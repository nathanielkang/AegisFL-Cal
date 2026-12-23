"""AegisFL-Cal: classifier calibration from verified class-conditional aggregates.

Security modes
  encrypted  threshold encryption, relation check through an ideal functionality,
             t-of-n decryption of the verified sum only
  integer    same fixed-point arithmetic, band check, abstention, and quorum, but
             the sum is formed in the clear. Decryption is exact, so the
             calibrator receives the same integers as in encrypted mode. Offers
             no confidentiality; meant for accuracy experiments.
  off        no band check, no encryption, no quorum ("w/o security")
"""
import math
import time
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from utils.features import get_classifier
from utils.fixed_point import (AGGREGATE_BOUNDS, Band, Moments,
                               add_statistics, clip_box_band, make_band,
                               moments_from_aggregate, packed_length,
                               variance_caps, within_box)
from utils.relation import IdealRelation
from utils.subspace import Subspace, SubspaceFunctionality, subspace_from_covariance
from utils.synthetic_generation import sample_projected
from utils.threshold_rlwe import (add_ciphertexts, combine, partial_decrypt,
                                  setup_committee, threshold_for)

from .base import FedAvgStrategy

SECURITY_MODES = ("encrypted", "integer", "off")
RELATION_MODES = ("mean", "full")
VALIDATION_FRACTION = 0.2
MAX_RESTARTS = 3


class AegisFLCalStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None, *, data_type: str,
                 synthetic_ratio: float, calibration_epochs: int, calibration_lr: float,
                 security: str = "encrypted", max_subspace_dim: int = 15,
                 variance_retained: float = 0.99, kappa: float = 3.0,
                 v_min: int = 3,
                 offline_probability: float = 0.0, calibration_batch_size: int = 64,
                 calibration_patience: int = 3, seed: int = 0,
                 n_max: int = 1 << 18, relation: str = "full"):
        super().__init__(model, clients, device, roster_size)
        if security not in SECURITY_MODES:
            raise ValueError(f"security must be one of {SECURITY_MODES}")
        if relation not in RELATION_MODES:
            raise ValueError(f"relation must be one of {RELATION_MODES}")
        if v_min < 1:
            raise ValueError("v_min must be at least 1")
        self.data_type = data_type
        self.security = security
        self.relation = relation
        self.max_subspace_dim = max_subspace_dim
        self.variance_retained = variance_retained
        self.kappa = kappa
        self.v_min = v_min
        self.offline_probability = offline_probability
        self.synthetic_ratio = synthetic_ratio
        self.calibration_epochs = calibration_epochs
        self.calibration_lr = calibration_lr
        self.calibration_batch_size = calibration_batch_size
        self.calibration_patience = calibration_patience
        self.n_max = n_max
        self.rng = np.random.default_rng(seed)
        # Separate stream: the number of dropout draws depends on the security mode,
        # and it must not shift the synthetic features drawn from self.rng.
        self.dropout_rng = np.random.default_rng([seed, 1])

        self.subspaces: Dict[int, Subspace] = {}
        self.bands: Dict[int, Band] = {}
        self.taus: Dict[int, List[int]] = {}
        self.moments: Dict[int, Moments] = {}

    # ----------------------------------------------------------------- setup
    def discover_subspaces(self) -> None:
        """Run once before training. Only the class covariances are opened."""
        functionality = SubspaceFunctionality()
        for client in self.clients:
            client.submit_to_subspace(self.model, functionality)
        for class_id, cov in functionality.open_covariances().items():
            subspace = subspace_from_covariance(
                cov, self.max_subspace_dim, self.variance_retained)
            self.subspaces[class_id] = subspace
            scale = np.sqrt(np.maximum(np.diag(subspace.projected_cov), 0.0))
            self.bands[class_id] = clip_box_band(subspace.dim)
            self.taus[class_id] = variance_caps(scale)

    # ----------------------------------------------------------------- round
    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        if not self.subspaces:
            self.discover_subspaces()
        participants = self.select_clients(participation_rate, round_idx)
        counters = defaultdict(float)
        relation = IdealRelation()

        public_key = None
        if self.security == "encrypted":
            start = time.perf_counter()
            public_key, shares = setup_committee([c.client_id for c in participants])
            for client in participants:
                client.key_share = shares[client.client_id]
            del shares
            counters["keygen_s"] += time.perf_counter() - start

        submissions = defaultdict(list)

        def update(client):
            for item in client.prepare_submissions(
                    self.model, self.subspaces, self.bands, round_idx, self.security,
                    public_key, relation, counters, taus=self.taus,
                    relation_name=self.relation):
                submissions[item.class_id].append(item)
            return client.local_update(self.model, local_epochs, lr)

        updates, loss = self.collect(participants, update)
        self.model.load_state_dict(self.aggregate(updates))

        online = [c for c in participants if self.dropout_rng.random() >= self.offline_probability]
        needed = threshold_for(len(participants))
        metrics = {"train_loss": loss, "online": len(online)}
        if self.security == "off" or len(online) >= needed:
            self._update_moments(submissions, participants, online,
                                 round_idx, public_key, relation, counters)
            metrics.update(self._calibrate())
        else:
            metrics["calibration_skipped"] = 1
        for client in participants:
            client.key_share = None  # keys are fresh in every round

        metrics["classes_with_moments"] = len(self.moments)
        for name in ("accepted", "rejected", "abstained", "classes_opened",
                     "classes_outside_box", "restarts", "keygen_s", "encrypt_s",
                     "decrypt_s", "ciphertext_bytes"):
            metrics[name] = counters[name]
        return metrics

    def _committee_sum(self, verified, class_id, round_idx, public_key, relation,
                       counters):
        """Committee recheck: acceptance records, count, recomputed sum, then decrypt."""
        accepted = []
        for item in verified:
            if relation.verify(public_key, item.ciphertext, self.bands[class_id],
                               class_id, round_idx, item.client_id,
                               n_max=self.n_max, relation=self.relation):
                accepted.append(item)
        if len(accepted) != len(verified):
            counters["rejected"] += len(verified) - len(accepted)
        if not accepted:
            return None, []
        recomputed = add_ciphertexts([s.ciphertext for s in accepted])
        return recomputed, accepted

    def _decrypt_with_restarts(self, total, online, needed, dim, counters,
                               round_idx, class_id):
        """Open `total` with a threshold set. A dropout announces a new set.
        Every attempt uses a new attempt number. Members that already answered
        are treated as having sent a masked message for that attempt, so masks
        and floods are never reused."""
        pool = list(online)
        attempt = 1
        restarts = 0
        while restarts <= MAX_RESTARTS:
            if len(pool) < needed:
                return None
            decryptors = pool[:needed]
            chosen = [c.key_share.index for c in decryptors]
            dropped = []
            partials = []
            for client in decryptors:
                # Compute the masked partial even if a later dropout discards
                # this attempt, so the attempt number is consumed.
                partials.append(partial_decrypt(
                    client.key_share, total, chosen, round_idx=round_idx,
                    class_id=class_id, attempt=attempt))
                if self.dropout_rng.random() < self.offline_probability:
                    dropped.append(client)
            if dropped:
                counters["restarts"] += 1
                restarts += 1
                attempt += 1
                dropped_ids = {c.client_id for c in dropped}
                pool = [c for c in pool if c.client_id not in dropped_ids]
                continue
            return combine(total, partials, packed_length(dim))
        return None

    def _update_moments(self, submissions, participants, online, round_idx,
                        public_key, relation, counters) -> None:
        needed = threshold_for(len(participants))
        for class_id, items in submissions.items():
            if self.security == "encrypted":
                verified = [s for s in items if relation.verify(
                    public_key, s.ciphertext, self.bands[class_id], class_id,
                    round_idx, s.client_id, n_max=self.n_max,
                    relation=self.relation)]
            else:
                verified = items
            counters["accepted"] += len(verified)
            counters["rejected"] += len(items) - len(verified)
            if len(verified) < self.v_min:
                continue  # keep the last moments and band

            dim = self.subspaces[class_id].dim
            if self.security == "encrypted":
                start = time.perf_counter()
                total, accepted = self._committee_sum(
                    verified, class_id, round_idx, public_key, relation, counters)
                if total is None or len(accepted) < self.v_min:
                    counters["decrypt_s"] += time.perf_counter() - start
                    continue
                w = self._decrypt_with_restarts(
                    total, online, needed, dim, counters, round_idx, class_id)
                counters["decrypt_s"] += time.perf_counter() - start
                if w is None:
                    continue
            else:
                w = add_statistics([s.statistics for s in verified])
            counters["classes_opened"] += 1
            if w[0] < 1 or not within_box(w, dim, AGGREGATE_BOUNDS):
                counters["classes_outside_box"] += 1
                continue  # exact recovery is not claimed outside the box

            moments = moments_from_aggregate(w, dim, self.subspaces[class_id].projected_cov)
            self.moments[class_id] = moments
            self.bands[class_id] = make_band(moments.mean, moments.std, self.kappa)
            self.taus[class_id] = variance_caps(moments.std)

    # ----------------------------------------------------------- calibration
    def _draw(self, per_class: int):
        features: List[np.ndarray] = []
        labels: List[np.ndarray] = []
        for class_id, moments in sorted(self.moments.items()):
            z = sample_projected(moments, per_class, self.data_type, self.rng)
            features.append(z @ self.subspaces[class_id].basis.T)
            labels.append(np.full(per_class, class_id, dtype=np.int64))
        x = torch.from_numpy(np.concatenate(features)).to(self.device, torch.float32)
        y = torch.from_numpy(np.concatenate(labels)).to(self.device)
        return x, y

    def _calibrate(self) -> Dict[str, float]:
        """Retrain the final classifier on class-balanced synthetic features."""
        if not self.moments:
            return {}
        total = sum(m.count for m in self.moments.values())
        per_class = math.ceil(self.synthetic_ratio * total / len(self.moments))
        x_train, y_train = self._draw(per_class)
        x_val, y_val = self._draw(max(1, math.ceil(VALIDATION_FRACTION * per_class)))

        head = get_classifier(self.model)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(head.parameters(), lr=self.calibration_lr)

        def validate():
            head.eval()
            with torch.no_grad():
                logits = head(x_val)
                return (criterion(logits, y_val).item(),
                        (logits.argmax(1) == y_val).float().mean().item())

        best_loss, best_acc = validate()
        best_state, stale, epochs_run = deepcopy(head.state_dict()), 0, 0
        for _ in range(self.calibration_epochs):
            head.train()
            order = torch.randperm(len(y_train), device=self.device)
            for idx in order.split(self.calibration_batch_size):
                optimizer.zero_grad()
                criterion(head(x_train[idx]), y_train[idx]).backward()
                optimizer.step()
            epochs_run += 1
            val_loss, val_acc = validate()
            if val_loss < best_loss:
                best_loss, best_acc = val_loss, val_acc
                best_state, stale = deepcopy(head.state_dict()), 0
            else:
                stale += 1
                if stale >= self.calibration_patience:
                    break
        head.load_state_dict(best_state)
        return {"synthetic_per_class": per_class, "calibration_epochs_run": epochs_run,
                "synthetic_val_loss": best_loss, "synthetic_val_accuracy": 100.0 * best_acc}
