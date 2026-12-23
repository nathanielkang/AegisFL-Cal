"""Federated client: local training, baseline perturbations, class statistics."""
import math
import time
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import scipy.fft
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from utils.data_loader import collate_batch
from utils.features import extract_features, split_batch
from utils.attacks import apply_attack
from utils.fixed_point import (Band, encode_statistics, satisfies_relation,
                               subsample_class)
from utils.relation import IdealRelation
from utils.subspace import Subspace, SubspaceFunctionality
from utils.threshold_rlwe import (Ciphertext, KeyShare, PublicKey, encrypt,
                                  sample_encryption_randomness)

LR_DECAY = 0.98  # per local epoch
MOMENTUM = 0.9


@dataclass
class Submission:
    """What one client sends for one class in one round."""
    client_id: int
    class_id: int
    ciphertext: Optional[Ciphertext] = None  # encrypted mode
    statistics: Optional[List[int]] = None   # integer and off modes


def dataset_labels(dataset) -> np.ndarray:
    """Integer labels without loading the samples where the dataset stores them."""
    if isinstance(dataset, Subset):
        return dataset_labels(dataset.dataset)[np.asarray(dataset.indices, dtype=np.int64)]
    for name in ("targets", "labels", "_labels"):
        stored = getattr(dataset, name, None)
        if isinstance(stored, (torch.Tensor, np.ndarray)):
            return np.asarray(stored, dtype=np.int64)
        if stored is not None:
            return np.asarray([int(v) for v in stored], dtype=np.int64)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


class Client:
    def __init__(self, client_id: int, dataset: Subset, labels: np.ndarray,
                 device: torch.device, batch_size: int = 32,
                 n_max: int = 1 << 18, attack: str = "none",
                 subsample_seed: int = 0):
        if len(dataset) == 0:
            raise ValueError(f"client {client_id} has no data")
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.num_samples = len(dataset)
        self.label_counts = Counter(int(v) for v in labels)
        self.key_share: Optional[KeyShare] = None
        self.n_max = n_max
        self.attack = attack
        self.subsample_rng = np.random.default_rng(subsample_seed + 10007 * client_id)

        base = dataset.dataset if isinstance(dataset, Subset) else dataset
        collate = collate_batch if hasattr(base, "vocab_size") else None
        size = min(batch_size, self.num_samples)
        # Only a trailing batch of one is dropped (batch normalization needs two).
        self.train_loader = DataLoader(
            dataset, batch_size=size, shuffle=True, collate_fn=collate,
            drop_last=self.num_samples > size and self.num_samples % size == 1)
        # Statistics use every sample.
        self.full_loader = DataLoader(
            dataset, batch_size=256, shuffle=False, collate_fn=collate)

    # ------------------------------------------------------------------ training
    def _train(self, global_model: nn.Module, epochs: int, lr: float,
               grad_clip: Optional[float] = None):
        """SGD with momentum from the broadcast model. Returns (model, mean loss)."""
        model = deepcopy(global_model).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=LR_DECAY)
        criterion = nn.CrossEntropyLoss()
        model.train()
        if self.num_samples == 1:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

        total, batches = 0.0, 0
        for _ in range(epochs):
            for batch in self.train_loader:
                inputs, target = split_batch(batch, self.device)
                if target.numel() == 0:
                    continue
                optimizer.zero_grad()
                loss = criterion(model(*inputs), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"client {self.client_id}: non-finite training loss")
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                total += loss.item()
                batches += 1
            scheduler.step()
        return model, total / max(1, batches)

    def local_update(self, global_model, epochs, lr):
        model, loss = self._train(global_model, epochs, lr)
        return model.state_dict(), loss

    # ----------------------------------------------------------------- baselines
    def local_update_ldpfl(self, global_model, epochs, lr, epsilon, ranges):
        """Clip each weight to its layer range, then the two-point LDP mechanism."""
        model, loss = self._train(global_model, epochs, lr)
        ratio = 1.0 / math.tanh(epsilon / 2.0)  # (e^eps + 1) / (e^eps - 1)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in ranges:
                    continue
                center, radius = ranges[name]
                if radius <= 0:
                    param.fill_(center)
                    continue
                offset = param.clamp(center - radius, center + radius) - center
                p_high = 0.5 + offset / (2.0 * radius * ratio)
                high = torch.rand_like(param) < p_high
                param.copy_(torch.where(high, center + radius * ratio,
                                        center - radius * ratio))
        return model.state_dict(), loss

    def local_update_acsfl(self, global_model, epochs, lr, epsilon, ranges, keep_ratio):
        """Clip, add Laplace noise of scale 2r/eps, keep the largest DCT coefficients."""
        model, loss = self._train(global_model, epochs, lr)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name not in ranges:
                    continue
                center, radius = ranges[name]
                value = param.clamp(center - radius, center + radius)
                if radius > 0:
                    value = value + torch.distributions.Laplace(
                        0.0, 2.0 * radius / epsilon).sample(value.shape).to(value)
                if keep_ratio < 1.0 and value.numel() > 1:
                    coeff = scipy.fft.dct(value.flatten().cpu().numpy(), norm="ortho")
                    keep = max(1, int(coeff.size * keep_ratio))
                    dropped = np.argpartition(np.abs(coeff), coeff.size - keep)[:coeff.size - keep]
                    coeff[dropped] = 0.0
                    value = torch.from_numpy(
                        scipy.fft.idct(coeff, norm="ortho")).to(param).view_as(param)
                param.copy_(value)
        return model.state_dict(), loss

    def local_update_fedmps(self, global_model, epochs, lr, sigma, server_direction):
        """Keep update entries whose sign matches the last server update, then add
        Gaussian noise to the kept entries. Before any server update, keep all."""
        reference = {n: p.detach().clone() for n, p in global_model.named_parameters()}
        model, loss = self._train(global_model, epochs, lr)
        with torch.no_grad():
            for name, param in model.named_parameters():
                delta = param - reference[name]
                if server_direction is None:
                    mask = torch.ones_like(delta)
                else:
                    mask = (torch.sign(delta) == torch.sign(server_direction[name])).to(delta)
                noise = sigma * torch.randn_like(delta)
                param.copy_(reference[name] + mask * (delta + noise))
        return model.state_dict(), loss

    # ---------------------------------------------------------- class statistics
    def _features_by_class(self, model) -> Dict[int, np.ndarray]:
        features, labels = extract_features(model, self.full_loader, self.device)
        features = features.to(torch.float64).numpy()
        labels = labels.numpy()
        return {int(c): features[labels == c] for c in np.unique(labels)}

    def submit_to_subspace(self, model, functionality: SubspaceFunctionality) -> None:
        for class_id, x in self._features_by_class(model).items():
            functionality.submit(class_id, x)

    def prepare_submissions(self, model, subspaces: Dict[int, Subspace],
                            bands: Dict[int, Band], round_idx: int, security: str,
                            public_key: Optional[PublicKey], relation: IdealRelation,
                            counters: Dict[str, float], *,
                            taus: Optional[Dict[int, List[int]]] = None,
                            relation_name: str = "full") -> List[Submission]:
        """Project, cap the class count, encode, self-check, then encrypt.

        A client whose statistics violate the relation abstains for that class.
        A malicious client rewrites the packed triple before the self-check.
        """
        out = []
        taus = taus or {}
        for class_id, x in self._features_by_class(model).items():
            if class_id not in subspaces:
                continue
            projected = subsample_class(
                x @ subspaces[class_id].basis, self.n_max, self.subsample_rng)
            w = encode_statistics(projected)
            band = bands[class_id]
            if self.attack != "none":
                w = apply_attack(w, band, self.attack, self.n_max, round_idx)
            if security == "off":
                out.append(Submission(self.client_id, class_id, statistics=w))
                continue
            tau = taus.get(class_id)
            if not satisfies_relation(w, band, n_max=self.n_max, tau=tau,
                                      relation=relation_name):
                counters["abstained"] += 1
                continue
            if security == "integer":
                out.append(Submission(self.client_id, class_id, statistics=w))
                continue
            start = time.perf_counter()
            randomness = sample_encryption_randomness()
            ciphertext = encrypt(public_key, w, randomness)
            counters["encrypt_s"] += time.perf_counter() - start
            counters["ciphertext_bytes"] += ciphertext.num_bytes
            relation.prove(public_key, ciphertext, band, class_id, round_idx,
                           self.client_id, w, randomness, n_max=self.n_max,
                           tau=tau, relation=relation_name)
            out.append(Submission(self.client_id, class_id, ciphertext=ciphertext))
        return out
