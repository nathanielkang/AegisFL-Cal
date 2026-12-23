"""Plaintext CCVR: Gaussian virtual features from full class moments.

This is the published calibrator, not the protected protocol with security
switched off. Each participant reports the count, mean, and covariance of its
full-dimensional class features. The server pools those moments, draws Gaussian
virtual features, and retrains the classifier. No projection, band, or
encryption is applied.
"""
import math
from copy import deepcopy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from utils.features import extract_features, get_classifier
from utils.fixed_point import floor_eigenvalues

from .base import FedAvgStrategy

VALIDATION_FRACTION = 0.2


class CCVRStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None, *,
                 synthetic_ratio: float, calibration_epochs: int,
                 calibration_lr: float, calibration_batch_size: int = 64,
                 calibration_patience: int = 3, seed: int = 0):
        super().__init__(model, clients, device, roster_size)
        self.synthetic_ratio = synthetic_ratio
        self.calibration_epochs = calibration_epochs
        self.calibration_lr = calibration_lr
        self.calibration_batch_size = calibration_batch_size
        self.calibration_patience = calibration_patience
        self.rng = np.random.default_rng(seed)
        self.moments: Dict[int, tuple] = {}

    def _pool_moments(self, participants) -> None:
        sums = {}
        for client in participants:
            features, labels = extract_features(self.model, client.full_loader, self.device)
            features = features.to(torch.float64).numpy()
            labels = labels.numpy()
            for class_id in np.unique(labels):
                x = features[labels == class_id]
                n, s, m = x.shape[0], x.sum(axis=0), x.T @ x
                if int(class_id) in sums:
                    n0, s0, m0 = sums[int(class_id)]
                    n, s, m = n + n0, s + s0, m + m0
                sums[int(class_id)] = (n, s, m)
        pooled = {}
        for class_id, (n, s, m) in sums.items():
            mean = s / n
            cov = m / n - np.outer(mean, mean) if n > 1 else np.eye(mean.shape[0])
            pooled[class_id] = (int(n), mean, floor_eigenvalues(cov, 1e-6))
        if pooled:
            self.moments = pooled

    def _draw(self, per_class: int):
        features, labels = [], []
        for class_id, (_n, mean, cov) in sorted(self.moments.items()):
            draw = self.rng.multivariate_normal(mean, cov, size=per_class)
            features.append(draw)
            labels.append(np.full(per_class, class_id, dtype=np.int64))
        x = torch.from_numpy(np.concatenate(features)).to(self.device, torch.float32)
        y = torch.from_numpy(np.concatenate(labels)).to(self.device)
        return x, y

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        participants = self.select_clients(participation_rate, round_idx)
        updates, loss = self.collect(
            participants, lambda c: c.local_update(self.model, local_epochs, lr))
        self.model.load_state_dict(self.aggregate(updates))
        self._pool_moments(participants)
        metrics = {"train_loss": loss}
        metrics.update(self._calibrate())
        return metrics

    def _calibrate(self) -> Dict[str, float]:
        if not self.moments:
            return {}
        total = sum(n for n, _mean, _cov in self.moments.values())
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
