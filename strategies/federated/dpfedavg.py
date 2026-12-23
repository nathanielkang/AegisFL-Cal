"""DP-FedAvg: clip each client update, average uniformly, add Gaussian noise."""
import math

import torch
from scipy.optimize import brentq
from scipy.stats import norm

from .base import FedAvgStrategy


def gaussian_noise_multiplier(epsilon: float, delta: float) -> float:
    """Smallest sigma/sensitivity giving (epsilon, delta)-DP for one release.

    Uses the exact Gaussian-mechanism condition. The textbook formula
    sqrt(2 ln(1.25/delta))/epsilon is only valid for epsilon <= 1.
    """
    def excess(z):
        return (norm.cdf(0.5 / z - epsilon * z)
                - math.exp(epsilon + norm.logcdf(-0.5 / z - epsilon * z)) - delta)
    return brentq(excess, 1e-3, 1e3)


class DPFedAvgStrategy(FedAvgStrategy):
    """The budget is per round. It is not composed over the training run."""

    def __init__(self, model, clients, device, roster_size=None,
                 epsilon=10.0, delta=1e-5, clip_norm=5.0):
        super().__init__(model, clients, device, roster_size)
        self.clip_norm = clip_norm
        self.noise_multiplier = gaussian_noise_multiplier(epsilon, delta)

    def _released_tensors(self):
        """Each trainable parameter once, plus floating-point buffers."""
        yield from ((n, p) for n, p in self.model.named_parameters() if p.requires_grad)
        yield from ((n, b) for n, b in self.model.named_buffers() if b.is_floating_point())

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        participants = self.select_clients(participation_rate, round_idx)
        updates, loss = self.collect(
            participants, lambda c: c.local_update(self.model, local_epochs, lr))
        targets = dict(self._released_tensors())
        mean_delta = {n: torch.zeros_like(t) for n, t in targets.items()}
        for state, _ in updates:
            delta = {n: state[n].to(t) - t.detach() for n, t in targets.items()}
            norm_sq = sum(float(d.double().pow(2).sum()) for d in delta.values())
            factor = min(1.0, self.clip_norm / (math.sqrt(norm_sq) + 1e-12))
            for n, d in delta.items():
                mean_delta[n] += factor * d / len(updates)

        # Uniform weights: one client moves the average by at most clip / m.
        std = self.noise_multiplier * self.clip_norm / len(updates)
        with torch.no_grad():
            for n, t in targets.items():
                t.add_(mean_delta[n] + std * torch.randn_like(t))
                if n.endswith("running_var"):
                    t.clamp_(min=1e-5)
        return {"train_loss": loss}
