"""Federated averaging, and the helpers shared by every strategy."""
import random
from typing import Callable, Dict, List, Optional, Tuple

import torch


class FedAvgStrategy:
    def __init__(self, model, clients, device, roster_size: Optional[int] = None):
        """`roster_size` is N. It can exceed len(clients), because a Dirichlet
        split may leave some clients without data."""
        self.model = model
        self.clients = clients
        self.device = device
        self.roster_size = roster_size or len(clients)

    def select_clients(self, participation_rate: float,
                       round_idx: Optional[int] = None) -> List:
        wanted = max(1, round(participation_rate * self.roster_size))
        if wanted > len(self.clients):
            raise ValueError(f"{wanted} participants requested, "
                             f"only {len(self.clients)} clients hold data")
        # A dedicated generator keeps the participant set identical across
        # methods for a given seed and round, independent of other RNG use.
        rng = getattr(self, "selection_rng", None)
        if rng is None or round_idx is None:
            return random.sample(self.clients, wanted)
        order = list(self.clients)
        rng.shuffle(order)
        return order[:wanted]

    def aggregate(self, updates: List[Tuple[Dict, int]]) -> Dict:
        """Sample-weighted average. Integer buffers keep their current value."""
        total = sum(n for _, n in updates)
        merged = {}
        for key, current in self.model.state_dict().items():
            if not current.is_floating_point():
                merged[key] = current.clone()
                continue
            acc = torch.zeros_like(current)
            for state, n in updates:
                acc += (n / total) * state[key].to(current)
            merged[key] = acc
        return merged

    def collect(self, participants, update: Callable):
        """Run `update(client) -> (state_dict, loss)` for every participant."""
        updates, losses = [], []
        for client in participants:
            state, loss = update(client)
            updates.append((state, client.num_samples))
            losses.append(loss)
        return updates, sum(losses) / len(losses)

    def weight_ranges(self) -> Dict[str, Tuple[float, float]]:
        """Center and radius of each trainable layer of the broadcast model."""
        ranges = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                low, high = param.min().item(), param.max().item()
                ranges[name] = ((low + high) / 2.0, (high - low) / 2.0)
        return ranges

    def run_round(self, round_idx, participation_rate, local_epochs, lr) -> Dict[str, float]:
        updates, loss = self.collect(
            self.select_clients(participation_rate, round_idx),
            lambda c: c.local_update(self.model, local_epochs, lr))
        self.model.load_state_dict(self.aggregate(updates))
        return {"train_loss": loss}
