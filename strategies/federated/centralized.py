"""Centralized reference: the same network trained on the pooled training set."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.features import split_batch

from .base import FedAvgStrategy

LR_DECAY = 0.98
MOMENTUM = 0.9


class CentralizedStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None, *,
                 dataset, batch_size: int = 64, epochs_per_round: int = 1,
                 collate=None):
        super().__init__(model, clients, device, roster_size)
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                 collate_fn=collate)
        self.epochs_per_round = epochs_per_round

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        model = self.model
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=LR_DECAY)
        criterion = nn.CrossEntropyLoss()
        model.train()
        total, batches = 0.0, 0
        for _ in range(self.epochs_per_round):
            for batch in self.loader:
                inputs, target = split_batch(batch, self.device)
                if target.numel() == 0:
                    continue
                optimizer.zero_grad()
                loss = criterion(model(*inputs), target)
                loss.backward()
                optimizer.step()
                total += loss.item()
                batches += 1
            scheduler.step()
        return {"train_loss": total / max(1, batches)}
