"""AdapLDP-FL: per-weight two-point local DP with layer-wise ranges, no shuffling."""
from .base import FedAvgStrategy


class LDPFLStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None, epsilon=10.0):
        super().__init__(model, clients, device, roster_size)
        self.epsilon = epsilon

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        ranges = self.weight_ranges()
        updates, loss = self.collect(
            self.select_clients(participation_rate, round_idx),
            lambda c: c.local_update_ldpfl(self.model, local_epochs, lr,
                                           self.epsilon, ranges))
        self.model.load_state_dict(self.aggregate(updates))
        return {"train_loss": loss}
