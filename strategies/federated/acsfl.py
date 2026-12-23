"""ACS-FL: local DP plus DCT compression, with a single cluster.

The perturbation is a Laplace mechanism on the clipped weights.
"""
from .base import FedAvgStrategy


class ACSFLStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None,
                 epsilon=10.0, compression_ratio=0.5):
        super().__init__(model, clients, device, roster_size)
        self.epsilon = epsilon
        self.compression_ratio = compression_ratio

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        ranges = self.weight_ranges()
        updates, loss = self.collect(
            self.select_clients(participation_rate, round_idx),
            lambda c: c.local_update_acsfl(self.model, local_epochs, lr, self.epsilon,
                                           ranges, self.compression_ratio))
        self.model.load_state_dict(self.aggregate(updates))
        return {"train_loss": loss}
