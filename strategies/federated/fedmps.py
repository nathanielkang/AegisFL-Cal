"""Fed-MPS: sign-consistent parameter selection with Gaussian perturbation.

The noise level sigma is set directly; epsilon and delta are its nominal budget
and are recorded in the run configuration.
"""
from .base import FedAvgStrategy


class FedMPSStrategy(FedAvgStrategy):
    def __init__(self, model, clients, device, roster_size=None, sigma=0.01):
        super().__init__(model, clients, device, roster_size)
        self.sigma = sigma
        self.server_direction = None

    def run_round(self, round_idx, participation_rate, local_epochs, lr):
        before = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        updates, loss = self.collect(
            self.select_clients(participation_rate, round_idx),
            lambda c: c.local_update_fedmps(self.model, local_epochs, lr,
                                            self.sigma, self.server_direction))
        self.model.load_state_dict(self.aggregate(updates))
        self.server_direction = {n: p.detach() - before[n]
                                 for n, p in self.model.named_parameters()}
        return {"train_loss": loss}
