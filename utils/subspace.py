"""Class subspaces from the global class covariance.

`SubspaceFunctionality` is an ideal functionality, not a multi-party
computation: it adds the clients' inputs in one process. Its interface matches
what the protocol opens, which is the class covariance and nothing else. Counts,
sums, and means stay inside the object.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class Subspace:
    basis: np.ndarray       # d_f x s_c, orthonormal columns
    projected_cov: np.ndarray  # s_c x s_c, U^T Sigma U

    @property
    def dim(self) -> int:
        return self.basis.shape[1]


class SubspaceFunctionality:
    def __init__(self) -> None:
        self.__sums: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}

    def submit(self, class_id: int, features: np.ndarray) -> None:
        x = np.asarray(features, dtype=np.float64)
        n, s, m = x.shape[0], x.sum(axis=0), x.T @ x
        if class_id in self.__sums:
            n0, s0, m0 = self.__sums[class_id]
            n, s, m = n + n0, s + s0, m + m0
        self.__sums[class_id] = (n, s, m)

    def open_covariances(self) -> Dict[int, np.ndarray]:
        opened = {}
        for class_id, (n, s, m) in self.__sums.items():
            mean = s / n
            cov = m / n - np.outer(mean, mean)
            opened[class_id] = (cov + cov.T) / 2.0
        return opened


def subspace_from_covariance(cov: np.ndarray, max_dim: int = 15,
                             retained: float = 0.99, ridge: float = 1e-4) -> Subspace:
    """Smallest leading eigenspace that keeps `retained` of the mass, capped."""
    d = cov.shape[0]
    values, vectors = np.linalg.eigh(cov + ridge * np.eye(d))
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0.0), vectors[:, order]
    mass = np.cumsum(values) / values.sum()
    dim = int(np.searchsorted(mass, retained)) + 1
    dim = max(1, min(dim, max_dim, d))
    basis = vectors[:, :dim]
    return Subspace(basis, basis.T @ cov @ basis)
