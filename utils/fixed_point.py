"""Fixed-point class statistics, the acceptance predicate, and server moments.

Every projected coordinate is clipped to [-Z, Z] and rounded to the lattice
2^-f Z before the sums are formed. A client's triple (n, S, O) is encoded as
n, the s sums, and the upper triangle of O, so symmetry holds by construction.
At s = 15 that is 1 + 15 + 15*16/2 = 136 entries. The acceptance predicate is
evaluated on Python integers.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

FRACTION_BITS = 8
CLIP = 16.0
SCALE = 1 << FRACTION_BITS
KAPPA_V = 3.0
COUNT_CAP_POWER = 18
COUNT_CAP_FACTOR = 10

# Aggregate box that the public count cap makes a consequence of the relation:
# 30 * 2^18 < 2^23, |S| <= 2^35, |O| <= 2^47.
AGGREGATE_BOUNDS = (1 << 23, 1 << 35, 1 << 47)

Band = Tuple[List[int], List[int]]


@dataclass
class Moments:
    """Decrypted moments of one class in its projected space."""
    count: int
    mean: np.ndarray
    cov: np.ndarray

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def packed_length(dim: int) -> int:
    return 1 + dim + dim * (dim + 1) // 2


def upper_triangle_indices(dim: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(dim) for j in range(i, dim)]


def count_cap(train_size: int, num_clients: int) -> int:
    """Public per-class count cap: min(2^18, 10 * ceil(|D_fit| / N)).

    `train_size` is the fit split after the 10 percent validation hold-out.
    """
    if train_size < 1 or num_clients < 1:
        raise ValueError("train size and client count must be positive")
    per_client = int(np.ceil(train_size / num_clients))
    return min(1 << COUNT_CAP_POWER, COUNT_CAP_FACTOR * per_client)


def subsample_class(z: np.ndarray, n_max: int, rng: np.random.Generator) -> np.ndarray:
    """Keep a uniform subset of n_max rows when a client exceeds the count cap."""
    z = np.asarray(z)
    if z.shape[0] <= n_max:
        return z
    chosen = rng.choice(z.shape[0], size=n_max, replace=False)
    return z[np.sort(chosen)]


def encode_statistics(z: np.ndarray) -> List[int]:
    """Return [n, 2^f S, 2^{2f} upper triangle of O] for projected samples z."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("encode_statistics needs a non-empty (n, s) array")
    if not np.isfinite(z).all():
        raise ValueError("projected features contain NaN or Inf")
    lattice = np.rint(np.clip(z, -CLIP, CLIP) * SCALE).astype(np.int64)
    sums = lattice.sum(axis=0)
    outer = lattice.T @ lattice
    packed = [int(lattice.shape[0])] + [int(v) for v in sums]
    for i, j in upper_triangle_indices(lattice.shape[1]):
        packed.append(int(outer[i, j]))
    return packed


def unpack_outer(w: Sequence[int], dim: int) -> np.ndarray:
    """Rebuild a symmetric outer-product matrix from the packed upper triangle."""
    outer = np.zeros((dim, dim), dtype=np.float64)
    cursor = 1 + dim
    for i, j in upper_triangle_indices(dim):
        value = float(w[cursor])
        outer[i, j] = value
        outer[j, i] = value
        cursor += 1
    return outer


def clip_box_band(dim: int) -> Band:
    """Cold-start mean band: the clip box [-Z, Z] in lattice units."""
    edge = int(CLIP * SCALE)
    return [-edge] * dim, [edge] * dim


def make_band(center: np.ndarray, std: np.ndarray, kappa: float) -> Band:
    """Band center +/- kappa * std, rounded outward, then clamped to [-Z, Z]."""
    center = np.asarray(center, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    edge = CLIP * SCALE
    lo = np.clip(np.floor((center - kappa * std) * SCALE), -edge, edge)
    hi = np.clip(np.ceil((center + kappa * std) * SCALE), -edge, edge)
    lo = np.minimum(lo, hi)
    return [int(v) for v in lo], [int(v) for v in hi]


def variance_caps(std: np.ndarray, kappa_v: float = KAPPA_V) -> List[int]:
    """Per-coordinate tau_j = kappa_v * sigma_j, rounded outward, clamped to [0, Z]."""
    std = np.asarray(std, dtype=np.float64)
    edge = CLIP * SCALE
    tau = np.clip(np.ceil(np.maximum(kappa_v * std, 0.0) * SCALE), 0, edge)
    return [int(v) for v in tau]


def within_box(w: Sequence[int], dim: int, bounds: Tuple[int, int, int]) -> bool:
    n_max, s_max, o_max = bounds
    if len(w) != packed_length(dim):
        return False
    return (0 <= w[0] <= n_max
            and all(abs(v) <= s_max for v in w[1:1 + dim])
            and all(abs(v) <= o_max for v in w[1 + dim:]))


def _diagonal_and_off(w: Sequence[int], dim: int):
    outer = {}
    cursor = 1 + dim
    for i, j in upper_triangle_indices(dim):
        outer[(i, j)] = w[cursor]
        cursor += 1
    return outer


def satisfies_relation(w: Sequence[int], band: Band, *,
                       n_max: int,
                       tau: Optional[Sequence[int]] = None,
                       relation: str = "full") -> bool:
    """Acceptance predicate on the packed integer triple.

    relation='mean' is the mean-only check: 1 <= n, the mean band, and
    the Cauchy-Schwarz lower bound on each diagonal. relation='full' adds the
    public count cap, the variance cap, and the off-diagonal bound. The band
    and tau are assumed already clamped.
    """
    if relation not in ("mean", "full"):
        raise ValueError("relation must be 'mean' or 'full'")
    lo, hi = band
    dim = len(lo)
    if len(w) != packed_length(dim):
        return False
    n = w[0]
    if n < 1:
        return False
    if relation == "full" and n > n_max:
        return False
    outer = _diagonal_and_off(w, dim)
    off_limit = n * int(CLIP) ** 2 * (SCALE ** 2)
    for j in range(dim):
        s_j = w[1 + j]
        o_jj = outer[(j, j)]
        if not n * lo[j] <= s_j <= n * hi[j]:
            return False
        variance = n * o_jj - s_j * s_j
        if variance < 0:
            return False
        if relation == "full":
            if tau is None or len(tau) != dim:
                return False
            if variance > (n * n) * (tau[j] * tau[j]):
                return False
    if relation == "full":
        for (i, j), value in outer.items():
            if abs(value) > off_limit:
                return False
    return True


def add_statistics(vectors: Sequence[Sequence[int]]) -> List[int]:
    return [sum(column) for column in zip(*vectors)]


def moments_from_aggregate(w: Sequence[int], dim: int, fallback_cov: np.ndarray,
                           eig_floor: float = 1e-6) -> Moments:
    """Mean and floored sample covariance from an exact integer aggregate.

    With a single sample there is no sample covariance, so the projected global
    covariance is used in its place.
    """
    n = int(w[0])
    if n < 1:
        raise ValueError("aggregate count must be at least one")
    s = np.array(w[1:1 + dim], dtype=np.float64) / SCALE
    o = unpack_outer(w, dim) / SCALE ** 2
    mean = s / n
    cov = np.array(fallback_cov, dtype=np.float64) if n == 1 \
        else (o - np.outer(s, s) / n) / (n - 1)
    return Moments(n, mean, floor_eigenvalues(cov, eig_floor))


def floor_eigenvalues(matrix: np.ndarray, floor: float) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    out = (vectors * np.maximum(values, floor)) @ vectors.T
    return (out + out.T) / 2.0
