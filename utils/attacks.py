"""Malicious submissions that stay inside, or try to leave, the acceptance relation.

These helpers rewrite an honest packed triple. They do not run a training loop.
"""
from typing import List, Sequence

from utils.fixed_point import CLIP, SCALE, packed_length, upper_triangle_indices

ATTACKS = ("none", "count", "variance", "offdiag", "band_edge")


def apply_attack(w: Sequence[int], band, attack: str, n_max: int,
                 round_idx: int) -> List[int]:
    """Return a rewritten packed triple for one malicious client and class."""
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack: {attack}")
    out = [int(v) for v in w]
    dim = len(band[0])
    if len(out) != packed_length(dim) or attack == "none":
        return out
    n = max(1, out[0])
    if attack == "count":
        # Inflate the count and scale the sums so the mean stays put.
        target = max(n_max, n)
        if n > 0:
            scale = target / n
            out[0] = target
            for j in range(dim):
                out[1 + j] = int(round(out[1 + j] * scale))
            cursor = 1 + dim
            for _ in upper_triangle_indices(dim):
                out[cursor] = int(round(out[cursor] * scale))
                cursor += 1
        return out
    if attack == "variance":
        # Push each diagonal to the clip limit while keeping the submitted mean.
        cursor = 1 + dim
        for i, j in upper_triangle_indices(dim):
            if i == j:
                out[cursor] = n * (int(CLIP) ** 2) * (SCALE ** 2)
            cursor += 1
        return out
    if attack == "offdiag":
        cursor = 1 + dim
        limit = n * (int(CLIP) ** 2) * (SCALE ** 2)
        for i, j in upper_triangle_indices(dim):
            if i != j:
                out[cursor] = limit
            cursor += 1
        return out
    # band_edge: walk the mean toward the clamped upper edge, farther each round.
    lo, hi = band
    step = min(1.0, 0.05 * max(1, round_idx))
    clip_hi = int(CLIP * SCALE)
    for j in range(dim):
        edge = min(hi[j], clip_hi)
        current = out[1 + j] / n
        moved = int(round((1.0 - step) * current + step * edge))
        out[1 + j] = n * moved if n else moved
    return out
