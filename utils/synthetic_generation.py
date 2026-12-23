"""Copula sampler with Gaussian marginals in the projected class space.

text     Student-t copula, nu = max(3, min(10, 30 / sqrt(s)))
tabular  Gaussian copula when the mean absolute correlation is below 0.3,
         Clayton copula otherwise
image    Gaussian copula whose correlation is damped by distance on a grid

No draw is clamped, rescaled to match sample moments, or replaced by a fallback.
"""
import numpy as np
from scipy.stats import norm, t as student_t

from utils.fixed_point import Moments, floor_eigenvalues

CLAYTON_THRESHOLD = 0.3
_EPS = 1e-12


def correlation(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return (corr + corr.T) / 2.0


def _as_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Nearest usable correlation matrix: floor eigenvalues, then unit diagonal."""
    return correlation(floor_eigenvalues(matrix, floor))


def neighborhood_correlation(corr: np.ndarray) -> np.ndarray:
    """rho_ij * exp(-d_ij / ell) with coordinates laid out on a square grid."""
    dim = corr.shape[0]
    side = int(np.ceil(np.sqrt(dim)))
    idx = np.arange(dim)
    xy = np.stack([idx % side, idx // side], axis=1).astype(np.float64)
    dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    return _as_correlation(corr * np.exp(-dist / (np.sqrt(dim) / 4.0)))


def _gaussian_scores(corr, m, rng):
    chol = np.linalg.cholesky(_as_correlation(corr))
    return rng.standard_normal((m, corr.shape[0])) @ chol.T


def _student_t_scores(corr, m, rng):
    dim = corr.shape[0]
    nu = max(3.0, min(10.0, 30.0 / np.sqrt(dim)))
    mix = np.sqrt(rng.chisquare(nu, size=(m, 1)) / nu)
    u = student_t.cdf(_gaussian_scores(corr, m, rng) / mix, df=nu)
    return norm.ppf(np.clip(u, _EPS, 1.0 - _EPS))


def _clayton_scores(strength, dim, m, rng):
    """Marshall-Olkin sampler. Exchangeable, so it keeps one dependence level
    and cannot represent negative correlation."""
    tau = min(strength, 0.95)
    theta = 2.0 * tau / (1.0 - tau)
    frailty = rng.gamma(1.0 / theta, 1.0, size=(m, 1))
    ratio = rng.exponential(1.0, size=(m, dim)) / np.maximum(frailty, 1e-300)
    u = np.exp(-np.log1p(ratio) / theta)
    return norm.ppf(np.clip(u, _EPS, 1.0 - _EPS))


def sample_projected(moments: Moments, m: int, data_type: str,
                     rng: np.random.Generator) -> np.ndarray:
    """Draw m projected features z with marginals N(mean_i, std_i^2)."""
    corr = correlation(moments.cov)
    dim = corr.shape[0]
    if data_type == "text":
        scores = _student_t_scores(corr, m, rng)
    elif data_type == "image":
        scores = _gaussian_scores(neighborhood_correlation(corr), m, rng)
    elif data_type == "tabular":
        off_diagonal = np.abs(corr).sum() - dim
        strength = off_diagonal / (dim * (dim - 1)) if dim > 1 else 0.0
        scores = (_clayton_scores(strength, dim, m, rng)
                  if strength >= CLAYTON_THRESHOLD else _gaussian_scores(corr, m, rng))
    else:
        raise ValueError(f"unknown data type: {data_type}")
    return moments.mean + moments.std * scores
