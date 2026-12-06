"""Kernel maximum-mean-discrepancy monitor with a frozen RBF bandwidth."""

from __future__ import annotations

import numpy as np

from szrel.monitor.base import Monitor


def median_heuristic_gamma(x: np.ndarray, rng: np.random.Generator,
                           max_pairs: int = 2000) -> float:
    """RBF gamma from the median pairwise squared distance of `x`.

    gamma = 1 / (2 * median_sq_dist). Subsampled to `max_pairs` rows so the
    heuristic costs the same regardless of reference size. A degenerate median
    (all points identical) falls back to gamma = 1.0.
    """
    n = x.shape[0]
    if n > max_pairs:
        x = x[rng.choice(n, max_pairs, replace=False)]
    sq = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    med = np.median(sq[np.triu_indices_from(sq, k=1)]) if x.shape[0] > 1 else 0.0
    return 1.0 / (2.0 * med) if med > 0 else 1.0


def mmd2_unbiased(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    """Unbiased MMD^2 estimator with an RBF kernel (Gretton et al. 2012, Lemma 6).

    Diagonal self-similarity terms are excluded from the within-sample means,
    which is what makes the estimator unbiased (and lets it go slightly
    negative when the two samples really are from the same distribution).
    """
    n, m = x.shape[0], y.shape[0]
    if n < 2 or m < 2:
        return 0.0
    kxx = np.exp(-gamma * _sqdist(x, x))
    kyy = np.exp(-gamma * _sqdist(y, y))
    kxy = np.exp(-gamma * _sqdist(x, y))
    sum_xx = kxx.sum() - np.trace(kxx)
    sum_yy = kyy.sum() - np.trace(kyy)
    return sum_xx / (n * (n - 1)) + sum_yy / (m * (m - 1)) - 2.0 * kxy.mean()


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.einsum("ij,ij->i", a, a)[:, None]
    bb = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)


class MMDMonitor(Monitor):
    """Two-sample MMD between reference and incoming detector scores.

    The bandwidth is set by the median heuristic on the reference sample at
    `fit_reference` time and then frozen -- it is part of `config_hash`. This
    matters: re-estimating gamma per look would make the statistic's null
    distribution drift with the data it is meant to be testing.

    `max_batch` caps how many rows of a look enter the statistic (subsampled
    with the frozen seed). MMD is O(n^2); without a cap the statistic becomes
    both slow and increasingly sensitive at later looks purely because the
    sample grew, which would confound shift with sample size.
    """

    name = "mmd"

    def __init__(self, *, max_batch: int = 512, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_batch = max_batch
        self._gamma: float | None = None

    def _fit(self, reference: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        self._gamma = median_heuristic_gamma(reference, rng)

    def _frozen_params(self) -> dict:
        return {"gamma": round(float(self._gamma), 12), "max_batch": self.max_batch}

    def _subsample(self, a: np.ndarray, tag: int) -> np.ndarray:
        if a.shape[0] <= self.max_batch:
            return a
        rng = np.random.default_rng(self.seed + tag)
        return a[rng.choice(a.shape[0], self.max_batch, replace=False)]

    def _statistic(self, reference: np.ndarray, batch: np.ndarray) -> float:
        x = self._subsample(reference, 1)
        y = self._subsample(batch, 2)
        return mmd2_unbiased(x, y, self._gamma)
