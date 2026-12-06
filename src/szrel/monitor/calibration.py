"""Dependence-aware calibration of sequential warning thresholds.

Two problems have to be solved together.

1. **Dependence.** EEG windows overlap and are strongly autocorrelated, so an
   i.i.d. permutation null badly understates the variance of any two-sample
   statistic and the monitor fires too often. We resample *contiguous blocks*
   (moving-block bootstrap, Kunsch 1989) of length `block_len` windows, which
   preserves short-range dependence within a block.

2. **Multiplicity across looks.** Thresholding each of `n_looks` looks at level
   alpha gives a cumulative false-warning rate far above alpha. We calibrate the
   whole trajectory at once: generate `n_boot` null trajectories, standardise
   each look, and find the single critical constant `c` such that the maximum
   standardised statistic over all looks exceeds `c` with probability alpha.
   The familywise error is then alpha by construction, up to Monte Carlo error.

`spending` shapes how alpha is distributed across looks:
  - "pocock"          : equal weight at every look (constant boundary on the
                        standardised scale) -- sensitive early, the usual choice
                        when an early warning is as valuable as a late one.
  - "obrien_fleming"  : conservative early, liberal late; weights follow
                        1/sqrt(k/K), so early looks need a larger excursion.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def split_into_looks(stream: np.ndarray, n_looks: int) -> list[np.ndarray]:
    """Split a stream into `n_looks` accumulating prefixes.

    Look k sees the first (k+1)/n_looks of the stream, which is what a monitor
    watching data arrive would actually have. Returns a list of arrays, not a
    generator, because callers index it.
    """
    n = stream.shape[0]
    if n < n_looks:
        raise ValueError(f"stream has {n} windows, fewer than {n_looks} looks")
    edges = np.linspace(0, n, n_looks + 1).astype(int)[1:]
    return [stream[:e] for e in edges]


def moving_block_bootstrap(
    pool: np.ndarray, n_out: int, block_len: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `n_out` rows from `pool` as contiguous blocks of `block_len`.

    Blocks start at uniformly random positions and wrap around the end of the
    pool, so every row has equal marginal probability of selection while
    within-block ordering (hence short-range dependence) is preserved.
    """
    n = pool.shape[0]
    block_len = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n_out / block_len))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]) % n
    return pool[idx.reshape(-1)[:n_out]]


def null_trajectories(
    statistic_fn: Callable[[np.ndarray, np.ndarray], float],
    reference: np.ndarray,
    n_looks: int,
    n_boot: int,
    block_len: int,
    seed: int,
) -> np.ndarray:
    """`(n_boot, n_looks)` statistics under the null of no shift.

    Each replicate splits the reference pool into a disjoint reference half and
    a bootstrap stream drawn from the other half, so the statistic is computed
    exactly as it will be at run time -- same estimator, same look schedule --
    but on data where no shift exists.
    """
    rng = np.random.default_rng(seed)
    n = reference.shape[0]
    half = n // 2
    out = np.empty((n_boot, n_looks), dtype=np.float64)
    for b in range(n_boot):
        perm = rng.permutation(n)
        ref_b = reference[perm[:half]]
        pool_b = reference[perm[half:]]
        stream_b = moving_block_bootstrap(pool_b, half, block_len, rng)
        for k, chunk in enumerate(split_into_looks(stream_b, n_looks)):
            out[b, k] = statistic_fn(ref_b, chunk)
    return out


def spending_weights(n_looks: int, spending: str) -> np.ndarray:
    """Per-look weights on the standardised scale (larger = easier to cross)."""
    k = np.arange(1, n_looks + 1)
    if spending == "pocock":
        return np.ones(n_looks)
    if spending == "obrien_fleming":
        return np.sqrt(k / n_looks)
    raise ValueError(f"unknown spending function: {spending!r}")


def calibrate_thresholds(
    statistic_fn: Callable[[np.ndarray, np.ndarray], float],
    reference: np.ndarray,
    n_looks: int,
    alpha: float,
    n_boot: int,
    block_len: int,
    spending: str,
    seed: int,
) -> np.ndarray:
    """Per-look critical values with familywise false-warning rate = alpha.

    Standardise each look by its own null centre and scale, weight by the
    spending shape, then take the (1 - alpha) quantile of the per-trajectory
    maximum. Mapping that single constant back through each look's centre and
    scale gives the per-look thresholds.
    """
    traj = null_trajectories(statistic_fn, reference, n_looks, n_boot, block_len, seed)
    centre = np.median(traj, axis=0)
    # Normalised IQR is a scale estimate that survives the heavy right tail of
    # MMD-like statistics far better than the standard deviation.
    iqr = np.subtract(*np.percentile(traj, [75, 25], axis=0))
    scale = np.where(iqr > 0, iqr / 1.349, np.maximum(traj.std(axis=0), 1e-12))

    w = spending_weights(n_looks, spending)
    z = (traj - centre) / scale * w
    c = float(np.quantile(z.max(axis=1), 1.0 - alpha))
    return centre + c * scale / w


def empirical_false_warning_rate(
    thresholds: np.ndarray, null_traj: np.ndarray
) -> float:
    """Fraction of null trajectories that cross at any look. Audit helper."""
    return float((null_traj > thresholds[None, :]).any(axis=1).mean())
