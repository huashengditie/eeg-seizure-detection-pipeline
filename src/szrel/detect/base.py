"""Detector interface: anything that emits per-window continuous scores.

This is the load-bearing half of the model-agnostic claim. A detector is
monitorable exactly when it can produce

    predict_scores(signal, fs) -> (n_models, n_windows) float array

of *continuous* scores, before any thresholding. `n_models` is 1 for a single
estimator and k for a k-fold ensemble; keeping the per-model axis rather than
averaging it away gives the monitor a free second channel (inter-model
disagreement), which costs nothing extra to compute.

Thresholding, event aggregation and scoring all live downstream in `szrel.eval`,
so a detector never needs to know how it will be evaluated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Detector(ABC):
    name: str = "detector"
    window_seconds: float = 4.0
    stride_seconds: float = 1.0

    @property
    @abstractmethod
    def n_models(self) -> int:
        """Number of ensemble members whose scores are returned."""

    @abstractmethod
    def predict_scores(self, signal: np.ndarray, fs: float) -> np.ndarray:
        """Continuous per-window scores, shape `(n_models, n_windows)`.

        `signal` is `(n_channels, n_samples)`, already filtered and in the
        montage the detector expects. No thresholding, no smoothing.
        """

    def window_starts(self, n_samples: int, fs: float) -> np.ndarray:
        """Start sample of each window, consistent with `predict_scores`."""
        w = int(round(self.window_seconds * fs))
        s = int(round(self.stride_seconds * fs))
        if n_samples < w:
            return np.empty(0, dtype=int)
        return np.arange(0, n_samples - w + 1, s)

    def scores_to_mask(self, scores: np.ndarray, n_samples: int, fs: float,
                       threshold: float) -> np.ndarray:
        """Expand per-window scores into a per-sample binary mask.

        Each window writes its decision across its own span; overlapping windows
        combine by maximum, so a positive window is never erased by a negative
        neighbour. The result is what `szrel.eval.szcore` scores.
        """
        w = int(round(self.window_seconds * fs))
        starts = self.window_starts(n_samples, fs)
        pooled = scores.mean(axis=0) if scores.ndim == 2 else scores
        mask = np.zeros(n_samples, dtype=np.int8)
        for start, value in zip(starts, pooled):
            if value > threshold:
                mask[start:start + w] = 1
        return mask
