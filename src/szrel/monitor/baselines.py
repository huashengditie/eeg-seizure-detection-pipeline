"""Cheap monitors that MMD has to beat to justify its cost.

Both consume the same `(n_windows, d)` feature matrices and use the same
sequential calibration, so any difference in warning behaviour is attributable
to the statistic rather than to the thresholding scheme.
"""

from __future__ import annotations

import numpy as np

from szrel.monitor.base import Monitor


class ScoreMomentMonitor(Monitor):
    """Standardised shift in the mean of the feature stream.

    The weakest sensible monitor: if detector scores move their average, this
    sees it. It is blind to changes in shape, spread or multimodality that
    leave the mean intact -- which is exactly the contrast that tells you
    whether MMD's extra machinery is buying anything.
    """

    name = "score_moment"

    def _fit(self, reference: np.ndarray) -> None:
        self._mu = reference.mean(axis=0)
        self._sd = np.maximum(reference.std(axis=0), 1e-12)

    def _frozen_params(self) -> dict:
        return {"mu": np.round(self._mu, 10).tolist(), "sd": np.round(self._sd, 10).tolist()}

    def _statistic(self, reference: np.ndarray, batch: np.ndarray) -> float:
        return float(np.max(np.abs((batch.mean(axis=0) - self._mu) / self._sd)))


class ChannelRMSMonitor(Monitor):
    """Shift in per-channel RMS, measured on the signal rather than the scores.

    This is the honest competitor for hardware faults: dropout and gain errors
    are visible directly in channel amplitude without any model at all. If this
    matches MMD on a fault, that fault did not need a learned monitor. Feed it
    a `(n_windows, n_channels)` matrix of per-window channel RMS.
    """

    name = "channel_rms"

    def _fit(self, reference: np.ndarray) -> None:
        self._mu = reference.mean(axis=0)
        self._sd = np.maximum(reference.std(axis=0), 1e-12)

    def _frozen_params(self) -> dict:
        return {"mu": np.round(self._mu, 10).tolist(), "sd": np.round(self._sd, 10).tolist()}

    def _statistic(self, reference: np.ndarray, batch: np.ndarray) -> float:
        z = (batch.mean(axis=0) - self._mu) / self._sd
        return float(np.max(np.abs(z)))
