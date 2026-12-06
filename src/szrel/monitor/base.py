"""Monitor interface: every reliability monitor maps a feature stream to warnings.

The contract is deliberately narrow so that MMD, a channel-RMS baseline and a
score-moment baseline are interchangeable in every experiment:

    monitor.fit_reference(ref)            # ref: (n_windows, d) from clean, in-distribution data
    trace = monitor.warnings(stream)      # stream: (n_windows, d) from the condition under test

`d` is whatever the monitor consumes: 1 for a single detector score, 5 for the
per-fold score matrix of an ensemble, 18 for per-channel RMS. Nothing in this
module knows about EEG -- that is the point. A detector is monitorable as soon
as it can emit a per-window feature matrix.

Sequential control. A monitor is looked at `n_looks` times as data accumulates.
Naively thresholding each look at alpha inflates the cumulative false-warning
rate far above alpha -- this is the defect the project set out to measure. The
base class therefore calibrates per-look thresholds from a bootstrap null of
whole 10-look trajectories (see `calibration.py`), so the probability of *any*
crossing under the null is alpha by construction.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from szrel.monitor.calibration import calibrate_thresholds, split_into_looks


@dataclass(frozen=True)
class WarningTrace:
    """Outcome of monitoring one stream across a sequence of looks."""

    statistic: np.ndarray       # (n_looks,) observed statistic at each look
    threshold: np.ndarray       # (n_looks,) calibrated critical value at each look
    flagged: np.ndarray         # (n_looks,) bool, statistic > threshold
    first_flag: int | None      # index of the earliest flagging look, else None
    monitor: str = ""
    alpha: float = 0.05

    @property
    def warned(self) -> bool:
        """Did the monitor raise a warning at any look? This is the unit of the
        cumulative false-warning rate."""
        return self.first_flag is not None

    def to_dict(self) -> dict:
        return {
            "monitor": self.monitor,
            "alpha": self.alpha,
            "warned": bool(self.warned),
            "first_flag": self.first_flag,
            "statistic": self.statistic.tolist(),
            "threshold": self.threshold.tolist(),
        }


class Monitor(ABC):
    """Base class. Subclasses implement `_statistic` and declare `name`."""

    name: str = "monitor"

    def __init__(self, *, n_looks: int = 10, alpha: float = 0.05,
                 n_boot: int = 1000, block_len: int = 32,
                 spending: str = "pocock", seed: int = 2026) -> None:
        self.n_looks = n_looks
        self.alpha = alpha
        self.n_boot = n_boot
        self.block_len = block_len
        self.spending = spending
        self.seed = seed
        self._reference: np.ndarray | None = None
        self._thresholds: np.ndarray | None = None
        self._frozen_hash: str | None = None

    # ---- subclass hooks -------------------------------------------------
    @abstractmethod
    def _fit(self, reference: np.ndarray) -> None:
        """Freeze any nuisance parameters (e.g. kernel bandwidth) on reference data."""

    @abstractmethod
    def _statistic(self, reference: np.ndarray, batch: np.ndarray) -> float:
        """Two-sample statistic comparing `batch` against `reference`. Larger = more shift."""

    def _frozen_params(self) -> dict:
        """Parameters that must not change after `fit_reference`. Included in the hash."""
        return {}

    # ---- public API -----------------------------------------------------
    def fit_reference(self, reference: np.ndarray) -> "Monitor":
        """Freeze the monitor on clean reference data and calibrate look thresholds.

        After this call the monitor is immutable: `config_hash` pins the reference
        summary and every nuisance parameter, so a monitor cannot be silently
        retuned between conditions.
        """
        reference = np.asarray(reference, dtype=np.float64)
        if reference.ndim == 1:
            reference = reference[:, None]
        if reference.shape[0] < 2 * self.n_looks:
            raise ValueError(
                f"reference has {reference.shape[0]} windows; need at least "
                f"{2 * self.n_looks} for {self.n_looks} looks"
            )
        self._reference = reference
        self._fit(reference)
        self._thresholds = calibrate_thresholds(
            statistic_fn=lambda ref, batch: self._statistic(ref, batch),
            reference=reference,
            n_looks=self.n_looks,
            alpha=self.alpha,
            n_boot=self.n_boot,
            block_len=self.block_len,
            spending=self.spending,
            seed=self.seed,
        )
        self._frozen_hash = self._compute_hash(reference)
        return self

    def warnings(self, stream: np.ndarray) -> WarningTrace:
        """Monitor `stream`, looking `n_looks` times as it accumulates."""
        if self._thresholds is None or self._reference is None:
            raise RuntimeError("call fit_reference() before warnings()")
        stream = np.asarray(stream, dtype=np.float64)
        if stream.ndim == 1:
            stream = stream[:, None]

        stats = np.array([
            self._statistic(self._reference, chunk)
            for chunk in split_into_looks(stream, self.n_looks)
        ])
        flagged = stats > self._thresholds
        first = int(np.argmax(flagged)) if flagged.any() else None
        return WarningTrace(
            statistic=stats, threshold=self._thresholds.copy(),
            flagged=flagged, first_flag=first, monitor=self.name, alpha=self.alpha,
        )

    @property
    def config_hash(self) -> str:
        if self._frozen_hash is None:
            raise RuntimeError("monitor not fitted")
        return self._frozen_hash

    def _compute_hash(self, reference: np.ndarray) -> str:
        payload = {
            "monitor": self.name,
            "n_looks": self.n_looks,
            "alpha": self.alpha,
            "n_boot": self.n_boot,
            "block_len": self.block_len,
            "spending": self.spending,
            "seed": self.seed,
            "ref_shape": list(reference.shape),
            "ref_mean": np.round(reference.mean(axis=0), 10).tolist(),
            "ref_std": np.round(reference.std(axis=0), 10).tolist(),
            "frozen": self._frozen_params(),
            "thresholds": np.round(self._thresholds, 10).tolist(),
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]
