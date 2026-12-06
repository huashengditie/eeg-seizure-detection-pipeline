"""Controlled hardware-style faults injected into already-filtered EEG.

Every fault is a pure function of (signal, severity, seed), so a condition in
the sweep grid is fully reproducible from three scalars recorded in the result
row. Faults act on the cached, filtered signal rather than on raw EDF, so a
sweep never re-decodes the corpus.

Severity is always in [0, 1] and is monotone: 0 leaves the signal untouched,
1 is the most severe version of that fault. This lets the degradation-vs-warning
figure put every fault family on one x-axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaultSpec:
    """A reproducible fault condition. `name` is the family, not the instance."""

    name: str
    severity: float
    seed: int = 2026

    def key(self) -> str:
        return f"{self.name}_s{self.severity:.2f}_r{self.seed}"


def _affected_channels(n_channels: int, severity: float,
                       rng: np.random.Generator) -> np.ndarray:
    """How many channels a fault touches, and which. At severity 1 it is half
    the montage -- beyond that the recording is not plausibly still in use."""
    k = int(np.round(severity * (n_channels // 2)))
    if k == 0:
        return np.array([], dtype=int)
    return rng.choice(n_channels, size=k, replace=False)


def channel_dropout(signal: np.ndarray, spec: FaultSpec) -> np.ndarray:
    """Zero out a severity-dependent subset of channels (electrode disconnection).

    `signal` is `(n_channels, n_samples)`. Dropped channels are set to exactly
    zero rather than to noise: a disconnected lead in a referential montage
    produces a flat or rail-pinned trace, and zero is the version a band-pass
    filtered cache will show.
    """
    rng = np.random.default_rng(spec.seed)
    out = signal.copy()
    out[_affected_channels(signal.shape[0], spec.severity, rng)] = 0.0
    return out


def gain_fault(signal: np.ndarray, spec: FaultSpec,
               max_log2_gain: float = 2.0) -> np.ndarray:
    """Multiply a subset of channels by a wrong calibration gain.

    Gains are drawn log-uniformly in [2^-g, 2^+g] with g scaling with severity,
    so a channel is as likely to be attenuated as amplified. This is the fault
    the project found MMD handles no better than channel RMS -- unsurprising in
    hindsight, since it is a pure amplitude effect.
    """
    rng = np.random.default_rng(spec.seed + 1)
    out = signal.copy()
    idx = _affected_channels(signal.shape[0], spec.severity, rng)
    if idx.size:
        g = spec.severity * max_log2_gain
        out[idx] *= 2.0 ** rng.uniform(-g, g, size=(idx.size, 1))
    return out


def additive_noise(signal: np.ndarray, spec: FaultSpec,
                   max_snr_db: float = 0.0, min_snr_db: float = 20.0) -> np.ndarray:
    """White noise at a severity-dependent SNR on a subset of channels."""
    rng = np.random.default_rng(spec.seed + 2)
    out = signal.copy()
    idx = _affected_channels(signal.shape[0], spec.severity, rng)
    if idx.size:
        snr_db = min_snr_db + spec.severity * (max_snr_db - min_snr_db)
        rms = np.sqrt(np.mean(out[idx] ** 2, axis=1, keepdims=True))
        noise_rms = rms / (10.0 ** (snr_db / 20.0))
        out[idx] += rng.standard_normal(out[idx].shape) * noise_rms
    return out


FAULTS = {
    "channel_dropout": channel_dropout,
    "gain": gain_fault,
    "noise": additive_noise,
}


def apply_fault(signal: np.ndarray, spec: FaultSpec) -> np.ndarray:
    """Dispatch to a fault by name. `severity == 0` is an identity no-op."""
    if spec.severity == 0.0:
        return signal.copy()
    try:
        fn = FAULTS[spec.name]
    except KeyError:
        raise ValueError(f"unknown fault {spec.name!r}; have {sorted(FAULTS)}") from None
    return fn(signal, spec)


def channel_rms(signal: np.ndarray, window_samples: int, stride_samples: int) -> np.ndarray:
    """Per-window per-channel RMS -- the feature the channel-RMS monitor watches.

    Returns `(n_windows, n_channels)`, matching the Monitor input contract.
    """
    n = signal.shape[1]
    starts = np.arange(0, max(n - window_samples + 1, 0), stride_samples)
    if starts.size == 0:
        return np.empty((0, signal.shape[0]))
    idx = starts[:, None] + np.arange(window_samples)[None, :]
    batch = signal[:, idx]                      # (n_channels, n_windows, window_samples)
    return np.sqrt((batch ** 2).mean(axis=-1)).T
