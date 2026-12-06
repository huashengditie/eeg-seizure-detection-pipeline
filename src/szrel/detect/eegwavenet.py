"""Adapter for the EPFL SzCORE reproduction of EEGWaveNet (Thuwajit et al. 2021).

Why an adapter and not a vendored copy
--------------------------------------
`esl-epfl/eegwavenet_2021` ships an **empty LICENSE file** (0 bytes on GitHub),
while its CITATION.CFF declares `license: MIT`. The original authors' repo,
`IoBT-VISTEC/EEGWaveNet`, has no LICENSE file at all. Copying either source
tree into this repository would redistribute code whose terms are unstated, so
we depend on the upstream checkout instead and keep our adapter in this file.

What we change and why
----------------------
Upstream `utils.predict()` ends with `np.argmax(..., axis=1)` and a majority
vote across the five folds. That discards the continuous score the monitor
needs. This adapter reimplements the forward pass to return per-fold softmax
probabilities and never thresholds.

Point `checkpoint_dir` at the upstream `thuwajit_2021/src/thuwajit_2021/models`
directory; nothing from upstream is redistributed with this repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from szrel.detect.base import Detector

N_CHANNELS_EXPECTED = 18  # checkpoints are EEGWaveNet(18, 2): the SzCORE bipolar montage


class EEGWaveNetDetector(Detector):
    name = "eegwavenet"
    window_seconds = 4.0
    stride_seconds = 1.0

    def __init__(self, checkpoint_dir: str | Path, *, device: str = "cpu",
                 batch_size: int = 512, n_folds: int = 5) -> None:
        import torch  # imported lazily so the monitor layer has no torch dependency

        self._torch = torch
        self.device = device
        self.batch_size = batch_size
        self.checkpoint_dir = Path(checkpoint_dir)
        self._models = self._load(n_folds)

    def _load(self, n_folds: int):
        torch = self._torch
        try:
            from thuwajit_2021.architecture import EEGWaveNet
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "EEGWaveNet architecture not importable. Install the upstream "
                "package (not vendored here, see module docstring):\n"
                "  pip install git+https://github.com/esl-epfl/eegwavenet_2021"
                "#subdirectory=thuwajit_2021"
            ) from exc

        models = []
        for fold in range(1, n_folds + 1):
            path = self.checkpoint_dir / f"model_fold_{fold}.pt"
            if not path.exists():
                raise FileNotFoundError(f"missing checkpoint {path}")
            model = EEGWaveNet(N_CHANNELS_EXPECTED, 2).float()
            model.load_state_dict(torch.load(path, weights_only=True))
            model.eval().to(self.device)
            models.append(model)
        return models

    @property
    def n_models(self) -> int:
        return len(self._models)

    def predict_scores(self, signal: np.ndarray, fs: float) -> np.ndarray:
        """Per-fold P(seizure) for every window, shape `(n_folds, n_windows)`.

        This is the one-line divergence from upstream that the whole project
        depends on: softmax probability of the positive class instead of
        `argmax`, and no majority vote across folds.
        """
        torch = self._torch
        if signal.shape[0] != N_CHANNELS_EXPECTED:
            raise ValueError(
                f"EEGWaveNet checkpoints expect {N_CHANNELS_EXPECTED} bipolar "
                f"channels, got {signal.shape[0]}. Re-reference with "
                f"epilepsy2bids Eeg.reReferenceToBipolar() first."
            )
        w = int(round(self.window_seconds * fs))
        starts = self.window_starts(signal.shape[1], fs)
        if starts.size == 0:
            return np.empty((self.n_models, 0))

        idx = starts[:, None] + np.arange(w)[None, :]
        batch = np.ascontiguousarray(signal[:, idx].transpose(1, 0, 2))  # (n_win, ch, w)
        out = np.empty((self.n_models, batch.shape[0]), dtype=np.float64)

        with torch.no_grad():
            for m, model in enumerate(self._models):
                probs = []
                for i in range(0, batch.shape[0], self.batch_size):
                    chunk = torch.from_numpy(batch[i:i + self.batch_size]).float().to(self.device)
                    probs.append(torch.softmax(model(chunk), dim=1)[:, 1].cpu().numpy())
                out[m] = np.concatenate(probs)
        return out
