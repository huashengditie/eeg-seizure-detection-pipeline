"""Patient-level uncertainty for clustered EEG evaluation.

Windows within a patient are not independent: they share an electrode montage,
a seizure focus, a skull, and a recording session. Treating N windows as N
independent observations understates variance badly, so a window-level
confidence interval around sensitivity or AUROC is far too narrow and will not
cover the truth at its nominal rate. `validate_stats.py` measures exactly how
badly.

The fix is to resample the *cluster* -- the patient -- not the window. Two
estimators are provided:

  - `cluster_bootstrap_ci`: resample patients with replacement, recompute the
    patient-weighted statistic each time.
  - `paired_cluster_bootstrap`: for comparing two models evaluated on the SAME
    patients, resample patients once per replicate and take the difference
    within the resample. Pairing removes between-patient variance, which
    dominates here, and typically halves the interval width.

Patient weighting follows the SzCORE convention used in `szcore.py`: average
within a patient first, then across patients, so a patient with many recordings
does not dominate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a bootstrap interval."""

    point: float
    lo: float
    hi: float
    n_clusters: int
    alpha: float = 0.05
    method: str = "cluster_bootstrap"

    def __str__(self) -> str:
        pct = int(round((1 - self.alpha) * 100))
        return (f"{self.point:.4f} ({pct}% CI {self.lo:.4f} to {self.hi:.4f}; "
                f"{self.n_clusters} patients, {self.method})")

    def as_dict(self) -> dict:
        return {"point": self.point, "lo": self.lo, "hi": self.hi,
                "n_clusters": self.n_clusters, "alpha": self.alpha,
                "method": self.method}


def patient_weighted_mean(df: pd.DataFrame, metric: str,
                          subject_col: str = "subject") -> float:
    """Mean within patient, then across patients."""
    return float(df.groupby(subject_col)[metric].mean().mean())


def _resample_subjects(subjects: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(subjects, size=subjects.size, replace=True)


def cluster_bootstrap_ci(df: pd.DataFrame, metric: str, *,
                         subject_col: str = "subject", n_boot: int = 2000,
                         alpha: float = 0.05, seed: int = 2026) -> Estimate:
    """Percentile bootstrap CI for a patient-weighted metric, resampling patients.

    Each replicate draws `n_patients` patients with replacement and recomputes
    the patient-weighted mean over the drawn patients' rows. A patient drawn
    twice contributes twice, which is what propagates between-patient variance
    into the interval.
    """
    rng = np.random.default_rng(seed)
    per_subject = df.groupby(subject_col)[metric].mean()
    subjects = per_subject.index.to_numpy()
    values = per_subject.to_numpy(dtype=float)
    if subjects.size < 2:
        raise ValueError("need at least 2 patients for a cluster bootstrap")

    pos = {s: i for i, s in enumerate(subjects)}
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = [pos[s] for s in _resample_subjects(subjects, rng)]
        draws[b] = values[idx].mean()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return Estimate(point=float(values.mean()), lo=float(lo), hi=float(hi),
                    n_clusters=int(subjects.size), alpha=alpha)


def paired_cluster_bootstrap(df: pd.DataFrame, metric: str, *,
                             model_col: str = "model", subject_col: str = "subject",
                             model_a: str, model_b: str, n_boot: int = 2000,
                             alpha: float = 0.05, seed: int = 2026) -> Estimate:
    """CI for (model_a - model_b) on the same patients, resampling patients.

    Both models are evaluated on whichever patients the replicate draws, so the
    between-patient component cancels in the difference. Patients missing either
    model are dropped, and that is reported through `n_clusters`.
    """
    rng = np.random.default_rng(seed)
    wide = (df.pivot_table(index=subject_col, columns=model_col, values=metric,
                           aggfunc="mean")
              .loc[:, [model_a, model_b]].dropna())
    if wide.shape[0] < 2:
        raise ValueError("need at least 2 patients with both models evaluated")

    diff = (wide[model_a] - wide[model_b]).to_numpy(dtype=float)
    draws = np.array([rng.choice(diff, size=diff.size, replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return Estimate(point=float(diff.mean()), lo=float(lo), hi=float(hi),
                    n_clusters=int(diff.size), alpha=alpha,
                    method="paired_cluster_bootstrap")


def naive_window_bootstrap_ci(df: pd.DataFrame, metric: str, *,
                              n_boot: int = 2000, alpha: float = 0.05,
                              seed: int = 2026) -> Estimate:
    """Bootstrap that ignores clustering. Provided to be measured, not used.

    This is the estimator an unwary analysis reaches for. `validate_stats.py`
    reports its coverage so the cost of ignoring patient structure is a number
    in the repository rather than an assertion in a paragraph.
    """
    rng = np.random.default_rng(seed)
    values = df[metric].to_numpy(dtype=float)
    draws = np.array([rng.choice(values, size=values.size, replace=True).mean()
                      for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return Estimate(point=float(values.mean()), lo=float(lo), hi=float(hi),
                    n_clusters=int(values.size), alpha=alpha,
                    method="naive_window_bootstrap")
