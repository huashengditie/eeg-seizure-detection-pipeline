"""SzCORE-compatible event scoring, wrapping `timescoring`.

Why this exists as its own module: event-level sensitivity is not window-level
sensitivity, and the two are not comparable. SzCORE scores *events* with a
tolerance window around each reference seizure, merges nearby detections and
splits over-long ones. A window-level sensitivity re-labelled as an event
sensitivity will not match the benchmark leaderboard and will not survive
review.

Defaults are the SzCORE challenge parameters as shipped by `timescoring`:
30 s tolerance before onset, 60 s after offset, any overlap counts as a
detection, events longer than 5 min are split, events less than 90 s apart are
merged.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from timescoring import annotations as ts_annotations
from timescoring import scoring as ts_scoring

TOLERANCE_START_S = 30.0
TOLERANCE_END_S = 60.0
MIN_OVERLAP = 0.0
MAX_EVENT_DURATION_S = 5 * 60.0
MIN_DURATION_BETWEEN_EVENTS_S = 90.0


def szcore_parameters() -> ts_scoring.EventScoring.Parameters:
    """The challenge's event-scoring parameters, stated explicitly rather than
    inherited from a library default that could change under us."""
    return ts_scoring.EventScoring.Parameters(
        toleranceStart=TOLERANCE_START_S,
        toleranceEnd=TOLERANCE_END_S,
        minOverlap=MIN_OVERLAP,
        maxEventDuration=MAX_EVENT_DURATION_S,
        minDurationBetweenEvents=MIN_DURATION_BETWEEN_EVENTS_S,
    )


@dataclass(frozen=True)
class EventScores:
    sensitivity: float
    precision: float
    f1: float
    false_alarms_per_day: float
    n_ref_events: int
    n_hyp_events: int
    n_true_positives: float

    def as_dict(self) -> dict:
        return asdict(self)


def score_events(reference_mask: np.ndarray, hypothesis_mask: np.ndarray,
                 fs: float) -> EventScores:
    """Event-level scores for one recording.

    Both masks are per-sample binary arrays of equal length at sampling rate
    `fs`. Returns NaN rates rather than raising when a recording contains no
    reference events -- those recordings still contribute false alarms, and
    dropping them would bias sensitivity upward.
    """
    if reference_mask.shape != hypothesis_mask.shape:
        raise ValueError(
            f"mask length mismatch: ref {reference_mask.shape} vs hyp {hypothesis_mask.shape}"
        )
    ref = ts_annotations.Annotation(np.asarray(reference_mask, dtype=bool), int(fs))
    hyp = ts_annotations.Annotation(np.asarray(hypothesis_mask, dtype=bool), int(fs))
    s = ts_scoring.EventScoring(ref, hyp, szcore_parameters())
    return EventScores(
        sensitivity=float(s.sensitivity),
        precision=float(s.precision),
        f1=float(s.f1),
        false_alarms_per_day=float(s.fpRate),
        n_ref_events=int(s.refTrue),
        n_hyp_events=int(s.tp + s.fp),
        n_true_positives=float(s.tp),
    )


def aggregate_patient_level(per_recording: list[dict]) -> dict:
    """Patient-weighted means, as the SzCORE benchmark reports them.

    Averaging over recordings would let a patient with many recordings dominate;
    the benchmark averages within patient first, then across patients. Each
    input dict needs a `subject` key plus the metric fields.
    """
    import pandas as pd

    df = pd.DataFrame(per_recording)
    if df.empty:
        return {}
    metrics = ["sensitivity", "precision", "f1", "false_alarms_per_day"]
    by_subject = df.groupby("subject")[metrics].mean()
    out = {f"{m}_mean": float(by_subject[m].mean()) for m in metrics}
    out |= {f"{m}_std": float(by_subject[m].std(ddof=1)) for m in metrics}
    out["n_subjects"] = int(by_subject.shape[0])
    out["n_recordings"] = int(df.shape[0])
    return out
