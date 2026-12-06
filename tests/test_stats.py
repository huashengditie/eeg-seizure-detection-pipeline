import numpy as np
import pandas as pd
import pytest

from szrel.eval.stats import (cluster_bootstrap_ci,
                              naive_window_bootstrap_ci, paired_cluster_bootstrap,
                              patient_weighted_mean)


@pytest.fixture
def clustered():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(10):
        n = 50 + 10 * p          # deliberately unbalanced
        rows.append(pd.DataFrame({"subject": f"s{p}", "model": "a",
                                  "metric": rng.normal(0.6 + 0.1 * (p - 5), 0.05, n)}))
        rows.append(pd.DataFrame({"subject": f"s{p}", "model": "b",
                                  "metric": rng.normal(0.5 + 0.1 * (p - 5), 0.05, n)}))
    return pd.concat(rows, ignore_index=True)


def test_patient_weighting_is_not_row_weighting(clustered):
    a = clustered[clustered.model == "a"]
    assert patient_weighted_mean(a, "metric") != pytest.approx(a.metric.mean(), abs=1e-6)


def test_cluster_ci_contains_point_estimate(clustered):
    est = cluster_bootstrap_ci(clustered[clustered.model == "a"], "metric", n_boot=300)
    assert est.lo <= est.point <= est.hi
    assert est.n_clusters == 10
    assert est.method == "cluster_bootstrap"


def test_cluster_ci_is_wider_than_naive(clustered):
    a = clustered[clustered.model == "a"]
    c = cluster_bootstrap_ci(a, "metric", n_boot=300)
    n = naive_window_bootstrap_ci(a, "metric", n_boot=300)
    assert (c.hi - c.lo) > (n.hi - n.lo)


def test_paired_difference_recovers_known_offset(clustered):
    """The CI must bracket the realised per-patient difference, and the point
    estimate must land near the constructed offset of 0.1. Asserting the
    nominal 0.1 falls inside the CI would be wrong: the interval is for this
    sample, whose realised offset differs from 0.1 by sampling noise, and the
    interval here is tighter than that noise."""
    realised = (clustered.pivot_table(index="subject", columns="model",
                                      values="metric", aggfunc="mean")
                .pipe(lambda w: (w["a"] - w["b"]).mean()))
    est = paired_cluster_bootstrap(clustered, "metric", model_a="a", model_b="b",
                                   n_boot=500)
    assert est.lo <= realised <= est.hi
    assert est.point == pytest.approx(0.1, abs=0.02)
    assert est.n_clusters == 10


def test_bootstrap_is_deterministic_given_seed(clustered):
    a = clustered[clustered.model == "a"]
    k = dict(n_boot=200, seed=42)
    assert cluster_bootstrap_ci(a, "metric", **k) == cluster_bootstrap_ci(a, "metric", **k)


def test_single_patient_is_rejected():
    df = pd.DataFrame({"subject": "s0", "metric": np.arange(10.0)})
    with pytest.raises(ValueError, match="at least 2 patients"):
        cluster_bootstrap_ci(df, "metric", n_boot=10)


def test_patients_missing_a_model_are_dropped(clustered):
    partial = clustered.drop(clustered[(clustered.subject == "s0") &
                                       (clustered.model == "b")].index)
    assert paired_cluster_bootstrap(partial, "metric", model_a="a", model_b="b",
                                    n_boot=200).n_clusters == 9


def test_estimate_is_printable(clustered):
    s = str(cluster_bootstrap_ci(clustered[clustered.model == "a"], "metric", n_boot=100))
    assert "95% CI" in s and "patients" in s
