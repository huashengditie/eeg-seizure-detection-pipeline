import numpy as np
import pytest

from szrel.monitor import ChannelRMSMonitor, MMDMonitor, ScoreMomentMonitor
from szrel.monitor.calibration import moving_block_bootstrap, split_into_looks
from szrel.monitor.mmd import mmd2_unbiased


def ar1(n, d=1, rho=0.9, seed=0, shift=0.0, scale=1.0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, d))
    e = rng.standard_normal((n, d))
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    return x * scale + shift


def test_mmd_is_symmetric_and_near_zero_under_null():
    a, b = ar1(300, seed=1), ar1(300, seed=2)
    assert mmd2_unbiased(a, b, 0.5) == pytest.approx(mmd2_unbiased(b, a, 0.5), abs=1e-12)
    assert abs(mmd2_unbiased(a, b, 0.5)) < 0.05


def test_mmd_sees_variance_change_that_the_mean_misses():
    """The discriminating case: same mean, different spread."""
    a = ar1(400, seed=1)
    b = ar1(400, seed=2, scale=3.0)
    assert abs(b.mean() - a.mean()) < 0.3           # means barely differ
    assert mmd2_unbiased(a, b, 0.5) > 0.05          # MMD still separates them


def test_looks_are_accumulating_prefixes():
    looks = split_into_looks(np.arange(100)[:, None], 10)
    assert len(looks) == 10
    assert [len(x) for x in looks] == list(range(10, 101, 10))
    assert looks[-1].shape[0] == 100


def test_block_bootstrap_preserves_autocorrelation():
    pool = ar1(2000, rho=0.95, seed=3)[:, 0]
    rng = np.random.default_rng(0)
    blocked = moving_block_bootstrap(pool[:, None], 2000, 64, rng)[:, 0]
    iid = rng.permutation(pool)

    def lag1(x):
        return np.corrcoef(x[:-1], x[1:])[0, 1]

    assert lag1(blocked) > 0.7      # dependence survives block resampling
    assert abs(lag1(iid)) < 0.1     # and is destroyed by iid shuffling


@pytest.mark.parametrize("cls", [MMDMonitor, ScoreMomentMonitor, ChannelRMSMonitor])
def test_monitor_interface_is_uniform(cls):
    mon = cls(n_looks=5, n_boot=50, seed=1)
    mon.fit_reference(ar1(400, d=3, seed=4))
    trace = mon.warnings(ar1(400, d=3, seed=5))
    assert trace.statistic.shape == trace.threshold.shape == (5,)
    assert isinstance(trace.warned, bool)
    assert len(mon.config_hash) == 16


def test_monitor_refuses_to_run_before_fitting():
    with pytest.raises(RuntimeError):
        MMDMonitor().warnings(ar1(100))


def test_fit_is_frozen_hash_changes_with_config():
    a = MMDMonitor(n_looks=5, n_boot=50, seed=1).fit_reference(ar1(400, seed=4))
    b = MMDMonitor(n_looks=5, n_boot=50, seed=2).fit_reference(ar1(400, seed=4))
    assert a.config_hash != b.config_hash


def test_reference_too_short_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        MMDMonitor(n_looks=10, n_boot=10).fit_reference(ar1(15))
