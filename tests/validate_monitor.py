"""Validation run for the monitor layer (not a unit test -- it costs seconds).

Checks the three properties the reliability claim rests on:
  A. MMD^2 is ~0 under the null and positive under a real shift.
  B. The calibrated sequential threshold delivers the nominal false-warning
     rate, where naive per-look thresholding at alpha does not.
  C. The monitor still has power against a shift it should catch.
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from szrel.monitor import MMDMonitor
from szrel.monitor.mmd import mmd2_unbiased, median_heuristic_gamma
from szrel.monitor.calibration import null_trajectories, empirical_false_warning_rate

rng = np.random.default_rng(0)


def ar1(n, d=1, rho=0.9, rng=rng, shift=0.0, scale=1.0):
    """Autocorrelated score stream -- EEG windows are not i.i.d."""
    x = np.zeros((n, d))
    e = rng.standard_normal((n, d))
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    return x * scale + shift


print("=" * 66)
print("A. MMD^2 under the null vs under a real shift")
a, b = ar1(600), ar1(600)
g = median_heuristic_gamma(a, rng)
null_val = mmd2_unbiased(a, b, g)
shift_val = mmd2_unbiased(a, ar1(600, shift=0.8), g)
scale_val = mmd2_unbiased(a, ar1(600, scale=2.0), g)
print(f"   same distribution   MMD^2 = {null_val:+.5f}   (expect ~0)")
print(f"   mean shift +0.8     MMD^2 = {shift_val:+.5f}")
print(f"   variance x4         MMD^2 = {scale_val:+.5f}   (mean unchanged)")
ok_a = abs(null_val) < 0.01 and shift_val > 0.05 and scale_val > 0.05

print("=" * 66)
print("B. Cumulative false-warning rate over 10 looks, nominal alpha = 0.05")
ALPHA, NB, NLOOK = 0.05, 400, 10
ref = ar1(1200)
mon = MMDMonitor(n_looks=NLOOK, alpha=ALPHA, n_boot=NB, block_len=32, seed=2026)
mon.fit_reference(ref)

audit = null_trajectories(mon._statistic, ar1(1200, rng=np.random.default_rng(7)),
                          NLOOK, 300, 32, seed=99)
calibrated = empirical_false_warning_rate(mon._thresholds, audit)
naive_thr = np.quantile(audit, 1 - ALPHA, axis=0)
naive = empirical_false_warning_rate(naive_thr, audit)
print(f"   naive per-look alpha=0.05 -> cumulative {naive:6.1%}   (multiplicity ignored)")
print(f"   calibrated trajectory     -> cumulative {calibrated:6.1%}   (target {ALPHA:.0%})")
print(f"   frozen config hash        -> {mon.config_hash}")
ok_b = abs(calibrated - ALPHA) < 0.035 and naive > calibrated

print("=" * 66)
print("C. Power against a genuine shift")
caught = sum(mon.warnings(ar1(1200, rng=np.random.default_rng(1000 + t), shift=0.5)).warned
             for t in range(40))
print(f"   mean shift +0.5 detected in {caught}/40 streams ({caught/40:.0%})")
ok_c = caught / 40 > 0.5

print("=" * 66)
print(f"A {'PASS' if ok_a else 'FAIL'} | B {'PASS' if ok_b else 'FAIL'} | C {'PASS' if ok_c else 'FAIL'}")
sys.exit(0 if (ok_a and ok_b and ok_c) else 1)
