"""Coverage audit for patient-level vs window-level confidence intervals.

The estimand is the population mean of a per-patient metric (e.g. sensitivity).
Data are simulated with a patient random effect, so windows within a patient are
correlated exactly as they are in EEG. We then ask the only question that
matters of an interval: how often does a nominal 95% CI actually contain the
truth?
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from szrel.eval.stats import (cluster_bootstrap_ci, naive_window_bootstrap_ci,
                              paired_cluster_bootstrap)

TRUTH = 0.60
N_PATIENTS, N_WINDOWS, N_BOOT, N_REP, ALPHA = 13, 200, 400, 300, 0.05


def simulate(icc, rng, truth=TRUTH, n_patients=N_PATIENTS, n_windows=N_WINDOWS):
    """One study: `n_patients` patients, each contributing `n_windows` rows."""
    total_var = 0.04
    tau = np.sqrt(icc * total_var)            # between-patient SD
    sigma = np.sqrt((1 - icc) * total_var)    # within-patient SD
    pe = rng.normal(0, tau, n_patients)
    rows = []
    for p in range(n_patients):
        vals = truth + pe[p] + rng.normal(0, sigma, n_windows)
        rows.append(pd.DataFrame({"subject": f"chb{p+1:02d}", "metric": vals}))
    return pd.concat(rows, ignore_index=True)


print("=" * 74)
print(f"Coverage of nominal {1-ALPHA:.0%} CIs for a patient-weighted mean")
print(f"{N_PATIENTS} patients x {N_WINDOWS} windows, {N_REP} simulated studies\n")
print(f"{'ICC':>5} | {'cluster cover':>13} {'width':>8} | {'naive cover':>12} {'width':>8}")
print("-" * 74)

ok = True
for icc in (0.2, 0.5):
    rng = np.random.default_rng(7)
    cc = cw = nc = nw = 0
    for r in range(N_REP):
        df = simulate(icc, rng)
        c = cluster_bootstrap_ci(df, "metric", n_boot=N_BOOT, alpha=ALPHA, seed=r)
        n = naive_window_bootstrap_ci(df, "metric", n_boot=N_BOOT, alpha=ALPHA, seed=r)
        cc += c.lo <= TRUTH <= c.hi
        cw += c.hi - c.lo
        nc += n.lo <= TRUTH <= n.hi
        nw += n.hi - n.lo
    cc, nc = cc / N_REP, nc / N_REP
    print(f"{icc:>5.1f} | {cc:>12.1%} {cw/N_REP:>8.4f} | {nc:>11.1%} {nw/N_REP:>8.4f}")
    ok &= (abs(cc - 0.95) < 0.06) and (nc < cc)

print("\n" + "=" * 74)
print("Paired comparison on the same patients: coverage, width and power")
print("Both models share the patient effect (same skull, focus, montage); each")
print("also has its own per-patient deviation. True difference = 0.03.\n")

TOTAL_VAR, ICC_P, TRUE_DIFF = 0.04, 0.5, 0.03
tau = np.sqrt(ICC_P * TOTAL_VAR)
sigma = np.sqrt((1 - ICC_P) * TOTAL_VAR)


def simulate_pair(rng, n_patients=N_PATIENTS, tau_model_frac=0.5):
    shared = rng.normal(0, tau, n_patients)
    frames = []
    for name, offset in (("random_forest", TRUE_DIFF), ("eegwavenet", 0.0)):
        dev = rng.normal(0, tau_model_frac * tau, n_patients)
        for p in range(n_patients):
            vals = TRUTH + offset + shared[p] + dev[p] + rng.normal(0, sigma, N_WINDOWS)
            frames.append(pd.DataFrame({"subject": f"s{p:02d}", "metric": vals,
                                        "model": name}))
    return pd.concat(frames, ignore_index=True)


print(f"{'patients':>9} | {'cover(true)':>11} {'excl. 0':>8} | "
      f"{'paired w':>9} {'unpaired w':>11}")
print("-" * 74)
for n_pat in (13, 24, 50):
    rng = np.random.default_rng(11)
    cov = excl = pw = uw = 0
    reps = 200
    for r in range(reps):
        d = simulate_pair(rng, n_patients=n_pat)
        pr = paired_cluster_bootstrap(d, "metric", model_a="random_forest",
                                      model_b="eegwavenet", n_boot=300, seed=r)
        ca = cluster_bootstrap_ci(d[d.model == "random_forest"], "metric",
                                  n_boot=300, seed=r)
        cb = cluster_bootstrap_ci(d[d.model == "eegwavenet"], "metric",
                                  n_boot=300, seed=r)
        cov += pr.lo <= TRUE_DIFF <= pr.hi
        excl += not (pr.lo <= 0 <= pr.hi)
        pw += pr.hi - pr.lo
        uw += 2 * np.hypot((ca.hi - ca.lo) / 2, (cb.hi - cb.lo) / 2)
    print(f"{n_pat:>9} | {cov/reps:>10.1%} {excl/reps:>8.1%} | "
          f"{pw/reps:>9.4f} {uw/reps:>11.4f}")
    if n_pat == N_PATIENTS:
        ok &= abs(cov / reps - 0.95) < 0.08 and pw < uw

print("\nRead the 'excl. 0' column as power: the share of studies whose paired CI")
print("excludes zero when the two models really do differ by 0.03.")

print("\n" + "=" * 74)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
