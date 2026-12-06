# EEG seizure detection pipeline — reliability monitoring

`szrel` is a research prototype for evaluating whether a seizure detector's
warnings track a measured drop in performance. The monitor and statistical
checks below use **synthetic score streams**; this repository does not yet
report a completed real-EEG degradation-versus-warning experiment. The
EEGWaveNet adapter requires separately obtained upstream code and checkpoints.
See [LIMITATIONS.md](LIMITATIONS.md) before interpreting any result.

Can a machine-learning seizure detector be trusted to report its own failure?

This repository separates that question into two interchangeable layers so
future experiments can measure whether warnings from the second track harm in
the first.

```
detector.predict_scores(signal, fs) -> (n_models, n_windows)   continuous, unthresholded
monitor.warnings(features)          -> WarningTrace            10 looks, calibrated
```

Any detector that implements the first is monitorable; any monitor that
implements the second is comparable against every other. This interface lets
the monitor be tested with different detectors.

## The result this repo is built to produce

A planned figure: **measured performance degradation on the x-axis, warning rate
on the y-axis**, one line per monitor, one point per (detector, fault,
severity) cell. A monitor that is useful bends upward; a monitor that merely
detects distribution shift does not.

This matters because *shift is not harm*. A kernel-MMD statistic on detector
scores fires when the score distribution moves, which is neither necessary nor
sufficient for the detector having got worse.

## Layout

| Path | What lives there |
|---|---|
| `src/szrel/detect/` | detector adapters; `base.py` defines `predict_scores` |
| `src/szrel/monitor/` | `mmd.py`, `baselines.py`, and the sequential calibration |
| `src/szrel/perturb/` | seeded, severity-parameterised fault injection |
| `src/szrel/eval/` | SzCORE event scoring via `timescoring` |
| `tests/` | unit tests plus `validate_monitor.py`, the calibration audit |
| `scripts/demo_spine.py` | end-to-end run on synthetic EEG |

## Quick start

```bash
pip install -e ".[dev]"          # add ".[deep]" for the EEGWaveNet detector
make test                        # 24 unit tests, no data needed
make validate                    # false-warning-rate audit
make demo CKPT=/path/to/models   # end-to-end on synthetic EEG
```

## Sequential calibration (synthetic score streams)

Looking at a monitor ten times and thresholding each look at alpha does not
give a 5% false-warning rate. `make validate` measures both:

```
naive per-look alpha=0.05 -> cumulative  16.7%   (multiplicity ignored)
calibrated trajectory     -> cumulative   5.0%   (target 5%)
```

The calibration generates `n_boot` null trajectories by **moving-block
bootstrap** (contiguous blocks, so EEG autocorrelation survives resampling),
standardises each look, and solves for the single critical constant whose
whole-trajectory crossing probability is alpha. `spending="pocock"` weights all
looks equally; `"obrien_fleming"` is conservative early.

Every fitted monitor exposes `config_hash`, a 16-hex digest of the reference
summary, the frozen kernel bandwidth and the calibrated thresholds. A monitor
cannot be silently retuned between conditions without the hash changing.

## Patient-level uncertainty (simulation)

Windows within a patient are not independent, so a window-level confidence
interval is far too narrow. `make validate-stats` measures the cost on
simulated data with a patient random effect (13 patients x 200 windows,
300 studies, nominal 95%):

| ICC | cluster bootstrap | width | naive window bootstrap | width |
|---|---|---|---|---|
| 0.2 | 93.3% | 0.091 | **28.3%** | 0.015 |
| 0.5 | 94.0% | 0.143 | **18.3%** | 0.015 |

Ignoring patient structure produces intervals roughly 6-10x too narrow that
cover the truth less than a third of the time.

For comparing two detectors on the same patients, `paired_cluster_bootstrap`
resamples patients once per replicate and differences within the resample,
which removes the shared between-patient variance:

| patients | coverage of true difference | power to exclude 0 | paired width | unpaired width |
|---|---|---|---|---|
| 13 | 90.5% | **32.5%** | 0.101 | 0.230 |
| 24 | 95.5% | 37.5% | 0.077 | 0.169 |
| 50 | 96.0% | 63.0% | 0.054 | 0.122 |

The power column is the design consequence worth internalising: with 13
patients, a real 0.03 difference between two detectors is detected in about a
third of studies. Full CHB-MIT (24 subjects) barely improves on that. **Model
comparisons on this corpus are underpowered, and the honest reporting is an
interval, not a winner.** Coverage also drifts slightly below nominal at 13
clusters, which is expected of a percentile bootstrap with few clusters.

## On the EEGWaveNet adapter

`esl-epfl/eegwavenet_2021` ships pretrained 5-fold checkpoints, which is why it
is the deep baseline here. Two things to know:

1. Upstream `predict()` ends in `np.argmax` and a majority vote, discarding the
   continuous score. `detect/eegwavenet.py` reimplements the forward pass to
   return per-fold softmax probabilities. It is an **adapter, not a patch** —
   upstream is a dependency, not vendored (see `LIMITATIONS.md` for why).
2. The checkpoints are `EEGWaveNet(18, 2)` — the 18-channel SzCORE bipolar
   montage, not a 23-derivation CHB-MIT montage. Re-reference with
   `epilepsy2bids` before calling the detector; it raises if you do not.

The repository contains no EEG recordings, patient data, pretrained weights,
or copied upstream implementation. Run `make demo CKPT=/path/to/models` only
after obtaining compatible upstream checkpoints. The adapter is attributed to
the external EEGWaveNet work; this repository makes no affiliation claim.
