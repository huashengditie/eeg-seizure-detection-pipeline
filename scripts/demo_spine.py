"""End-to-end smoke test of the prototype spine, on synthetic EEG.

Runs the whole chain the real sweep will run -- detector -> continuous scores
-> fault injection -> monitor -> SzCORE event scoring -- without needing the
corpus. If this passes, the only thing standing between it and a real result
is the data cache.

Synthetic signal: pink-ish background with a burst of higher-amplitude rhythmic
activity standing in for a seizure. It is NOT a validity check on the detector
(the model was trained on real EEG and should not be judged on this); it exists
to prove the interfaces line up and the shapes are right.
"""
import sys
import pathlib
import time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from szrel.detect.eegwavenet import EEGWaveNetDetector
from szrel.perturb.faults import FaultSpec, apply_fault, channel_rms
from szrel.monitor import MMDMonitor, ChannelRMSMonitor
from szrel.eval.szcore import score_events

if len(sys.argv) != 2:
    raise SystemExit("Usage: python scripts/demo_spine.py /path/to/upstream/models")
CKPT = pathlib.Path(sys.argv[1])
FS, N_CH, MINUTES = 256, 18, 20
rng = np.random.default_rng(0)


def synth_recording(n_sec):
    n = int(n_sec * FS)
    x = rng.standard_normal((N_CH, n))
    b, a = __import__("scipy.signal", fromlist=["butter"]).butter(2, 20, fs=FS, btype="low")
    from scipy.signal import filtfilt
    x = filtfilt(b, a, x, axis=-1) * 50.0
    onset, dur = int(0.5 * n), int(60 * FS)
    t = np.arange(dur) / FS
    x[:, onset:onset + dur] += 120.0 * np.sin(2 * np.pi * 3.0 * t)[None, :]
    ref = np.zeros(n, dtype=bool)
    ref[onset:onset + dur] = True
    return x, ref


print("1. detector")
t0 = time.time()
det = EEGWaveNetDetector(CKPT)
signal, ref_mask = synth_recording(MINUTES * 60)
scores = det.predict_scores(signal, FS)
print(f"   loaded {det.n_models} folds, scored {scores.shape[1]:,} windows "
      f"in {time.time()-t0:.1f}s -> shape {scores.shape}")
print(f"   score range [{scores.min():.4f}, {scores.max():.4f}]  "
      f"(continuous, not thresholded)")
assert scores.shape[0] == 5 and 0.0 <= scores.min() and scores.max() <= 1.0

print("2. SzCORE event scoring")
hyp = det.scores_to_mask(scores, signal.shape[1], FS, threshold=0.5)
es = score_events(ref_mask, hyp, FS)
print(f"   ref events={es.n_ref_events} hyp events={es.n_hyp_events} "
      f"sens={es.sensitivity:.2f} FA/day={es.false_alarms_per_day:.1f}")

print("3. fault injection")
clean_feat = scores.T
for sev in (0.0, 0.5, 1.0):
    spec = FaultSpec("channel_dropout", sev)
    faulted = apply_fault(signal, spec)
    n_zeroed = int((faulted.std(axis=1) == 0).sum())
    s2 = det.predict_scores(faulted, FS)
    print(f"   {spec.key():28s} channels zeroed={n_zeroed:2d}  "
          f"mean score {clean_feat.mean():.4f} -> {s2.mean():.4f}")

print("4. monitors on the same stream")
ref_scores = clean_feat[: len(clean_feat) // 2]
spec = FaultSpec("channel_dropout", 1.0)
faulted = apply_fault(signal, spec)
test_scores = det.predict_scores(faulted, FS).T

mmd = MMDMonitor(n_looks=10, alpha=0.05, n_boot=200, block_len=16, seed=2026)
mmd.fit_reference(ref_scores)
tr = mmd.warnings(test_scores)
print(f"   mmd          warned={tr.warned} first_look={tr.first_flag} hash={mmd.config_hash}")

rms_ref = channel_rms(signal, 4 * FS, 1 * FS)
rms_test = channel_rms(faulted, 4 * FS, 1 * FS)
rmsm = ChannelRMSMonitor(n_looks=10, alpha=0.05, n_boot=200, block_len=16, seed=2026)
rmsm.fit_reference(rms_ref[: len(rms_ref) // 2])
tr2 = rmsm.warnings(rms_test)
print(f"   channel_rms  warned={tr2.warned} first_look={tr2.first_flag} hash={rmsm.config_hash}")

print("\nSPINE OK -- detector, faults, monitors and scoring all interoperate.")
