# Limitations and open questions

Written first, not last. Everything here is a known gap, not a discovered one.

## 1. Upstream licensing is unresolved

`esl-epfl/eegwavenet_2021` ships a **0-byte LICENSE file** (confirmed against
the raw file on GitHub, not just a local checkout), while its `CITATION.CFF`
declares `license: MIT`. The original authors' repository,
`IoBT-VISTEC/EEGWaveNet`, has **no LICENSE file at all**.

Intent appears to be MIT, but intent is not a grant. We therefore **depend on**
the upstream package rather than vendoring its source or redistributing its
checkpoints. Licensing clarity from the upstream maintainers remains pending.

## 2. Training provenance of the pretrained checkpoints is undocumented

The repository does not state which corpus the five folds were trained on. If
CHB-MIT subjects were included, any patient-independent claim evaluated on
CHB-MIT is invalid through leakage. Resolve before quoting EEGWaveNet numbers:
confirm with the maintainers, or retrain the folds on our own patient-level
splits (45,734 parameters — minutes of CPU).

## 3. The monitor is new code, and prior reliability numbers are not yet reproduced

The kernel-MMD monitor, dependence-aware bootstrap and ten-look stopping rule
in this repository were written from scratch. Reliability figures quoted in
earlier project write-ups — a 32.9-point rise in warning rate under severe
channel dropout (95% CI 14.5 to 52.8), a ~11% cumulative false-warning rate
against a nominal 5% over 400 replicates, and MMD failing to beat a channel-RMS
baseline on gain faults — have **no code provenance in any repository** and must
be re-derived here before being cited. Treat them as hypotheses to test.

## 4. Event-level numbers must be recomputed under SzCORE

Earlier window-level results are not comparable to event-level benchmarks.
Event sensitivity under SzCORE uses a 30 s pre-onset and 60 s post-offset
tolerance, merges events less than 90 s apart and splits events longer than
5 minutes. Any "N of M seizure events recovered" figure has to come from
`szrel.eval.szcore`, with M stated explicitly along with its exclusions.

## 5. The corpus on hand is partial

The local CHB-MIT copy holds 13 subjects, 289 of 664 EDF files and 89 of 198
seizures. Patient-level variance across five folds is already large in the
existing baselines (RF per-fold sensitivity spans 0.33 to 0.98), so
conclusions from 13 subjects are correspondingly fragile.

## 6. Faults are synthetic and independent

Channel dropout, gain error and additive noise are injected into the filtered
cache as independent, stationary faults. Real electrode failure is correlated
across neighbouring derivations, often transient, and frequently accompanied by
movement artefact. A monitor that handles these synthetic faults has not been
shown to handle clinical ones.

## 7. Not assessed

Monitor behaviour under genuine patient shift (as opposed to injected faults);
calibration under non-stationary baseline drift; any claim about real-time or
on-device deployment.
