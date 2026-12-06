# Phase 0 Validation Log

Execution date: 2026-12-06
Repository: local audit clone, branch `audit/phase-0-20261206`
Baseline: `862c6770fbff72d8b1c5752252af8a43cd8462f4`

## Environment

- Windows 11; Python 3.14.6.
- NumPy 2.3.5, SciPy 1.18.0, pandas 2.3.3, Matplotlib 3.11.0.
- Intel Core i5-1235U (10 cores / 12 logical processors).
- OpenBLAS 0.3.30, 12 threads. No OMP/MKL/NUMEXPR thread override was set.
- Peak memory and wall-clock durations were not captured.

## Commands and outcomes

| Command (from `repro_code/` unless stated) | Outcome |
|---|---|
| `python -m compileall -q repro_code` | Passed. |
| `python -m unittest -v test_time_alignment test_robust_innovation test_cholupdate` | 18 tests passed in 2.285 s. |
| `python run_main.py 0 1` | 30/30 trials; 270 rows; all completed. |
| `python run_new.py 0 1` | 30/30 trials; 270 rows; all completed. |
| `python run_battery3.py 0 1` | 30/30 trials; 270 rows; all completed. |
| Corrected `run_targeted_studies.py` beta-delay study | 420 rows; all completed; 2 input profiles × 7 beta values × 30 paired seeds. At beta=.3, Step median delay 2.45 s, Abrupt 2.70 s. |
| `Supplement/scripts/verify_theory_script.py` | 21/21 current numerical checks passed; the check is not a proof audit. |
| `Supplement/scripts/lag_exact_check.py` | Exact −3.7254 s; empirical −3.7032 s; relative error 0.6%. |
| Independent archived position-statistics recomputation | 440 paired comparisons and Holm values reproduce within floating-point tolerance from 15,300 rows. |
| UrbanNav saved-trace diagnostic replay | Selected RJSI state/input traces match to max absolute difference `4.55e-13`; raw source-data hash/provenance is not packaged here. |

## Smoke output checksums

SHA-256:

- `repro_code/results/main_trials_0_1.csv`: `04609ff6e6925b15dc1ecf0ec194a73d1b4096931ff28304f0ecce16f46a7547` (55,824 bytes; 270/270 completed).
- `repro_code/results/new_trials_0_1.csv`: `3ab307f3628d018904a97828b2e014f364328a324c442c7395af64b0b20717ea` (55,489 bytes; 270/270 completed).
- `repro_code/results/battery3_trials_0_1.csv`: `c99f0a6764678e4349c8cbac3c63a3f6bd45886366dcbc8db939a94fbb284673` (57,003 bytes; 270/270 completed).
- `repro_code/results/beta_delay_trials.csv`: `a9ccd4262080cb7f70ba4b8ccf5c34455d15d7161d2f292cf32fd3ec201e771c` (57,098 bytes; 420/420 completed).

The four run products are local ignored files; they are retained in the audit clone. Full source and archived-input hashes are in `reproduction_manifest.json`.

## Interpretation / limitations

These are compilation, focused regression, and smoke-test results. They do not establish that all scenarios or a full corrected campaign complete, nor that the proposed method is superior. The corrected beta-delay experiment is targeted and exploratory, not a substitute for the pre-specified confirmatory campaign. Historical input-dependent metrics remain invalid until regenerated from transition-aligned traces. The old 19/20 theory log's C8 sign-convention note is historical; the current script/log run has 21/21 checks, while the independent lag script currently reports 0.6% relative error.
