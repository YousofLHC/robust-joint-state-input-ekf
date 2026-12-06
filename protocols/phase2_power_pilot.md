# Phase 2 Exploratory Power Pilot

**Status:** Pre-registered exploratory pilot; not confirmatory evidence.

**Purpose:** Estimate paired-sequence variance for the robust-versus-Gaussian input-RMSE contrast so that confirmatory replication counts can be chosen by power analysis.

**Authorized by:** User approval of the narrowed matched-ablation scope and exploratory pilot.

**Seed root:** `20261206` via `numpy.random.SeedSequence`.

## Research scope

The pilot operationalizes the approved question as a bounded simulation diagnostic: how does the RJSI-EKF's componentwise pseudo-Huber innovation shaping change input/state accuracy relative to an otherwise matched Gaussian joint-state/input filter, and does the effect vary with the available measurement channels and impulsive contamination?

This is not a comparison against every robust unknown-input estimator in the literature. No faithfully implemented independent robust joint-input method is currently available in the repository. The pilot also does not support a real-data unknown-input claim because UrbanNav does not supply independent physical-acceleration truth.

## Fixed design

- **Plant:** Existing planar robot simulation, `dt=0.1 s`, 1000 transitions, with the current `f_fun`, `G`, process covariance, and speed-regulation term. No plant or estimator code is changed.
- **Input sequence:** A new, independently randomized piecewise-constant acceleration profile for each replicate. It has four change times, each segment lasts at least 8 s, amplitudes are bounded by `0.25 m/s^2`, and every adjacent level changes by at least `0.10 m/s^2`. Input profile is generated once per replicate and shared across the four measurement/noise cells.
- **Measurement-channel factor:** (1) position plus speed (`H_FULL`), and (2) position only (`H_POS`). Heading is not directly measured in either case.
- **Noise factor:** (1) nominal Gaussian observations, and (2) independent per-channel/per-step contamination with probability 0.05 and impulse magnitude `8` times that channel's measurement standard deviation, matching the existing simulator's contamination convention.
- **Cells:** `full_gaussian`, `full_outlier`, `position_gaussian`, and `position_outlier`.
- **Pilot size:** 50 independent input-profile replicates per cell. Under the normal paired-log-ratio approximation, 50 observations give an approximate relative standard error of 10.1% for the sample standard deviation; the corresponding approximate 95% half-width is about 20%. The pilot estimates variance, not efficacy.
- **Methods:** Primary matched pair: (a) `RJSIEKF(robust=True, robust_mode="componentwise", Qd=0.005, beta=0.3, gamma=2.5)` and (b) the same class and parameters with `robust=False`. Secondary descriptive control: `AEKFAug(Qd=0.005)`; it differs in damping and is not used to isolate the robustness effect or calculate the primary power.
- **Pairing:** Construct one dataset per replicate/cell and pass the exact same observations and truth to all methods. Generate and save profile and simulation seeds before running filters. Do not regenerate or replace a sequence after seeing a failure.
- **Primary pilot statistic:** Per-run transition-aligned input RMSE, comparing `dhat[k+1]` to `d_phys[k]`. For the matched pair, calculate `log(RMSE_robust / RMSE_gaussian)`. A method failure is retained in the output and prevents a valid complete-pair variance estimate for that cell; failed pairs are not silently dropped.
- **Secondary pilot statistics:** Position RMSE, velocity RMSE, and transition-detection delays. These do not determine the confirmatory sample size.

## Sample-size calculation after the pilot

Use the paired log-RMSE ratio within each of the four cells. Set the minimum relevant relative difference to 5%, represented by `delta = log(1.05)`. For family-wise alpha `0.05` across four primary cell contrasts, use the conservative per-cell two-sided alpha `0.05/4` and target power `0.80`. For each cell, calculate the minimum `n` whose noncentral-t power for a paired-mean difference of magnitude `delta` reaches 0.80, using the pilot SD and `df=n-1`. The confirmatory number of independent profile replicates per cell is the maximum of the four calculated values. Also report sensitivity at relative differences of 2% and 10%.

The exact formula, pilot SD and interval, required `n` by cell, and maximum required `n` must be written into the final confirmatory protocol before any confirmatory data are generated. If a cell contains a pilot failure, or the required `n` is implausibly large for the available compute budget, stop and revise the protocol; do not lower the target effect or select a convenient trial count after seeing the pilot.

## Exclusions and separation from confirmation

All Phase 0/Phase 1 historical trials, the existing beta-delay/adaptive-beta/radial-robust explorations, UrbanNav outputs, and every observation generated in this pilot are development/power-estimation data. They are excluded from confirmatory inference. Confirmation must use a separate `SeedSequence` root (`20261207`) and a pre-generated, committed seed registry. No confirmatory run may start until the exact protocol, code/configuration hashes, baseline settings, power calculation, and seed registry are committed and tagged.

## Reproducible outputs

Run from `repro_code/`:

```powershell
python run_phase2_power_pilot.py
```

The script writes:

- `data/phase2_power_pilot_seed_registry.csv`
- `data/phase2_power_pilot_trials.csv`
- `data/phase2_power_pilot_power_by_cell.csv`
- `data/phase2_power_pilot_power.json`

These are exploratory artifacts and must not be copied into manuscript result tables as confirmatory findings.

## Completed pilot record

The pilot produced 600 method-trial rows across 200 replicate/cell datasets; all 600 runs completed. The paired-log-ratio point-SD power calculation requires up to 1,654 independent profiles per cell to detect a 5% relative difference with 80% power at the conservative per-cell alpha. The position-only/outlier cell has much greater between-profile variability than the other cells. No confirmatory protocol has been frozen or run; the full trial-level results and uncertainty are in the output files above and [`REPORT_PHASE_2_POWER_PILOT.md`](../reports/REPORT_PHASE_2_POWER_PILOT.md).
