# Phase 2 Exploratory Power Pilot — Results

## Status and scope

This is an exploratory variance-estimation pilot only. It is not confirmatory evidence, does not establish superiority, and has not been incorporated into the manuscript. The pilot compared the matched robust and Gaussian RJSI-EKF variants on 50 independently generated input profiles in each of four simulation cells. Each profile was evaluated under the four combinations of full/position-only measurements and Gaussian/impulsive observation noise.

The estimand used for planning is the paired per-profile log ratio

`log(input_RMSE_robust / input_RMSE_gaussian)`,

with transition-aligned input truth (`dhat[k+1]` against `d_phys[k]`). Negative values favor the robust variant. The simulation design, seeds, trial metrics, and power calculations are preserved in the adjacent CSV/JSON artifacts.

## Execution integrity

- 200 replicate/cell datasets were registered before filtering.
- 600 method-trial rows were produced (200 datasets × three estimators).
- All 600 runs completed; there were no failed or missing robust/Gaussian pairs.
- The required sample size was computed using a paired noncentral-*t* calculation, two-sided per-cell alpha `0.05/4`, and 80% target power.
- The 5% planning effect is `log(1.05)`. The 2% and 10% values are sensitivity analyses.
- The generator, test, and protocol were committed before the pilot ran. The generated registry and results are retained as exploratory data.

## Results

| Cell | Complete pairs | Mean paired log ratio | Paired SD | Geometric RMSE ratio | Required profiles/cell at 2% / 5% / 10% |
|---|---:|---:|---:|---:|---:|
| Full, Gaussian | 50 | 0.00165 | 0.00433 | 1.0017 | 4 / 3 / 3 |
| Full, outliers | 50 | -0.02560 | 0.01563 | 0.9747 | 11 / 5 / 4 |
| Position-only, Gaussian | 50 | -0.00057 | 0.01018 | 0.9994 | 7 / 4 / 5 |
| Position-only, outliers | 50 | -0.48229 | 0.59350 | 0.6173 | 10,020 / 1,654 / 436 |

The geometric RMSE ratio is `exp(mean paired log ratio)` and is a descriptive pilot statistic. In the position-only/outlier cell, individual robust/Gaussian RMSE ratios ranged from approximately 0.163 to 2.306, showing substantial sequence-to-sequence heterogeneity and that the robust variant was worse on some profiles. The 95% chi-square interval for this cell's paired SD is approximately 0.496–0.740; substituting the upper endpoint into the same sample-size calculation gives roughly 2,566 profiles per cell for the 5% effect. This is a post-pilot sensitivity calculation, not the preregistered point-SD estimate.

## Interpretation and decision gate

The pilot does not support a blanket performance claim. The estimated effect is near zero in both Gaussian cells, modest in full-measurement/outlier conditions, and highly variable in position-only/outlier conditions. Therefore, any future manuscript claim must be conditional on the tested measurement and contamination regime and on a separately frozen confirmatory analysis.

At the registered 5% planning effect, the point-SD estimate implies 1,654 independent profiles per cell (6,616 total), or 19,848 filter trajectories with the three methods. Using the position-only/outlier SD upper confidence bound increases this to about 2,566 profiles per cell (10,264 total). No confirmatory run has been authorized or executed. Before such a run, the user must review the required scale and approve either the full four-cell design at the chosen predeclared variance-planning rule or a revised research question/protocol. The difficult cell must not be silently removed, and the target effect must not be changed after inspecting the pilot.

## Reproduction

From `repro_code/`, run:

```powershell
python run_phase2_power_pilot.py
```

Outputs:

- `data/phase2_power_pilot_seed_registry.csv`
- `data/phase2_power_pilot_trials.csv`
- `data/phase2_power_pilot_power_by_cell.csv`
- `data/phase2_power_pilot_power.json`

The pilot protocol and executable implementation are [`phase2_power_pilot.md`](../protocols/phase2_power_pilot.md), [`run_phase2_power_pilot.py`](../repro_code/run_phase2_power_pilot.py), and [`test_phase2_power_pilot.py`](../repro_code/test_phase2_power_pilot.py).
