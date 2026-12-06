# Phase 0 discrepancy register

Scope: `Final_Release_Candidate` sources and archived outputs were inspected read-only. Audit fixes and tests live only on the local `audit/phase-0-20261206` clone; the release candidate, manuscripts, archived data, and figures were not edited.

## Critical for reported input results

1. **Input estimate time index is off by one in the released metric helpers.** In `core.py`, the plant applies `d_phys[k]` during `x_hist[k] -> x_hist[k+1]`, then generates `y[k]` from `x_hist[k+1]`. The filter writes its post-measurement input estimate to `dhat[k+1]`. Therefore the transition-aligned comparison is `dhat[1:]` versus `d_phys[:]`, with `Pd[1:]`, not `dhat[:N]` versus the transition input. Historical `input_rmse`, `input_coverage`, step delays, and plateau metrics use the pre-correction slot. This affects all input-estimation CSVs, the 99-comparison input map, the input heatmap, workbook input sheet, and manuscript claims that depend on those outputs.
2. **Lag is forced to zero in the set-1 output.** `run_main.py` computes a lag in samples but writes `lag_s = lag * 0`; the expression zeroes every reported value. Separately, `sinusoid_lag_amp` in the historical `core.py` includes the stale initial estimate at index zero. Those reported lag values are invalid.
3. **Input coverage uses inconsistent truth for gain mismatch.** Set-1 `run_main.py` scores RMSE against `d_phys` but computes coverage against `d_eff`. Under `GainMismatch`, `d_phys` is the realized gain-scaled plant input; coverage therefore uses a different target than RMSE and the filter estimate.
4. **Failure rows are not distinguishable in archived trial data.** The three primary runners catch broad exceptions, freeze the partial state trajectory, and continue to score it. The archived 15,300-row aggregate has no `status`, `completed`, `failure_step`, or exception columns. All position RMSE cells are finite, but finite values do not prove every run completed without an exception. Position comparisons reproduce from the archived metrics, yet their failure-free interpretation cannot be independently established.
5. **The initial input covariance history is incorrect in the release code.** `Pd` starts at `PD0=1`, while `Pdh[0]` remains zero. Any calculation using the first covariance slot is invalid. The audit clone records `Pdh[0]=PD0`; aligned post-update coverage uses `Pd[1:]`.

## Manuscript-to-scenario mismatches

| Item | Manuscript statement | Actual registry/plant behavior | Consequence |
|---|---|---|---|
| Set-1 `SpeedOutage` | Speed packet missing on `[30,50)` s, unannounced | `core.py` uses announced speed variance `R_vv=1` on `[40,60)` s; a separate `SpeedDegrad` case uses the same window unannounced | Different timing and knowledge condition; scenario label/table and results interpretation are wrong |
| Set-1 `NoSpeed` | Position-only with a multi-step input | `core.py` uses `d_step_arr()` (three-level Step), not the six-level `d_multi_step_arr()` | Input profile and claims about the case differ |
| Set-1 `GainMismatch` | True input gain drifts linearly by +10% | `core.py` uses `gamma(t)=0.5+0.5 sin(2 pi t/40)`, ranging from 0 to 1, applied to the sinusoidal commanded input | Far larger and oscillatory mismatch than described |
| Set-2 `MeasOutage` | Complete outage `[45,55)` s | The mask in `core.py` removes all three measurement channels on `[35,45)` s while the sustained input is active | Outage window is shifted by 10 s |
| Set-3 Family X | OU gust, drifting gain, drag, glitches, announced 6-s blackout | `scenarios3.py` uses sustained 0.8 input, drag 0.02, 2% glitches and a blackout mask `[37,43)` s; no OU input or gain drift is applied | Combined-stress scenario narrative is not the simulated experiment |

## Other numerical and provenance issues

- The model and the scalar-input implementation agree for the campaign: `G=[0,0,0,0.1]^T` at `dt=.1 s`, so `d` is acceleration in `m/s^2`. The plant first applies the nominal speed regulator and then adds `d*dt`; drag scenarios add a further unmodelled physical acceleration. Code zero-based `y[k]` corresponds to the post-transition state `x[k+1]`; manuscript notation needs an explicit index convention.
- Missing measurements are represented by a `1e10` diagonal variance, which approximates (rather than literally deletes) an observation. Manuscript language should say this or the simulator should be changed in a later approved phase.
- The set-1 input overlay in `figs3.py` plots each transition input against the post-transition time grid `time[1:]`; this is index-aligned to the post-measurement estimate but labels the applied input 0.1 s later than the transition start.
- Constructor defaults (`Qd=.05`, `beta=.5`) differ from the fixed paper/campaign values (`Qd=.005`, `beta=.3`). This is visible in source but needs to remain explicit in any reproduction command.
- The paper's restricted MVUE statement is explicitly bounded to a linear-Gaussian reference experiment, not the robust damped nonlinear filter. The numerical script supports selected identities but is not a proof review or citation audit.
- `M-UIEKF` code is regularized by `1/Pd` and uses an input-free covariance in its input gain despite its internal docstring claiming a prior-free gain from the full covariance. `MCEKF` uses a weighted mean correction but an unweighted-gain covariance update. Both are custom/approximate baseline implementations.
- Existing position statistics are reproducible from the archived trial table; input-dependent data products are not valid as currently indexed. Reproducing a data table does not establish that its source scenarios match the paper narrative.

## Exact evidence and required recalculation

- An independent recomputation from the 15,300 archived rows reproduces all 440 stored position-RMSE comparisons (paired t tests, effect sizes, confidence intervals, Holm values) within floating-point tolerance: 30 significant improvements, 6 significant losses, 19 nonsignificant comparisons, and 27 decisive gains versus Huber-EKF. This is a result about the archived position metrics only.
- Corrected audit-clone beta-delay study: 420 records (2 profiles x 7 beta values x 30 shared seeds), zero failed runs. At `beta=.3`, Step median delay is 2.45 s and Abrupt is 2.70 s; every commanded change is detected in this study. Corrected median input RMSE is 0.171326 for Step and 0.145292 for Abrupt. Archived medians were 0.173585 and 0.146802, respectively. The delay medians happen to match the archived rounded medians; the input-RMSE values do not.
- On the archived Step trial-0 trajectory, old versus aligned RJSI-EKF input RMSE is 0.163656 versus 0.161719; sinusoid is 0.300848 versus 0.294023. These are illustrative single-trial recomputations, not replacement campaign statistics.
- Regenerate all input-dependent metrics and artifacts from transition-aligned traces after approval. Re-run the full campaign only after a locked protocol and failure schema are approved; do not overwrite the historical CSVs.
