# Robust Joint State–Input EKF (RJSI-EKF) — Reproducibility Package

Code and data for the simulation study of a **robust joint state–input extended Kalman
filter** (implementation label **RJSI-EKF**) for joint state and unknown-input estimation.
The study covers **55 scenarios**, **30–40 paired trials per scenario**, and **nine filters**.
The combined per-trial file contains **15,300 method–trial rows**.

> **Note.** The revised manuscript does not claim general minimum-variance unbiased
> optimality for its robust, damped nonlinear update. The reported advantages are
> simulation-specific and conditional on the tested profiles.

## Repository contents

- `repro_code/` — Python scripts for the filters, scenario registry, campaign runners,
  statistics, figure generation, and workbook generation.
- `data/` — per-trial metrics (`all_trials_with_b3.csv`), paired statistics with Holm
  adjustment, effect sizes and confidence intervals, outage-window statistics, and
  input-side statistics. The plateau-amplitude ratios quoted in the response letter
  (0.91 for Step, 0.97 for Abrupt) are the medians of the `plateau_mean` column over
  the 30 RJSI-EKF trials of those two scenarios in `all_trials_with_b3.csv`.
- `figures/` — the four manuscript figures (PDF), regenerated from the supplied data:
  - `superiority_map_heatmap.pdf` — paired position-RMSE improvement against eight
    baselines across all 55 scenarios.
  - `rjsi_top_wins.pdf` — eight scenarios where RJSI-EKF has the lowest mean position
    RMSE of the nine filters.
  - `dose_response_curves.pdf` — improvement along five severity axes.
  - `outage_ride_through.pdf` — representative outage following an input step.
- `RJSI_EKF_results.xlsx` — six-sheet applicability map: **Superiority Map**,
  **Dose-Response Sweeps**, **Per-Scenario Means**, **Verdict Summary**,
  **Scenario Definitions**, and **Input-Estimation Map**.

## Headline results

- The primary position-RMSE family uses one Holm correction across all **440**
  scenario-by-baseline comparisons (55 scenarios × eight baselines). Against Huber-EKF,
  **27/55** scenarios meet the decisive rule (adjusted *p* < 0.05, improvement ≥ 3%,
  *d_z* ≥ 0.5); effect estimates range from +3.7% to +33.5%.
- Against Huber-EKF, 30 comparisons are significant improvements, six are significant
  losses, and 19 are nonsignificant. Results against the other baselines are mixed.
- A final audit corrected the SR-UKF rank-one Cholesky update and reran all trials.
  Under matched settings, UKF and SR-UKF agree to four decimal places; both remain in
  the 440-test family for transparency, but are not independent evidence.
- Within the four outage-duration windows and the outage following an input step,
  position-RMSE improvement over Huber-EKF ranges from +16.5% to +35.4%; the
  combined-stress window shows +14.4%. These interval-only percentages are distinct
  from the whole-scenario comparisons in the superiority map.
- In the input-RMSE family, after a separate Holm correction across **99** comparisons,
  TS-UMV has 16 significant improvements and three losses in 33 scenarios, AEKF-AUG has
  18 and one, and M-UIEKF has 13 and three; 26 of 33 scenarios improve against at least
  one input-aware baseline, and four show a significant loss against at least one.
- The combined-stress profile has the lowest observed mean position RMSE but is **not**
  significantly better than Huber-EKF (*p* ≈ 0.19) or AEKF-AUG (*p* ≈ 0.09) after global
  correction.

## Installation

```powershell
git clone https://github.com/YousofLHC/robust-joint-state-input-ekf.git
cd robust-joint-state-input-ekf
pip install numpy scipy pandas matplotlib openpyxl
```

## Reproduction

Full simulation rerun, from the repository root:

```powershell
python repro_code\run_main.py 0 3
python repro_code\run_main.py 3 13
python repro_code\run_new.py
python repro_code\run_battery3.py
python repro_code\run_aux.py
python repro_code\stats2.py
python repro_code\stats3.py
python repro_code\figs3.py
python repro_code\build_xlsx.py
```

To regenerate the statistics, figures, and workbook from the supplied data **without**
repeating the simulations:

```powershell
cd repro_code
python stats3.py
python figs3.py
python build_xlsx.py
```

The corrected rank-one Cholesky update and downdate identities can be checked with:

```powershell
python repro_code\test_cholupdate.py
```

Dependencies: `numpy`, `scipy`, `pandas`, `matplotlib`, `openpyxl`.
All runs use fixed seeds and shared-noise pairing. The aggregate CSVs support rerunning
the statistics and most figures without the full simulation. The event-aligned
trajectory source is included; rerunning the scenario-set-3 simulation recreates it.

## Additional source code

- `repro_code/run_adaptive_beta_study.py` and
  `repro_code/run_radial_robust_study.py` are exploratory alternatives, not part
  of the manuscript's confirmatory results. Their generated trials and figures
  are excluded from this public code release. In the latest separate-seed
  adaptive-beta study, the selected CUSUM threshold was 6 with a one-update
  hold; the overall paired position-RMSE change was -0.000012 m (adaptive
  minus fixed, 95% CI [-0.000041, +0.000018] m). This does not establish an
  improvement.
- `repro_code/real_data/run_urbannav_real_validation.py` is an optional,
  separate real-data script. The UrbanNav files are not included; place
  authorized local copies under `Real_Data/UrbanNav-HK-Medium-Urban-1/` and
  check redistribution terms before sharing any data or outputs.
- `Supplement/scripts/` contains numerical and bibliography audit utilities.
  The manuscript, theory supplement, and bibliography inputs are intentionally
  not included here. `paired_demo.py` uses the released trial table in `data/`;
  scripts that inspect manuscript or bibliography files require those inputs
  to be supplied locally.

## Figures and typography

The PDF figures are drawn at their final print width (7 in ≈ the journal text width),
so no downscaling occurs in LaTeX. Fonts are STIX serif, matching the manuscript body
font. Axis labels are 8–9 pt, as required by the journal two-column format.

## Citing

If you use this code or data, please cite the associated manuscript. The expanded
scenario set was not prospectively preregistered; favorable findings should be
interpreted as exploratory and conditional on the tested profiles, not as independent
confirmation or guaranteed superiority.

## License

MIT — see `LICENSE`.
