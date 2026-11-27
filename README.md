# RJSI-EKF revision package (final delivery)

This package contains the revised manuscript and supporting evidence for a simulation
study of a robust joint state--input extended Kalman filter (implementation label
RJSI-EKF). The revised manuscript does not claim general minimum-variance unbiased
optimality for its robust, damped nonlinear update. The campaign includes **55 scenario
points, 30--40 paired trials per point, and nine filters**. Its combined per-trial file
contains 15,300 method-trial rows.

## Journal deliverables (English)

- `response_letter_v2.tex` / `response_letter_v2.pdf` — point-by-point response to the
  Action Editor and both reviewers; the PDF is compiled from the included final TeX.
- `manuscript_revised_v2.tex` / `manuscript_revised_v2.pdf` — the revised manuscript:
  corrected and qualified derivation, algebraic PSD discussion (not a stability proof),
  55-scenario statistical analysis, applicability boundaries, and figures.
  The Wiley class and fonts are journal-provided build dependencies and are not
  redistributed here.

## Campaign outputs

- `RJSI_EKF_results.xlsx` — six-sheet applicability map: **Superiority Map**
  (55 scenarios against eight baselines, with verdicts), **Dose-Response Sweeps**
  (five severity axes with anchors), **Per-Scenario Means**, **Verdict Summary**,
  **Scenario Definitions**, and **Input-Estimation Map**.
- `figures/dose_response_curves.pdf`, `figures/outage_ride_through.pdf`,
  `figures/superiority_map_heatmap.pdf`, `figures/rjsi_top_wins.pdf` — the manuscript
  figures, regenerated from the supplied aggregate data and the included event-aligned
  trajectory. The last one shows the eight representative scenarios in which the proposed
  filter has the lowest mean position RMSE of the nine filters.
- `data/` — per-trial metrics (`all_trials_with_b3.csv`), paired statistics with Holm
  adjustment, effect sizes and confidence intervals, outage-window statistics, and
  input-side statistics. The plateau-amplitude ratios quoted in the response letter
  (0.91 for Step, 0.97 for Abrupt) are the medians of the `plateau_mean` column over
  the 30 RJSI-EKF trials of those two scenarios in `all_trials_with_b3.csv`.
- `repro_code/` — the campaign scripts (filters, scenario registry, runners,
  statistics, figures, workbook).

## Headline result

- The primary position-RMSE family uses one Holm correction across all 440
  scenario-by-baseline comparisons (55 scenarios against eight baselines). Against
  Huber-EKF, **27/55** scenarios meet the decisive rule (adjusted p < 0.05, improvement
  >= 3%, d_z >= 0.5); effect estimates range from +3.7% to +33.5%.
- Against Huber-EKF, 30 comparisons are significant improvements, six are significant
  losses, and 19 are nonsignificant. Performance against the other baselines is mixed.
- A final audit corrected the SR-UKF rank-one Cholesky update and reran all campaign
  trials. Under matched settings, UKF and SR-UKF agree to four decimal places; both
  remain in the 440-test family for transparency, but are not independent evidence.
- Within the four outage-duration windows and the outage following an input step,
  position-RMSE improvement over Huber-EKF ranges from +16.5% to +35.4%; the
  combined-stress window shows +14.4%. These interval-only percentages are distinct
  from the whole-scenario comparisons in the superiority map. In the input-RMSE family,
  after a separate Holm correction across 99 comparisons, TS-UMV has 16 significant
  improvements and three losses in 33 scenarios, AEKF-AUG has 18 and one, and M-UIEKF
  has 13 and three; 26 of 33 scenarios improve against at least one input-aware
  baseline, and four show a significant loss against at least one.
- The combined-stress profile has the lowest observed mean position RMSE but is not
  significantly better than Huber-EKF (p about 0.19) or AEKF-AUG (p about 0.09) after
  global correction.
- These are simulation-specific applicability results, not guarantees of superiority,
  stability, or performance on real navigation data.

## Reproduction

From the package root, a full simulation rerun uses
`python repro_code\run_main.py 0 3` and `python repro_code\run_main.py 3 13`
for the two scenario-set-1 chunks, followed by `python repro_code\run_new.py`,
`python repro_code\run_battery3.py`, and `python repro_code\run_aux.py` in that order.
Then run `python repro_code\stats2.py`, `python repro_code\stats3.py`,
`python repro_code\figs3.py`, and `python repro_code\build_xlsx.py`. To regenerate the
statistics and figures from the supplied data without repeating the simulations, run
`stats3.py`, `figs3.py`, and `build_xlsx.py` from `repro_code\`.
The corrected rank-one Cholesky update and downdate identities can be checked with
`python repro_code\test_cholupdate.py`.
Dependencies: numpy, scipy, pandas, matplotlib, and openpyxl. The runs use fixed seeds
and shared-noise pairing. The aggregate CSV supports rerunning the statistics and most
figures without the full simulation. The event-aligned trajectory source is included in
the reproducibility package; rerunning the scenario-set-3 simulation recreates it.

## Rebuilding the journal PDFs

The response letter imports section labels from the manuscript with `xr-hyper`.
Compile the manuscript first, then the response letter, twice each so that both
documents' references resolve:

```powershell
xelatex -interaction=nonstopmode manuscript_revised_v2.tex
xelatex -interaction=nonstopmode manuscript_revised_v2.tex
xelatex -interaction=nonstopmode response_letter_v2.tex
xelatex -interaction=nonstopmode response_letter_v2.tex
```

The manuscript's Wiley class and fonts must be available to XeLaTeX as described
above; keep the generated manuscript `.aux` file until the response letter is built.
Section references in the response letter then update automatically from the
manuscript labels. The delivery path is 263 characters long, so compile from the
short working copy at `C:\ajc\` and copy the PDFs and `.aux` back afterwards.

In TeXstudio, open `C:\ajc\manuscript_revised_v2.tex` and press F5/F6. Both source
files begin with TeXstudio magic comments that force XeLaTeX for this document, so
no global setting change is needed. The Wiley class loads `fontspec`, so pdfLaTeX
is not supported; the journal-provided `Fonts` folder must stay beside the source.
Compile the manuscript twice, then compile `response_letter_v2.tex` twice. If the
PDF pane shows stale output, close that PDF tab and reopen the file. The batch
file `C:\ajc\COMPILE_HERE.bat` performs the same four passes in one click.

This expanded scenario set was not prospectively preregistered; interpret its favorable
findings as exploratory and conditional on the tested profiles, not as independent
confirmation or guaranteed superiority. The TeX manuscript, CSV outputs, workbook, and
figure captions are the current analysis sources.
