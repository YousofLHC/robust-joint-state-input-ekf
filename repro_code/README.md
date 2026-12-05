# RJSI-EKF campaign — reproduction package

For a full simulation rerun, run `python run_main.py 0 3` and
`python run_main.py 3 13` (scenario set 1, 13 scenarios), then `python
run_new.py` (scenario set 2, nine scenarios) and `python run_battery3.py`
(scenario set 3, 33 points). Run `python run_aux.py` for the reported ablation
and sensitivity campaigns. The auxiliary sensitivity sweep uses 20 paired
trials in four representative scenarios per parameter. Run `stats2.py` to
summarize the ablation and sensitivity outputs, `stats3.py` for the primary
global-Holm analysis, `figs3.py` for the three manuscript figures, and
`build_xlsx.py` for the workbook. The event-aligned outage figure uses the
saved trajectory for the outage following an input step; rerun the relevant
scenario-set-3 trial to recreate it. Run `python test_cholupdate.py` for a
focused numerical check of the SR-UKF rank-one covariance update and downdate.

To regenerate the primary statistics and figures without repeating the
simulations, change to this directory and run `python stats3.py`, `python
figs3.py`, and `python build_xlsx.py`.
The archived scenario-set-3 trial file has the corrected blackout-window
position RMSE metric: a missing measurement at index `k` affects state row
`k+1`, and the reported window includes exactly those affected state rows.
The auxiliary summary script requires `results/ablation_trials.csv` and
`results/sens_trials.csv`.

The targeted follow-up studies reported in the revision can be regenerated with
`python run_targeted_studies.py all`. This writes paired trial-level and summary
CSVs for (i) the complete augmented input-covariance pathway on/off comparison
in three full-sensing and two position-only scenarios, and (ii) input RMSE and
detection delay across seven damping values for Step and Abrupt inputs. The
off setting removes both the state-covariance projection and the state--input
cross-covariance used by the input gain; the input estimate stays at zero and
the state estimate matches Huber-EKF trial by trial. This comparison does not
isolate the $G P^d G^\top$ term alone. The selectors `beta-delay` and
`pd-prediction` run either study separately. The output files are
`results/beta_delay_trials.csv`, `results/beta_delay_summary.csv`,
`results/pd_prediction_ablation_trials.csv`, and
`results/pd_prediction_ablation_summary.csv`. The damping study uses 30
shared-noise trials per value, matching the main Step/Abrupt trial seeds. The
process-covariance study uses 30 trials per scenario, with all methods paired on
the same simulated measurement sequence; its exploratory paired-t p-values are
unadjusted and are not used to make confirmatory claims.

The optional persistence-triggered input-gain experiment can be rerun with
`python run_adaptive_beta_study.py`; regenerate its paired-difference plot with
`python plot_adaptive_beta_study.py`. It tunes the CUSUM threshold and gain-hold
duration over 16 configurations using 12 trials per scenario, then evaluates
the selected setting on 30 disjoint-seed trials per scenario. This is
exploratory and is not included in the manuscript's confirmatory analysis. In
the current run, the selected threshold was 6 and the hold duration was one
update; adaptive gain was active for less than 0.1% of held-out steps. The
overall paired position-RMSE change was -0.000012 m (adaptive minus fixed;
95% CI [-0.000041, +0.000018] m). The outage-scenario position RMSE was
slightly worse. These results do not support claiming an improvement. The
optional radial innovation-shaping experiment is similarly documented under
`results/radial_robust_study/` and also did not establish a general gain.

Requirements: Python 3 with numpy, scipy, pandas, matplotlib, openpyxl.
Protocol: shared-noise pairing (all nine filters see the same trajectory,
noise, corrupted sequence, and outage/dropout masks within a trial), documented
scenario settings, and fixed seeds (base seed 20260719). Pilot settings are
Q_d = 0.005 and beta = 0.3. The expanded scenario set is exploratory and was
not prospectively preregistered. `core.py` implements the nine active filters;
one disabled legacy implementation is retained as comments for audit only.
`scenarios3.py` defines the extended scenario registry.
