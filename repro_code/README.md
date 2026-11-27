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
The auxiliary summary script requires `results/ablation_trials.csv` and
`results/sens_trials.csv`.

The targeted follow-up studies reported in the revision can be regenerated with
`python run_targeted_studies.py all`. This writes paired trial-level and summary
CSVs for (i) the effect of including the propagated input covariance in the
state prediction, tested on three full-sensing and two position-only scenarios
against Huber-EKF, and (ii) input RMSE and detection delay across seven damping
values for Step and Abrupt inputs. The selectors `beta-delay` and
`pd-prediction` run either study separately. The output files are
`results/beta_delay_trials.csv`, `results/beta_delay_summary.csv`,
`results/pd_prediction_ablation_trials.csv`, and
`results/pd_prediction_ablation_summary.csv`. The damping study uses 30
shared-noise trials per value, matching the main Step/Abrupt trial seeds. The
process-covariance study uses 30 trials per scenario, with all methods paired on
the same simulated measurement sequence; its exploratory paired-t p-values are
unadjusted and are not used to make confirmatory claims.

Requirements: Python 3 with numpy, scipy, pandas, matplotlib, openpyxl.
Protocol: shared-noise pairing (all nine filters see the same trajectory,
noise, corrupted sequence, and outage/dropout masks within a trial), documented
scenario settings, and fixed seeds (base seed 20260719). Pilot settings are
Q_d = 0.005 and beta = 0.3. The expanded scenario set is exploratory and was
not prospectively preregistered. `core.py` implements the nine active filters;
one disabled legacy implementation is retained as comments for audit only.
`scenarios3.py` defines the extended scenario registry.
