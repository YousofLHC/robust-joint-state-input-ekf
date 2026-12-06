# Phase 0 Report — Repository, Mathematics, and Reproduction Audit

**Status:** Phase 0 completed to the extent supported by available artifacts. Phase 1 has not started. No estimator redesign, confirmatory campaign, manuscript edit, release-candidate edit, or remote push was performed.

## 1. Objective, scope, and inputs

The audit tests whether the released equations, implementation, saved results, and scenario descriptions agree. The reference baseline is commit `862c6770fbff72d8b1c5752252af8a43cd8462f4`, checked out on the local branch `audit/phase-0-20261206`. The initial clone was clean; audit changes are isolated on that branch. The repository has an `origin` remote and initially had no tags; local tag `v0-baseline-audit` was created at the baseline. No branch or tag was pushed.

Inspected inputs include the release-candidate manuscript/source and archived outputs, the reproduction package and README, the theory supplement and its numerical scripts, and the project master prompt. `data/all_trials_with_b3.csv` is the archived 15,300-row method/trial aggregate. Its SHA-256 and the audited source/output hashes are recorded in `docs/audit/reproduction_manifest.json`. A local annotated tag, `v0-baseline-audit`, preserves the verified baseline commit. No raw UrbanNav sensor dataset is packaged in this clone; its source-data provenance and availability must be confirmed before a clean-room rerun.

The release candidate and historical result files were read-only throughout. All fixes/tests and this report are audit-only changes in the clone.

## 2. Environment and commands

- Windows 11; Python 3.14.6; NumPy 2.3.5; SciPy 1.18.0; pandas 2.3.3; Matplotlib 3.11.0.
- Intel Core i5-1235U, 10 cores / 12 logical processors. NumPy uses SciPy OpenBLAS 0.3.30 (12 threads).
- `python -m compileall -q repro_code` — passed.
- `python -m unittest -v test_time_alignment test_robust_innovation test_cholupdate` — 18 tests passed.
- Smoke runs: `python run_main.py 0 1`, `python run_new.py 0 1`, and `python run_battery3.py 0 1`. Each produced 270 records; all 270 records in each output have `status=completed` and `completed=true`. Checksums are in the manifest.
- A corrected targeted delay study produced 420 records (Step/Abrupt × seven beta values × 30 shared seeds), with zero failed records.
- `Supplement/scripts/verify_theory_script.py` — current script/log comparison: 21/21 numerical checks passed. This is numerical consistency evidence, not proof of the propositions.
- `Supplement/scripts/lag_exact_check.py` — exact lag −3.7254 s versus empirical −3.7032 s; relative error 0.6% for this run. Do not substitute the older 0.5% value.
- Runtime and peak memory were not instrumented for these runs. No full corrected campaign was run.

Exact commands, output row counts, status checks, and SHA-256 hashes are in `docs/audit/phase0_validation_log.md` and `docs/audit/reproduction_manifest.json`.

## 3. What the implementation estimates and its time convention

The simulated unknown input is a scalar acceleration, in `m/s^2`. At transition index `k`, the plant applies `d_phys[k]` to move `x_hist[k]` to `x_hist[k+1]`; `y[k]` is generated from the post-transition state. The filter's post-measurement input estimate and its covariance are stored at index `k+1`. The valid transition-aligned comparisons are therefore `dhat[1:]` against `d_phys[:]` and `Pd[1:]` against the corresponding transition errors.

The released metrics instead compare the input truth with the prior array slot in several places. Consequently the historical input RMSE/MAE, bias/variance, interval coverage, step/change detection, plateau amplitude, and sinusoid amplitude/phase/lag products must be recalculated from aligned trial traces. In addition, the released Set-1 runner multiplies measured lag by zero, and its coverage target is `d_eff` while its RMSE target is `d_phys`. The release code initializes `Pd` to `PD0=1` but leaves `Pdh[0]=0`; the audit clone records the initial covariance correctly. Deterministic constant, step, ramp, lag-sign, covariance-history, and failure-status tests verify the corrected convention.

The plant's acceleration contribution is integrated into speed and then position through the state transition; this alone does not establish that it explains every real-data error. State, input, and measurement timestamps must be stated explicitly in any revised manuscript.

## 4. Equation-to-code and mathematical boundary

`docs/audit/equation_code_map.csv` maps manuscript Eqs. 7–22, dimensions, time indices, assumptions, correspondence, caveats, and needed tests. For the implemented **scalar-input, linear-measurement simulation**, the prediction, augmented covariance blocks, innovation, finite-prior joint gain, componentwise pseudo-Huber shaping, damped mean update, and Joseph-form design-covariance update are algebraically consistent with the mapped recursions, subject to the initialization and timing defects above.

Important claim boundaries:

- The diffuse-prior GLS/BLUE limit (Eq. 16) is a result for the specified linear reference experiment under its rank and covariance assumptions. It is not a proof that the robust, damped, nonlinear RJSI-EKF is MVU/MVUE.
- The robust shaping matrix is data-dependent. Its diagonal representation is an identity for a realized innovation, not a linear-Gaussian sampling model.
- The Joseph update uses the effective robust/damped gain and preserves a design-covariance form under its stated conditions; this audit did not establish that it is the exact posterior or sampling covariance of the robust estimator.
- The simulation specializes the paper's nonlinear measurement model to a linear measurement and implements one unknown-input channel. It does not validate arbitrary nonlinear or multi-input claims.
- Missing observations are represented by a very large variance (`1e10`), an approximation to deleting a measurement.
- No complete independent line-by-line proof audit or claim-to-source-text audit was completed in Phase 0. The theory script's passing tests do not fill that gap. Stability of the implemented nonlinear robust filter remains unproved.

## 5. Reproduction findings and negative results

| Result or claim | Finding | Disposition |
|---|---|---|
| Archived position comparisons | Independently recomputed all 440 stored paired position-RMSE comparisons and global Holm values from 15,300 aggregate rows; values agree within floating-point tolerance. Versus Huber-EKF: 30 significant improvements, 6 significant losses, 19 nonsignificant; 27 decisive gains. | Reproducible as calculations on the archived position metrics only. The original rows lack failure status, so they do not prove all trials completed successfully. |
| Historical input estimates and plots | Metrics are one sample early; Set-1 lag is forced to zero; Set-1 coverage uses a different truth under gain mismatch. | Invalid as currently reported; regenerate every input-dependent summary and artifact. |
| Step-delay regression | Corrected 420-record study has zero failures. At beta=.3, median delays are 2.45 s (Step) and 2.70 s (Abrupt); corrected median input RMSE is .171326 and .145292, respectively. Archived input-RMSE medians were .173585 and .146802. | Delay value reproduces for Step, but input RMSE changes under correct indexing. This targeted study is not a replacement full campaign. |
| UrbanNav outage | Instrumented replay matches the saved selected-RJSI state/input traces within `4.55e-13`. In the 130-epoch GNSS outage, estimated speed changes from .192 to −76.323 m/s and position error from 3.04 to 4685.78 m; the input gain norm peaks near `5.36e-7`, while `dhat` stays near −.593 m/s². | Strong evidence for practical loss of speed/input observability under heading-only measurements, leaving acceleration largely prior-driven and integrated through speed/position. It is not proof of physical acceleration error: true unknown input is unavailable, and a reference-speed derivative is only an offline proxy. Confirm source data, timing, coordinates, initialization, and baseline tuning before a new claim. |
| Numerical theory checks | 21/21 current checks pass; current independent ramp-lag relative error is 0.6%. | Supports only tested numeric identities/configurations, not general proofs or citation accuracy. |
| Corrected campaign runners | One scenario smoke run per primary runner generated 270 completed rows apiece; 18 focused tests and package compilation pass. | Confirms the audit schema/paths for smoke scope only. Does not verify every scenario, the complete campaign, or superiority. |

### Historical result disposition

Position-only statistics can be cited as arithmetic reproductions of the archived position table, with the explicit caveat that trial completion cannot be verified from its schema. All input-dependent figures/tables/workbook sheets, delay and lag results, input coverage, and conclusions about input-estimation performance require regeneration. Scenario-description changes also require relabeling or rerunning the affected cases. No prior result is promoted as evidence that the proposed method is generally superior.

## 6. Configuration and comparator audit

The full configuration matrix is in `docs/audit/configuration_matrix.csv`. Constructor defaults (`Qd=.05`, `beta=.5`) differ from campaign settings (`Qd=.005`, `beta=.3`). Sensitivity and auxiliary runs use other settings and must not be conflated with the main campaign.

The manuscript and simulator disagree on several scenario definitions: Set-1 SpeedOutage timing/announcement, NoSpeed input profile, and GainMismatch law; Set-2 MeasOutage interval; and Set-3 Family X stressors. The exact claims and consequences are in `docs/audit/known_discrepancies.md`. These were not silently harmonized.

The baseline classifications and deviations are documented in `docs/audit/baseline_implementation_audit.csv`. EKF/UKF are reasonable standard references with numerical adaptations; AEKF-AUG is the closest direct architectural control. Huber-EKF is a custom matched robust control, not a reproduced published method. SR-UKF is hybrid and has fallback behavior. TS-UMV, M-UIEKF, and MCEKF are adapted/custom or insufficiently verified implementations, not faithful state-of-the-art reproductions. They are not sufficient to support a broad superiority claim until literature, implementation fidelity, pairing, failure accounting, and equal-tuning conditions are checked.

## 7. Repository changes and validation

Audit-only code changes correct input timing and related metric targets, expose trial status/failure diagnostics instead of scoring frozen partial trajectories as successes, initialize the covariance history, and make affected primary/auxiliary runners consume the corrected schema. Added deterministic alignment/failure tests and an UrbanNav outage diagnostic. Existing release-candidate source, manuscript, figures, and archived outputs were not changed.

Changed files: `repro_code/core.py`; `repro_code/real_data/run_urbannav_real_validation.py`; `repro_code/run_adaptive_beta_study.py`; `repro_code/run_aux.py`; `repro_code/run_battery3.py`; `repro_code/run_main.py`; `repro_code/run_new.py`; `repro_code/run_radial_robust_study.py`; `repro_code/run_targeted_studies.py`; `repro_code/test_cholupdate.py`; `repro_code/test_robust_innovation.py`; new `repro_code/test_time_alignment.py` and `repro_code/real_data/audit_urbannav_outage.py`; the six audit inventory/mapping/discrepancy files under `docs/audit/`; `docs/audit/phase0_validation_log.md`; `docs/audit/reproduction_manifest.json`; and this report. The manifest contains the same complete path list.

## 8. Phase 0 exit criteria

| Exit question | Answer |
|---|---|
| What does the algorithm estimate, at what index, and in what units? | Scalar acceleration (`m/s^2`) applied over transition `k`; its post-measurement estimate/covariance are stored at `k+1`. Correct comparison: `dhat[1:]` / `Pd[1:]` against transition-indexed truth/errors. |
| Which equations match and which do not? | Mapped Eqs. 7–22 mostly match the scalar linear-simulation recursion algebraically. Eq. 16 has only the restricted linear-reference BLUE/MVUE scope; robust covariance semantics, nonlinear/multi-input generality, stability, and complete theorem proofs are not established. Initialization and metric indexing are defective in release code. |
| Which results reproduce, fail, or cannot be reproduced? | Archived position arithmetic and selected numerical checks reproduce. Historical input metrics are misaligned/invalid; targeted corrected Step delay reproduces at 2.45 s while RMSE changes. UrbanNav trace replay reproduces but physical input causality is unresolved. Full corrected campaign and clean-room real-data rerun were not completed. |
| Which input metrics are affected by timing? | RMSE/MAE, bias/variance, coverage, detection delay/change counts, plateau amplitude, sinusoid amplitude/phase/lag, and downstream input-dependent figures/tables. |
| Most plausible UrbanNav explanation and missing evidence? | Heading-only outage leaves speed/acceleration weakly observable; near-zero input gain and persistent `dhat` allow speed/position errors to grow. Need raw-data provenance, independent input/IMU truth, timing/coordinate audit, and controlled observability/baseline tests. |
| Are baselines valid enough for a new comparison? | Not as an unqualified SOTA comparison. AEKF-AUG is a useful direct control; other baselines need fidelity review, consistent tuning, complete failure status, and corrected metrics. |
| What historical claims are preserved or invalidated? | Position arithmetic is preserved only as archive-table arithmetic, qualified by unknown trial completion. Input claims/artifacts must be recalculated; scenario claims must match actual simulations; no global superiority claim is supported yet. |

## 9. Unresolved issues and deviations

1. The full corrected 15,300-row campaign and all dependent plots/tables/workbook were not regenerated; this requires a locked and approved protocol.
2. The raw UrbanNav files and their checksums are not included in this clone; the saved-trace replay is not an independent clean-room reproduction.
3. Full proof reconstruction, DOI/Crossref metadata validation, source-locator verification, and source-text support review remain open. No citation is treated as verified by this report.
4. The archived trial aggregate does not record completion/failure. Position metric arithmetic cannot repair this provenance gap.
5. Timing and wall-memory profiles were not collected. The smoke tests establish status/schema, not full-campaign resource feasibility.
6. Smoke outputs are local ignored run products; hashes and commands are preserved in the manifest/log. They are not historical result replacements.

## 10. Proposed Phase 1 protocol — not executed

After approval, conduct a reproducible literature/novelty audit before changing the estimator or running confirmatory experiments:

1. Freeze this Phase 0 branch and report. Record search date, exact queries, databases actually accessible, deduplication rules, and inclusion/exclusion decisions.
2. Verify each mandatory starting reference in the master prompt against Crossref/DOI and publisher or institutional pages; inspect full text where available. Record metadata corrections and access limitations.
3. Search foundational and 2023–2026 work across unknown-input estimation/SISE, augmented and two-stage filters, unbiased minimum-variance estimation, observability/identifiability, robust Kalman filtering, heavy-tailed likelihoods, adaptive covariance, IMM/change detection, robust MHE, stability, square-root methods, and relevant applications.
4. Use backward/forward citation chaining around verified direct competitors. For each closest method, compare assumptions, input model/channel rank, state-input covariance, robust likelihood, uncertainty meaning, stability claims, runtime, benchmarks, and limitations.
5. Produce a verified literature matrix, novelty-overlap matrix, and claim-risk register. Propose at most one research question and 3–4 evidence-backed contributions; explicitly reject unsupported MVU/MVU-like, stability, and universal-superiority claims.
6. End at the Phase 1 gate. Do not redesign, tune for a positive result, or launch confirmatory evaluation until the user approves the research question and novelty boundary; the later evaluation protocol must be locked before any confirmatory run.

## 11. Recommendation and decision requested

**Recommendation:** Continue to Phase 1 only as a literature/novelty audit. The current evidence supports a careful correction and diagnosis, not a claim that the method is best-performing. It is too early to revise the release candidate or to promise a Q1 outcome.

**Decision requested:** Approve or decline Phase 1 under the bounded protocol above. No Phase 1 search, estimator change, manuscript revision, or confirmatory campaign has been started.

**Commit reference:** Baseline commit: `862c6770fbff72d8b1c5752252af8a43cd8462f4`. The audit deliverable commit is recorded in the accompanying local Git history; its SHA is reported in the handoff so this report need not contain a self-referential commit hash.
