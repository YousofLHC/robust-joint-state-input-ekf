# Phase 2 — Confirmatory Pre-registration Status

**Status:** In progress; confirmatory execution is not authorized.  
**Branch:** `audit/phase-2-power-pilot-20261206`  
**Last committed revision at log creation:** `cc392135959dad1037443919befd174fb8fd810d` (`Record exploratory Phase 2 pilot results`).  
**User decision:** Proceed with the conservative pilot-SD upper-bound planning rule: 2,566 independent profile/cell replicates in each of four cells. This authorizes protocol preparation only, not running the confirmatory experiment.

## Completed and preserved

1. The exploratory Phase 2 pilot and its report/data were committed in `cc39213`:
   - 50 independent profiles per cell, four cells, three estimators.
   - 600/600 estimator runs completed, with no failed pairs.
   - The difficult position-only/outlier cell had paired log-RMSE SD 0.59350 and a chi-square 95% upper SD bound of 0.73957.
   - At the predeclared 5% planning effect, the point-SD calculation needs 1,654 profiles/cell; using the selected upper bound requires 2,566/cell.
   - A 10,000-resample bootstrap power check shaped to the upper SD estimated power 0.8118 at n=2,566 (Monte Carlo SE 0.0039). The pilot's difficult-cell log ratios were non-normal by Shapiro-Wilk (p=0.00045), so the chi-square SD interval is an approximate conservative planning rule, not proof of normality.
2. Drafted `protocols/phase2_confirmatory_protocol.md` with the question, claim boundary, cells, estimators, endpoints, margins, power rule, failure handling, statistics, randomization, execution gate, and provenance requirements.
3. Implemented `repro_code/generate_phase2_confirmatory_registry.py`. It deterministically generates and validates a seed registry and explicitly does not generate simulated observations or run filters.
4. Added `repro_code/test_phase2_confirmatory_registry.py`; the three focused registry tests passed.

## Files included in this progress checkpoint

- `protocols/phase2_confirmatory_protocol.md`
- `repro_code/generate_phase2_confirmatory_registry.py`
- `repro_code/test_phase2_confirmatory_registry.py`
- `reports/REPORT_PHASE_2_PREREGISTRATION_STATUS.md`

These draft/preflight artifacts are recorded together in the progress commit for this checkpoint. No confirmatory seed registry has yet been generated. No confirmatory data or estimator run has been created.

## Verification performed

- `python -m unittest -v test_phase2_confirmatory_registry` — 3 tests passed.
- Pilot output recomputed from trial-level CSV; paired counts, means, SDs, and ratio ranges matched the saved summary.
- `git diff --check` was clean before the current additions.
- Environment observed for protocol: Windows 11 build 22621, Intel i5-1235U, CPython 3.14.6, NumPy 2.3.5, SciPy 1.18.0.

## Immediate continuation point

1. Reopen this report and the protocol.
2. Finish preflight implementation: generate the 10,264-row seed registry only (no observations), verify deterministic byte-for-byte regeneration and hash, and commit it.
3. Add a guarded confirmatory runner that refuses to execute unless the protocol is frozen/tagged and a separate explicit authorization is supplied. Add analysis functions/tests using synthetic dummy data only; test failure records and multiplicity handling.
4. Run all relevant preflight tests, validate hashes and repository cleanliness, update this report with commit hashes and test evidence, then commit/tag the protocol package.
5. Stop and ask the user for separate explicit authorization before any confirmatory data generation or filter execution.

## Non-negotiable boundary

Do not run `run_phase2_confirmatory.py`, generate observations, execute filters on the confirmatory registry, tune parameters, edit the manuscript, or claim confirmed superiority before the protocol is committed/tagged, all preflight gates pass, and the user separately authorizes confirmation.
