# Phase 2 — Confirmatory Pre-registration Status

**Status:** Preflight implementation complete; confirmatory execution is not authorized.
**Branch:** `audit/phase-2-power-pilot-20261206`  
**Prior committed revision:** `bb7e1cf` (`Freeze Phase 2 confirmatory preflight package`). A Git line-ending warning was then identified, so LF attributes and the hash manifest are being corrected before final commit/tag.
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
5. Generated the seed/profile registry only: 10,264 rows (2,566 per cell), 2,034,147 bytes, SHA-256 `B96BE70C10EC90059DEBBE9C01B2791056A4048C4BFBE287F590DCC9E84F2585`. It includes planned input profiles and RNG seeds, not observations. Deterministic byte-for-byte regeneration passed.
6. Added `repro_code/phase2_confirmatory_config.json`, a gated runner (`run_phase2_confirmatory.py`), analysis script (`analyze_phase2_confirmatory.py`), hash-manifest builder (`build_phase2_manifest.py`), and synthetic-data tests. The runner requires the frozen protocol tag, verified hashes, a clean worktree (except documented run outputs for resume), a command-line execution switch, and a separate explicit authorization environment value. No execution authorization was set.
7. Analysis tests cover Holm adjustment, primary/secondary endpoints, equivalence/non-inferiority outputs, failed/incomplete pairs, and guard behavior. Failed primary pairs block inferential claims for that cell; missing contrasts are conservatively assigned p=1 for the frozen Holm family.
8. Generated and checked `protocols/phase2_confirmatory_manifest.json`; after adding explicit LF attributes for cross-platform reproducibility, the manifest is being refreshed to hash 16 frozen inputs including code, tests, protocol, configuration, line-ending policy, and the 10,264-row seed registry.

## Files included in this progress checkpoint

- `protocols/phase2_confirmatory_protocol.md`
- `repro_code/generate_phase2_confirmatory_registry.py`
- `repro_code/test_phase2_confirmatory_registry.py`
- `repro_code/phase2_confirmatory_config.json`
- `repro_code/run_phase2_confirmatory.py`
- `repro_code/analyze_phase2_confirmatory.py`
- `repro_code/test_phase2_confirmatory_analysis.py`
- `repro_code/build_phase2_manifest.py`
- `data/phase2_confirmatory_seed_registry.csv`
- `protocols/phase2_confirmatory_manifest.json`
- `.gitattributes` (added in the line-ending correction)
- `reports/REPORT_PHASE_2_PREREGISTRATION_STATUS.md`

The files above are the preflight package pending manifest refresh, commit/tag, and frozen-runner preflight. No confirmatory observations or estimator run has been created. The tagged protocol itself has not yet been frozen.

## Verification performed

- `python -m unittest -v test_phase2_confirmatory_analysis test_phase2_confirmatory_registry test_phase2_manifest test_phase2_power_pilot test_robust_innovation test_cholupdate` — 23 tests passed.
- `python -m py_compile` on the Phase 2 registry, runner, analysis, manifest-builder, and test files — passed.
- Frozen configuration validation against the protocol's cell definitions, estimator settings, sample size, endpoint, and design constants — passed.
- `python generate_phase2_confirmatory_registry.py --check` — byte-for-byte reproducibility passed.
- `python build_phase2_manifest.py --write` followed by `--check` — frozen hash manifest generated and verified.
- `python run_phase2_confirmatory.py --execute-confirmatory` without authorization — correctly exited with a permission error before simulation; no confirmatory output files were created.
- Pylance syntax validation was attempted but could not access these files because this session-state folder is not a Pylance user workspace; terminal compilation and tests were used instead.
- Pilot output recomputed from trial-level CSV; paired counts, means, SDs, and ratio ranges matched the saved summary.
- `git diff --check` was clean before the current additions.
- Environment observed for protocol: Windows 11 build 22621, Intel i5-1235U, CPython 3.14.6, NumPy 2.3.5, SciPy 1.18.0.

## Immediate continuation point

1. Re-run the targeted tests and registry `--check` after any needed fixes.
2. Commit the complete preflight package and tag the exact commit `phase2-confirmatory-v1.0`.
3. Run only `python run_phase2_confirmatory.py --preflight`; verify tag, hashes, registry, and clean tree. Do not set `RJSI_CONFIRMATORY_AUTHORIZATION` and do not pass `--execute-confirmatory`.
4. Update the session checkpoint with the final commit, tag, hashes, and preflight evidence; stop and ask the user for separate explicit authorization before any confirmatory data generation or filter execution.

## Non-negotiable boundary

Do not invoke `run_phase2_confirmatory.py --execute-confirmatory`, generate observations, execute filters on the confirmatory registry, tune parameters, edit the manuscript, or claim confirmed superiority before the protocol is committed/tagged, all preflight gates pass, and the user separately authorizes confirmation.
