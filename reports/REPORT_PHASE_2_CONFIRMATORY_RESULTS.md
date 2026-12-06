# Phase 2 Confirmatory Simulation — Results and Audit

## Status and scope

The preregistered simulation campaign completed under tag `phase2-confirmatory-v1.0`, commit `bf14b73dec7c5ae3bad60efdee6fbfeb4a8ed3be`. This is synthetic planar-robot evidence for a matched ablation of componentwise pseudo-Huber shaping versus the otherwise same Gaussian RJSI-EKF. It is not a real-data result, not a comparison against every unknown-input filter, and not an MVU/MVU-E or universal-superiority result.

The predeclared experimental unit was one independently seeded input-profile/process/measurement realization within a cell. There were 2,566 units in each of four cells and three estimator runs per unit: 10,264 units and 30,792 method trajectories. Every method in a unit was passed the same generated data object; the runner checked its data hash before and after each estimator.

## Completion and integrity checks

- Trial CSV: 30,792 rows; all `(cell, replicate, method)` keys unique and expected.
- Each cell contains 2,566 complete pairs for the primary robust/Gaussian comparison.
- All 30,792 runs reported `completed`, `usable=1`, and 1,000 completed transitions.
- No exceptions, incomplete trials, PSD warnings, or other warning strings were recorded.
- Event log: 71,848 events, exactly 10,264 dataset-ready events plus 30,792 start and 30,792 finish events.
- Run manifest status: `completed`; analysis status: `complete`.
- The frozen hash manifest still matches all preregistered code, protocol, configuration, and registry inputs. No frozen file was changed after the campaign.
- Re-running the frozen analysis from the trial CSV completed; an independent recomputation from the CSV reproduced the primary paired means, SDs, and ratios.
- Focused regression/preflight suite: 23 tests passed after campaign completion.

## Primary endpoint

The primary statistic is the paired per-unit log ratio `log(input_RMSE_robust / input_RMSE_gaussian)`. A ratio below 1 favors robust mode. The table reports the geometric mean of paired RMSE ratios and the preregistered family-wise Bonferroni 98.75% paired-*t* confidence interval. Holm-adjusted two-sided *p*-values are for statistical difference, not a claim of practical superiority. The practical relevance target was a 5% ratio margin.

| Cell | n | Geometric mean RMSE ratio | 98.75% family-wise CI | Holm-adjusted p | Robust wins | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Position + speed, Gaussian | 2,566 | 1.00117 | [1.00098, 1.00135] | 3.74e-51 | 36.9% | Statistically higher input RMSE for robust mode, but only 0.12%; both Gaussian cells pass the predeclared ±5% equivalence test. |
| Position + speed, 5% outliers | 2,566 | 0.97505 | [0.97423, 0.97588] | 4.89e-646 | 97.9% | Robust mode lowers input RMSE by about 2.5%; statistically clear, but below the 5% planning/relevance target. |
| Position only, Gaussian | 2,566 | 0.99401 | [0.98610, 1.00198] | 0.0601 | 46.1% | No evidence of a primary mean difference; estimated change is about 0.6% lower with robust mode. The result is within the ±5% equivalence margin. |
| Position only, 5% outliers | 2,566 | 0.65014 | [0.63124, 0.66962] | 2.00e-234 | 83.8% | Large average benefit under this stress cell: geometric mean input RMSE is about 35.0% lower. However, the effect is highly heterogeneous and robust mode is >5% worse on 10.5% of profiles. |

“Robust wins” is the fraction of independent profiles with lower input RMSE for robust mode; it is descriptive, not a separate hypothesis test. In the position-only/outlier cell, the median paired ratio was 0.791 (about 20.9% lower), whereas the geometric mean paired ratio was 0.650. This difference reflects a broad, skewed distribution and should not be hidden by quoting only the mean or median.

## Secondary state endpoints

Ratios below 1 favor robust mode. Intervals below are the preregistered nominal 95% paired-*t* intervals; the eight secondary tests were Holm-adjusted in `analysis.json`. These endpoints remain secondary.

| Cell | Position RMSE ratio (95% CI) | Speed RMSE ratio (95% CI) |
|---|---:|---:|
| Position + speed, Gaussian | 1.01788 [1.01743, 1.01833] | 1.01759 [1.01721, 1.01798] |
| Position + speed, 5% outliers | 0.67381 [0.67288, 0.67475] | 0.71477 [0.71384, 0.71569] |
| Position only, Gaussian | 1.00564 [1.00524, 1.00604] | 0.97478 [0.96762, 0.98200] |
| Position only, 5% outliers | 0.65088 [0.65001, 0.65175] | 0.55466 [0.54119, 0.56847] |

Thus, in the full-measurement Gaussian cell, robustification slightly worsened position and speed RMSE (about 1.8%), despite near-identical input RMSE. The strong state-RMSE gains occur in the outlier cells. The findings do not establish that robustification improves every endpoint in every regime.

AEKF-AUG was the preregistered descriptive reference only; it has different damping and is not a matched causal comparator. Its mean input/position/speed RMSE values are preserved in `data/phase2_confirmatory/analysis.json`; no inferential superiority claim against AEKF-AUG is made.

## Distributional and statistical cautions

1. **Pilot variance did not capture all tails.** The position-only/Gaussian paired log-ratio SD was 0.16180 in confirmation, versus 0.01018 in the 50-profile pilot. The confirmation distribution had skewness -2.47 and excess kurtosis 59.43. Several profiles had large opposing effects: robust/Gaussian input-RMSE ratios ranged from about 0.186 to 4.529. This is direct evidence that a small variance-estimation pilot can miss rare sequence-level behavior. The final registered sample size was nevertheless based on the more variable position-only/outlier pilot cell's upper SD bound (0.73957).
2. The position-only/outlier cell also remained variable in confirmation (paired log-ratio SD 0.59815; 2.5th–97.5th percentile of per-profile ratios about 0.202–2.358). Its average effect is large, but this spread and the 10.5% of profiles with >5% higher robust input RMSE are operationally important.
3. A post-run, 20,000-resample paired bootstrap sensitivity (seed root `20261211`, percentile intervals for mean log ratio) gave ratio intervals: full/Gaussian [1.00102, 1.00132], full/outlier [0.97440, 0.97570], position-only/Gaussian [0.98784, 1.00025], and position-only/outlier [0.63522, 0.66557]. These are supplementary, post-run robustness checks and do not replace the preregistered *t*-based analysis.
4. The frozen SciPy analysis serializes some extremely small tail *p*-values as numeric `0.0` due floating-point underflow. These are not zero-probability results. The four primary two-sided *p*-values and Holm values in the table were independently recomputed at high precision using the Student-*t* incomplete-beta identity. For example, the full/outlier primary *p* is approximately `1.22e-646`, not zero. Treat `0.0` entries elsewhere in the frozen JSON as underflow; do not quote them as exactly zero.
5. These are Monte Carlo results conditional on one simulator, one profile-generating design, and the frozen filter parameters. They do not measure performance on real vehicle data or demonstrate generalization to other dynamics, sampling, contamination, sensor dropouts, or competing robust joint estimators.

## Figures and reproducibility

- [Three-panel confirmatory results figure (PNG)](../figures/phase2_confirmatory_effects.png)
- [Three-panel confirmatory results figure (PDF)](../figures/phase2_confirmatory_effects.pdf)
- Machine-readable trial-level output: `data/phase2_confirmatory_trials.csv`
- Frozen analysis output: `data/phase2_confirmatory/analysis.json`
- Per-run events: `data/phase2_confirmatory/events.jsonl`
- Environment, source hashes, and run timestamps: `data/phase2_confirmatory/run_manifest.json`
- Independent high-precision primary *p*-value audit: `data/phase2_confirmatory/primary_pvalue_audit.json`. It recomputes the four primary paired-*t* tests and multiplicity adjustments directly from the trial CSV using the regularized incomplete-beta identity at 100 decimal digits. Its input SHA-256 is recorded in the JSON.

From `repro_code/`, regenerate the analysis and plots from the saved campaign:

```powershell
python analyze_phase2_confirmatory.py --expected-replicates 2566
python plot_phase2_confirmatory_results.py
python audit_phase2_primary_pvalues.py
```

The campaign began at `2026-12-06T11:52:02Z` and completed at `2026-12-06T14:37:29Z` (about 2 h 45 min). Final trial and output checksums are recorded below.

### SHA-256 release snapshot

These hashes identify the final post-run inputs and outputs used for this report; the preregistered tag and its frozen source files were not modified.

| File | SHA-256 |
|---|---|
| `data/phase2_confirmatory_trials.csv` | `6317c1acf6f5402db6deeed3c4553a38389f65b87aa7369cb6d6fd4579a17b88` |
| `data/phase2_confirmatory/analysis.json` | `1046f91ce1a54af790f376a7587d6bdb149589b17c6d2abfa94a2386298674dc` |
| `data/phase2_confirmatory/events.jsonl` | `7286bc83fa33329f8b1069cccaf5801b77f263354308e34550347d8cd8760b5b` |
| `data/phase2_confirmatory/run_manifest.json` | `5c2f33c68cfb36079c910c648fc7b27378065fd0fdfee53a9ea6f744999af872` |
| `data/phase2_confirmatory/primary_pvalue_audit.json` | `d6cf3c36367aeb4337987587af7ceef09ee0d5b34261a424e7c0efefdaebdf36` |
| `figures/phase2_confirmatory_effects.png` | `1aed55d5a743c68cc0a4048d189ca092755278b7362e726cf45e1b6083271008` |
| `figures/phase2_confirmatory_effects.pdf` | `6540ba9f21f8e08c61fa62ec472939043eec75dc1f89eb04a6acba1561f8a90c` |

The independent audit was run from the checked-in script; `py_compile` passed and the focused test suite passed (33 tests). Text outputs use LF line endings for stable cross-platform checksums. The repository ignores PDFs by policy; regenerate the local PDF using the plot script above.

## Conclusion and next decision

The confirmatory simulation supports a **conditional** robustification benefit in the specified 5%-outlier cells, particularly with position-only observations. It does not show a practically meaningful input-RMSE gain in either Gaussian cell, and full-measurement Gaussian state RMSE is slightly worse. The primary full-measurement outlier improvement is statistically precise but smaller than the 5% target. The position-only/outlier effect is large on average but has substantial profile-level risk.

Do not revise the manuscript to claim general superiority, guaranteed improvement, or real-world validation. Before any manuscript change, the research team should review the extreme-tail profiles and the actual trajectory/input-error traces for representative best and worst outcomes, decide whether to report a conditional stress-regime claim or a diagnostic finding, and independently review the paper's theory/claims and real-data evidence.
