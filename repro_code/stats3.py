"""Scenario-set-3 statistics and the global superiority map (all 55 scenario points).

Outputs (../data/):
  battery3_paired_summary.txt  - paired tests and campaign summary
  superiority_map.csv          - global-Holm tests for all 440 position comparisons
  dose_response.csv            - severity sweep tables (incl. anchors)
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
R = PACKAGE_DIR / "repro_code" / "results"
DATA = PACKAGE_DIR / "data"
DATA.mkdir(parents=True, exist_ok=True)

METHODS = ["RJSI-EKF", "EKF", "UKF", "SR-UKF", "Huber-EKF",
           "MCEKF", "AEKF-AUG", "TS-UMV", "M-UIEKF"]
BASELINES = ["Huber-EKF", "EKF", "UKF", "SR-UKF", "MCEKF", "AEKF-AUG",
             "TS-UMV", "M-UIEKF"]
DISPLAY_SCENARIO = {"Outage-after-step": "Outage after input step"}


def disp(scenario):
    return DISPLAY_SCENARIO.get(scenario, scenario)


raw_files = [
    R / "main_trials_0_3.csv",
    R / "main_trials_3_13.csv",
    R / "new_trials_0_9.csv",
]
b3_files = sorted(R.glob("battery3_trials_*.csv"))
if all(path.exists() for path in raw_files) and b3_files:
    main = pd.concat([pd.read_csv(path) for path in raw_files[:2]],
                     ignore_index=True)
    main["battery"] = "main"
    new = pd.read_csv(raw_files[2])
    new["battery"] = "new"
    b3 = pd.concat([pd.read_csv(path) for path in b3_files],
                   ignore_index=True)
    b3["battery"] = "b3"
    ALL = pd.concat([main, new, b3], ignore_index=True)
else:
    packaged_trials = DATA / "all_trials_with_b3.csv"
    if not packaged_trials.exists():
        raise FileNotFoundError(
            "Trial data not found: run the simulation campaign or provide "
            f"{packaged_trials}"
        )
    ALL = pd.read_csv(packaged_trials)
    main = ALL[ALL["battery"] == "main"].copy()
    new = ALL[ALL["battery"] == "new"].copy()
    b3 = ALL[ALL["battery"] == "b3"].copy()
ALL.to_csv(DATA / "all_trials_with_b3.csv", index=False)

SCENS = list(dict.fromkeys(ALL.scenario))     # preserve global order of appearance
print(f"total: {ALL.scenario.nunique()} scenarios, {len(ALL)} rows")

FAMILY = dict(zip(b3.scenario, b3.family))
FAMILY.update({s: 'main' for s in main.scenario.unique()})
FAMILY.update({s: 'new' for s in new.scenario.unique()})


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def paired(sub, scen, metric, m_a, m_b):
    """Paired stats of m_b - m_a (positive => m_a better) on one scenario."""
    a = sub.loc[(sub.scenario == scen) & (sub.method == m_a),
                ["trial", metric]]
    b = sub.loc[(sub.scenario == scen) & (sub.method == m_b),
                ["trial", metric]]
    pairs = a.merge(b, on="trial", suffixes=("_a", "_b"),
                    validate="one_to_one").dropna()
    n = len(pairs)
    if n < 5:
        return None
    x = pairs[f"{metric}_a"].to_numpy()
    y = pairs[f"{metric}_b"].to_numpy()
    d = y - x
    if np.allclose(d, 0):
        return None
    _, tp = stats.ttest_rel(y, x)
    sd = np.std(d, ddof=1)
    dz = np.mean(d) / sd if sd > 0 else np.nan
    half_width = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"n": n, "imp_pct": 100 * np.mean(d) / np.mean(y),
            "mean_d": np.mean(d),
            "ci_lo": np.mean(d) - half_width,
            "ci_hi": np.mean(d) + half_width,
            "t_p": tp, "dz": dz, "win": float(np.mean(d > 0))}


# ---------------------------------------------------------------- paired tests
out = []
map_rows = []
for baseline in BASELINES:
    res_by_scen = {}
    for s in SCENS:
        r = paired(ALL, s, 'pos_rmse', "RJSI-EKF", baseline)
        if r is not None:
            r["scenario"] = s
            res_by_scen[s] = r
    padj = holm([r["t_p"] for r in res_by_scen.values()])
    for (s, r), ph in zip(res_by_scen.items(), padj):
        r["holm_by_baseline"] = ph
        r["holm"] = ph
    out.append(f"\n[pos_rmse] RJSI-EKF vs {baseline}: "
               f"within-baseline Holm diagnostic "
               f"{sum(1 for r in res_by_scen.values() if r['holm']<0.05)}/"
               f"{len(res_by_scen)} scenarios")
    for s in SCENS:
        if s not in res_by_scen:
            continue
        r = res_by_scen[s]
        mark = "*" if r["holm"] < 0.05 else " "
        out.append(f"  {disp(s):24s} imp={r['imp_pct']:+7.2f}%  dz={r['dz']:+5.2f} "
                   f"win={r['win']:.2f} p={r['t_p']:.1e} holm={r['holm']:.1e} {mark}")
        map_rows.append({"baseline": baseline, "scenario": s, **r})
    # keep per-baseline map
    globals()[f"MAP_{baseline.replace('-','_')}"] = res_by_scen

map_df = pd.DataFrame(map_rows)
map_df["holm_global"] = holm(map_df["t_p"].to_numpy())
map_df["holm"] = map_df["holm_global"]
for _, row in map_df.iterrows():
    key = f"MAP_{row['baseline'].replace('-', '_')}"
    globals()[key][row["scenario"]].update(
        holm_by_baseline=row["holm_by_baseline"],
        holm_global=row["holm_global"],
        holm=row["holm_global"],
    )
map_df.to_csv(DATA / "superiority_map.csv", index=False)
out.append("\nPrimary position family: Holm correction across all "
           f"{len(map_df)} scenario-by-baseline tests.")
for baseline, rows in map_df.groupby("baseline", sort=False):
    sig = int((rows["holm_global"] < 0.05).sum())
    out.append(f"  {baseline}: globally significant {sig}/{len(rows)}")

# ------------------------------------------------------------- per-family view
fam_summary = {}
for fam_name, members in [
        ("A: input-channel absent, clean", [s for s in SCENS if FAMILY.get(s) == 'A']),
        ("B: absent + impulsive noise", [s for s in SCENS if FAMILY.get(s) == 'B']),
        ("C: absent + model mismatch", [s for s in SCENS if FAMILY.get(s) == 'C']),
        ("D: absent + outages", [s for s in SCENS if FAMILY.get(s) == 'D']),
        ("E: speed dropout sweep", [s for s in SCENS if FAMILY.get(s) == 'E']),
        ("F: speed noise sweep", [s for s in SCENS if FAMILY.get(s) == 'F']),
        ("G: input magnitude sweep", [s for s in SCENS if FAMILY.get(s) == 'G']),
        ("X: combined stress", [s for s in SCENS if FAMILY.get(s) == 'X'])]:
    wins, dec, losses = 0, 0, 0
    for s in members:
        rH = globals()["MAP_Huber_EKF"].get(s)
        if rH is None:
            continue
        if rH["holm"] < 0.05 and rH["imp_pct"] > 0:
            wins += 1
            if rH["imp_pct"] >= 3 and rH["dz"] >= 0.5:
                dec += 1
        elif rH["holm"] < 0.05 and rH["imp_pct"] < 0:
            losses += 1
    fam_summary[fam_name] = (len(members), wins, dec, losses)
    out.append(f"\nfamily {fam_name}: {len(members)} scenarios, "
               f"wins vs Huber-EKF {wins} (decisive {dec}), losses {losses}")

# ---------------------------------------------------------------- dose-response
SWEEPS = {
    "contamination (pos-only, multi-step)": [
        (0.00, "NoSpeed-MS"), (0.01, "NoSpeed-Glitch1"), (0.02, "NoSpeed-Glitch"),
        (0.05, "NoSpeed-Glitch5"), (0.10, "NoSpeed-Glitch10")],
    "outage length (pos-only, sustained)": [
        (0, "Sustained-NoOutage"), (2, "Outage-L2"), (4, "Outage-L4"),
        (6, "Outage-L6"), (8, "Outage-L8")],
    "speed dropout rate (full sensing)": [
        (0.0, "Multi-Step"), (0.2, "Drop20"), (0.4, "Drop40"), (0.6, "Drop60"),
        (0.8, "Drop80"), (1.0, "NoSpeed-MS")],
    "speed-noise variance (full sensing)": [
        (0.01, "Abrupt"), (0.1, "SpeedNoise-0.1"), (1.0, "SpeedNoise-1"),
        (4.0, "HighNoiseSpeed"), (16.0, "SpeedNoise-16")],
    "input magnitude (pos-only, 2% glitch)": [
        (0.25, "MagGlitch-025"), (0.5, "MagGlitch-05"), (1.0, "NoSpeed-Glitch"),
        (1.5, "MagGlitch-15")],
}
dose_rows = []
out.append("\n\n================ DOSE-RESPONSE (improvement of RJSI-EKF, pos RMSE) ============")
for sweep, pts in SWEEPS.items():
    out.append(f"\n-- {sweep} --")
    for sev, s in pts:
        for bl in ["Huber-EKF", "AEKF-AUG"]:
            r = paired(ALL, s, 'pos_rmse', "RJSI-EKF", bl)
            if r is None:
                continue
            mu = ALL[(ALL.scenario == s) & (ALL.method == "RJSI-EKF")].pos_rmse.mean()
            dose_rows.append({"sweep": sweep, "severity": sev, "scenario": s,
                              "baseline": bl, "rjsi_mean": mu,
                              "imp_pct": r["imp_pct"], "dz": r["dz"],
                              "p": r["t_p"], "win": r["win"], "n": r["n"]})
            out.append(f"  sev={sev:<6} {disp(s):24s} vs {bl:10s} imp={r['imp_pct']:+7.2f}% "
                       f"dz={r['dz']:+5.2f} p={r['t_p']:.1e} win={r['win']:.2f}")
    # trend of improvement vs severity (vs Huber-EKF)
    rows = [d for d in dose_rows if d["sweep"] == sweep and d["baseline"] == "Huber-EKF"]
    if len(rows) >= 3:
        rho, rp = stats.spearmanr([d["severity"] for d in rows],
                                  [d["imp_pct"] for d in rows])
        out.append(f"  --> Spearman trend vs severity: rho={rho:+.2f}, p={rp:.3g}")

dose_df = pd.DataFrame(dose_rows)
map_adjustments = map_df.set_index(["baseline", "scenario"])["holm_global"]
dose_df["holm_global"] = [
    map_adjustments.get((row.baseline, row.scenario), np.nan)
    for row in dose_df.itertuples()
]
dose_df.to_csv(DATA / "dose_response.csv", index=False)

# ------------------------------------------------------- outage-window metric
out.append("\n================ OUTAGE-WINDOW POSITION ERROR (families D, X) ===============")
ow_rows = []
for s in SCENS:
    if 'out_rmse' not in ALL.columns:
        break
    sub = ALL[ALL.scenario == s].dropna(subset=['out_rmse'])
    if sub.empty:
        continue
    for bl in ["Huber-EKF", "AEKF-AUG", "EKF"]:
        r = paired(sub.dropna(subset=['out_rmse']), s, 'out_rmse', "RJSI-EKF", bl)
        if r is None:
            continue
        mu_u = sub[(sub.method == "RJSI-EKF")].out_rmse.mean()
        out.append(f"  {disp(s):24s} vs {bl:10s} RJSI={mu_u:.3f} imp={r['imp_pct']:+7.2f}% "
                   f"dz={r['dz']:+5.2f} p={r['t_p']:.1e} win={r['win']:.2f}")
        ow_rows.append({"scenario": s, "baseline": bl, **r})
ow_df = pd.DataFrame(ow_rows)
if not ow_df.empty:
    ow_df["holm_global"] = holm(ow_df["t_p"].to_numpy())
    ow_df["holm"] = ow_df["holm_global"]
ow_df.to_csv(DATA / "outage_window_stats.csv", index=False)

# ------------------------------------------------------- input-side map (in_rmse)
out.append("\n================ INPUT-ESTIMATION MAP (in_rmse, RJSI-EKF vs input estimators) ====")
in_rows = []
b3_scens = list(dict.fromkeys(b3.scenario.unique()))
for baseline in ["AEKF-AUG", "TS-UMV", "M-UIEKF"]:
    res_by_scen = {}
    for s in b3_scens:
        r = paired(ALL, s, 'in_rmse', "RJSI-EKF", baseline)
        if r is not None:
            r["scenario"] = s
            res_by_scen[s] = r
    if res_by_scen:
        padj = holm([r["t_p"] for r in res_by_scen.values()])
        for (s, r), ph in zip(res_by_scen.items(), padj):
            r["holm_by_baseline"] = ph
            in_rows.append({"baseline": baseline, "scenario": s, **r})
input_df = pd.DataFrame(in_rows)
if not input_df.empty:
    input_df["holm_global"] = holm(input_df["t_p"].to_numpy())
    input_df["holm"] = input_df["holm_global"]
    for baseline, rows in input_df.groupby("baseline", sort=False):
        sig = int((rows["holm_global"] < 0.05).sum())
        out.append(f"[in_rmse] vs {baseline}: global-Holm significant "
                   f"{sig}/{len(rows)} scenario-set-3 scenarios")
        for row in rows.itertuples():
            mark = "*" if row.holm_global < 0.05 else " "
            out.append(f"  {disp(row.scenario):24s} imp={row.imp_pct:+8.2f}% "
                       f"dz={row.dz:+5.2f} win={row.win:.2f} "
                       f"Holm={row.holm_global:.1e} {mark}")
input_df.to_csv(DATA / "input_map_stats.csv", index=False)

# ------------------------------------------------ velocity honesty check
out.append("\n================ VELOCITY-RMSE win/loss counts per family (RJSI-EKF vs Huber) ====")
vel_res = {}
for s in SCENS:
    r = paired(ALL, s, 'vel_rmse', "RJSI-EKF", "Huber-EKF")
    if r is not None:
        vel_res[s] = r
if vel_res:
    velocity_adjusted = holm([r["t_p"] for r in vel_res.values()])
    for (scenario, result), adjusted_p in zip(vel_res.items(),
                                               velocity_adjusted):
        result["holm"] = adjusted_p
for fam in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'X']:
    members = [s for s in SCENS if FAMILY.get(s) == fam]
    if not members:
        continue
    w = sum(1 for s in members if s in vel_res and vel_res[s]["holm"] < 0.05
            and vel_res[s]["imp_pct"] > 0)
    l = sum(1 for s in members if s in vel_res and vel_res[s]["holm"] < 0.05
            and vel_res[s]["imp_pct"] < 0)
    wj = sum(1 for s in members if s in vel_res and vel_res[s]["imp_pct"] > 0)
    out.append(f"  family {fam}: velocity global-Holm wins {w} "
               f"(all effect-estimate wins {wj}), losses {l}, of {len(members)}")

# ------------------------------------------------------------ verdict map
out.append("\n================ SUPERIORITY MAP (pos RMSE, RJSI-EKF vs baseline) ============")
verdict_rows = []
mean_pos = ALL.groupby(['scenario', 'method'])['pos_rmse'].mean()
for s in SCENS:
    mus = {m: mean_pos.loc[(s, m)] for m in METHODS if (s, m) in mean_pos.index}
    best_other = min((m for m in METHODS if m != "RJSI-EKF" and not pd.isna(mus.get(m, np.nan))),
                     key=lambda m: mus[m], default=None)
    rH = globals()["MAP_Huber_EKF"].get(s)
    rA = globals()["MAP_AEKF_AUG"].get(s)
    rB = globals()["MAP_Huber_EKF"].get(s)
    rBest = paired(ALL, s, 'pos_rmse', "RJSI-EKF", best_other) if best_other else None
    verdict = "n/a"
    if rH:
        if rH["holm"] < 0.05 and rH["imp_pct"] >= 3 and rH["dz"] >= 0.5:
            verdict = "DECISIVE vs Huber"
        elif rH["holm"] < 0.05 and rH["imp_pct"] > 0:
            verdict = "win vs Huber"
        elif rH["holm"] < 0.05 and rH["imp_pct"] < 0:
            verdict = "loss vs Huber"
        else:
            verdict = "parity vs Huber"
    verdict_rows.append({
        "scenario": s, "family": FAMILY.get(s, '?'),
        "rjsi_pos": mus.get("RJSI-EKF", np.nan),
        "best_other": best_other,
        "best_other_pos": mus.get(best_other, np.nan),
        "imp_vs_Huber_pct": rH["imp_pct"] if rH else np.nan,
        "dz_vs_Huber": rH["dz"] if rH else np.nan,
        "holm_vs_Huber": rH["holm"] if rH else np.nan,
        "imp_vs_AEKF_pct": rA["imp_pct"] if rA else np.nan,
        "imp_vs_best_pct": rBest["imp_pct"] if rBest else np.nan,
        "verdict": verdict})
vdf = pd.DataFrame(verdict_rows)
vdf.to_csv(DATA / "superiority_map_verdicts.csv", index=False)
for _, v in vdf.iterrows():
    out.append(f"  {disp(v.scenario):24s} [{str(v.family):4s}] RJSI={v.rjsi_pos:.3f} "
               f"best_other={str(v.best_other):14s}({v.best_other_pos:.3f}) "
               f"vsH={v.imp_vs_Huber_pct:+6.2f}% vsBest={v.imp_vs_best_pct:+6.2f}% "
               f"{v.verdict}")

n_dec = (vdf.verdict.str.startswith("DECISIVE")).sum()
n_loss = (vdf.verdict == "loss vs Huber").sum()
out.append(f"\nTOTAL: {n_dec} decisive scenarios; "
           f"{n_loss} losses vs Huber-EKF, out of {len(vdf)}")

with open(DATA / "battery3_paired_summary.txt", 'w', encoding="utf-8") as f:
    f.write("\n".join(out))
print("\n".join(out[-30:]))
print("\nfamily summary:")
for k, v in fam_summary.items():
    print(f"  {k}: n={v[0]}, wins={v[1]} (decisive={v[2]}), losses={v[3]}")
