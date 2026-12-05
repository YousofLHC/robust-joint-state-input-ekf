"""Scenario-set-3 figures for the manuscript:
  1. dose_response_curves.pdf  - 5 severity axes, improvement of RJSI-EKF
                                 vs Huber-EKF and AEKF-AUG (paired, 95% CI)
  2. outage_ride_through.pdf   - outage after an input step: position error
                                 and input estimate inside the blackout
  3. superiority_map_heatmap.pdf - all 55 scenarios x baselines, improvement
                                 in position RMSE (Holm significance marked)
  4. rjsi_top_wins.pdf          - eight representative scenarios where the
                                 proposed filter has the lowest RMSE of nine
"""
import numpy as np
import pandas as pd
from scipy import stats
from core import DT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
R = PACKAGE_DIR / "repro_code" / "results"
DATA = PACKAGE_DIR / "data"
OUT = PACKAGE_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ALL = pd.read_csv(DATA / "all_trials_with_b3.csv")
MAP = pd.read_csv(DATA / "superiority_map.csv")
OUTAGE_STATS = pd.read_csv(DATA / "outage_window_stats.csv")
GLOBAL_HOLM = {
    (row.baseline, row.scenario): row.holm_global
    for row in MAP.itertuples()
}
# Figures are drawn at their final print width (~7 in = \\textwidth), so font
# sizes below are the sizes that appear in the journal PDF (8-10 pt).
# STIX serif matches the manuscript's STIX2 body font (Q1 journal standard).
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'STIXSizeOneSym', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.titlesize': 9.5,
    'axes.labelsize': 9, 'legend.fontsize': 8.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'figure.dpi': 200})
C_PROP, C_AE, C_OTHER = "#0072B2", "#D55E00", "#009E73"

SCENS = list(dict.fromkeys(ALL.scenario))
FAMILY = dict(zip(ALL[ALL.battery == 'b3'].scenario,
                  ALL[ALL.battery == 'b3'].family))


def paired_imp(scen, baseline, metric='pos_rmse'):
    a = ALL.loc[(ALL.scenario == scen) & (ALL.method == "RJSI-EKF"),
                ["trial", metric]]
    b = ALL.loc[(ALL.scenario == scen) & (ALL.method == baseline),
                ["trial", metric]]
    pairs = a.merge(b, on="trial", suffixes=("_a", "_b"),
                    validate="one_to_one").dropna()
    n = len(pairs)
    if n < 2:
        return np.nan, np.nan, np.nan, n
    x = pairs[f"{metric}_a"].to_numpy()
    y = pairs[f"{metric}_b"].to_numpy()
    d = y - x
    _, p = stats.ttest_rel(y, x)
    imp = 100 * d.mean() / y.mean()
    ci = (100 * stats.t.ppf(0.975, n - 1) * d.std(ddof=1) /
          np.sqrt(n) / y.mean())
    return imp, ci, p, n


SWEEPS = [
    ("(a) Contamination rate", "contam",
     [(0.0, "NoSpeed-MS"), (1, "NoSpeed-Glitch1"), (2, "NoSpeed-Glitch"),
      (5, "NoSpeed-Glitch5"), (10, "NoSpeed-Glitch10")], "%", False),
    ("(b) Outage length", "outage",
     [(0, "Sustained-NoOutage"), (2, "Outage-L2"), (4, "Outage-L4"),
      (6, "Outage-L6"), (8, "Outage-L8")], "s", False),
    ("(c) Speed dropout", "dropout",
     [(0, "Multi-Step"), (20, "Drop20"), (40, "Drop40"), (60, "Drop60"),
      (80, "Drop80"), (100, "NoSpeed-MS")], "%", False),
    ("(d) Speed-noise variance", "speednoise",
     [(0.01, "Abrupt"), (0.1, "SpeedNoise-0.1"), (1, "SpeedNoise-1"),
      (4, "HighNoiseSpeed"), (16, "SpeedNoise-16")], "m$^2$/s$^2$", True),
    ("(e) Input magnitude", "magnitude",
     [(0.25, "MagGlitch-025"), (0.5, "MagGlitch-05"), (1.0, "NoSpeed-Glitch"),
      (1.5, "MagGlitch-15")], r"$\lambda$", True),
]

fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharey=True)
axes = axes.ravel()
for ax, (title, key, pts, xlab, logx) in zip(axes[:5], SWEEPS):
    for baseline, color, mk in [("Huber-EKF", C_PROP, "o"),
                                ("AEKF-AUG", C_AE, "s")]:
        xs, ys, cis, sigs = [], [], [], []
        for sev, s in pts:
            imp, ci, p, n = paired_imp(s, baseline)
            xs.append(sev)
            ys.append(imp)
            cis.append(ci)
            sigs.append(GLOBAL_HOLM.get((baseline, s), 1.0) < 0.05)
        ys, cis = np.array(ys), np.array(cis)
        ax.errorbar(xs, ys, yerr=cis, color=color, marker=mk, capsize=2.5,
                    lw=1.4, ms=4.5, label=f"RJSI-EKF vs {baseline}")
        # highlight significant points
        xsig = [x for x, sg in zip(xs, sigs) if sg]
        ysig = [y for y, sg in zip(ys, sigs) if sg]
        if xsig:
            ax.scatter(xsig, ysig, s=42, facecolor="none", edgecolor=color,
                       lw=1.3, zorder=5)
    ax.axhline(0, color="0.55", lw=0.8, ls="--")
    if logx:
        ax.set_xscale("log")
    ax.set_title(title, pad=5)
    ax.set_xlabel(xlab)
    ax.grid(alpha=0.25, lw=0.5)
for ax, ticks in [(axes[3], [0.01, 0.1, 1, 4, 16]),
                  (axes[4], [0.25, 0.5, 1.0, 1.5])]:
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:g}" for tick in ticks])
    ax.set_xlim(ticks[0] * 0.8, ticks[-1] * 1.2)
    ax.minorticks_off()

# Leave the sixth slot empty; its former note is now in the figure caption.
axes[5].axis("off")
# Name the proposed method beside its largest significant gain.
axp = axes[1]
peak = max(((sev, paired_imp(s, "Huber-EKF")[0])
            for sev, s in SWEEPS[1][2]), key=lambda t: t[1])
axp.annotate("RJSI-EKF peak\n{:+.0f}%".format(peak[1]), xy=peak,
             xytext=(0, -30), textcoords="offset points", ha="center",
             fontsize=8, color=C_PROP, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_PROP, lw=0.8))
fig.supylabel("position-RMSE improvement (%)", fontsize=9, x=0.027)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012),
           ncol=2, frameon=False, fontsize=8.5, columnspacing=2.0)
fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.16, wspace=0.30,
                    hspace=0.82)
fig.suptitle("Dose--response of the RJSI-EKF advantage along five severity axes "
             "(position RMSE)", fontsize=10, y=0.985)
fig.savefig(OUT / "dose_response_curves.pdf")
plt.close(fig)
print("wrote dose_response_curves.pdf")

# ------------------------------------------------------ step/outage local detail
trajectory_file = R / "trajs_b3" / "Outage-after-step.npz"
if trajectory_file.exists():
    outage_gain = OUTAGE_STATS.loc[
        (OUTAGE_STATS.scenario == "Outage-after-step")
        & (OUTAGE_STATS.baseline == "Huber-EKF"),
        "imp_pct",
    ]
    if len(outage_gain) != 1:
        raise ValueError(
            "Expected one paired outage-window result for "
            "Outage-after-step vs Huber-EKF"
        )
    z = np.load(trajectory_file)
    xt, time = z['x_true'], np.arange(1001) * DT
    step_time, outage = 10.0, (15.0, 21.0)
    window = (8.0, 24.0)
    keep = (time >= window[0]) & (time <= window[1])
    fig = plt.figure(figsize=(7.0, 5.4))
    grid = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 0.8], hspace=0.85)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.93, bottom=0.17)
    ax0 = fig.add_subplot(grid[0])
    ax1 = fig.add_subplot(grid[1])
    ax2 = fig.add_subplot(grid[2], sharex=ax1)

    # Local XY path and paired time traces focus on the input step immediately
    # before the announced outage; the plot is illustrative, not inferential.
    ax0.plot(xt[keep, 0], xt[keep, 1], color="black", lw=1.6,
             label="true path", zorder=4)
    for m, color, lab in [("RJSI-EKF", C_PROP, "RJSI-EKF"),
                          ("Huber-EKF", C_AE, "Huber-EKF"),
                          ("AEKF-AUG", C_OTHER, "AEKF-AUG")]:
        xh = z[f'traj_{m}']
        ax0.plot(xh[keep, 0], xh[keep, 1], lw=1.1, color=color, label=lab)
        err = np.sqrt(np.sum((xt[keep, :2] - xh[keep, :2]) ** 2, axis=1))
        ax1.plot(time[keep], err, lw=1.1, color=color, label=lab)
    for event_time, marker, label in [
            (step_time, "*", "input step (10 s)"),
            (outage[0], "s", "outage start (15 s)"),
            (outage[1], "s", "outage end (21 s)")]:
        idx = int(round(event_time / DT))
        ax0.scatter(xt[idx, 0], xt[idx, 1], marker=marker, s=48, zorder=6,
                    label=label,
                    color="black" if event_time == step_time else "0.35")
    ax0.set_ylabel("north position (m)")
    ax0.set_xlabel("east position (m)")
    ax0.set_title("(a) Local trajectory, 8--24 s")
    ax0.grid(alpha=0.25, lw=0.5)
    ax0.set_aspect("equal", adjustable="datalim")

    for ax in (ax1, ax2):
        ax.axvspan(*outage, color="0.85", zorder=0)
        ax.axvline(step_time, color="0.25", lw=1.0, ls="--")
    ax1.set_ylabel("position error (m)")
    ax1.set_title("(b) Position error")
    ax1.text(0.98, 0.05,
             f"RJSI-EKF: {outage_gain.iloc[0]:+.1f}% vs Huber-EKF\n(blackout window)",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5,
             color=C_PROP, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_PROP,
                       alpha=0.9))
    ax1.grid(alpha=0.25, lw=0.5)

    d_true = z['d_phys']
    ax2.plot(time[1:], d_true, color="0.2", lw=1.6)
    for m, color in [("RJSI-EKF", C_PROP), ("AEKF-AUG", C_OTHER)]:
        dh = z[f'dhat_{m}']
        ax2.plot(time[1:], dh[1:1001], lw=1.0, color=color, alpha=0.9)
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("input (m/s$^2$)")
    ax2.set_title("(c) Input step and damped response")
    ax2.grid(alpha=0.25, lw=0.5)
    ax2.set_xlim(*window)

    shared = [
        Line2D([0], [0], color="black", lw=1.6, label="true path"),
        Line2D([0], [0], color=C_PROP, lw=1.1, label="RJSI-EKF (proposed)"),
        Line2D([0], [0], color=C_AE, lw=1.1, label="Huber-EKF"),
        Line2D([0], [0], color=C_OTHER, lw=1.1, label="AEKF-AUG"),
        Line2D([0], [0], color="0.2", lw=1.6, label="true input"),
        Line2D([0], [0], color="0.25", lw=1.0, ls="--", label="input step (10 s)"),
        Patch(facecolor="0.85", label="outage (15--21 s)"),
    ]
    fig.legend(handles=shared, loc="lower center", bbox_to_anchor=(0.5, 0.008),
               ncol=4, frameon=False, fontsize=8.5, labelspacing=0.8)
    fig.savefig(OUT / "outage_ride_through.pdf")
    plt.close(fig)
    print("wrote outage_ride_through.pdf (outage after input step)")
else:
    print(f"Skipped outage trajectory plot: missing {trajectory_file}; "
          "rerun run_battery3.py to create it.")

# ------------------------------------------------------------------ heatmap
BASELINES = ["Huber-EKF", "EKF", "UKF", "SR-UKF", "MCEKF", "AEKF-AUG",
             "TS-UMV", "M-UIEKF"]
order_b12 = ALL[ALL.battery != 'b3'].scenario.unique().tolist()
fam_order = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'X']
b3_scens = ALL[ALL.battery == 'b3'].scenario.unique().tolist()
_pos = {s: i for i, s in enumerate(b3_scens)}
b3_scens.sort(key=lambda s: (fam_order.index(FAMILY[s]), _pos[s]))
rows = order_b12 + b3_scens
M = np.full((len(rows), len(BASELINES)), np.nan)
SIG = np.zeros((len(rows), len(BASELINES)), dtype=bool)
for i, s in enumerate(rows):
    for j, bl in enumerate(BASELINES):
        imp, ci, p, n = paired_imp(s, bl)
        if not np.isnan(imp):
            M[i, j] = np.clip(imp, -40, 40)
            SIG[i, j] = GLOBAL_HOLM.get((bl, s), 1.0) < 0.05

DISPLAY = {
    "Outage-after-step": "Outage after input step",
    "Combined-stress": "Combined stress",
}
row_labels = [DISPLAY.get(s, s) for s in rows]

Mc = np.ma.masked_invalid(M)
cmap = ListedColormap(plt.cm.RdBu_r(np.linspace(0.08, 0.92, 256)))
fig, ax = plt.subplots(figsize=(7.0, 9.6))
# Matrix occupies the middle of the page; the top strip holds a one-line
# legend and the bottom strip holds a separate colorbar axes, so neither
# element can collide with the matrix rows or the rotated x tick labels.
fig.subplots_adjust(left=0.22, right=0.86, top=0.90, bottom=0.19)
norm = TwoSlopeNorm(vmin=-40, vcenter=0, vmax=40)
im = ax.imshow(Mc, cmap=cmap, norm=norm, aspect="auto")
ax.set_xticks(range(len(BASELINES)))
ax.set_xticklabels(BASELINES, rotation=50, ha="right", fontsize=8.5)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(row_labels, fontsize=8)
ax.tick_params(axis="y", length=0, pad=3)

# Separate the scenario sets and the families of set 3.
if order_b12:
    ax.axhline(len(order_b12) - 0.5, color="k", lw=1.6)
previous_family = None
for i, scenario in enumerate(rows[len(order_b12):], start=len(order_b12)):
    family = FAMILY[scenario]
    if previous_family is not None and family != previous_family:
        ax.axhline(i - 0.5, color="k", lw=1.2)
    previous_family = family

# Right-hand grouping labels: scenario sets 1-2 and families A-X.
right = ax.twinx()
right.set_ylim(ax.get_ylim())
centers = [(len(order_b12) - 1) / 2]
group_labels = ["Sets 1--2"]
start = len(order_b12)
for i in range(start, len(rows)):
    if i == start or FAMILY[rows[i]] != FAMILY[rows[i - 1]]:
        if i > start:
            centers.append((group_start + i - 1) / 2)
            group_labels.append(FAMILY[rows[i - 1]])
        group_start = i
centers.append((group_start + len(rows) - 1) / 2)
group_labels.append(FAMILY[rows[-1]])
right.set_yticks(centers)
right.set_yticklabels(group_labels, fontsize=8.5, fontweight="bold")
right.tick_params(length=0, pad=3)
for spine in right.spines.values():
    spine.set_visible(False)

# Distinct borders: decisive wins versus other significant comparisons.
DECISIVE = {(r.baseline, r.scenario) for r in MAP.itertuples()
            if r.holm_global < 0.05 and r.imp_pct >= 3 and r.dz >= 0.5}
for i, s in enumerate(rows):
    for j, bl in enumerate(BASELINES):
        if (bl, s) in DECISIVE:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="k", lw=2.0, zorder=4))
        elif SIG[i, j]:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="0.4", lw=1.0, zorder=3))

# Colorbar in its own axes, well below the rotated x tick labels.
cax = fig.add_axes([0.22, 0.060, 0.64, 0.022])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("position-RMSE improvement of RJSI-EKF (proposed) (%)  "
             "[clipped at ±40]", fontsize=8.5, labelpad=6)
cb.ax.tick_params(labelsize=8.5)

# One-line legend above the matrix, clear of the first scenario rows.
fig.legend(
    handles=[Patch(facecolor="none", edgecolor="k", lw=2.0),
             Patch(facecolor="none", edgecolor="0.4", lw=1.0)],
    labels=["decisive win ($p<0.05$, $\\geq3\\%$, $d_z\\geq0.5$)",
            "other significant ($p<0.05$)"],
    loc="upper center", bbox_to_anchor=(0.55, 0.958), ncol=2,
    frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=3.0,
    borderaxespad=0)
fig.suptitle("Superiority map: proposed RJSI-EKF versus eight alternative "
             "filters (55 scenarios)", fontsize=10.5, y=0.988)
fig.savefig(OUT / "superiority_map_heatmap.pdf")
plt.close(fig)
print("wrote superiority_map_heatmap.pdf")

# -------------------------------------------------- proposed-method wins
WIN_SCENS = ["Outage-L2", "Outage-L4", "Outage-L8", "MagGlitch-15",
             "Outage-after-step", "NoSpeed-StudentT", "RoughPos-Glitch",
             "NoSpeed-Glitch5"]
DISPLAY_W = {
    "Outage-L2": "Outage 2 s",
    "Outage-L4": "Outage 4 s",
    "Outage-L8": "Outage 8 s",
    "MagGlitch-15": "Input magnitude $\\times1.5$",
    "Outage-after-step": "Outage after input step",
    "NoSpeed-StudentT": "NoSpeed--Student-$t$",
    "RoughPos-Glitch": "Rough position + glitch",
    "NoSpeed-Glitch5": "NoSpeed--Glitch5",
}
means = ALL.groupby(["scenario", "method"]).pos_rmse.mean().unstack()
hub_map = MAP[MAP.baseline == "Huber-EKF"].set_index("scenario")
rj = np.array([means.loc[s, "RJSI-EKF"] for s in WIN_SCENS])
hu = np.array([means.loc[s, "Huber-EKF"] for s in WIN_SCENS])
alt_names = [means.loc[s].drop(["RJSI-EKF", "Huber-EKF"]).idxmin()
             for s in WIN_SCENS]
alts = np.array([means.loc[s, b] for s, b in zip(WIN_SCENS, alt_names)])
imps = np.array([hub_map.loc[s, "imp_pct"] for s in WIN_SCENS])

fig, ax = plt.subplots(figsize=(7.0, 4.4))
y = np.arange(len(WIN_SCENS))
h = 0.26
ax.barh(y + h, rj, h, color=C_PROP, label="RJSI-EKF (proposed)", zorder=3)
ax.barh(y, hu, h, color=C_AE, label="Huber-EKF", zorder=3)
ax.barh(y - h, alts, h, color=C_OTHER, label="best alternative filter", zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([DISPLAY_W[s] for s in WIN_SCENS], fontsize=9)
ax.invert_yaxis()
for yi, top, imp in zip(y, np.maximum.reduce([rj, hu, alts]), imps):
    ax.text(top * 1.02, yi, f"+{imp:.0f}%", va="center", ha="left",
            fontsize=8.5, color="0.2", fontweight="bold")
ax.set_xlabel("mean position RMSE (m)")
ax.set_title("Where the proposed filter leads: eight scenarios with the "
             "lowest mean RMSE of nine filters", fontsize=10, pad=10)
ax.grid(axis="x", alpha=0.25, lw=0.5, zorder=0)
ax.set_xlim(0, max(rj.max(), hu.max(), alts.max()) * 1.26)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
           ncol=3, frameon=False, fontsize=8.5, columnspacing=2.0)
fig.subplots_adjust(left=0.24, right=0.93, top=0.88, bottom=0.20)
fig.savefig(OUT / "rjsi_top_wins.pdf")
plt.close(fig)
print("wrote rjsi_top_wins.pdf")
