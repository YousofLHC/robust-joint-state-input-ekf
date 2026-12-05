"""Demonstrate the paired-statistics protocol on the released trial-level data."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

package_root = Path(__file__).resolve().parents[2]
trial_file = package_root / "data" / "all_trials_with_b3.csv"
if not trial_file.is_file():
    raise FileNotFoundError(f"Released trial data not found: {trial_file}")
df = pd.read_csv(trial_file)
print("columns:", list(df.columns))
print("methods:", sorted(df.method.unique()))
print("n scenarios:", df.scenario.nunique(), " rows:", len(df))

def paired(name_a, name_b, metric, scenarios=None, subset=None):
    a = df[df.method == name_a].set_index(['scenario', 'trial'])[metric]
    b = df[df.method == name_b].set_index(['scenario', 'trial'])[metric]
    if subset is not None:
        a = a[a.index.get_level_values(0).isin(subset)]
        b = b[b.index.get_level_values(0).isin(subset)]
    j = pd.concat([a, b], axis=1, join='inner').dropna()
    j.columns = [name_a, name_b]
    d = j[name_a] - j[name_b]
    t, p = stats.ttest_rel(j[name_a], j[name_b])
    dz = d.mean() / d.std(ddof=1)
    return d.mean(), dz, t, p, len(j)

# Baseline set-1 scenarios (full sensing)
base = ["Step", "Sinusoid", "Exp-Tanh", "RandomWalk", "Chirp", "Multi-Step", "Abrupt", "PulseTrain"]
print("\nPaired position-RMSE, RJSI-EKF vs Huber-EKF (set 1, full sensing):")
for s in base:
    m, dz, t, p, n = paired("RJSI-EKF", "Huber-EKF", "pos_rmse", subset=[s])
    hub = df[(df.method == "Huber-EKF") & (df.scenario == s)].pos_rmse.mean()
    print(f"  {s:12s} n={n} mean_diff={m:+.5f} ({100*m/hub:+.2f}%)  dz={dz:+.2f}  t={t:+.2f}  raw p={p:.4f}")

# Bonferroni/Holm within this family of 8
ps = []
for s in base:
    _, _, _, p, _ = paired("RJSI-EKF", "Huber-EKF", "pos_rmse", subset=[s])
    ps.append(p)
order = np.argsort(ps)
m = len(ps)
holm = np.empty(m)
prev = 0
for rank, idx in enumerate(order):
    val = min(1.0, max(prev, ps[idx] * (m - rank)))
    holm[idx] = val
    prev = val
print("\nHolm-adjusted p within the 8-scenario family:")
for s, p_raw, p_h in zip(base, ps, holm):
    print(f"  {s:12s} raw={p_raw:.4f}  Holm={p_h:.4f}  {'SIG' if p_h < 0.05 else 'ns'}")
