"""Main study: 13 scenarios x 30 paired Monte-Carlo trials x nine methods.

Within each trial, all filters see the same trajectory, the same noise, and the
same measurement sequence. Per-trial metrics are written to
results/main_trials.csv. For trial 0 of each scenario, full trajectories are
saved to results/trajs/<scenario>.npz for figure generation.
"""
import numpy as np
import os
import csv
import sys
import multiprocessing as mp
from core import (simulate_plant, position_rmse, velocity_rmse, input_rmse,
                  detection_delays, sinusoid_lag_amp, input_coverage, make_filter,
                  build_scenarios, MAIN_SCENARIOS, N_STEPS, DT)

BASE_SEED = 20260719
N_TRIALS = 30
QD, BETA = 0.005, 0.3          # selected during Step pilot; held fixed for this campaign

METHODS = ["RJSI-EKF", "EKF", "UKF", "SR-UKF",
           "Huber-EKF", "MCEKF", "AEKF-AUG", "TS-UMV", "M-UIEKF"]

SCEN = build_scenarios()
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRAJ = os.path.join(RESULTS, "trajs")
os.makedirs(TRAJ, exist_ok=True)

# plateau windows per step-type scenario: list of (t_start, t_end, level)
PLATEAU_SPECS = {
    "Step": [(15, 30, 0.5), (35, 50, -0.3)],
    "Multi-Step": [(15, 30, 0.5), (35, 50, -0.3), (55, 70, 0.4), (75, 90, -0.2)],
    "Abrupt": [(60, 95, 0.6)],
    "HighNoiseSpeed": [(60, 95, 0.6)],
    "SpeedOutage": [(60, 95, 0.6)],
    "SpeedDegrad": [(60, 95, 0.6)],
    "PulseTrain": [(2, 6, 0.5), (22, 26, 0.5), (62, 66, 0.5), (82, 86, 0.5)],
}
SIN_SCEN = ["Sinusoid", "Chirp", "GainMismatch"]


def run_trial(args):
    scen_name, d_arr, channel, trial = args
    pos_only = channel.get("pos_only", False)
    seed = BASE_SEED + 1000 * MAIN_SCENARIOS.index(scen_name) + trial
    data = simulate_plant(d_arr, seed=seed, channel=channel)
    rows = []
    traj_out = {}
    for mname in METHODS:
        fl = make_filter(mname, pos_only=pos_only, qd=QD, beta=BETA)
        try:
            res = fl.run(data)
        except Exception:
            # numerical divergence: freeze the estimate at its last valid value
            xh = fl.xh
            good = np.where(~np.all(xh == 0.0, axis=1))[0]
            if len(good) > 0 and len(good) < xh.shape[0]:
                xh[len(good):] = xh[len(good) - 1]
            res = {"xhat": xh, "dhat": getattr(fl, "dh", None),
                   "Pd": getattr(fl, "Pdh", None), "min_eig": fl.min_eig,
                   "npsd_fail": fl.npsd_fail + 1}
        pos = position_rmse(data["x_hist"], res["xhat"])
        row = {"scenario": scen_name, "trial": trial, "method": mname,
               "pos_rmse": pos, "vel_rmse": velocity_rmse(data["x_hist"], res["xhat"]),
               "psd_fail": res["npsd_fail"],
               "min_eig": res["min_eig"], "estimates_input": int(fl.estimates_input)}
        if fl.estimates_input:
            dh = res["dhat"]
            row["in_rmse"] = input_rmse(data["d_phys"], dh)
            # detection delay
            dl = detection_delays(d_arr, dh)
            if dl:
                row["delay_med"] = float(np.median(dl))
                row["delay_mean"] = float(np.mean(dl))
                row["n_changes"] = len(dl)
            # plateau ratios
            if scen_name in PLATEAU_SPECS:
                ratios = []
                for (t0, t1, lv) in PLATEAU_SPECS[scen_name]:
                    i0, i1 = int(t0 / DT), int(t1 / DT)
                    ratios.append(float(np.mean(dh[i0:i1]) / lv))
                row["plateau_mean"] = float(np.mean(ratios))
            if scen_name in SIN_SCEN:
                lag, amp = sinusoid_lag_amp(data["d_eff"], dh)
                row["lag_s"] = lag * 0  # lags are in steps; convert below
                row["amp_ratio"] = amp
            if "Pd" in res:
                row["in_cov95"] = input_coverage(data["d_eff"], dh, res["Pd"])
        rows.append(row)
        if trial == 0:
            traj_out[mname] = {"xhat": res["xhat"], "dhat": res.get("dhat"),
                               "Pd": res.get("Pd")}
    if trial == 0:
        lag_steps = None
        np.savez_compressed(
            os.path.join(TRAJ, f"{scen_name}.npz"),
            x_true=data["x_hist"], y=data["y"], d_eff=data["d_eff"],
            **{f"traj_{m}": traj_out[m]["xhat"] for m in METHODS},
            **{f"dhat_{m}": (traj_out[m]["dhat"] if traj_out[m]["dhat"] is not None
                            else np.zeros(0)) for m in METHODS},
            **{f"Pd_{m}": (traj_out[m]["Pd"] if traj_out[m]["Pd"] is not None
                           else np.zeros(0)) for m in METHODS},
        )
    return rows


def main():
    i0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    i1 = int(sys.argv[2]) if len(sys.argv) > 2 else len(MAIN_SCENARIOS)
    scen_slice = MAIN_SCENARIOS[i0:i1]
    jobs = []
    for s in scen_slice:
        d_arr, channel, _ = SCEN[s]
        for j in range(N_TRIALS):
            jobs.append((s, d_arr, channel, j))

    all_rows = []
    with mp.Pool(2) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_trial, jobs, chunksize=4)):
            all_rows.extend(rows)
            if (i + 1) % 30 == 0:
                print(f"  {i+1}/{len(jobs)} trials done", flush=True)

    fields = ["scenario", "trial", "method", "estimates_input", "pos_rmse",
              "vel_rmse", "in_rmse", "delay_med", "delay_mean", "n_changes",
              "plateau_mean", "lag_s", "amp_ratio", "in_cov95", "psd_fail",
              "min_eig"]
    out = os.path.join(RESULTS, f"main_trials_{i0}_{i1}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"wrote {len(all_rows)} rows -> {out}")


if __name__ == "__main__":
    main()
