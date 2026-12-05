"""Scenario set 3: applicability-domain scenario registry.

33 new scenario points in 8 families probe conditions under which joint
input reconstruction and robustification may be useful. This expanded set is
exploratory rather than a prospectively registered confirmatory benchmark:

  A  S-pure : input channel absent (position-only), clean Gaussian noise,
              various input structures (multistep / chirp / OU wind gust /
              bias fault / ramp drift / large maneuvers / rough position).
  B  S+R    : position-only + impulsive-noise dose-response (1%, 5%, 10%),
              burst glitches, heavy-tailed (Student-t) position noise.
  C  S+M    : position-only + model mismatch (time-varying input gain,
              unmodeled drag, both + glitches).
  D  S+O    : position-only + announced measurement outages of length
              L = 2, 4, 6, 8 s, four outages per run (one per plateau).
  E  drop   : speed-channel dropout dose-response (full sensing): the speed
              packet is lost with prob p = 0.2, 0.4, 0.6, 0.8 per step.
  F  noise  : speed-channel noise dose-response (full sensing, matched):
              R_vv = 0.1, 1, 16 (anchors 0.01, 4 already exist).
  G  mag    : input-magnitude dose-response (position-only + 2% glitches):
              multi-step levels scaled by lambda = 0.25, 0.5, 1.5.
  X  combined stress: wind gust (OU) + gain drift + drag + glitches
              + a 6-s outage, all with position-only sensing.

Anchors from scenario sets 1/2 reused for the dose-response curves:
  E: Multi-Step (p=0), NoSpeed-MS (p=1)      F: Abrupt (0.01), HighNoiseSpeed (4)
  G: NoSpeed-Glitch (lambda=1)                D: NoSpeed-MS (L=0)
  B: NoSpeed-MS (0%), NoSpeed-Glitch (2%)

Severity values are defined in this registry. The outage family uses 40 trials
(higher cross-trial variance); all others use 30.
"""
import numpy as np
from core import (N_STEPS, DT, d_multi_step_arr, d_chirp_arr, d_bias_fault_arr,
                  d_ramp_arr, d_ou_arr, d_abrupt_arr)

MS_LEVELS = np.array([0.0, 0.5, -0.3, 0.4, -0.2, 0.0])


def d_ms_scaled(lam):
    """Multi-step profile scaled by lambda (preserves the 10/30/50/70/90 edges)."""
    edges = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 1e9]
    levels = lam * MS_LEVELS
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    for i in range(len(levels)):
        m = (ts >= edges[i]) & (ts < edges[i + 1])
        d[m] = levels[i]
    return d


def _outage_mask(windows_s):
    """(N,3) announced-missing mask: all channels missing inside each window."""
    m = np.zeros((N_STEPS, 3), dtype=bool)
    for (t0, t1) in windows_s:
        m[int(round(t0 / DT)):int(round(t1 / DT))] = True
    return m


def _dropout_mask_builder(p):
    """Per-trial speed-channel dropout mask (Bernoulli p), announced."""
    def build(seed):
        rng = np.random.default_rng(seed ^ 0x5EED2026)
        m = np.zeros((N_STEPS, 3), dtype=bool)
        m[:, 2] = rng.random(N_STEPS) < p
        return m
    return build


def outage_windows(L):
    """Four outage windows of length L s centred in each multi-step plateau."""
    centres = [30.0, 50.0, 70.0, 90.0]
    return [(c - L / 2, c + L / 2) for c in centres]


MS_PLATEAU = [(15, 30, 0.5), (35, 50, -0.3), (55, 70, 0.4), (75, 90, -0.2)]
BF_PLATEAU = [(25, 55, 0.35), (65, 95, 0.70)]


def d_sustained_arr():
    """Sustained maneuver: 0.8 m/s^2 from t = 5 s (single persistent fault)."""
    ts = np.arange(N_STEPS) * DT
    return np.where(ts >= 5.0, 0.8, 0.0)


def build_battery3():
    S = {}

    def add(name, d, channel, family, sev, desc, plateau=None, n_trials=30,
            out_windows=None, lag=False):
        S[name] = {"d": d, "channel": channel, "family": family, "sev": sev,
                   "desc": desc, "plateau": plateau, "n_trials": n_trials,
                   "out_windows": out_windows, "lag": lag}

    # ---------------- A: S-pure (position-only, clean Gaussian) ----------------
    add("NoSpeed-MS", d_ms_scaled(1.0), {"pos_only": True}, "A", None,
        "S: multi-step input, position-only (input never measured)", MS_PLATEAU)
    add("NoSpeed-Chirp", d_chirp_arr(), {"pos_only": True}, "A", None,
        "S: chirp input 0.4 sin(2pi(0.05+0.25t/100)t), position-only", lag=True)
    add("NoSpeed-OU", d_ou_arr(), {"pos_only": True}, "A", None,
        "S: Ornstein-Uhlenbeck wind gust (tau=2 s, sd=0.35), position-only")
    add("NoSpeed-BiasFault", d_bias_fault_arr(), {"pos_only": True}, "A", None,
        "S: escalating actuator fault 0->0.35->0.70, position-only", BF_PLATEAU)
    add("NoSpeed-RampDrift", d_ramp_arr(), {"pos_only": True}, "A", None,
        "S: slow drift 0->0.8 over [10,90) s (bias emulation), position-only")
    add("RoughPos-Clean", d_ms_scaled(1.0), {"pos_only": True, "r_pos": 1.0},
        "A", None, "S: multi-step, position-only, sigma_pos = 1.0 m (matched)",
        MS_PLATEAU)
    add("NoSpeed-Large", d_ms_scaled(2.5), {"pos_only": True}, "A", None,
        "S: severe maneuvers (levels 1.25,-0.75,1.0,-0.5), position-only",
        [(15, 30, 1.25), (35, 50, -0.75), (55, 70, 1.0), (75, 90, -0.5)])

    # ---------------- B: S+R (position-only + impulsive/heavy-tailed) ---------
    add("NoSpeed-Glitch1", d_ms_scaled(1.0),
        {"pos_only": True, "contamination": (0.01, 8.0)}, "B", 0.01,
        "S+R: position-only + 1% glitch outliers (8 sigma)", MS_PLATEAU)
    add("NoSpeed-Glitch5", d_ms_scaled(1.0),
        {"pos_only": True, "contamination": (0.05, 8.0)}, "B", 0.05,
        "S+R: position-only + 5% glitch outliers (8 sigma)", MS_PLATEAU)
    add("NoSpeed-Glitch10", d_ms_scaled(1.0),
        {"pos_only": True, "contamination": (0.10, 8.0)}, "B", 0.10,
        "S+R: position-only + 10% glitch outliers (8 sigma)", MS_PLATEAU)
    add("NoSpeed-Bursts", d_ms_scaled(1.0),
        {"pos_only": True, "contam_bursts": ([25.0, 55.0, 85.0], 8, 12.0)},
        "B", None, "S+R: position-only + glitch bursts (8 samples at 12 sigma "
        "every 30 s)", MS_PLATEAU)
    add("NoSpeed-StudentT", d_ms_scaled(1.0),
        {"pos_only": True, "pos_t_df": 3}, "B", None,
        "S+R: position-only + Student-t(3) position noise (variance matched)",
        MS_PLATEAU)
    add("WindGust-Glitch", d_ou_arr(seed=20260719, tau=2.0, sd=0.35),
        {"pos_only": True, "contamination": (0.02, 8.0)}, "B", None,
        "S+R: position-only + OU wind gust + 2% glitches")

    # ---------------- C: S+M (position-only + model mismatch) -----------------
    # mild, realistic calibration error: gamma = 1 + 0.3 sin(2 pi t/60)
    # (plus 30 % gain error, slow); NOT adversarial full-range modulation.
    gamma_fn = 1.0 + 0.3 * np.sin(2 * np.pi * np.arange(N_STEPS) * DT / 60.0)
    add("GainDrift-NoSpeed", d_ms_scaled(1.0), {"pos_only": True,
        "gain_fn": gamma_fn}, "C", None,
        "S+M: position-only, plant gain gamma=1+0.3sin(2 pi t/60) (+-30% slow "
        "calibration error), filter assumes gamma=1", MS_PLATEAU)
    add("Drag-NoSpeed", d_ms_scaled(1.0), {"pos_only": True, "drag": 0.04},
        "C", None,
        "S+M: position-only, unmodeled drag -0.04 v|v| plus the input",
        MS_PLATEAU)
    add("Mismatch-Combo", d_ms_scaled(1.0),
        {"pos_only": True, "gain_fn": gamma_fn, "drag": 0.04,
         "contamination": (0.02, 8.0)}, "C", None,
        "S+M+R: position-only, +-30% gain error + drag + 2% glitches",
        MS_PLATEAU)

    # ---------------- D: S+O (position-only + outages, dose-response) --------
    # Sustained maneuver (0.8 m/s^2 from t=5 s, fully converged input estimates
    # long before the first outage); four announced outages of length L s
    # centred at t = 30, 50, 70, 90 s. Isolates the outage ride-through
    # mechanism: the filter's prediction quality is all that matters inside
    # the blackout, so the frozen input estimate carries the filter through.
    add("Sustained-NoOutage", d_sustained_arr(), {"pos_only": True}, "D", 0.0,
        "S anchor: position-only, sustained 0.8 m/s^2 maneuver, no outage "
        "(L = 0 anchor of the outage dose-response)")
    # Missing measurements at k affect state row k+1, so metric windows shift by DT.
    for L in [2, 4, 6, 8]:
        wins = [(c - L / 2, c + L / 2) for c in [30.0, 50.0, 70.0, 90.0]]
        add(f"Outage-L{L}", d_sustained_arr(),
            {"pos_only": True, "miss": _outage_mask(wins)}, "D", float(L),
            f"S+O: position-only, sustained 0.8 m/s^2 maneuver, four announced "
            f"{L}-s measurement outages (t=30/50/70/90)", n_trials=40,
            out_windows=[(t0 + DT, t1 + DT) for (t0, t1) in wins])
    # Boundary marker (kept for honesty): the outage strikes 5 s AFTER the
    # level change at t=10 s, while the damped input estimate is still in its
    # transient. Documents the tracking-speed / robustness trade-off of beta.
    add("Outage-after-step", d_ms_scaled(1.0),
        {"pos_only": True, "miss": _outage_mask([(15.0, 21.0)])}, "D", None,
        "S+O boundary: position-only, multi-step input, one 6-s outage "
        "starting 5 s after the first level change (d_hat still transient)",
        MS_PLATEAU, out_windows=[(15.0 + DT, 21.0 + DT)])

    # ---------------- E: speed-dropout dose-response (full sensing) -----------
    for p in [0.2, 0.4, 0.6, 0.8]:
        add(f"Drop{int(p*100)}", d_ms_scaled(1.0),
            {"mask_builder": _dropout_mask_builder(p)}, "E", float(p),
            f"speed packet lost with probability {p} (announced), multi-step "
            f"input, Gaussian noise", MS_PLATEAU)

    # ---------------- F: speed-noise dose-response (full sensing) --------------
    for rv in [0.1, 1.0, 16.0]:
        tag = {0.1: "0.1", 1.0: "1", 16.0: "16"}[rv]
        add(f"SpeedNoise-{tag}", d_abrupt_arr(), {"r_speed": rv}, "F", float(rv),
            f"abrupt input, matched speed-noise variance R_vv = {rv}",
            [(60, 95, 0.6)])

    # ---------------- G: input-magnitude dose-response (S+R) ------------------
    for lam in [0.25, 0.5, 1.5]:
        tag = {0.25: "025", 0.5: "05", 1.5: "15"}[lam]
        pl = [(t0, t1, lam * lv) for (t0, t1, lv) in MS_PLATEAU]
        add(f"MagGlitch-{tag}", d_ms_scaled(lam),
            {"pos_only": True, "contamination": (0.02, 8.0)}, "G", float(lam),
            f"S+R: position-only + 2% glitches, input levels x{lam}", pl)

    # ---------------- X: combined stress ---------------------------------------
    # Sustained actuator fault + impulsive position outliers + a 6-s blackout
    # + weak channel + unmodeled drag: every severity axis that the dose-
    # response sweeps identified, in one physically coherent scenario.
    add("Combined-stress", d_sustained_arr(),
        {"pos_only": True, "drag": 0.02,
         "contamination": (0.02, 8.0), "miss": _outage_mask([(37.0, 43.0)])},
        "X", None,
        "X: position-only + sustained 0.8 m/s^2 fault + drag + 2% glitches "
        "+ 6-s measurement blackout at t=40 s", n_trials=40,
        out_windows=[(37.0 + DT, 43.0 + DT)])

    return S


BATTERY3_ORDER = ["NoSpeed-MS", "NoSpeed-Chirp", "NoSpeed-OU", "NoSpeed-BiasFault",
                  "NoSpeed-RampDrift", "RoughPos-Clean", "NoSpeed-Large",
                  "NoSpeed-Glitch1", "NoSpeed-Glitch5", "NoSpeed-Glitch10",
                  "NoSpeed-Bursts", "NoSpeed-StudentT", "WindGust-Glitch",
                  "GainDrift-NoSpeed", "Drag-NoSpeed", "Mismatch-Combo",
                  "Sustained-NoOutage", "Outage-L2", "Outage-L4", "Outage-L6",
                  "Outage-L8", "Outage-after-step", "Drop20", "Drop40", "Drop60",
                  "Drop80", "SpeedNoise-0.1", "SpeedNoise-1", "SpeedNoise-16",
                  "MagGlitch-025", "MagGlitch-05", "MagGlitch-15", "Combined-stress"]
