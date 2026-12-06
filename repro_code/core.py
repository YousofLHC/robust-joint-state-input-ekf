"""
RJSI-EKF revision study: core simulation library.

Benchmark: planar robot, state x = [px, py, psi, v], dt = 0.1 s, turn rate 0.5 rad/s.
Model:   x_{k+1} = f(x_k) + G_k d_k + w_k,  G = [0,0,0,dt]^T,  d in m/s^2 (unknown input)
         y_k    = h(x_k) + v_k
Baseline: Q = diag(.01,.01,.01,.01),  R = diag(.25,.25,.01),  N = 1000 steps (100 s).

All filters share, within a trial, the same true trajectory, the same process and
measurement noise, and the same (possibly corrupted) measurement sequence, so that
paired statistical comparisons are exact.

Revision package for Ghalenoei & Sadoghi Yazdi, Asian Journal of Control.
"""
import numpy as np
import warnings

# ----------------------------- benchmark constants ----------------------------
DT = 0.1
OMEGA = 0.5
N_STEPS = 1000
T_END = N_STEPS * DT
V_NOM = 1.05   # baseline regulated speed (m/s)
KAPPA = 0.3    # first-order speed-regulation rate (1/s), known to plant AND filters

G4 = np.array([[0.0], [0.0], [0.0], [DT]])            # input distribution (4 x 1)
H_FULL = np.array([[1.0, 0, 0, 0],
                   [0, 1.0, 0, 0],
                   [0, 0, 0, 1.0]])
H_POS = np.array([[1.0, 0, 0, 0],
                  [0, 1.0, 0, 0]])
Q_BASE = np.diag([0.01, 0.01, 0.01, 0.01])
R_BASE = np.diag([0.25, 0.25, 0.01])

X0_TRUE = np.array([0.0, 0.0, 0.05, 1.05])
X0_EST = np.array([0.5, 0.5, 0.05, 1.05])
P0_X = np.diag([1.0, 1.0, 0.1, 0.1])
D0 = 0.0
PD0 = 1.0

EPS = 1e-10          # regularization in S
DELTA = 1.5          # pseudo-Huber threshold
# ALPHA_D_ORIG = 0.95


# ------------------------------- model functions -------------------------------
def f_fun(x):
    px, py, psi, v = x
    c, s = np.cos(psi), np.sin(psi)
    return np.array([px + v * c * DT,
                    py + v * s * DT,
                    psi + OMEGA * DT,
                    v - KAPPA * (v - V_NOM) * DT])


def F_jac(x):
    _, _, psi, v = x
    c, s = np.cos(psi), np.sin(psi)
    F = np.eye(4)
    F[0, 2] = -v * s * DT
    F[0, 3] = c * DT
    F[1, 2] = v * c * DT
    F[1, 3] = s * DT
    F[3, 3] = 1.0 - KAPPA * DT
    return F


def h_fun(x, pos_only=False):
    if pos_only:
        return np.array([x[0], x[1]])
    return np.array([x[0], x[1], x[3]])


def H_mat(pos_only=False):
    return H_POS if pos_only else H_FULL


# ------------------------------- input profiles --------------------------------
def d_step_arr():
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    d[(ts >= 10) & (ts < 30)] = 0.5
    d[(ts >= 30) & (ts < 50)] = -0.3
    return d


def d_sinusoid_arr():
    ts = np.arange(N_STEPS) * DT
    return 0.4 * np.sin(2 * np.pi * 0.1 * ts)


def d_exp_tanh_arr():
    ts = np.arange(N_STEPS) * DT
    return 0.5 * np.exp(-ts / 20.0) * np.tanh(ts - 30.0)


def d_chirp_arr():
    ts = np.arange(N_STEPS) * DT
    return 0.4 * np.sin(2 * np.pi * (0.05 + 0.25 * ts / 100.0) * ts)


def d_multi_step_arr():
    edges = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 1e9]
    levels = [0.0, 0.5, -0.3, 0.4, -0.2, 0.0]
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    for i in range(len(levels)):
        m = (ts >= edges[i]) & (ts < edges[i + 1])
        d[m] = levels[i]
    return d


def d_abrupt_arr():
    ts = np.arange(N_STEPS) * DT
    return np.where(ts < 50.0, 0.0, 0.6)


def d_pulse_arr():
    """Amplitude 0.5, period 20 s, on-time 6 s."""
    ts = np.arange(N_STEPS) * DT
    return np.where((ts % 20.0) < 6.0, 0.5, 0.0)


def d_random_walk_arr(seed=123):
    rng = np.random.default_rng(seed)
    inc = rng.normal(0.0, 0.02, size=N_STEPS)
    return np.clip(np.cumsum(inc), -0.6, 0.6)


# -------- profiles for the extended applicability-domain scenarios -------------
def d_large_multistep_arr():
    """Severe maneuvers: levels 0, 1.5, -1.0, 1.2, -0.8, 0 at 10/30/50/70/90 s."""
    edges = [0.0, 10.0, 30.0, 50.0, 70.0, 90.0, 1e9]
    levels = [0.0, 1.5, -1.0, 1.2, -0.8, 0.0]
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    for i in range(len(levels)):
        m = (ts >= edges[i]) & (ts < edges[i + 1])
        d[m] = levels[i]
    return d


def d_chirp_arr(amp=0.4):
    ts = np.arange(N_STEPS) * DT
    return amp * np.sin(2 * np.pi * (0.05 + 0.25 * ts / 100.0) * ts)


def d_sinusoid_arr(amp=0.4):
    ts = np.arange(N_STEPS) * DT
    return amp * np.sin(2 * np.pi * 0.1 * ts)


def d_ou_arr(seed=20260719, tau=2.0, sd=0.35):
    """Ornstein-Uhlenbeck input, correlation time tau, stationary sd."""
    rng = np.random.default_rng(seed)
    a = np.exp(-DT / tau)
    innov = sd * np.sqrt(max(1.0 - a * a, 0.0))
    d = np.zeros(N_STEPS)
    for k in range(1, N_STEPS):
        d[k] = a * d[k - 1] + innov * rng.normal()
    return d


def d_ramp_arr():
    """Slow drift: 0 -> 0.8 linearly over [10, 90) s (sensor-bias emulation)."""
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    m = (ts >= 10.0) & (ts < 90.0)
    d[m] = 0.01 * (ts[m] - 10.0)
    d[ts >= 90.0] = 0.8
    return d


def d_bias_fault_arr():
    """Escalating actuator fault: 0 -> 0.35 at t=20 s -> 0.70 at t=60 s."""
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    d[(ts >= 20.0) & (ts < 60.0)] = 0.35
    d[ts >= 60.0] = 0.70
    return d


def d_fast_sine_arr():
    ts = np.arange(N_STEPS) * DT
    return 0.8 * np.sin(2 * np.pi * 0.5 * ts)


def d_outage_arr():
    """0 -> 0.8 at t = 25 s, back to 0 at t = 55 s: a sustained maneuver spanning
    the complete measurement outage at [35, 45) s. With the speed-regulation term
    the speed stays bounded near 1.05 + 0.8/kappa = 3.7 m/s."""
    ts = np.arange(N_STEPS) * DT
    d = np.zeros(N_STEPS)
    d[(ts >= 25.0) & (ts < 55.0)] = 0.8
    return d


# fixed dropout / outage masks (deterministic, shared by all trials)
def _miss_veldrop50():
    rng = np.random.default_rng(777)
    m = np.zeros((N_STEPS, 3), dtype=bool)
    m[:, 2] = rng.random(N_STEPS) < 0.5
    return m


def _miss_decim5():
    m = np.ones((N_STEPS, 3), dtype=bool)
    m[::5] = False
    return m


def _miss_outage100():
    m = np.zeros((N_STEPS, 3), dtype=bool)
    m[350:450] = True          # t in [35, 45) s: complete 10-s outage
    return m


# scenario registry: name -> (input array, channel spec, description)
# channel spec: dict with optional keys:
#   pos_only=True           -> position-only measurements
#   r_speed=...             -> speed-channel measurement variance (matched in plant+filters)
#   outage=(t0,t1,var)      -> unannounced speed outage window [t0,t1), plant var only
#   gain_fn=array gamma_k   -> plant input gain gamma_k (filters assume 1)
def build_scenarios():
    scen = {}
    scen["Step"] = (d_step_arr(), {}, "3-level step: 0, .5, -.3, 0 at 10/30/50 s")
    scen["Sinusoid"] = (d_sinusoid_arr(), {}, "0.4 sin(2pi 0.1 t) m/s^2")
    scen["Exp-Tanh"] = (d_exp_tanh_arr(), {}, "0.5 e^{-t/20} tanh(t-30)")
    scen["RandomWalk"] = (d_random_walk_arr(), {}, "clipped RW, increments sd 0.02")
    scen["Chirp"] = (d_chirp_arr(), {}, "0.4 sin(2pi (0.05+0.25t/100) t)")
    scen["Multi-Step"] = (d_multi_step_arr(), {}, "levels 0,.5,-.3,.4,-.2,0 @ 10/30/50/70/90 s")
    scen["Abrupt"] = (d_abrupt_arr(), {}, "0 -> 0.6 m/s^2 at t = 50 s")
    scen["PulseTrain"] = (d_pulse_arr(), {}, "amplitude .5, period 20 s, on 6 s")
    scen["HighNoiseSpeed"] = (d_abrupt_arr(), {"r_speed": 4.0},
                              "Abrupt input; speed-channel R_vv = 4 (matched)")
    scen["SpeedOutage"] = (d_abrupt_arr(), {"outage": (40.0, 60.0, 1.0, True)},
                           "Abrupt input; announced speed outage [40,60) s: plant and "
                           "filters use R_vv = 1.0 (10x sd), filter knows")
    scen["SpeedDegrad"] = (d_abrupt_arr(), {"outage": (40.0, 60.0, 1.0, False)},
                           "Abrupt input; unannounced speed degradation [40,60) s: "
                           "plant R_vv = 1.0, filters assume baseline 0.01")
    scen["NoSpeed"] = (d_step_arr(), {"pos_only": True},
                       "Step input; position-only y (rank(HG)=0, rank(HFG)=1)")
    scen["GainMismatch"] = (d_sinusoid_arr(),
                            {"gain_fn": 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(N_STEPS) * DT / 40.0)},
                            "plant G_k = gamma_k G, gamma = 0.5+0.5 sin(2 pi t/40); filter assumes gamma=1")
    return scen


MAIN_SCENARIOS = ["Step", "Sinusoid", "Exp-Tanh", "RandomWalk", "Chirp",
                  "Multi-Step", "Abrupt", "PulseTrain", "HighNoiseSpeed",
                  "SpeedOutage", "SpeedDegrad", "NoSpeed", "GainMismatch"]


# ==================== extended applicability-domain scenarios ===================
# Scenario families probing the applicability domain of RJSI-EKF:
#   S = sensing degradation / weak observability of the input channel,
#   R = realistic (non-Gaussian, impulsive) measurement noise,
#   T = fault / drift estimation use cases.
# This expanded scenario set is exploratory; parameter values are defined below.
# The speed regulation keeps |v| < 6.5 m/s.
def build_new_scenarios():
    scen = {}
    # ---- S family: input not directly measured / channels degrade ----------
    scen["NoSpeed-Glitch"] = (d_multi_step_arr(), {"pos_only": True,
        "contamination": (0.02, 8.0)},
        "S+R: position-only (rank(HG)=0); 2% glitch outliers at 8 sigma; "
        "multi-step input")
    scen["RoughPos-Glitch"] = (d_multi_step_arr(), {"pos_only": True, "r_pos": 1.0,
        "contamination": (0.02, 8.0)},
        "S+R: position-only, sigma_pos = 1.0 m, 2% glitches (8 sigma); multi-step input")
    scen["VelDrop-Glitch"] = (d_multi_step_arr(), {"miss": _miss_veldrop50(),
        "contamination": (0.02, 8.0)},
        "S+R: speed packet loss Bernoulli(0.5) + 2% glitches; multi-step input")
    scen["MeasOutage"] = (d_outage_arr(), {"miss": _miss_outage100()},
        "S: complete measurement outage t in [35,45) s during a sustained "
        "0.8 m/s^2 maneuver (10 s prediction-only phase)")
    # ---- R family: impulsive measurement noise with full sensing ------------
    scen["HighNoise-Glitch"] = (d_abrupt_arr(), {"r_speed": 4.0,
        "contamination": (0.02, 8.0)},
        "R+S: R_vv = 4 speed channel (rank(HG) marginally satisfied); "
        "2% glitches at 8 sigma; abrupt input")
    scen["GlitchBurst"] = (d_multi_step_arr(),
        {"contam_bursts": ([25.0, 55.0, 85.0], 8, 12.0)},
        "R: glitch bursts, 8 consecutive samples at 12 sigma every 30 s; "
        "multi-step input")
    # ---- T family: fault / drift estimation use cases ------------------------
    scen["Bias-Fault"] = (d_bias_fault_arr(), {},
        "T: escalating actuator fault 0 -> 0.35 (t=20 s) -> 0.70 (t=60 s)")
    scen["Bias-Fault-Glitch"] = (d_bias_fault_arr(), {"contamination": (0.02, 8.0)},
        "T+R: escalating actuator fault + 2% glitches (8 sigma)")
    scen["Ramp-Drift"] = (d_ramp_arr(), {},
        "T: slow drift 0 -> 0.8 m/s^2 over [10,90) s (bias/inclination emulation)")
    return scen


NEW_SCENARIOS = ["NoSpeed-Glitch", "RoughPos-Glitch", "VelDrop-Glitch",
                 "MeasOutage", "HighNoise-Glitch", "GlitchBurst",
                 "Bias-Fault", "Bias-Fault-Glitch", "Ramp-Drift"]


# --------------------------------- plant ---------------------------------------
def simulate_plant(d_arr, seed, channel=None, contamination=None, speed_t_df=None):
    """Simulate the plant once per trial; all filters see the same data.

    contamination: None or (p, mult): per channel and step, probability p of an
                   additive impulse of magnitude mult*sigma with random sign.
    speed_t_df   : None or df: speed measurement noise ~ Student-t(df), variance-matched.

    Additional channel keys (scenario set 3):
      pos_t_df    : df: position-channel noise ~ Student-t(df), variance-matched
                    (heavy tails without discrete glitch impulses)
      miss        : (N,3) bool mask as before (per-trial masks allowed)
      All previous keys remain supported; default behaviour is unchanged.
    """
    channel = channel or {}
    if contamination is None:
        contamination = channel.get("contamination")
    if speed_t_df is None:
        speed_t_df = channel.get("speed_t_df")
    pos_only = channel.get("pos_only", False)
    pos_t_df = channel.get("pos_t_df")
    drag_c = channel.get("drag", 0.0)
    H = H_mat(pos_only)
    p = H.shape[0]
    R = np.diag([0.25, 0.25]) if pos_only else R_BASE.copy()
    if channel.get("r_pos") is not None and pos_only:
        R[0, 0] = R[1, 1] = channel["r_pos"]
    if channel.get("r_speed") is not None and not pos_only:
        R[2, 2] = channel["r_speed"]
    R_filt = R.copy()  # what filters are allowed to know (outage stays hidden)

    outage = channel.get("outage", None)
    gain_fn = channel.get("gain_fn", None)
    miss = channel.get("miss", None)
    if miss is not None:
        miss = np.asarray(miss)[:, :p]
    bursts = channel.get("contam_bursts", None)
    if bursts is not None:
        b_starts, b_len, b_mult = bursts
        burst_mask = np.zeros(N_STEPS, dtype=bool)
        for t0 in b_starts:
            burst_mask[int(t0 / DT):int(t0 / DT) + b_len] = True
    d_eff = np.asarray(d_arr, dtype=float).copy()
    if gain_fn is not None:
        d_eff = d_eff * np.asarray(gain_fn, dtype=float)
    d_phys = d_eff.copy()

    rng = np.random.default_rng(seed)
    x = X0_TRUE.copy()
    x_hist = np.zeros((N_STEPS + 1, 4))
    x_hist[0] = x
    y = np.zeros((N_STEPS, p))
    R_steps = np.zeros((N_STEPS, p, p))
    R_filt_steps = np.zeros((N_STEPS, p, p))
    tgrid = np.arange(N_STEPS) * DT

    for k in range(N_STEPS):
        x = f_fun(x)
        a_tot = d_eff[k]
        if drag_c > 0.0:
            a_drag = -drag_c * x[3] * abs(x[3])
            x[3] += a_drag * DT
            a_tot += a_drag
        x[3] += d_eff[k] * DT
        d_phys[k] = a_tot
        x = x + rng.multivariate_normal(np.zeros(4), Q_BASE)
        x_hist[k + 1] = x
        Rk = R.copy()
        Rk_f = R_filt.copy()
        if miss is not None:
            for i in range(p):
                if miss[k, i]:
                    Rk[i, i] = 1e10
                    Rk_f[i, i] = 1e10
        if outage is not None and not pos_only:
            t0, t1, ovar, announced = outage
            if t0 <= tgrid[k] < t1:
                Rk[2, 2] = ovar
                if announced:
                    Rk_f[2, 2] = ovar
        vnoise = rng.multivariate_normal(np.zeros(p), Rk)
        if speed_t_df is not None and not pos_only:
            df = speed_t_df
            sc = np.sqrt(Rk[2, 2] * (df - 2) / df)
            vnoise[2] = rng.standard_t(df) * sc
        if pos_t_df is not None:
            df = pos_t_df
            for i in range(min(2, p)):
                if Rk[i, i] < 1e8:      # skip missing-channel placeholder variance
                    sc = np.sqrt(Rk[i, i] * (df - 2) / df)
                    vnoise[i] = rng.standard_t(df) * sc
        yk = H @ x + vnoise
        if contamination is not None:
            pc, mult = contamination
            sig = np.sqrt(np.diag(Rk))
            hit = rng.random(p) < pc
            signs = rng.choice([-1.0, 1.0], size=p)
            yk = yk + hit * signs * mult * sig
        if bursts is not None and burst_mask[k]:
            sig = np.sqrt(np.diag(R))
            signs = rng.choice([-1.0, 1.0], size=p)
            yk = yk + signs * b_mult * sig
        y[k] = yk
        R_steps[k] = Rk
        R_filt_steps[k] = Rk_f

    return {"x_hist": x_hist, "y": y, "d_eff": d_eff, "d_phys": d_phys,
            "R": R_steps, "R_filters": R_filt_steps, "pos_only": pos_only}


# --------------------------------- metrics -------------------------------------
def position_rmse(x_hist, xhat_hist):
    """Original definition: sqrt( (1/N) sum_k [ (px-pxh)^2 + (py-pyh)^2 ] ), k=1..N."""
    err = x_hist[1:, :2] - xhat_hist[1:, :2]
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))


def velocity_rmse(x_hist, xhat_hist):
    """sqrt(mean over k=1..N of (v - vhat)^2) (body-frame speed channel)."""
    err = x_hist[1:, 3] - xhat_hist[1:, 3]
    return float(np.sqrt(np.mean(err ** 2)))


def _transition_aligned_input(d_true, dhat_hist):
    """Align the estimate after observing y_k with the input applied at transition k."""
    d_true = np.asarray(d_true, dtype=float)
    dhat_hist = np.asarray(dhat_hist, dtype=float)
    n = len(d_true)
    if d_true.ndim != 1 or dhat_hist.ndim != 1 or len(dhat_hist) < n + 1:
        raise ValueError("Input estimate history must contain the initial estimate and N updates")
    return d_true, dhat_hist[1:n + 1]


def input_rmse(d_eff, dhat_hist):
    """RMSE between d_k and its post-y_k estimate dhat_{k+1}, k=0..N-1."""
    d_eff, dhat = _transition_aligned_input(d_eff, dhat_hist)
    e = dhat - d_eff
    return float(np.sqrt(np.mean(e ** 2)))


def detection_delays(d_arr, dhat, thr=0.5, max_wait=400, reference=None):
    """For each input step, measure time to crossing from its transition time."""
    d, dd = _transition_aligned_input(d_arr, dhat)
    if reference is None:
        levels = d
    else:
        levels = np.asarray(reference, dtype=float)
        if levels.ndim != 1 or len(levels) < len(d):
            raise ValueError("Reference input must contain one value per transition")
    delays = []
    for k in range(1, len(d)):
        if d[k] != d[k - 1]:
            old, new = levels[k - 1], levels[k]
            if new == old:
                continue
            target = old + thr * (new - old)
            for kk in range(k, min(k + max_wait, len(d))):
                if (new >= old and dd[kk] >= target) or (new < old and dd[kk] <= target):
                    delays.append((kk - k + 1) * DT)
                    break
    return delays


def is_step_profile(d_arr):
    """Current step scenarios have at most ten transitions; smooth profiles do not."""
    return int(np.count_nonzero(np.diff(np.asarray(d_arr, dtype=float)))) <= 10


def expected_step_changes(d_arr):
    """Count commanded nonzero input transitions for detection-rate reporting."""
    return int(np.count_nonzero(np.diff(np.asarray(d_arr, dtype=float))))


def sinusoid_lag_amp(d_true, dhat, max_lag_samples=200):
    """Sample lag (positive = estimate lags truth) and amplitude ratio."""
    a, b = _transition_aligned_input(d_true, dhat)
    a = a - np.mean(a)
    b = b - np.mean(b)
    full = np.correlate(b, a, mode="full")
    lags_full = np.arange(-len(a) + 1, len(a))
    mask = np.abs(lags_full) <= max_lag_samples
    cc = full[mask]
    lf = lags_full[mask]
    lag = float(lf[np.argmax(cc)])
    amp = float(np.std(b) / (np.std(a) + 1e-12))
    return lag, amp


def input_coverage(d_true, dhat, Pd_series, z=1.96):
    """Coverage of the interval stored with each post-y_k input estimate."""
    d_true, dhat = _transition_aligned_input(d_true, dhat)
    Pd_series = np.asarray(Pd_series, dtype=float)
    if Pd_series.ndim != 1 or len(Pd_series) < len(d_true) + 1:
        raise ValueError("Input covariance history must contain the initial value and N updates")
    sd = np.sqrt(np.maximum(Pd_series[1:len(d_true) + 1], 1e-300))
    cover = np.mean(np.abs(dhat - d_true) <= z * sd)
    return float(cover)


# ================================ filters =======================================
def pseudo_hubel(nu, delta=DELTA):
    """Element-wise pseudo-Huber psi(nu) = nu / sqrt(1+(nu/delta)^2) and scale c."""
    c = np.sqrt(1.0 + (nu / delta) ** 2)
    return nu / c, c


def shape_innovation(nu, covariance, gamma=2.5, mode="componentwise"):
    """Return a bounded innovation and its exact diagonal/scalar representation."""
    nu = np.asarray(nu, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if gamma <= 0.0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and positive")
    if mode == "radial":
        whitened = np.linalg.solve(np.linalg.cholesky(covariance), nu)
        normalized_norm = float(np.linalg.norm(whitened))
        weight = 1.0 / np.sqrt(1.0 + (normalized_norm / gamma) ** 2)
        return weight * nu, weight * np.eye(len(nu))
    if mode == "componentwise":
        sigma = np.sqrt(np.clip(np.diag(covariance), 1e-12, None))
        scale = np.sqrt(1.0 + (nu / (gamma * sigma)) ** 2)
        return nu / scale, np.diag(1.0 / scale)
    raise ValueError(f"Unknown robust innovation mode: {mode}")


class BaseFilter:
    """Common shell: records xhat_hist, audits PSD of covariances each step."""
    name = "base"
    estimates_input = False

    def __init__(self, pos_only=False):
        self.pos_only = pos_only
        self.p = 2 if pos_only else 3
        self.min_eig = np.inf
        self.npsd_fail = 0
        self.completed_steps = 0
        self.chol_failure = False
        self.condition_warning = False
        self.max_condition_number = 0.0
        self.warning_log = []

    def _run_steps(self, data):
        y, Rs = data["y"], data["R_filters"]
        self.min_eig = np.inf
        self.npsd_fail = 0
        self.completed_steps = 0
        self.chol_failure = False
        self.condition_warning = False
        self.max_condition_number = 0.0
        self.warning_log = []
        for k in range(N_STEPS):
            self.step(k, y[k], Rs[k])
            self.completed_steps = k + 1

    def record_warning(self, message):
        if message not in self.warning_log:
            self.warning_log.append(message)

    def record_cholesky_fallback(self, message):
        self.chol_failure = True
        self.record_warning(message)

    def check_condition(self, matrix, step, label="innovation covariance"):
        try:
            condition_number = float(np.linalg.cond(matrix))
        except (np.linalg.LinAlgError, ValueError):
            condition_number = np.inf
        self.max_condition_number = max(
            self.max_condition_number, condition_number
        )
        if not np.isfinite(condition_number) or condition_number > 1e12:
            self.condition_warning = True
            self.record_warning(
                f"{label} condition number {condition_number:.6g} at step {step}"
            )

    def audit(self, P):
        ev = np.linalg.eigvalsh(0.5 * (P + P.T))
        self.min_eig = min(self.min_eig, float(np.min(ev)))
        if np.min(ev) < -1e-10:
            self.npsd_fail += 1


def run_filter_with_status(filter_instance, data):
    """Run one filter and preserve exceptions and numerical-failure diagnostics."""
    error = None
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        try:
            result = filter_instance.run(data)
        except Exception as exc:
            error = exc
            result = {
                "xhat": getattr(filter_instance, "xh", None),
                "dhat": (getattr(filter_instance, "dh", None)
                         if filter_instance.estimates_input else None),
                "Pd": getattr(filter_instance, "Pdh", None),
                "min_eig": getattr(filter_instance, "min_eig", np.nan),
                "npsd_fail": getattr(filter_instance, "npsd_fail", 0),
            }

    xhat = result.get("xhat")
    dhat = result.get("dhat")
    nonfinite_state = bool(xhat is not None and not np.isfinite(xhat).all())
    nonfinite_input = bool(dhat is not None and not np.isfinite(dhat).all())
    diverged = nonfinite_state or nonfinite_input
    completed = (error is None
                 and filter_instance.completed_steps == N_STEPS
                 and not diverged)
    psd_violation = bool(getattr(filter_instance, "npsd_fail", 0))
    warning_messages = list(getattr(filter_instance, "warning_log", []))
    warning_messages.extend(
        f"{item.category.__name__}: {item.message}" for item in caught_warnings
    )
    warning_log = "; ".join(dict.fromkeys(warning_messages))
    exception_message = str(error) if error is not None else ""
    chol_failure = bool(getattr(filter_instance, "chol_failure", False) or
        error is not None
        and (
            isinstance(error, np.linalg.LinAlgError)
            or "cholesky" in exception_message.casefold()
            or "downdate" in exception_message.casefold()
        )
    )
    condition_warning = bool(getattr(filter_instance, "condition_warning", False) or any(
        "condition" in str(item.message).casefold() for item in caught_warnings
    ))
    failure_step = None
    if error is not None:
        failure_step = filter_instance.completed_steps
    elif diverged:
        bad_rows = []
        if nonfinite_state:
            bad_rows.extend(
                np.flatnonzero(~np.isfinite(xhat).all(axis=1)).tolist()
            )
        if nonfinite_input:
            bad_rows.extend(np.flatnonzero(~np.isfinite(dhat)).tolist())
        failure_step = max(0, min(bad_rows) - 1)

    if error is not None:
        status = "exception"
    elif diverged:
        status = "diverged"
    elif not completed:
        status = "incomplete"
    elif psd_violation:
        status = "completed_with_psd_violation"
    else:
        status = "completed"

    diagnostics = {
        "status": status,
        "completed": completed,
        "diverged": diverged,
        "failure_step": failure_step,
        "exception_type": type(error).__name__ if error is not None else "",
        "exception_message": exception_message,
        "nonfinite_state": nonfinite_state,
        "nonfinite_input": nonfinite_input,
        "chol_failure": chol_failure,
        "psd_violation": psd_violation,
        "condition_warning": condition_warning,
        "max_condition_number": getattr(
            filter_instance, "max_condition_number", np.nan
        ),
        "warning_log": warning_log,
        "completed_steps": filter_instance.completed_steps,
        "usable": completed,
    }
    return result, diagnostics


def trajectory_for_output(result, diagnostics):
    """Keep completed samples and mark uncomputed samples as missing."""
    trajectory = {}
    first_missing = int(diagnostics["completed_steps"]) + 1
    for key in ("xhat", "dhat", "Pd"):
        values = result.get(key)
        if values is None:
            trajectory[key] = None
            continue
        values = np.asarray(values).copy()
        if not diagnostics["usable"]:
            values[first_missing:] = np.nan
        trajectory[key] = values
    return trajectory


class RJSIEKF(BaseFilter):
    """Proposed RJSI-EKF: joint augmented-state recursion with
    Bayesian input gain K^d = P^{xd,-T} H^T S^{-1} (well-posed without the rank
    condition), scale-equivariant normalized pseudo-Huber shaping
    psi_i(e) = e / sqrt(1 + (e / (gamma*sqrt(S_ii)))^2) with the exact
    representation psi = D nu and a D-consistent joint Joseph update (PSD by
    construction), and the damped incremental input update
    d+ = d^- + beta K^d psi(nu).

    Ablation switches: robust, beta, use_cross, pd_in_pred, use_input.
    Setting pd_in_pred=False disables the full input-covariance pathway,
    including Pxd prediction and the resulting input gain, not only G Pd G'.
    Optional adaptive_beta mode uses a signed two-sided CUSUM of standardized
    input increments to select a temporary beta in [beta, beta_max].
    """
    name = "RJSI-EKF"
    estimates_input = True

    def __init__(self, pos_only=False, Qd=0.05, beta=0.5, robust=True,
                 use_cross=True, pd_in_pred=True, use_input=True, gamma=2.5,
                 robust_mode="componentwise", adaptive_beta=False,
                 beta_max=0.7, cusum_reference=1.5, cusum_threshold=4.0,
                 adaptive_hold_steps=1):
        super().__init__(pos_only)
        self.Qd = float(Qd)
        self.beta = float(beta)
        self.robust = robust
        self.use_cross = use_cross
        self.pd_in_pred = pd_in_pred
        self.use_input = use_input
        self.gamma = gamma
        if robust_mode not in ("componentwise", "radial"):
            raise ValueError(f"Unknown robust innovation mode: {robust_mode}")
        self.robust_mode = robust_mode
        if (not 0.0 <= beta <= 1.0
                or not 0.0 <= beta_max <= 1.0
                or (adaptive_beta and beta > beta_max)):
            raise ValueError(
                "Require 0 <= beta <= 1 and, when adaptive, beta <= beta_max <= 1"
            )
        if cusum_reference < 0.0 or cusum_threshold <= 0.0:
            raise ValueError("CUSUM reference must be nonnegative and threshold positive")
        if int(adaptive_hold_steps) != adaptive_hold_steps or adaptive_hold_steps < 1:
            raise ValueError("Adaptive beta hold duration must be a positive integer")
        self.adaptive_beta = bool(adaptive_beta)
        self.beta_max = float(beta_max)
        self.cusum_reference = float(cusum_reference)
        self.cusum_threshold = float(cusum_threshold)
        self.adaptive_hold_steps = int(adaptive_hold_steps)
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.d = D0
        self.Pd = PD0
        self.Pxd = np.zeros(4)
        self.input_change_score = 0.0
        self.input_change_score_positive = 0.0
        self.input_change_score_negative = 0.0
        self.beta_hold_remaining = 0
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.dh = np.zeros(N_STEPS + 1)
        self.Pdh = np.zeros(N_STEPS + 1)
        self.beta_hist = np.full(N_STEPS + 1, self.beta)
        self.cusum_hist = np.zeros(N_STEPS + 1)
        self.xh[0] = self.x
        self.dh[0] = self.d
        self.Pdh[0] = self.Pd

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        G = G4[:, 0]

        # --- prediction (augmented, with input uncertainty)
        F = F_jac(self.x)
        x_pred = f_fun(self.x) + (G * self.d if self.use_input else 0.0)
        Pxm = F @ self.P @ F.T + Q_BASE
        Pxdm = np.zeros(4)
        if self.use_input and self.pd_in_pred:
            if self.use_cross:
                Pxm = Pxm + np.outer(F @ self.Pxd, G) + np.outer(G, F @ self.Pxd)
                Pxdm = F @ self.Pxd + G * self.Pd
            else:
                Pxdm = G * self.Pd               # direct term only (ablation)
            Pxm[3, 3] += (G[3] ** 2) * self.Pd
        Pdm = self.Pd + self.Qd

        # --- innovation, gains
        nu = yk - H @ x_pred
        S = H @ Pxm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        Kx = np.linalg.solve(S, H @ Pxm).T
        Kd = np.linalg.solve(S, H @ Pxdm)

        # --- robust shaping (scale-equivariant normalized pseudo-Huber)
        if self.robust:
            psi, Dm = shape_innovation(
                nu, S, gamma=self.gamma, mode=self.robust_mode
            )
        else:
            psi = nu
            Dm = np.eye(self.p)

        beta_applied = self.beta
        change_detected = False
        if self.adaptive_beta and self.use_input:
            input_innovation_sd = np.sqrt(
                max(float(Kd @ S @ Kd), 1e-12)
            )
            normalized_input_increment = float(Kd @ psi) / input_innovation_sd
            self.input_change_score_positive = max(
                0.0,
                self.input_change_score_positive
                + normalized_input_increment
                - self.cusum_reference,
            )
            self.input_change_score_negative = max(
                0.0,
                self.input_change_score_negative
                - normalized_input_increment
                - self.cusum_reference,
            )
            self.input_change_score = max(
                self.input_change_score_positive,
                self.input_change_score_negative,
            )
            if self.input_change_score >= self.cusum_threshold:
                change_detected = True
                self.input_change_score_positive = 0.0
                self.input_change_score_negative = 0.0
                self.input_change_score = 0.0
                self.beta_hold_remaining = max(
                    self.beta_hold_remaining, self.adaptive_hold_steps - 1
                )
                beta_applied = self.beta_max
        if self.adaptive_beta and self.use_input and self.beta_hold_remaining > 0:
            beta_applied = self.beta_max
            if not change_detected:
                self.beta_hold_remaining -= 1

        # --- mean updates
        x_new = x_pred + Kx @ psi
        if self.use_input:
            d_new = self.d + beta_applied * (Kd @ psi)
        else:
            d_new = self.d

        # --- D-consistent joint Joseph update (gain actually applied to the mean)
        Kbar = np.zeros((5, self.p))
        Kbar[:4, :] = Kx
        Kbar[4, :] = beta_applied * Kd if self.use_input else 0.0
        C = Kbar @ Dm
        Hbar = np.zeros((self.p, 5))
        Hbar[:, :4] = H
        Pam = np.zeros((5, 5))
        Pam[:4, :4] = Pxm
        Pam[:4, 4] = Pxdm
        Pam[4, :4] = Pxdm
        Pam[4, 4] = Pdm
        A = np.eye(5) - C @ Hbar
        Pam_post = A @ Pam @ A.T + C @ R @ C.T
        self.audit(Pam_post)
        if self.use_input:
            self.P = Pam_post[:4, :4].copy()
            self.Pxd = Pam_post[:4, 4].copy() if self.use_cross else np.zeros(4)
            self.Pd = float(Pam_post[4, 4])
        else:
            self.P = Pam_post[:4, :4].copy()

        self.x = x_new
        self.d = d_new
        self.xh[k + 1] = self.x
        self.dh[k + 1] = self.d
        self.Pdh[k + 1] = self.Pd
        self.beta_hist[k + 1] = beta_applied
        self.cusum_hist[k + 1] = self.input_change_score

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": self.dh, "Pd": self.Pdh,
                "beta": self.beta_hist, "cusum": self.cusum_hist,
                "min_eig": self.min_eig, "npsd_fail": self.npsd_fail}


# class DisabledLegacyFilter(BaseFilter):
#     """Disabled legacy implementation retained for audit only; not used in
#     any reported comparison or figure.
#     """
#     name = "DISABLED"
#     estimates_input = True
#
#     def __init__(self, pos_only=False, alpha_d=ALPHA_D_ORIG, delta=DELTA):
#         super().__init__(pos_only)
#         self.alpha_d = alpha_d
#         self.delta = delta
#         self.reset()
#
#     def reset(self):
#         self.x = X0_EST.copy()
#         self.P = P0_X.copy()
#         self.d = D0
#         self.Pd = PD0
#         self.Pxd = np.zeros(4)
#         self.H = H_mat(self.pos_only)
#         self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
#         self.xh = np.zeros((N_STEPS + 1, 4))
#         self.dh = np.zeros(N_STEPS + 1)
#         self.Pdh = np.zeros(N_STEPS + 1)
#         self.xh[0] = self.x
#         self.dh[0] = self.d
#
#     def step(self, k, yk, Rk=None):
#         R = self.R if Rk is None else Rk
#         H = self.H
#         G = G4[:, 0]
#
#         F = F_jac(self.x)
#         x_pred = f_fun(self.x) + G * self.d
#         Pxm = F @ self.P @ F.T + np.outer(F @ self.Pxd, G) + np.outer(G, F @ self.Pxd) \
#             + np.outer(G, G) * self.Pd + Q_BASE
#         Pxdm = F @ self.Pxd + G * self.Pd
#         Pdm = self.Pd                       # superseded eq. (12): P^{d,-} = P^{d}
#
#         nu = yk - H @ x_pred
#         S = H @ Pxm @ H.T + R + EPS * np.eye(self.p)
#         Sinv = np.linalg.inv(S)
#         Kx = Pxm @ H.T @ Sinv
#         g = H @ G
#         denom = g @ Sinv @ g                # g^T S^{-1} g
#         if denom > 1e-14:
#             Mk = (Sinv @ g) / denom
#         else:
#             Mk = np.zeros(self.p)
#         psi, _ = pseudo_hubel(nu, self.delta)
#
#         x_new = x_pred + Kx @ psi
#         d_raw = Mk @ psi
#         d_new = self.alpha_d * self.d + (1 - self.alpha_d) * d_raw
#
#         IKH = np.eye(4) - Kx @ H
#         self.P = IKH @ Pxm @ IKH.T + Kx @ R @ Kx.T
#         self.Pxd = IKH @ Pxdm
#         Pd_post = Pdm - (Pdm * denom) * Pdm     # superseded eq. (21)
#         if Pd_post < 0:
#             self.npsd_fail += 1
#         self.Pd = float(Pd_post)
#
#         self.x = x_new
#         self.d = d_new
#         self.xh[k + 1] = self.x
#         self.dh[k + 1] = self.d
#         self.Pdh[k + 1] = self.Pd
#
#     def run(self, data):
#         y, Rs = data["y"], data["R_filters"]
#         self.reset()
#         for k in range(N_STEPS):
#             self.step(k, y[k], Rs[k])
#         return {"xhat": self.xh, "dhat": self.dh, "Pd": self.Pdh,
#                 "min_eig": self.min_eig, "npsd_fail": self.npsd_fail}
#
#
class EKF(BaseFilter):
    name = "EKF"
    estimates_input = False

    def __init__(self, pos_only=False):
        super().__init__(pos_only)
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.xh[0] = self.x

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        F = F_jac(self.x)
        x_pred = f_fun(self.x)
        Pm = F @ self.P @ F.T + Q_BASE
        nu = yk - H @ x_pred
        S = H @ Pm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        K = Pm @ H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ nu
        IKH = np.eye(4) - K @ H
        self.P = IKH @ Pm @ IKH.T + K @ R @ K.T
        self.audit(self.P)
        self.xh[k + 1] = self.x

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": None, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


class HuberEKF(BaseFilter):
    """Pseudo-Huber EKF with the identical robustification machinery as the
    proposed filter (scale-equivariant normalized shaping, D-consistent Joseph),
    but no input reconstruction. Controlled comparison."""
    name = "Huber-EKF"
    estimates_input = False

    def __init__(self, pos_only=False, gamma=2.5):
        super().__init__(pos_only)
        self.gamma = gamma
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.xh[0] = self.x

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        F = F_jac(self.x)
        x_pred = f_fun(self.x)
        Pm = F @ self.P @ F.T + Q_BASE
        nu = yk - H @ x_pred
        S = H @ Pm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        K = Pm @ H.T @ np.linalg.inv(S)
        sig = np.sqrt(np.clip(np.diag(S), 1e-12, None))
        c = np.sqrt(1.0 + (nu / (self.gamma * sig)) ** 2)
        psi = nu / c
        Dm = np.diag(1.0 / c)
        self.x = x_pred + K @ psi
        C = K @ Dm
        A = np.eye(4) - C @ H
        self.P = A @ Pm @ A.T + C @ R @ C.T
        self.audit(self.P)
        self.xh[k + 1] = self.x

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": None, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


class AEKFAug(BaseFilter):
    """Augmented-state EKF with random-walk input (no robustification, no damping):
    plain Bayesian gains, standard joint Joseph update."""
    name = "AEKF-AUG"
    estimates_input = True

    def __init__(self, pos_only=False, Qd=0.05):
        super().__init__(pos_only)
        self.Qd = float(Qd)
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.d = D0
        self.Pd = PD0
        self.Pxd = np.zeros(4)
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.dh = np.zeros(N_STEPS + 1)
        self.Pdh = np.zeros(N_STEPS + 1)
        self.xh[0] = self.x
        self.dh[0] = self.d
        self.Pdh[0] = self.Pd

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        G = G4[:, 0]
        F = F_jac(self.x)
        x_pred = f_fun(self.x) + G * self.d
        Pxm = F @ self.P @ F.T + np.outer(F @ self.Pxd, G) + np.outer(G, F @ self.Pxd) \
            + np.outer(G, G) * self.Pd + Q_BASE
        Pxdm = F @ self.Pxd + G * self.Pd
        Pdm = self.Pd + self.Qd
        nu = yk - H @ x_pred
        S = H @ Pxm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        Sinv = np.linalg.inv(S)
        Kx = Pxm @ H.T @ Sinv
        Kd = Pxdm @ H.T @ Sinv
        x_new = x_pred + Kx @ nu
        d_new = self.d + Kd @ nu
        Kbar = np.zeros((5, self.p))
        Kbar[:4, :] = Kx
        Kbar[4, :] = Kd
        Hbar = np.zeros((self.p, 5))
        Hbar[:, :4] = H
        Pam = np.zeros((5, 5))
        Pam[:4, :4] = Pxm
        Pam[:4, 4] = Pxdm
        Pam[4, :4] = Pxdm
        Pam[4, 4] = Pdm
        A = np.eye(5) - Kbar @ Hbar
        Pam_post = A @ Pam @ A.T + Kbar @ R @ Kbar.T
        self.audit(Pam_post)
        self.P = Pam_post[:4, :4].copy()
        self.Pxd = Pam_post[:4, 4].copy()
        self.Pd = float(Pam_post[4, 4])
        self.x = x_new
        self.d = d_new
        self.xh[k + 1] = self.x
        self.dh[k + 1] = self.d
        self.Pdh[k + 1] = self.Pd

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": self.dh, "Pd": self.Pdh,
                "min_eig": self.min_eig, "npsd_fail": self.npsd_fail}


class TSUMV(BaseFilter):
    """Two-stage unbiased minimum-variance filter, nonlinear adaptation
    (Hsieh-style two-stage): first stage runs with the input-compensated
    prediction x*^- = f(x*) + G d_hat and the full augmented (remnant) prior;
    second stage estimates the input from the stage-1 innovation with the
    prior-free MVU (GLS) gain M = (g' S*^-1 g)^{-1} g' S*^-1, applied
    incrementally (the compensated innovation
    carries the input error). Decoupled stage gains, joint Joseph update.
    """
    name = "TS-UMV"
    estimates_input = True

    def __init__(self, pos_only=False, Qd=0.05, reg=1e-10):
        super().__init__(pos_only)
        self.Qd = float(Qd)
        self.reg = reg
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.d = D0
        self.Pd = PD0
        self.Pxd = np.zeros(4)
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.dh = np.zeros(N_STEPS + 1)
        self.xh[0] = self.x
        self.dh[0] = self.d

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        G = G4[:, 0]
        F = F_jac(self.x)
        # stage 1: input-compensated prediction with augmented (remnant) prior
        x_pred = f_fun(self.x) + G * self.d
        Pxm = F @ self.P @ F.T + np.outer(F @ self.Pxd, G) + np.outer(G, F @ self.Pxd) \
            + np.outer(G, G) * self.Pd + Q_BASE
        Pxdm = F @ self.Pxd + G * self.Pd
        Pdm = self.Pd + self.Qd
        nu = yk - H @ x_pred
        Sstar = H @ Pxm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(Sstar, k, "stage-1 innovation covariance")
        Sinv = np.linalg.inv(Sstar)
        Kstar = Pxm @ H.T @ Sinv          # stage-1 state gain (Bayesian)
        g = H @ G
        a_star = g @ Sinv @ g
        # stage 2: prior-free MVU (GLS) input gain on the same covariance
        if a_star > self.reg:
            Mk = (Sinv @ g) / a_star
        else:
            Mk = np.zeros(self.p)         # rank(HG) < m: undefined, frozen
        x_new = x_pred + Kstar @ nu
        d_new = self.d + Mk @ nu
        Kbar = np.zeros((5, self.p))
        Kbar[:4, :] = Kstar
        Kbar[4, :] = Mk
        Hbar = np.zeros((self.p, 5))
        Hbar[:, :4] = H
        Pam = np.zeros((5, 5))
        Pam[:4, :4] = Pxm
        Pam[:4, 4] = Pxdm
        Pam[4, :4] = Pxdm
        Pam[4, 4] = Pdm
        A = np.eye(5) - Kbar @ Hbar
        Pam_post = A @ Pam @ A.T + Kbar @ R @ Kbar.T
        self.audit(Pam_post)
        self.P = Pam_post[:4, :4].copy()
        self.Pxd = Pam_post[:4, 4].copy()
        self.Pd = float(Pam_post[4, 4])
        self.x = x_new
        self.d = d_new
        self.xh[k + 1] = self.x
        self.dh[k + 1] = self.d

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": self.dh, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


class MUIEKF(BaseFilter):
    """Unknown-input EKF in the style of Meyer et al. (adaptation): prior-free MVU
    input gain from the full innovation covariance S (including input-uncertainty
    contributions), incremental input update, composite state gain, joint Joseph."""
    name = "M-UIEKF"
    estimates_input = True

    def __init__(self, pos_only=False, Qd=0.05, reg=1e-10):
        super().__init__(pos_only)
        self.Qd = float(Qd)
        self.reg = reg
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.d = D0
        self.Pd = PD0
        self.Pxd = np.zeros(4)
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.dh = np.zeros(N_STEPS + 1)
        self.xh[0] = self.x
        self.dh[0] = self.d

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        G = G4[:, 0]
        F = F_jac(self.x)
        # prediction compensated by the previous input estimate (Meyer-style)
        x_pred = f_fun(self.x) + G * self.d
        Pxm = F @ self.P @ F.T + np.outer(F @ self.Pxd, G) + np.outer(G, F @ self.Pxd) \
            + np.outer(G, G) * self.Pd + Q_BASE
        Pxdm = F @ self.Pxd + G * self.Pd
        Pdm = self.Pd + self.Qd
        nu = yk - H @ x_pred
        S = H @ Pxm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        Sinv = np.linalg.inv(S)
        Kx = Pxm @ H.T @ Sinv
        # prior-free (regularized) MVU gain from the input-free innovation covariance S_x
        Sx = H @ (Pxm - np.outer(G, G) * self.Pd) @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(Sx, k, "input-free innovation covariance")
        Sxinv = np.linalg.inv(Sx)
        g = H @ G
        a_star = g @ Sxinv @ g
        reg_term = 1.0 / max(Pdm_reg, 1e-12) if (Pdm_reg := (self.Pd + self.Qd)) > 0 else 0.0
        denom = a_star + reg_term
        Mk = (Sxinv @ g) / denom if denom > 0 else np.zeros(self.p)
        x_new = x_pred + Kx @ nu          # Bayesian state gain
        d_new = self.d + Mk @ nu         # INCREMENTAL: innovation carries the input ERROR
        Kbar = np.zeros((5, self.p))
        Kbar[:4, :] = Kx
        Kbar[4, :] = Mk
        Hbar = np.zeros((self.p, 5))
        Hbar[:, :4] = H
        Pam = np.zeros((5, 5))
        Pam[:4, :4] = Pxm
        Pam[:4, 4] = Pxdm
        Pam[4, :4] = Pxdm
        Pam[4, 4] = Pdm
        A = np.eye(5) - Kbar @ Hbar
        Pam_post = A @ Pam @ A.T + Kbar @ R @ Kbar.T
        self.audit(Pam_post)
        self.P = Pam_post[:4, :4].copy()
        self.Pxd = Pam_post[:4, 4].copy()
        self.Pd = float(Pam_post[4, 4])
        self.x = x_new
        self.d = d_new
        self.xh[k + 1] = self.x
        self.dh[k + 1] = self.d

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": self.dh, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


class MCEKF(BaseFilter):
    """Maximum-correntropy EKF (fixed kernel width sigma_mcc): weighted innovation
    update x+ = x- + K diag(w) nu, w_i = exp(-nu_i^2/(2 sigma^2))."""
    name = "MCEKF"
    estimates_input = False

    def __init__(self, pos_only=False, sigma_mcc=1.0):
        super().__init__(pos_only)
        self.sigma_mcc = sigma_mcc
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.xh[0] = self.x

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        F = F_jac(self.x)
        x_pred = f_fun(self.x)
        Pm = F @ self.P @ F.T + Q_BASE
        nu = yk - H @ x_pred
        S = H @ Pm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        K = Pm @ H.T @ np.linalg.inv(S)
        w = np.exp(-(nu ** 2) / (2 * self.sigma_mcc ** 2))
        self.x = x_pred + K @ (w * nu)
        IKH = np.eye(4) - K @ H
        self.P = IKH @ Pm @ IKH.T + K @ R @ K.T
        self.audit(self.P)
        self.xh[k + 1] = self.x

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": None, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


# --------------------------------- UKF family ----------------------------------
def _safe_cholesky(P, diagnostics=None, label="covariance"):
    """Cholesky with escalating diagonal jitter; robust to loss of PSD at large
    covariance scales (long prediction-only stretches). Falls back to the
    closest PSD reconstruction via eigendecomposition if needed."""
    n = P.shape[0]
    A = 0.5 * (P + P.T)
    for jit in (0.0, 1e-12, 1e-9, 1e-6, 1e-4, 1e-2):
        try:
            factor = np.linalg.cholesky(
                A + jit * np.trace(A) / n * np.eye(n)
                + 1e-300 * np.eye(n)
            )
            if jit and diagnostics is not None:
                diagnostics.record_cholesky_fallback(
                    f"{label} Cholesky required relative jitter {jit:g}"
                )
            return factor
        except np.linalg.LinAlgError:
            continue
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, np.maximum(w.max(), 0.0) * 1e-12 + 1e-300)
    if diagnostics is not None:
        diagnostics.record_cholesky_fallback(
            f"{label} Cholesky required eigenvalue projection"
        )
    return np.linalg.cholesky(V @ np.diag(w) @ V.T)


class UKF(BaseFilter):
    """Merwe scaled sigma-point UKF (alpha=.1, beta=2, kappa=0). No input model.
    Joseph-form measurement update for numerical PSD robustness."""
    name = "UKF"
    estimates_input = False

    def __init__(self, pos_only=False, alpha=0.1, beta=2.0, kappa=0.0):
        super().__init__(pos_only)
        self.alpha, self.beta, self.kappa = alpha, beta, kappa
        n = 4
        lam = alpha ** 2 * (n + kappa) - n
        self.lam = lam
        self.Wm = np.zeros(2 * n + 1)
        self.Wc = np.zeros(2 * n + 1)
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = self.Wm[0] + 1 - alpha ** 2 - beta
        self.Wm[1:] = 1.0 / (2 * (n + lam))
        self.Wc[1:] = self.Wm[1:]
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.P = P0_X.copy()
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.xh[0] = self.x

    def _sigmas(self, x, P):
        n = 4
        S = _safe_cholesky(P, self, "UKF state covariance")
        c = np.sqrt(n + self.lam)
        pts = np.zeros((2 * n + 1, n))
        pts[0] = x
        for i in range(n):
            pts[1 + i] = x + c * S[:, i]
            pts[1 + n + i] = x - c * S[:, i]
        return pts

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        pts = self._sigmas(self.x, self.P)
        Xp = np.array([f_fun(p) for p in pts])
        xm = self.Wm @ Xp
        dX = Xp - xm
        Pm = dX.T @ (self.Wc[:, None] * dX) + Q_BASE
        Pm = 0.5 * (Pm + Pm.T)
        nu = yk - H @ xm
        S = H @ Pm @ H.T + R + EPS * np.eye(self.p)
        Sinv = np.linalg.inv(S)
        K = Pm @ H.T @ Sinv
        self.x = xm + K @ nu
        IKH = np.eye(4) - K @ H
        self.P = IKH @ Pm @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.audit(self.P)
        self.xh[k + 1] = self.x

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": None, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


def cholupdate(S, x, sign=1.0):
    """Rank-1 Cholesky update (sign=+1) / downdate (sign=-1) of lower-triangular S."""
    S = S.copy()
    x = np.asarray(x, dtype=float).copy()
    n = S.shape[0]
    for i in range(n):
        r2 = S[i, i] ** 2 + sign * x[i] ** 2
        if r2 <= 0:
            raise ValueError("downdate not positive")
        r = np.sqrt(r2)
        c = r / S[i, i]
        s = x[i] / S[i, i]
        if i < n - 1:
            column = S[i + 1:, i].copy()
            tail = x[i + 1:].copy()
            S[i + 1:, i] = (column + sign * s * tail) / c
            x[i + 1:] = c * tail - s * S[i + 1:, i]
        S[i, i] = r
    return S


class SRUKF(BaseFilter):
    """Square-root UKF (van der Merwe): QR-based prediction, rank-1 Cholesky
    downdates in the measurement update. A genuine square-root implementation."""
    name = "SR-UKF"
    estimates_input = False

    def __init__(self, pos_only=False, alpha=0.1, beta=2.0, kappa=0.0):
        super().__init__(pos_only)
        self.alpha, self.beta, self.kappa = alpha, beta, kappa
        n = 4
        lam = alpha ** 2 * (n + kappa) - n
        self.lam = lam
        self.Wm = np.zeros(2 * n + 1)
        self.Wc = np.zeros(2 * n + 1)
        self.Wm[0] = lam / (n + lam)
        self.Wc[0] = self.Wm[0] + 1 - alpha ** 2 - beta
        self.Wm[1:] = 1.0 / (2 * (n + lam))
        self.Wc[1:] = self.Wm[1:]
        self.reset()

    def reset(self):
        self.x = X0_EST.copy()
        self.Sx = np.linalg.cholesky(P0_X + 1e-12 * np.eye(4))
        self.H = H_mat(self.pos_only)
        self.R = np.diag([0.25, 0.25]) if self.pos_only else R_BASE.copy()
        self.xh = np.zeros((N_STEPS + 1, 4))
        self.xh[0] = self.x

    def _points(self):
        n = 4
        c = np.sqrt(n + self.lam)
        pts = np.zeros((2 * n + 1, n))
        pts[0] = self.x
        for i in range(n):
            pts[1 + i] = self.x + c * self.Sx[:, i]
            pts[1 + n + i] = self.x - c * self.Sx[:, i]
        return pts

    def step(self, k, yk, Rk=None):
        R = self.R if Rk is None else Rk
        H = self.H
        n = 4
        pts = self._points()
        Xp = np.array([f_fun(p) for p in pts])
        xm = self.Wm @ Xp
        dX = Xp[1:] - xm
        Wsqrt = np.sqrt(np.maximum(self.Wc[1:], 0.0))
        Dmat = dX.T * Wsqrt                     # n x 2n
        Sq = np.linalg.cholesky(Q_BASE + 1e-12 * np.eye(n))
        B = np.hstack([Dmat, Sq])                # n x 3n
        Rt = np.linalg.qr(B.T, mode="r")         # n x n upper triangular
        # fix QR sign ambiguity so that S = R^T is a valid Cholesky factor
        neg = np.diag(Rt) < 0
        if np.any(neg):
            Rt[neg, :] = -Rt[neg, :]
        Sm = Rt.T
        # central point with (possibly negative) weight Wc[0]: rank-1 update
        w0 = self.Wc[0]
        u0 = np.sqrt(abs(w0)) * (Xp[0] - xm)
        try:
            Sm = cholupdate(Sm, u0, 1.0 if w0 >= 0 else -1.0)
        except (np.linalg.LinAlgError, ValueError):
            self.record_cholesky_fallback(
                f"SR-UKF central sigma-point update fallback at step {k}"
            )
            Pm = dX.T @ (self.Wc[1:, None] * dX) + w0 * np.outer(Xp[0] - xm, Xp[0] - xm) + Q_BASE
            Sm = _safe_cholesky(Pm, self, "SR-UKF predicted covariance")
        self.Sx = Sm
        self.x = xm
        Pm = Sm @ Sm.T
        S = H @ Pm @ H.T + R + EPS * np.eye(self.p)
        self.check_condition(S, k)
        K = Pm @ H.T @ np.linalg.inv(S)
        nu = yk - H @ xm
        self.x = xm + K @ nu
        Sy = np.linalg.cholesky(0.5 * (S + S.T) + 1e-15 * np.eye(self.p))
        U = K @ Sy
        ok = True
        Sx_try = self.Sx
        for j in range(self.p):
            try:
                Sx_try = cholupdate(Sx_try, U[:, j], -1.0)
            except (np.linalg.LinAlgError, ValueError):
                self.record_cholesky_fallback(
                    f"SR-UKF measurement downdate fallback at step {k}"
                )
                ok = False
                break
        if ok:
            self.Sx = Sx_try
        else:
            Pp = Sm @ Sm.T - U @ U.T
            self.Sx = _safe_cholesky(Pp, self, "SR-UKF posterior covariance")
        self.audit(self.Sx @ self.Sx.T)
        self.xh[k + 1] = self.x

    def run(self, data):
        self.reset()
        self._run_steps(data)
        return {"xhat": self.xh, "dhat": None, "min_eig": self.min_eig,
                "npsd_fail": self.npsd_fail}


# --------------------------------- factory -------------------------------------
def make_filter(name, pos_only=False, qd=0.05, beta=0.5, **kw):
    if name == "RJSI-EKF":
        return RJSIEKF(pos_only=pos_only, Qd=qd, beta=beta, **kw)
    if name == "EKF":
        return EKF(pos_only=pos_only)
    if name == "UKF":
        return UKF(pos_only=pos_only)
    if name == "SR-UKF":
        return SRUKF(pos_only=pos_only)
    if name == "Huber-EKF":
        return HuberEKF(pos_only=pos_only, **kw)
    if name == "MCEKF":
        return MCEKF(pos_only=pos_only, **kw)
    if name == "AEKF-AUG":
        return AEKFAug(pos_only=pos_only, Qd=qd)
    if name == "TS-UMV":
        return TSUMV(pos_only=pos_only, Qd=qd)
    if name == "M-UIEKF":
        return MUIEKF(pos_only=pos_only, Qd=qd)
    raise ValueError(name)
