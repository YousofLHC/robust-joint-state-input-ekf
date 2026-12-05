"""Numerical verification of the RJSI-EKF supplementary theory (v2).
Model: linear-Gaussian reference (F frozen) for exactness checks + nonlinear robot for PSD/lag.
Checks:
  C1  pseudo-Huber bias identity (closed-form bound, Stein lemma)
  C2  linear reference (D=I, beta=1) is an exactly consistent augmented KF:
      matched random IC -> NIS~p, design covariance = MC error covariance (state & input)
  C3  damped (beta=0.3): closed-form Cov identity with frozen SS gains
  C4  shaped (gamma=2.5, beta=1): sample covariance decomposition and correction PSD
  C5  diffuse-prior limit: augmented input gain -> GLS matrix
  C5b GLS covariance dominance over a competing linear unbiased estimator
  C6  scalar input-variance Joseph identity + unshaped decrease condition beta <= 2
  C7  PSD audit on nonlinear campaign
  C8  damped incremental update behaves as first-order smoother: ramp lag vs alpha_eff formula
"""
import numpy as np

rng = np.random.default_rng(7)
DT, OMEGA, KAPPA = 0.1, 0.5, 0.3
V_NOM = 1.05
Qd_design, beta_paper, gamma_paper = 0.005, 0.3, 2.5

def f_fun(x):
    return np.array([x[0] + x[3]*np.cos(x[2])*DT,
                     x[1] + x[3]*np.sin(x[2])*DT,
                     x[2] + OMEGA*DT,
                     x[3] - KAPPA*(x[3]-V_NOM)*DT])

def F_jac(x):
    return np.array([[1, 0, -x[3]*np.sin(x[2])*DT, np.cos(x[2])*DT],
                     [0, 1,  x[3]*np.cos(x[2])*DT, np.sin(x[2])*DT],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1-KAPPA*DT]])

H_FULL = np.array([[1.,0,0,0],[0,1.,0,0],[0,0,0,1.]])
G4 = np.array([0.,0,0,DT])
Q_BASE = np.diag([0.01]*4)
R_BASE = np.diag([0.25, 0.25, 0.01])
X0_EST = np.array([0.5, 0.5, 0.05, 1.05])
P0_X = np.diag([1.0, 1.0, 0.1, 0.1])
PD0 = 1.0
N_STEPS = 400
EPS = 1e-10
F0 = F_jac(np.array([0., 0., 0., V_NOM]))   # frozen Jacobian for the linear reference

results = []
def check(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

# ============ C0: robot model and analytic Jacobian consistency ===============
x_test = np.array([0.2, -0.1, 0.3, V_NOM])
h_fd = 1e-6
F_fd = np.column_stack([
    (f_fun(x_test + h_fd*np.eye(4)[i]) -
     f_fun(x_test - h_fd*np.eye(4)[i]))/(2*h_fd)
    for i in range(4)
])
model_jac_err = np.linalg.norm(F_fd-F_jac(x_test), ord=np.inf)
check("C0 paper robot dynamics: Jacobian and effective input channel",
      model_jac_err < 1e-8 and np.isclose(G4[3], DT),
      f"Jacobian max abs error={model_jac_err:.2e}; G4={G4[3]:.3f}, dt={DT:.3f}")

# ============ C1: pseudo-Huber scalar bias bound =============================
delta = gamma_paper
mc = 4_000_000
z = rng.standard_normal(mc)
for m in [0.0, 0.5, 1.0, 2.0, 4.0]:
    zz = z + m
    psi = zz / np.sqrt(1 + (zz/delta)**2)
    bias = np.mean(psi - zz)
    bound = abs(m)*(1+m**2)/(2*delta**2) + 2/(3*np.sqrt(3)*delta)
    check(f"C1 |E[psi(z)-z]| <= |m|(1+m^2)/(2d^2) + 2/(3sqrt3*d), m={m}",
          abs(bias) <= bound, f"emp={bias:+.5f} bound={bound:.5f} ratio={abs(bias)/bound:.3f}")
zz = z
psi = zz/np.sqrt(1+(zz/delta)**2)
check("C1 symmetry: E[psi(z)] = 0 for z~N(0,1)", abs(np.mean(psi)) < 5/np.sqrt(mc),
      f"E={np.mean(psi):.2e}")

# ============ generic augmented RJSI-EKF step (mirrors core.py) ==============
def aug_predict(P, Pxd, Pd, F, use_input=True):
    Pxm = F @ P @ F.T + Q_BASE
    Pxdm = F @ Pxd + G4*Pd
    if use_input:
        Pxm = Pxm + np.outer(F@Pxd, G4) + np.outer(G4, F@Pxd)
    Pxm = Pxm + np.outer(G4, G4)*Pd
    return Pxm, Pxdm, Pd + Qd_design

def rjsi_step(F, x_pred, P, Pxd, Pd, d, y, H, R, beta, gamma, robust,
              Kx_fixed=None, Kd_fixed=None, use_input=True):
    Pxm, Pxdm, Pdm = aug_predict(P, Pxd, Pd, F, use_input)
    nu = y - H @ x_pred
    S = H @ Pxm @ H.T + R + EPS*np.eye(H.shape[0])
    Sinv = np.linalg.inv(S)
    Kx = Pxm @ H.T @ Sinv if Kx_fixed is None else Kx_fixed
    Kd = Pxdm @ H.T @ Sinv if Kd_fixed is None else Kd_fixed
    if robust:
        sig = np.sqrt(np.diag(S))
        c = np.sqrt(1 + (nu/(gamma*sig))**2)
        D = np.diag(1/c)
    else:
        D = np.eye(H.shape[0])
    psi = D @ nu
    x_new = x_pred + Kx @ psi
    d_new = d + beta * (Kd @ psi)
    Kbar = np.zeros((5, H.shape[0])); Kbar[:4] = Kx; Kbar[4] = beta*Kd
    C = Kbar @ D
    Hbar = np.zeros((H.shape[0], 5)); Hbar[:, :4] = H
    Pam = np.zeros((5,5)); Pam[:4,:4]=Pxm; Pam[:4,4]=Pxdm; Pam[4,:4]=Pxdm; Pam[4,4]=Pdm
    A = np.eye(5) - C @ Hbar
    Ppost = A @ Pam @ A.T + C @ R @ C.T
    return dict(x_new=x_new, d_new=d_new, Ppost=Ppost, Pxm=Pxm, Pxdm=Pxdm, Pdm=Pdm,
                nu=nu, S=S, Kx=Kx, Kd=Kd, D=D, Kbar=Kbar, Hbar=Hbar)

def ss_gains(beta, robust, gamma, H, R, steps=400):
    P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
    Kxs, Kds, Pds = [], [], []
    for k in range(steps):
        o = rjsi_step(F0, np.zeros(4), P, Pxd, Pd, 0, np.zeros(3), H, R, beta, gamma, False)
        Kxs.append(o["Kx"]); Kds.append(o["Kd"]); Pds.append(o["Ppost"][4,4])
        P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
    return (np.mean(Kxs[steps//2:], axis=0), np.mean(Kds[steps//2:], axis=0),
            np.array(Pds[steps//2:]).mean(), P, Pxd, Pd)

def run_linear(robust, beta, gamma, H, R, freeze=None, n_trials=400, N_steps=N_STEPS,
               collect_from=150, diag=False):
    """Linear-Gaussian augmented simulation. freeze=(Kx,Kd) freezes gains for exact closed forms."""
    recs = []           # (eps_aug_prior(5), nu(3), diagD(3), err_post(5))
    per_step_true = []  # (k, var_eta_emp_only_used_if_diag)
    Pd_series = []
    KxF, KdF = freeze if freeze is not None else (None, None)
    for t in range(n_trials):
        x = X0_EST + rng.multivariate_normal(np.zeros(4), P0_X)   # matched random IC
        d_true = rng.normal(0.0, np.sqrt(PD0))
        xh = X0_EST.copy(); dh = 0.0
        P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
        for k in range(N_steps):
            # transition k->k+1 uses the CURRENT input d_k (manuscript convention)
            x = F0 @ x + G4*d_true + rng.multivariate_normal(np.zeros(4), Q_BASE)
            # input random-walk increment for the NEXT transition: d_{k+1} = d_k + w_d
            d_true = d_true + rng.normal(0, np.sqrt(Qd_design))
            y = H @ x + rng.multivariate_normal(np.zeros(H.shape[0]), R)
            xp = F0 @ xh + G4*dh
            o = rjsi_step(F0, xp, P, Pxd, Pd, dh, y, H, R, beta, gamma, robust,
                          Kx_fixed=KxF, Kd_fixed=KdF)
            eps_aug = np.concatenate([x - xp, [d_true - dh]])     # true augmented prior error
            err_post = np.concatenate([x - o["x_new"], [d_true - o["d_new"]]])
            if k >= collect_from:
                recs.append((eps_aug, o["nu"], np.diag(o["D"]), err_post, t))
                Pd_series.append(Pd)  # design Pd BEFORE update (prior)
            if diag and t == 0:
                per_step_true.append((k, err_post[4]))
            P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
            xh, dh = o["x_new"], o["d_new"]
    return recs, Pd_series, per_step_true

# ============ C2: consistent linear reference (D=I, beta=1, no freeze) =======
Kx_ss, Kd_ss, Pd_ss, _, _, _ = ss_gains(1.0, False, 2.5, H_FULL, R_BASE)
recs2, Pd_series2, _ = run_linear(False, 1.0, 2.5, H_FULL, R_BASE)
# NIS check with matched IC
nis_list = []
for t in range(80):
    x = X0_EST + rng.multivariate_normal(np.zeros(4), P0_X)
    d_true = rng.normal(0.0, np.sqrt(PD0)); xh = X0_EST.copy(); dh = 0.0
    P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
    for k in range(N_STEPS):
        x = F0@x + G4*d_true + rng.multivariate_normal(np.zeros(4), Q_BASE)
        d_true = d_true + rng.normal(0, np.sqrt(Qd_design))
        y = H_FULL@x + rng.multivariate_normal(np.zeros(3), R_BASE)
        xp = F0@xh + G4*dh
        Pxm, Pxdm, _ = aug_predict(P, Pxd, Pd, F0)
        nu = y - H_FULL@xp
        S = H_FULL@Pxm@H_FULL.T + R_BASE + EPS*np.eye(3)
        if k >= 150: nis_list.append(float(nu @ np.linalg.inv(S) @ nu))
        o = rjsi_step(F0, xp, P, Pxd, Pd, dh, y, H_FULL, R_BASE, 1.0, 2.5, False)
        P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
        xh, dh = o["x_new"], o["d_new"]
nis_mean = np.mean(nis_list)
check("C2 NIS mean ~ p=3 (consistent augmented KF)", abs(nis_mean-3) < 0.10, f"NIS={nis_mean:.4f}")

# design vs true covariances (both from matched-IC MC + deterministic design recursion)
ep_all2 = np.array([r[0] for r in recs2]); nu_all2 = np.array([r[1] for r in recs2])
err_all2 = np.array([r[3] for r in recs2])
Pm_true = np.cov(ep_all2.T)                 # true augmented prior covariance (5x5)
Cov_true = np.cov(err_all2.T)               # true posterior error covariance (5x5)
# deterministic design recursion to SS
P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
for k in range(400):
    o = rjsi_step(F0, np.zeros(4), P, Pxd, Pd, 0, np.zeros(3), H_FULL, R_BASE, 1.0, 2.5, False)
    P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
des_aug = np.zeros((5,5)); des_aug[:4,:4]=P; des_aug[:4,4]=Pxd; des_aug[4,:4]=Pxd; des_aug[4,4]=Pd
rel_state = np.linalg.norm(Cov_true[:4,:4]-des_aug[:4,:4])/np.linalg.norm(des_aug[:4,:4])
rel_d = abs(np.sqrt(Cov_true[4,4])-np.sqrt(des_aug[4,4]))/np.sqrt(des_aug[4,4])
check("C2 state-block: design covariance = MC error covariance", rel_state < 0.10, f"rel={rel_state:.4f}")
check("C2 input: design variance = MC error variance", rel_d < 0.10,
      f"MC sd={np.sqrt(Cov_true[4,4]):.5f} design sd={np.sqrt(des_aug[4,4]):.5f}")
trial_input_means = np.array([
    np.mean([r[3][4] for r in recs2 if r[4] == t]) for t in range(400)
])
mean_input_error = float(np.mean(trial_input_means))
se_input_error = float(np.std(trial_input_means, ddof=1)/np.sqrt(len(trial_input_means)))
check("C2 unbiased input estimate (linear reference; trial-level SE)",
      abs(mean_input_error) < 5*se_input_error,
      f"mean={mean_input_error:.2e} trial-level se={se_input_error:.2e}")

# ============ C3: damped beta=0.3 (frozen SS gains): closed-form identity ====
Kx_b, Kd_b, Pd_b, P_b, Pxd_b, _ = ss_gains(beta_paper, False, 2.5, H_FULL, R_BASE)
Kbar_b = np.zeros((5,3)); Kbar_b[:4]=Kx_b; Kbar_b[4]=beta_paper*Kd_b
Hbar = np.hstack([H_FULL, np.zeros((3,1))])
recs3, _, _ = run_linear(False, beta_paper, 2.5, H_FULL, R_BASE,
                         freeze=(Kx_b, Kd_b), collect_from=200)
ep3 = np.array([r[0] for r in recs3]); nu3 = np.array([r[1] for r in recs3]); er3 = np.array([r[3] for r in recs3])
Pm3 = np.cov(ep3.T); S3 = np.cov(nu3.T); Cross3 = np.cov(ep3.T, nu3.T)[:5,3:]
lhs3 = np.cov(er3.T)
rhs3 = Pm3 - Pm3@Hbar.T@Kbar_b.T - Kbar_b@Hbar@Pm3 + Kbar_b@S3@Kbar_b.T
rel3 = np.linalg.norm(lhs3-rhs3)/np.linalg.norm(lhs3)
check("C3 damped: Cov(err+) = P~-P~H'K'-KH'P~ + K S K' (frozen gains)", rel3 < 0.15, f"rel={rel3:.4f}")

# ============ C4: shaped gamma=2.5, beta=1 (frozen SS gains) =================
Kx_r, Kd_r, Pd_r, _, _, _ = ss_gains(1.0, True, gamma_paper, H_FULL, R_BASE)
Kbar_r = np.zeros((5,3)); Kbar_r[:4]=Kx_r; Kbar_r[4]=Kd_r
recs4, _, _ = run_linear(True, 1.0, gamma_paper, H_FULL, R_BASE,
                         freeze=(Kx_r, Kd_r), collect_from=200)
ep4 = np.array([r[0] for r in recs4]); nu4 = np.array([r[1] for r in recs4])
D4 = np.array([r[2] for r in recs4]); er4 = np.array([r[3] for r in recs4])
Pm4 = np.cov(ep4.T); S4 = np.cov(nu4.T); Cross4 = np.cov(ep4.T, nu4.T)[:5,3:]
Cov4 = np.cov(er4.T)
Cov_lin = Pm4 - Pm4@Hbar.T@Kbar_r.T - Kbar_r@Hbar@Pm4 + Kbar_r@S4@Kbar_r.T
Ed_nu = nu4 * (1-D4)                       # (I-D) nu per sample
delta_part = (Kbar_r @ Ed_nu.T).T          # Kbar (I-D) nu
Cov_del = np.cov(delta_part.T)
lin_part = ep4 - nu4 @ Kbar_r.T
cross = np.cov(np.hstack([lin_part, delta_part]).T)[:5,5:]
Cov_pred = Cov_lin + Cov_del + cross + cross.T
rel4 = np.linalg.norm(Cov4-Cov_pred)/np.linalg.norm(Cov4)
check("C4 shaped: sample covariance decomposition identity",
      rel4 < 0.15, f"relative Frobenius residual={rel4:.4f}")
min_eig_del = np.min(np.linalg.eigvalsh(0.5*(Cov_del+Cov_del.T)))
gap_ratio = np.linalg.norm(Cov4-Cov_lin, 'fro')/np.linalg.norm(Cov_lin, 'fro')
check("C4 correction covariance is PSD; report sample-specific gap",
      min_eig_del >= -1e-10,
      f"min eigenvalue={min_eig_del:.2e}; sample gap ratio={gap_ratio:.3%} (not a universal bound)")

# ============ C5: diffuse-prior GLS limit ====================================
Pd_big = 1e8
Pxm, Pxdm, _ = aug_predict(P0_X, np.zeros(4), Pd_big, F0)
S = H_FULL@Pxm@H_FULL.T + R_BASE + EPS*np.eye(3)
Kd = Pxdm @ H_FULL.T @ np.linalg.inv(S)
Stil = H_FULL@(F0@P0_X@F0.T+Q_BASE)@H_FULL.T + R_BASE
Gc = G4.reshape(-1,1)
Sinv_t = np.linalg.inv(Stil)
M_gls = (np.linalg.inv(Gc.T@H_FULL.T@Sinv_t@H_FULL@Gc) @ (Gc.T@H_FULL.T@Sinv_t)).ravel()
rel5 = np.linalg.norm(Kd-M_gls)/np.linalg.norm(M_gls)
check("C5 augmented gain -> GLS limit as Pd->inf (Woodbury identity)", rel5 < 1e-4, f"rel={rel5:.2e}")

# ============ C5b: GLS covariance dominance =================================
A_blue = np.array([[1.0], [2.0], [-1.0], [0.5]])
B_blue = np.array([[1.0, 0.2, 0.0, 0.1],
                   [0.0, 1.0, 0.3, 0.0],
                   [0.2, 0.0, 1.0, 0.4],
                   [0.0, 0.1, 0.0, 1.0]])
S_blue = B_blue @ B_blue.T + np.eye(4)
Sinv_blue = np.linalg.inv(S_blue)
M_blue = np.linalg.inv(A_blue.T @ Sinv_blue @ A_blue) @ A_blue.T @ Sinv_blue
q_blue = np.array([[0.4, -0.6, 1.2, 0.2]])
C_blue = q_blue - ((q_blue @ A_blue)/(A_blue.T @ A_blue)) * A_blue.T
L_blue = M_blue + C_blue
cov_gap = L_blue @ S_blue @ L_blue.T - M_blue @ S_blue @ M_blue.T
cov_gap_exact = C_blue @ S_blue @ C_blue.T
blue_identity_error = np.linalg.norm(cov_gap-cov_gap_exact)
blue_min_eig = np.min(np.linalg.eigvalsh(0.5*(cov_gap+cov_gap.T)))
blue_unbiased_error = max(np.linalg.norm(M_blue@A_blue-np.eye(1)),
                          np.linalg.norm(L_blue@A_blue-np.eye(1)))
check("C5b GLS covariance gap = C S C' >= 0 for a competing unbiased gain",
      blue_identity_error < 1e-10 and blue_min_eig >= -1e-10 and blue_unbiased_error < 1e-12,
      f"identity error={blue_identity_error:.2e}; min eig={blue_min_eig:.2e}; unbiased error={blue_unbiased_error:.2e}")

# ============ C6: scalar input-variance identity + decrease condition ========
ok_id, ok_psd, ok_unshaped_decrease = True, True, True
max_id_err = 0.0
P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
for k in range(400):
    nu = rng.multivariate_normal(np.zeros(3), np.diag([1.,1.,1.]))
    o = rjsi_step(F0, np.zeros(4), P, Pxd, Pd, 0, nu, H_FULL, R_BASE, beta_paper, gamma_paper, True)
    Pxm, Pxdm, Pdm, S, D = o["Pxm"], o["Pxdm"], o["Pdm"], o["S"], o["D"]
    c = H_FULL @ Pxdm
    Sinv = np.linalg.inv(S)
    S0 = H_FULL @ Pxm @ H_FULL.T + R_BASE
    ident = Pdm - 2*beta_paper*(c@Sinv@D@c) + beta_paper**2*(c@Sinv@D@S0@D.T@Sinv@c)
    err = abs(ident - o["Ppost"][4,4])/max(abs(o["Ppost"][4,4]),1e-12)
    max_id_err = max(max_id_err, err); ok_id &= err < 1e-9
    if np.min(np.linalg.eigvalsh(0.5*(o["Ppost"]+o["Ppost"].T))) < -1e-10: ok_psd = False
    o_unshaped = rjsi_step(F0, np.zeros(4), P, Pxd, Pd, 0, nu, H_FULL, R_BASE,
                           beta_paper, gamma_paper, False)
    ok_unshaped_decrease &= o_unshaped["Ppost"][4,4] <= o_unshaped["Pdm"] + 1e-12
    P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
check("C6 scalar Joseph identity with S0=H P H' + R (regularized gain S)", ok_id,
      f"max rel err={max_id_err:.2e}")
check("C6 Joseph form keeps augmented covariance PSD (shaped, damped, 400 steps)", ok_psd)
check("C6 unshaped input variance decreases for beta <= 2", ok_unshaped_decrease,
      f"beta={beta_paper}; no monotone-decrease claim for data-dependent shaping")

# ============ C7: PSD audit on nonlinear campaign ============================
lag_records = []
def run_robot(robust=True, beta=0.3, ramp=False, n_trials=30, N_steps=N_STEPS):
    min_eig = np.inf; fails = 0
    for t in range(n_trials):
        x = np.array([0.,0.,0.,1.0]); d_true = 0.0
        xh = X0_EST.copy(); dh = 0.0; P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
        for k in range(N_steps):
            x = f_fun(x) + G4*d_true + rng.multivariate_normal(np.zeros(4), Q_BASE)
            if ramp: d_true = 1.0*(k+1)*DT      # d_{k+1} drives the next transition
            y = H_FULL@x + rng.multivariate_normal(np.zeros(3), R_BASE)
            xp = f_fun(xh) + G4*dh
            o = rjsi_step(F_jac(xh), xp, P, Pxd, Pd, dh, y, H_FULL, R_BASE, beta, gamma_paper, robust)
            ev = np.min(np.linalg.eigvalsh(0.5*(o["Ppost"]+o["Ppost"].T)))
            min_eig = min(min_eig, ev); fails += ev < -1e-10
            P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
            xh, dh = o["x_new"], o["d_new"]
            if ramp and t==0 and k>50: lag_records.append((dh - d_true, o["Kd"]@np.array([0.,0,1.])))
    return min_eig, fails

me, fails = run_robot(True, beta_paper, ramp=False)
check("C7 nonlinear campaign: no PSD failures (30 trials x 400 steps)", fails == 0, f"min eig={me:.2e}")

# ============ C8: ramp lag vs exact joint SS formula and scalar reduction ====
def run_robot_lag(robust, beta, n_trials=6, N_steps=600):
    lags, kds = [], []
    for t in range(n_trials):
        x = np.array([0.,0.,0.,1.0]); d_true = 0.0
        xh = X0_EST.copy(); dh = 0.0; P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
        for k in range(N_steps):
            x = f_fun(x) + G4*d_true + rng.multivariate_normal(np.zeros(4), Q_BASE)
            d_true = 1.0*(k+1)*DT       # ramp: d_{k+1} = s*(k+1)*DT, s=1
            y = H_FULL@x + rng.multivariate_normal(np.zeros(3), R_BASE)
            xp = f_fun(xh) + G4*dh
            o = rjsi_step(F_jac(xh), xp, P, Pxd, Pd, dh, y, H_FULL, R_BASE, beta, gamma_paper, robust)
            P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
            xh, dh = o["x_new"], o["d_new"]
            if k > 300:
                lags.append(dh - d_true)
                kds.append(o["Kd"][2]*o["D"][2,2])
    return np.array(lags), np.array(kds)

lags_ro, kds_ro = run_robot_lag(False, beta_paper)
lag_emp_ro = float(np.mean(lags_ro))
# exact joint steady state: m* = (I - M)^{-1} b, M = (I - Kbar Hbar) Phi, b = [0;...;s]
Kx_b, Kd_b, _, _, _, _ = ss_gains(beta_paper, False, 2.5, H_FULL, R_BASE)
Kbar_b2 = np.zeros((5,3)); Kbar_b2[:4] = Kx_b; Kbar_b2[4] = beta_paper*Kd_b
Phi = np.block([[F0, G4.reshape(-1,1)],[np.zeros((1,4)), np.eye(1)]])
Hbar5 = np.hstack([H_FULL, np.zeros((3,1))])
M = (np.eye(5) - Kbar_b2@Hbar5) @ Phi
s_step = 1.0*DT
bvec = np.zeros(5); bvec[4] = s_step
m_star = np.linalg.solve(np.eye(5)-M, bvec)
lag_exact = float(m_star[4])
# empirical lag on the SAME linear model with frozen gains ( apples-to-apples )
lag_lin = []
for t in range(15):
    x = X0_EST + rng.multivariate_normal(np.zeros(4), P0_X); dt_ = rng.normal(0,1)
    xh = X0_EST.copy(); dh = 0.0; P = P0_X.copy(); Pxd = np.zeros(4); Pd = PD0
    for k in range(400):
        x = F0@x + G4*dt_ + rng.multivariate_normal(np.zeros(4), Q_BASE)
        dt_ = dt_ + rng.normal(0, np.sqrt(Qd_design)) + 1.0*DT
        y = H_FULL@x + rng.multivariate_normal(np.zeros(3), R_BASE)
        xp = F0@xh + G4*dh
        o = rjsi_step(F0, xp, P, Pxd, Pd, dh, y, H_FULL, R_BASE, beta_paper, gamma_paper, False,
                      Kx_fixed=Kx_b, Kd_fixed=Kd_b)
        if k > 200: lag_lin.append(dt_ - o["d_new"])
        P = o["Ppost"][:4,:4].copy(); Pxd = o["Ppost"][:4,4].copy(); Pd = float(o["Ppost"][4,4])
        xh, dh = o["x_new"], o["d_new"]
lag_emp_lin = float(np.mean(lag_lin))
rel_exact = abs(lag_emp_lin-lag_exact)/max(abs(lag_exact),1e-9)
check("C8 ramp lag: exact joint SS (I-M)^{-1}b vs linear-model empirical", rel_exact < 0.05,
      f"exact={lag_exact:.4f} emp={lag_emp_lin:.4f} rel={rel_exact:.3f}")
lags_r, _ = run_robot_lag(True, beta_paper)
lag_emp_r = float(np.mean(lags_r))
print(f"[INFO] robust-on nonlinear ramp empirical E[dhat-d]={lag_emp_r:+.4f}; "
      "not compared to the frozen-gain scalar lag formula")

print("\n================ SUMMARY ================")
npass = sum(1 for _,ok,_ in results if ok)
for name, ok, det in results: print(f"{'PASS' if ok else 'FAIL'} | {name} | {det}")
print(f"{npass}/{len(results)} checks passed")
