"""Targeted check: exact joint steady-state lag vs empirical lag on the SAME linear model."""
import numpy as np
rng = np.random.default_rng(3)
DT, OMEGA, KAPPA, V_NOM = 0.1, 0.5, 0.3, 1.05
Qd, beta = 0.005, 0.3
F0 = np.array([[1,0,0,DT],[0,1,V_NOM*DT,0],[0,0,1,0],[0,0,0,1-KAPPA*DT]], float)
H = np.array([[1.,0,0,0],[0,1.,0,0],[0,0,0,1.]])
G = np.array([0.,0,0,DT])
Q = np.diag([0.01]*4); R = np.diag([0.25,0.25,0.01])
X0E = np.array([0.5,0.5,0.05,1.05]); P0 = np.diag([1.,1.,0.1,0.1]); PD0=1.0
s = DT  # ramp slope per step

# steady-state gains (deterministic recursion, beta damped, robust off)
P = P0.copy(); Pxd = np.zeros(4); Pd = PD0
for k in range(400):
    Pxm = F0@P@F0.T + Q + np.outer(F0@Pxd,G) + np.outer(G,F0@Pxd) + np.outer(G,G)*Pd
    Pxdm = F0@Pxd + G*Pd; Pdm = Pd + Qd
    S = H@Pxm@H.T + R; Si = np.linalg.inv(S)
    Kx = Pxm@H.T@Si; Kd = Pxdm@H.T@Si
    Kb = np.vstack([Kx, beta*Kd]); Hb = np.hstack([H, np.zeros((3,1))])
    Pam = np.zeros((5,5)); Pam[:4,:4]=Pxm; Pam[:4,4]=Pxdm; Pam[4,:4]=Pxdm; Pam[4,4]=Pdm
    Ppost = (np.eye(5)-Kb@Hb)@Pam@(np.eye(5)-Kb@Hb).T + Kb@R@Kb.T
    P = Ppost[:4,:4]; Pxd = Ppost[:4,4]; Pd = Ppost[4,4]
Kbar = np.vstack([Kx, beta*Kd])
# exact steady-state lag: m* = (I-M)^{-1} b, M = (I-Kbar Hbar) Phi, b = [0;0;0;0;s]
Phi = np.block([[F0, G.reshape(-1,1)],[np.zeros((1,4)), np.eye(1)]])
M = (np.eye(5)-Kbar@Hb)@Phi
b = np.zeros(5); b[4] = s
m_star = np.linalg.solve(np.eye(5)-M, b)
print("exact E[eta*] =", m_star[4], " -> lag E[dhat-d] =", -m_star[4])
# empirical on the same linear model, frozen gains
lags = []
for t in range(40):
    x = X0E + rng.multivariate_normal(np.zeros(4), P0); d_true = rng.normal(0,1)
    xh = X0E.copy(); dh = 0.0; P = P0.copy(); Pxd = np.zeros(4); Pd = PD0
    for k in range(600):
        x = F0@x + G*d_true + rng.multivariate_normal(np.zeros(4), Q)
        d_true = d_true + rng.normal(0, np.sqrt(Qd)) + s   # ramp + random walk
        y = H@x + rng.multivariate_normal(np.zeros(3), R)
        xp = F0@xh + G*dh
        Pxm = F0@P@F0.T + Q + np.outer(F0@Pxd,G) + np.outer(G,F0@Pxd) + np.outer(G,G)*Pd
        Pxdm = F0@Pxd + G*Pd
        nu = y - H@xp
        xnew = xp + Kx@nu; dnew = dh + beta*(Kd@nu)
        if k > 300: lags.append(dnew - d_true)
        P = Ppost[:4,:4]; Pxd = Ppost[:4,4]; Pd = Ppost[4,4]
        xh, dh = xnew, dnew
emp = float(np.mean(lags)); se = float(np.std(lags)/np.sqrt(len(lags)))
print(f"empirical E[dhat-d] = {emp:.4f} (se {se:.4f})  exact = {-m_star[4]:.4f}  rel err = {abs(emp+m_star[4])/abs(m_star[4]):.3f}")
