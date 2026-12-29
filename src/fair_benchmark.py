"""
Fair comparison of controllers.

Protocol shared by all the controllers of each benchmark:
  * same budget: RESTARTS x ROUNDS x POP tuning evaluations;
  * same optimizer, same tuning scenarios and same objective;
  * the initial hand-chosen setting always enters as the first candidate;
  * evaluation in test scenarios never seen during tuning;
  * RESTARTS independent tunings: the one with the lowest tuning cost is reported,
    together with the spread over all of them.

Two objectives, fixed in advance:
  error     J = IAE / IAE0
  balanced  J = IAE / IAE0 + 0.1 * TV / TV0
IAE0 = sum|dr| * Tc and TV0 = smallest variation of u required by the setpoints and the load.

The simulations are vectorized: each row is a (candidate, scenario) pair.

Usage:  python fair_benchmark.py validate
        python fair_benchmark.py run <s1|s2|cstr|drift|drift_blind|thermal> [controller substring]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
POP, ROUNDS, RESTARTS, N_TRAIN, N_TEST = 50, 8, 10, 8, 50
LAMBDA_TV = 0.1
clip = np.clip


# ============================ PLANTS (vectorized) =============================
class Linear2:
    """Second order with delay; the parameters may change at t_change (RK4, 5 substeps)."""

    def __init__(self, ts, pre, post=None, k_change=10**9, delay=3):
        self.A = self._map(ts, *pre)
        self.B = self._map(ts, *post) if post is not None else self.A
        self.kc, self.delay = k_change, delay
        self.y = np.zeros_like(pre[0]); self.dy = np.zeros_like(pre[0])

    @staticmethod
    def _map(ts, g, w, z):
        def rk(y, v, u):
            h = ts / 5
            f = lambda a, b: (b, g * w**2 * u - 2 * z * w * b - w**2 * a)
            for _ in range(5):
                a1, b1 = f(y, v); a2, b2 = f(y + h/2*a1, v + h/2*b1)
                a3, b3 = f(y + h/2*a2, v + h/2*b2); a4, b4 = f(y + h*a3, v + h*b3)
                y = y + h/6*(a1 + 2*a2 + 2*a3 + a4); v = v + h/6*(b1 + 2*b2 + 2*b3 + b4)
            return y, v
        o, e = np.zeros_like(g), np.ones_like(g)
        return rk(e, o, o), rk(o, e, o), rk(o, o, e)

    def step(self, k, U, d):
        u = (U[:, k - self.delay] if k >= self.delay else 0.0) + d
        P, Q, R = self.A if k < self.kc else self.B
        self.y, self.dy = P[0]*self.y + Q[0]*self.dy + R[0]*u, P[1]*self.y + Q[1]*self.dy + R[1]*u
        return self.y


class TanhPlant:
    def __init__(self, ts, amp, pole):
        self.ts, self.amp, self.p = ts, amp, pole
        self.y = np.zeros_like(amp)

    def step(self, k, U, d):
        u = U[:, k - 2] if k >= 2 else np.zeros_like(self.y)
        g = self.amp * np.tanh(0.4 * u) + 0.15 * u + d
        h, y, p = self.ts / 5, self.y, self.p
        for _ in range(5):
            a = -p*y + g; b = -p*(y + h/2*a) + g; c = -p*(y + h/2*b) + g; e = -p*(y + h*c) + g
            y = y + h/6*(a + 2*b + 2*c + e)
        self.y = y
        return y


class Thermal:
    def __init__(self, ts, tau1, k1, tau2, k2):
        self.ts, self.a, self.b = ts, (tau1, k1), (tau2, k2)
        self.y = np.full_like(tau1, 25.0)

    def step(self, k, U, d):
        tau, kh = self.a if k < 300 else self.b
        u = U[:, k - 2] if k >= 2 else 0.0
        for _ in range(5):
            self.y = self.y + self.ts/5 * (-(self.y - 25.0)/tau + kh*u + d)
        return self.y


class CSTR:
    K0, ER, DH, V = 7.2e10, 8750.0, 209.2, 100.0

    def __init__(self, ts, ca, T, ua):
        self.ts, self.ca, self.T, self.ua = ts, ca.copy(), T.copy(), ua

    def step(self, F, Tc, d1, d2):
        F, Tc = clip(F, 20, 220), clip(Tc, 250, 360)
        q, h = F / self.V, self.ts / 10
        def f(c, T):
            r = self.K0 * np.exp(-self.ER / np.maximum(T, 200.0)) * np.maximum(c, 0.0)
            return q*(1.0 + d1 - c) - r, q*(350.0 + d2 - T) + self.DH*r + self.ua*(Tc - T)
        c, T = self.ca, self.T
        for _ in range(10):
            a1, b1 = f(c, T); a2, b2 = f(c + h/2*a1, T + h/2*b1)
            a3, b3 = f(c + h/2*a2, T + h/2*b2); a4, b4 = f(c + h*a3, T + h*b3)
            c = c + h/6*(a1 + 2*a2 + 2*a3 + a4); T = T + h/6*(b1 + 2*b2 + 2*b3 + b4)
        self.ca, self.T = c, T
        return np.stack([c, T], 1)

    @classmethod
    def steady_u(cls, ca, T, ua, d1, d2):
        r = cls.K0 * np.exp(-cls.ER / T) * ca
        F = cls.V * r / (1.0 + d1 - ca)
        return F, T - (F/cls.V*(350.0 + d2 - T) + cls.DH*r) / ua


# ============================ SISO CONTROLLERS ================================
class PID:
    def __init__(self, p, ts, lo, hi, kb=1.0, quant=None):
        self.p, self.ts, self.lo, self.hi, self.kb, self.q = p, ts, lo, hi, kb, quant
        self.I = self.D = 0.0; self.yp = None

    def step(self, k, r, y, U):
        p, ts = self.p, self.ts
        if self.yp is None: self.yp = y
        a = ts / (np.maximum(p["tf"], ts) + ts); e = r - y
        self.D = (1 - a)*self.D + a*(-p["kd"]*(y - self.yp)/ts)
        v = p["kp"]*e + self.I + self.D; u = clip(v, self.lo, self.hi)
        self.I = self.I + (p["ki"]*e + self.kb*(u - v))*ts
        self.yp = y
        return self.q(u) if self.q else u


class MRAC:
    def __init__(self, p, ts):
        self.p, self.ts = p, ts; self.ym = self.t2 = self.ui = 0.0; self.t1 = 0.8

    def step(self, k, r, y, U):
        p = self.p; a = np.exp(-self.ts / p["tau_m"])
        self.ym = a*self.ym + (1 - a)*r; em = y - self.ym; den = 1 + r**2 + y**2
        self.t1 = clip(self.t1 - p["gamma"]*em*r/den, 0.05, 5.0)
        self.t2 = clip(self.t2 + p["gamma"]*em*y/den, -2.0, 5.0)
        v = self.t1*r - self.t2*y + self.ui; u = clip(v, -10, 10)
        self.ui = clip(self.ui + (p["ki"]*(r - y) + 0.5*(u - v))*self.ts, -6, 6)
        return u


class NRPD:
    """mode: 'rls' (scalar), 'arx' (ARX(1)-RLS) or 'none' (no adaptation, J = 1)."""

    def __init__(self, p, mode, cfg):
        self.p, self.mode, self.c = p, mode, cfg
        n = len(p["alpha"]); z = np.zeros(n)
        self.J = np.full(n, cfg["j0"] if mode != "none" else 1.0)
        self.a, self.b = np.full(n, cfg["th"][0]), np.full(n, cfg["th"][1])
        self.P11, self.P12, self.P22 = np.full(n, 5.0), z.copy(), np.full(n, 5.0)
        self.s = np.full(n, 10.0)
        self.dy, self.dyp, self.du, self.u = z.copy(), z.copy(), z.copy(), z.copy()
        self.yp = None; self.idx = np.arange(n)
        self.log = []

    def _adapt(self, k, y, U):
        p, c = self.p, self.c
        d = np.rint(p["delay"]).astype(int)
        g = lambda j: np.where(j >= 0, U[self.idx, np.maximum(j, 0)], 0.0)
        du = g(k - d) - g(k - d - 1)
        self.dyp = self.dy
        self.dy = p["beta"]*self.dy + (1 - p["beta"])*(y - self.yp)
        self.du = p["beta"]*self.du + (1 - p["beta"])*du
        lam, x, w = p["lam"], self.dyp, self.du
        if self.mode == "rls":
            on = np.abs(w) >= c["dz"]
            K = self.s*w/(lam + w*w*self.s)
            J = clip(self.J + K*(self.dy - self.J*w), c["jmin"], c["jmax"])
            self.s = np.where(on, clip((1 - K*w)*self.s/lam, 1e-3, 1e3), self.s)
            self.J = np.where(on, J, self.J)
            return
        on = (np.abs(w) >= c["dz"]) | (np.abs(x) >= c["dz2"])
        q1, q2 = self.P11*x + self.P12*w, self.P12*x + self.P22*w
        D = lam + x*q1 + w*q2; k1, k2 = q1/D, q2/D
        e = self.dy - x*self.a - w*self.b
        a, b = clip(self.a + k1*e, *c["ab"]), clip(self.b + k2*e, *c["bb"])
        for nme, val in (("P11", self.P11 - k1*q1), ("P12", self.P12 - k1*q2), ("P22", self.P22 - k2*q2)):
            setattr(self, nme, np.where(on, clip(val/lam, -1e3, 1e3), getattr(self, nme)))
        self.a, self.b = np.where(on, a, self.a), np.where(on, b, self.b)
        self.J = np.where(on, clip(b/(1 - a), c["jmin"], c["jmax"]), self.J)

    def step(self, k, r, y, U):
        p, c = self.p, self.c
        if self.yp is None: self.ef = r - y
        elif self.mode != "none": self._adapt(k, y, U)
        prev = self.ef
        self.ef = p["be"]*self.ef + (1 - p["be"])*(r - y)
        gain = 1.0 if self.mode == "none" else self.J/(self.J**2 + p["eps"])
        du = clip(p["alpha"]*gain*(self.ef + p["kd"]*(self.ef - prev)), -c["dumax"], c["dumax"])
        self.u = clip(self.u + du, c["lo"], c["hi"])
        if c.get("quant"): self.u = c["quant"](self.u)
        self.yp = y; self.log.append(self.J)
        return self.u


class STPID(NRPD):
    """Indirect self-tuning PID: the same ARX(1)-RLS estimator as NR-PD and the IMC-PID rule for first order plus delay.
    K = b/(1-a), tau = -ts/ln(a); th (apparent delay) and lc (closed-loop constant) are tuned.
    Variants: tau_est=False uses a fixed (tuned) time constant tau0; deriv=False removes the derivative action."""

    def __init__(self, p, cfg, ts, tau_est=True, deriv=True):
        super().__init__({**p, "alpha": p["lc"]}, "arx", cfg); self.ts, self.tau_est, self.deriv = ts, tau_est, deriv

    def step(self, k, r, y, U):
        p, c, ts = self.p, self.c, self.ts
        if self.yp is None: self.ef = r - y; self.yf = self.yf1 = y
        else: self._adapt(k, y, U)
        pe, y1, y2 = self.ef, self.yf, self.yf1; be = p["be"]
        self.ef = be*pe + (1 - be)*(r - y); self.yf = be*y1 + (1 - be)*y; self.yf1 = y1
        tau, th = -ts/np.log(self.a) if self.tau_est else p["tau0"], p["th"]
        Kc = (tau + th/2)/(self.J*(p["lc"] + th/2)); Ti = tau + th/2; Td = tau*th/(2*tau + th)*self.deriv
        du = Kc*(self.ef - pe + ts/Ti*self.ef - Td/ts*(self.yf - 2*y1 + y2))
        self.u = clip(self.u + clip(du, -c["dumax"], c["dumax"]), c["lo"], c["hi"]); self.yp = y; self.log.append(self.J)
        return self.u


class NRFLOW(NRPD):
    """Newton-Raphson flow with output prediction (Wardi et al.), in discrete time: u += alpha*(r - yhat(k+N))/S_N, with yhat the
    prediction for constant input and S_N = d yhat/d u. model: known nominal (g, w, z), or None to use the estimated ARX(1).
    The prediction is incremental (no steady-state error under constant load) and has the same limiters as NR-PD.
    Variants: tau_est=False uses the fixed pole exp(-ts/tau0) and only the estimated gain; pred=False uses the measured output instead of the predicted one."""
    NMAX = 40

    def __init__(self, p, cfg, ts, model=None, tau_est=True, pred=True):
        self.a0 = None if tau_est else np.exp(-ts/p["tau0"]); self.pred = pred
        if model: p = {**p, "delay": np.full(len(p["alpha"]), 3.0), "beta": 0*p["alpha"], "lam": 0*p["alpha"] + 1}
        super().__init__(p, "arx", cfg); n = len(p["alpha"]); self.N = np.rint(p["N"]).astype(int); self.model = model
        if model:  # y(k+1) = c1 y(k) + c2 y(k-1) + q1 u(k-2) + q2 u(k-3): exact discretization of the nominal model
            P, Q, B = Linear2._map(ts, *(np.array([v]) for v in model)); A = np.array([[P[0][0], Q[0][0]], [P[1][0], Q[1][0]]]); b = np.array([B[0][0], B[1][0]])
            tr = np.trace(A); self.co = (tr, -np.linalg.det(A), b[0], (A @ b)[0] - tr*b[0])

    def step(self, k, r, y, U):
        p, c = self.p, self.c
        if self.yp is None: self.yf = y; self.v = self.v1 = 0*y
        elif not self.model: self._adapt(k, y, U)
        y1 = self.yf; self.yf = p["be"]*y1 + (1 - p["be"])*y; self.v1, self.v = self.v, self.yf - y1
        g = lambda j: np.where((j >= 0) & (j < k), U[self.idx, np.clip(j, 0, max(k - 1, 0))], np.where(j < 0, 0.0, self.u))
        d = np.rint(p["delay"]).astype(int); c1, c2, q1, q2 = self.co if self.model else (self.a, 0.0, self.b, 0.0)
        yh, a, b = self.yf.copy(), self.v, self.v1; S = 0*yh; s1 = s2 = 0*yh
        if not self.model:  # ARX(1): after d-1 steps the input is already constant and the rest is a geometric series
            if self.a0 is not None: c1 = self.a0; q1 = self.J*(1 - c1)
            for i in range(1, int(d.max())):
                on = (i <= self.N) & (i < d); j = k + i - d; a = np.where(on, c1*a + q1*(g(j) - g(j - 1)), a); yh = yh + on*a
            rest = np.maximum(self.N - d + 1, 0); geo = (1 - c1**rest)/(1 - c1); yh = yh + a*c1*geo; S = q1*geo
        for i in range(1, self.NMAX + 1 if self.model else 0):
            on = i <= self.N; j = k + i - d
            a, b = c1*a + c2*b + q1*(g(j) - g(j - 1)) + q2*(g(j - 1) - g(j - 2)), a
            s1, s2 = c1*s1 + c2*s2 + q1*(j == k) + q2*(j - 1 == k), s1
            yh = yh + on*a; S = S + on*s1
        du = p["alpha"]*(r - (yh if self.pred else self.yf))/np.maximum(S, 0.05)
        self.u = clip(self.u + clip(du, -c["dumax"], c["dumax"]), c["lo"], c["hi"]); self.yp = y; self.log.append(self.J)
        return self.u


# ============================ MIMO CONTROLLERS ================================
YS, US = np.array([0.20, 20.0]), np.array([40.0, 20.0])
U0, ULO, UHI, DUM = np.array([100., 300.]), np.array([25., 260.]), np.array([200., 350.]), np.array([15., 6.])


class PIDMIMO:
    """cross=False: F<-CA, Tc<-T (initial pairing). cross=True: F<-T, Tc<-CA (pairing given by the RGA)."""

    def __init__(self, p, ts, cross):
        self.p, self.ts, self.cross = p, ts, cross
        self.I, self.D, self.yp = U0[None, :], 0.0, None
        self.g = {n: np.stack([p[n + "1"], p[n + "2"]], 1) for n in ("kp", "ki", "kd")}

    def step(self, k, r, y):
        if self.cross:
            r = np.stack([r[:, 1], -r[:, 0]], 1); y = np.stack([y[:, 1], -y[:, 0]], 1)
        if self.yp is None: self.yp = y
        ts, g = self.ts, self.g; a = (ts/(np.maximum(self.p["tf"], ts) + ts))[:, None]; e = r - y
        self.D = (1 - a)*self.D + a*(-g["kd"]*(y - self.yp)/ts)
        v = g["kp"]*e + self.I + self.D; u = clip(v, ULO, UHI)
        self.I = self.I + (g["ki"]*e + (u - v))*ts; self.yp = y
        return u


class PIDMATCH:
    """Decentralized PID with the same conditioning as NR-PD: error filter, incremental
    form, and rate and amplitude limits. It differs from NR-PD only in the gain matrix and the D action."""

    def __init__(self, p, ts, cross):
        self.p, self.ts, self.cross = p, ts, cross
        self.u, self.D, self.yp = np.tile(U0, (len(p["kp1"]), 1)), 0.0, None
        self.g = {n: np.stack([p[n + "1"], p[n + "2"]], 1) for n in ("kp", "ki", "kd")}

    def step(self, k, r, y):
        if self.cross:
            r = np.stack([r[:, 1], -r[:, 0]], 1); y = np.stack([y[:, 1], -y[:, 0]], 1)
        e = r - y
        if self.yp is None: self.yp, self.ef = y, e
        ts, g, be = self.ts, self.g, self.p["be"][:, None]; a = (ts/(np.maximum(self.p["tf"], ts) + ts))[:, None]
        pe, pD = self.ef, self.D
        self.ef = be*self.ef + (1 - be)*e; self.D = (1 - a)*self.D + a*(-g["kd"]*(y - self.yp)/ts)
        du = g["kp"]*(self.ef - pe) + g["ki"]*ts*self.ef + self.D - pD
        self.u = clip(self.u + clip(du, -DUM, DUM), ULO, UHI); self.yp = y
        return self.u


class MFAC:
    def __init__(self, p, J0):
        n = len(p["rho"]); self.p = p; self.Phi = np.tile(J0, (n, 1, 1)); self.u = np.tile(U0, (n, 1))
        self.du = np.zeros((n, 2)); self.yp = None

    def step(self, k, r, y):
        p, yn = self.p, y/YS
        if self.yp is not None:
            n2 = (self.du**2).sum(1); err = yn - self.yp - np.einsum("bij,bj->bi", self.Phi, self.du)
            new = clip(self.Phi + (p["eta"]/(p["mu"] + n2))[:, None, None]*err[:, :, None]*self.du[:, None, :], -10, 10)
            self.Phi = np.where((n2 > 1e-8)[:, None, None], new, self.Phi)
        dn = (p["rho"]/(p["lu"] + (self.Phi**2).sum((1, 2))))[:, None]*np.einsum("bji,bj->bi", self.Phi, r/YS - yn)
        u = clip(self.u + clip(dn*US, -DUM, DUM), ULO, UHI)
        self.du, self.u, self.yp = (u - self.u)/US, u, yn
        return u


class MFACFF:
    """MFAC with full-form dynamic linearization (FFDL, Ly = Lu = 1): dy(k+1) = A dy(k) + B du(k).
    Law: minimizes |rho e - rho1 A dy - B du|^2 + lu |du|^2 (with the inverse, not the simplified transpose).
    A and B start from the one-step nominal model; adapt=False keeps them fixed."""

    def __init__(self, p, AB, adapt=True):
        n = len(p["rho"]); self.p, self.T0, self.adapt = p, np.hstack(AB), adapt; self.T = np.tile(self.T0, (n, 1, 1))
        self.u = np.tile(U0, (n, 1)); self.du = np.zeros((n, 2)); self.dy = np.zeros((n, 2)); self.yp = None

    def step(self, k, r, y):
        p, yn = self.p, y/YS; dy = np.zeros_like(yn) if self.yp is None else yn - self.yp
        if self.yp is not None and self.adapt:
            x = np.hstack([self.dy, self.du]); err = dy - np.einsum("bij,bj->bi", self.T, x)
            T = clip(self.T + (p["eta"]/(p["mu"] + (x**2).sum(1)))[:, None, None]*err[:, :, None]*x[:, None, :], -10, 10)
            d0 = np.linalg.det(self.T0[:, 2:]); bad = NRMIMO.det(T[:, :, 2:])*d0 <= 1e-3*d0**2   # reset
            T = np.where(bad[:, None, None], self.T0, T)
            self.T = np.where(((self.du**2).sum(1) > 1e-8)[:, None, None], T, self.T)
        A, B = self.T[:, :, :2], self.T[:, :, 2:]
        b = np.einsum("bji,bj->bi", B, p["rho"][:, None]*(r/YS - yn) - p["r1"][:, None]*np.einsum("bij,bj->bi", A, dy))
        M = np.einsum("bji,bjk->bik", B, B); a, c, d = M[:, 0, 0] + p["lu"], M[:, 0, 1], M[:, 1, 1] + p["lu"]
        dn = np.stack([d*b[:, 0] - c*b[:, 1], a*b[:, 1] - c*b[:, 0]], 1)/(a*d - c*c)[:, None]
        u = clip(self.u + clip(dn*US, -DUM, DUM), ULO, UHI)
        self.du, self.u, self.yp, self.dy = (u - self.u)/US, u, yn, dy
        return u


class MPC:
    NP, NC = 12, 4

    def __init__(self, p, J0):
        a = p["a"]; n = len(a); S = np.zeros((n, 2*self.NP, 2*self.NC))
        for i in range(self.NP):
            for j in range(min(i + 1, self.NC)):
                S[:, 2*i:2*i+2, 2*j:2*j+2] = (1 - a**(i - j + 1))[:, None, None]*J0
        q = np.stack([np.ones(n), p["q2"]], 1); Q = np.tile(q, (1, self.NP))
        self.StQ = np.swapaxes(S, 1, 2)*Q[:, None, :]
        self.H = self.StQ @ S + p["R"][:, None, None]*np.eye(2*self.NC)
        self.L = np.linalg.eigvalsh(self.H)[:, -1] + 1e-6
        self.pw = np.cumsum(np.stack([a**(i + 1) for i in range(self.NP)], 1), 1)
        self.u = np.tile(U0/US, (n, 1)); self.yp = None

    def step(self, k, r, y):
        yn = y/YS
        if self.yp is None: self.yp = yn
        free = yn[:, None, :] + self.pw[:, :, None]*(yn - self.yp)[:, None, :]
        g = -np.einsum("bij,bj->bi", self.StQ, ((r/YS)[:, None, :] - free).reshape(len(yn), -1))
        x = np.zeros_like(g); lim = np.tile(DUM/US, self.NC); s = (1/self.L)[:, None]
        for _ in range(20):
            x = clip(x - s*((self.H @ x[:, :, None])[:, :, 0] + g), -lim, lim)
        self.u = clip(self.u + x[:, :2], ULO/US, UHI/US); self.yp = yn
        return self.u*US


class NRMIMO:
    TH, RJ = 1e-4, 3.5   # thresholds of the orientation projection (-inf, inf disable it)

    def __init__(self, p, J0, adapt=True):
        n = len(p["alpha"]); self.p, self.J0, self.adapt = p, J0, adapt
        self.J = np.tile(J0, (n, 1, 1)); self.P = np.tile(np.eye(2)*5.0, (n, 1, 1))
        self.u = np.tile(U0, (n, 1)); self.h = [self.u/US]*4
        self.dy = np.zeros((n, 2)); self.du = np.zeros((n, 2)); self.yp = None
        self.W2 = np.stack([p["w1"], p["w2"]], 1)**2

    @staticmethod
    def det(M): return M[:, 0, 0]*M[:, 1, 1] - M[:, 0, 1]*M[:, 1, 0]

    def _rls(self, yn):
        b = self.p["beta"][:, None]; lam = self.p["lam"]
        self.dy = b*self.dy + (1 - b)*(yn - self.yp)
        self.du = b*self.du + (1 - b)*(self.h[-2] - self.h[-3])
        on = np.sqrt((self.du**2).sum(1)) >= 0.004
        pd = np.einsum("bij,bj->bi", self.P, self.du); K = pd/(lam + (self.du*pd).sum(1))[:, None]
        J = self.J + (self.dy - np.einsum("bij,bj->bi", self.J, self.du))[:, :, None]*K[:, None, :]
        P = (self.P - K[:, :, None]*pd[:, None, :])/lam[:, None, None]
        tr, dt = P[:, 0, 0] + P[:, 1, 1], self.det(P); sq = np.sqrt(np.maximum(tr**2/4 - dt, 0))
        bad = (tr/2 + sq > 1e3) | (tr/2 - sq < 1e-4)
        P = np.where(bad[:, None, None], clip(P, -1e3, 1e3), P); J = clip(J, -8, 8)
        d0 = np.linalg.det(self.J0)
        pr = (d0*self.det(J) <= self.TH) | (np.sqrt(((J - self.J0)**2).sum((1, 2))) > self.RJ)
        J1 = 0.7*J + 0.3*self.J0
        J1 = np.where((self.det(J1)*d0 <= self.TH)[:, None, None], self.J0, J1)
        J = np.where(pr[:, None, None], J1, J); o = on[:, None, None]
        self.J, self.P = np.where(o, J, self.J), np.where(o, P, self.P)

    def step(self, k, r, y):
        p, yn = self.p, y/YS; e = r/YS - yn
        if self.yp is None: self.ef = e
        elif self.adapt: self._rls(yn)
        prev = self.ef; be = p["be"][:, None]
        self.ef = be*self.ef + (1 - be)*e; v = self.ef + p["kd"][:, None]*(self.ef - prev)
        JW = np.swapaxes(self.J, 1, 2)*self.W2[:, None, :]
        M = JW @ self.J; M[:, 0, 0] += p["eps"]; M[:, 1, 1] += p["eps"]
        b = np.einsum("bij,bj->bi", JW, v); D = self.det(M)
        x = np.stack([M[:, 1, 1]*b[:, 0] - M[:, 0, 1]*b[:, 1], M[:, 0, 0]*b[:, 1] - M[:, 1, 0]*b[:, 0]], 1)/D[:, None]
        self.u = clip(self.u + clip(p["alpha"][:, None]*x*US, -DUM, DUM), ULO, UHI)
        self.yp = yn; self.h = self.h[1:] + [self.u/US]
        return self.u


# ============================ SEARCH SPACES ===================================
# name: (min, max, log scale, initial value)
def pid_space(a, b, c, tf):
    return {"kp": (a/12, a*12, 1, a), "ki": (b/50, b*12, 1, b), "kd": (c/30, c*12, 1, c), "tf": (0.1, 6.0, 1, tf)}


def nr_space(al, kd, eps, lam, beta, be, delay, dmax=10):
    return {"alpha": (al/12, al*50, 1, al), "kd": (0.0, 40.0, 0, kd), "eps": (1e-4, 2.0, 1, eps),
            "lam": (0.92, 0.999, 0, lam), "beta": (0.3, 0.95, 0, beta), "be": (0.0, 0.8, 0, be),
            "delay": (1, dmax, 0, delay)}


def fix_space(g):
    return {"alpha": (g/12, g*50, 1, g), "kd": (0.0, 40.0, 0, 2.0), "be": (0.0, 0.8, 0, 0.25)}


Q12 = lambda T: np.round(clip(T/100, 0, 1)*4095)/4095*100
Q10 = lambda u: np.round(clip(u/100, 0, 1)*1023)/1023*100
CFG = dict(lo=-10., hi=10., ab=(.2, .96), bb=(.02, 5.), th=(.85, .15), jmax=8.0)
CF1 = dict(CFG, j0=1.5, jmin=0.9, dz=0.008, dz2=0, dumax=0.45)
CF2 = dict(CFG, j0=2.5, jmin=0.65, dz=0.006, dz2=0, dumax=0.6)
CF4 = dict(CFG, j0=1.0, jmin=0.4, jmax=10.0, dz=0.005, dz2=0.005, dumax=0.6)
CF5 = dict(lo=0., hi=100., ab=(.3, .97), bb=(.01, 2.), th=(.88, .10), j0=0.8, jmin=0.5, jmax=3.0,
           dz=0.05, dz2=0.01, dumax=8.0, quant=Q10)
MRAC_SP = {"tau_m": (0.05, 30.0, 1, 1.2), "gamma": (1e-4, 0.5, 1, 0.025), "ki": (0.02, 2.0, 1, 0.25)}
S4PID = pid_space(0.95, 0.85, 0.45, 0.25)
S4NR = nr_space(0.045, 2.0, 0.08, 0.96, 0.70, 0.25, 3)
MP = {"kp1": 120., "kp2": 1.3, "ki1": 180., "ki2": 1.8, "kd1": 15., "kd2": 0.25}
XP = {"kp1": 2., "kp2": 60., "ki1": 2., "ki2": 60., "kd1": 0.3, "kd2": 6.}
mk = lambda d: {**{k: (v/12, v*12, 1, v) for k, v in d.items()}, "tf": (0.05, 0.6, 1, 0.15)}
mb = lambda d: {**mk(d), "be": (0., .8, 0, .25)}
NRM = {"alpha": (0.02, 10.0, 1, .22), "kd": (0., 40., 0, 2.8), "eps": (1e-3, 2., 1, .06), "lam": (.92, .999, 0, .985),
       "beta": (.3, .95, 0, .78), "be": (0., .8, 0, .25), "w1": (.1, 15., 1, .85), "w2": (.1, 15., 1, 2.4)}
MFF = {"rho": (5e-4, 10., 1, .06), "lu": (1e-6, 50., 1, .01), "eta": (1e-4, 1., 1, .08), "mu": (1e-3, 5., 1, .5), "r1": (1e-3, 10., 1, .5)}

SCEN = {
    "s1": dict(ts=.1, n=450, tc=1.1, ctrl={
        "PID": (pid_space(.65, .55, .35, .25), lambda p: PID(p, .1, -10., 10.)),
        "NR-PD": (nr_space(.052, 2.8, .18, .99, .90, .25, 8), lambda p: NRPD(p, "rls", CF1)),
        "NR-PD, fixed gain": (fix_space(.035), lambda p: NRPD(p, "none", CF1))}),
    "s2": dict(ts=.1, n=450, tc=1.4, ctrl={
        "PID": (pid_space(.28, .35, .08, .25), lambda p: PID(p, .1, -10., 10.)),
        "NR-PD": (nr_space(.075, 2.2, .12, .96, .84, .20, 4), lambda p: NRPD(p, "rls", CF2)),
        "NR-PD, fixed gain": (fix_space(.03), lambda p: NRPD(p, "none", CF2))}),
    "drift": dict(ts=.1, n=480, tc=1.0, ctrl={
        "PID": (S4PID, lambda p: PID(p, .1, -10., 10.)),
        "MRAC-MIT": (MRAC_SP, lambda p: MRAC(p, .1)),
        "NR-PD (ARX-RLS)": (S4NR, lambda p: NRPD(p, "arx", CF4)),
        "NR-PD, fixed gain": (fix_space(.03), lambda p: NRPD(p, "none", CF4))}),
    "thermal": dict(ts=.2, n=600, tc=14., ctrl={
        "PID": (pid_space(2.6, .18, 1.2, .5), lambda p: PID(p, .2, 0., 100., .5, Q10)),
        "NR-PD (ARX-RLS)": (nr_space(.08, 2.5, .12, .97, .72, .25, 3), lambda p: NRPD(p, "arx", CF5)),
        "NR-PD, fixed gain": (fix_space(.1), lambda p: NRPD(p, "none", CF5))}),
    "cstr": dict(ts=.05, n=360, tc=1.0, ctrl={
        "PID (F-CA, Tc-T)": (mk(MP), lambda p: PIDMIMO(p, .05, False)),
        "PID (F-T, Tc-CA)": (mk(XP), lambda p: PIDMIMO(p, .05, True)),
        "PID matched (F-CA, Tc-T)": (mb(MP), lambda p: PIDMATCH(p, .05, False)),
        "PID matched (F-T, Tc-CA)": (mb(XP), lambda p: PIDMATCH(p, .05, True)),
        "MFAC": ({"rho": (.0005, 10., 1, .06), "lu": (.01, 50., 1, 4.5), "eta": (1e-4, 1., 1, .08), "mu": (.05, 5., 1, .5)},
                 lambda p: MFAC(p, J0())),
        "MFAC-FFDL": (MFF, lambda p: MFACFF(p, AB0())),
        "MFAC-FFDL, fixed model": ({k: MFF[k] for k in ("rho", "lu", "r1")}, lambda p: MFACFF(p, AB0(), False)),
        "Linearized MPC": ({"R": (1e-4, 40., 1, 2.5), "a": (.6, .99, 0, .86), "q2": (.1, 10., 1, 2.)}, lambda p: MPC(p, J0())),
        "NR-PD": (NRM, lambda p: NRMIMO(p, J0())),
        "NR-PD, fixed J0": (NRM, lambda p: NRMIMO(p, J0(), False))}),
}
EST = {k: S4NR[k] for k in ("lam", "beta", "be", "delay")}   # same ranges as NR-PD
NRF = {"alpha": (.005, 1., 1, .1), "N": (3, 40, 0, 12), "be": S4NR["be"]}
def imc_fixed(p):
    """Non-adaptive version of the self-tuning PID: same law, filter and limiters, with fixed unit gain and fixed time constant tau0."""
    n = len(p["lc"]); q = {**p, "lam": np.ones(n), "beta": np.zeros(n), "delay": np.ones(n)}
    return STPID(q, {**CF4, "dz": 1e9, "dz2": 1e9}, .1, tau_est=False)


SCEN["drift"]["ctrl"].update({
    "IMC-PID, fixed model": ({"lc": (.05, 10., 1, 1.), "th": (.1, 2., 1, .3), "tau0": (.2, 5., 1, 1.15), "be": S4NR["be"]}, imc_fixed),
    "Self-tuning PID": ({"lc": (.05, 10., 1, 1.), "th": (.1, 2., 1, .3), **EST}, lambda p: STPID(p, CF4, .1)),
    "NR flow, nominal model": (NRF, lambda p: NRFLOW(p, CF4, .1, (1.2, 1.3, .75))),
    "NR flow, ARX-RLS model": ({**NRF, **EST}, lambda p: NRFLOW(p, CF4, .1))})
SCEN["drift_blind"] = SCEN["drift"]   # same controllers; only the tuning set changes
_J0 = None
_EQ = None
_AB = None


def equilibrium():
    global _EQ
    if _EQ is None:
        pl = CSTR(.05, np.array([.5]), np.array([350.]), np.array([2.092]))
        for _ in range(200): y = pl.step(100., 300., 0., 0.)
        _EQ = y[0]
    return _EQ


def J0():
    """Normalized nominal Jacobian."""
    global _J0
    if _J0 is None:
        y0 = equilibrium(); cols = []
        for du in (np.array([5., 0.]), np.array([0., 2.])):
            pl = CSTR(.05, y0[:1], y0[1:], np.array([2.092]))
            for _ in range(150): y = pl.step(100. + du[0], 300. + du[1], 0., 0.)
            cols.append((y[0] - y0)/YS/(du/US).sum())
        _J0 = np.stack(cols, 1)
    return _J0


def AB0():
    """Normalized one-step nominal model at the equilibrium: dy(k+1) = A dy(k) + B du(k) (central differences)."""
    global _AB
    if _AB is None:
        y0, e = equilibrium(), 1e-3
        f = lambda dy, du: CSTR(.05, y0[:1] + dy[:1]*YS[0], y0[1:] + dy[1:]*YS[1], np.array([2.092])).step(U0[0] + du[0]*US[0], U0[1] + du[1]*US[1], 0., 0.)[0]
        z, g = np.zeros(2), lambda a, b: (f(a, b) - f(-a, -b))/YS/(2*e)
        _AB = (np.stack([g(i, z) for i in np.eye(2)*e], 1), np.stack([g(z, i) for i in np.eye(2)*e], 1))
    return _AB


# ============================ RANDOM SCENARIOS ================================
def steps(t, times, vals, base=0.0):
    r = np.full(len(t), base)
    for a, v in zip(times, vals): r[t >= a] = v
    return r


def make(name, rng, drift=True):
    """One random scenario: setpoints, times, parameters, load and noise."""
    S = SCEN[name]; n, ts = S["n"], S["ts"]; t = np.arange(n)*ts; U = rng.uniform
    if name in ("s1", "s2"):
        tm = [U(1, 3), U(14, 18), U(30, 34)]; td = U(22, 26)
        if name == "s1":
            v = [U(1, 3), U(1, 4), U(.5, 3)]; pr = [1.5*U(.85, 1.15), 1.2*U(.85, 1.15), .7*U(.85, 1.15)]; d = U(-1., -.4)
            ss = [x/pr[0] for x in v]
        else:
            v = [U(.6, 1.8), U(5, 6.3), U(1.5, 3)]; pr = [6.5*U(.95, 1.15), .85*U(.9, 1.05)]; d = U(-1.2, -.5)
            g = np.linspace(-10, 10, 4001); gy = (pr[0]*np.tanh(.4*g) + .15*g)/pr[1]; ss = list(np.interp(v, gy, g))
        tv0 = np.abs(np.diff([0] + ss)).sum() + abs(d)/(1 if name == "s1" else 1.5)
        return dict(r=steps(t, tm, v), d=steps(t, [td], [d]), noise=rng.normal(0, .02, n), par=pr,
                    iae0=np.abs(np.diff([0] + v)).sum()*S["tc"], tv0=tv0)
    if name.startswith("drift"):
        tm = [U(1, 3), U(9, 13), U(22, 26), U(37, 41)]; v = [U(1, 3), U(2, 4), U(1, 2.5), U(2, 4)]
        pre = [U(.95, 1.45), U(1.1, 1.5), U(.65, .85)]; post = [U(2.6, 4.), U(1.4, 1.8), U(.45, .65)]
        if not drift: post = pre
        d = U(-.9, -.4); g = [pre[0], pre[0], post[0], post[0]]; ss = [x/k for x, k in zip(v, g)]
        tv0 = np.abs(np.diff([0] + ss)).sum() + abs(d) + 0.0
        return dict(r=steps(t, tm, v), d=steps(t, [34.], [d]), noise=rng.normal(0, U(.015, .04), n), par=pre + post,
                    iae0=np.abs(np.diff([0] + v)).sum(), tv0=tv0)
    if name == "thermal":
        tm = [U(3, 7), U(42, 48), U(82, 88)]; v = [U(42, 55), U(56, 68), U(40, 52)]
        pr = [18*U(.85, 1.15), .045*U(.9, 1.15), 10.5*U(.85, 1.15), .072*U(.9, 1.15)]
        a, d = U(93, 98), U(-.8, -.3); ss = [(x - 25)/(pr[i]*pr[i+1]) for x, i in zip(v, (0, 2, 2))]
        return dict(r=steps(t, tm, v, 25.), d=np.where((t >= a) & (t <= a + 10), d, 0.), noise=rng.normal(0, .08, n), par=pr,
                    iae0=np.abs(np.diff([25] + v)).sum()*S["tc"], tv0=np.abs(np.diff([0] + ss)).sum() + 2*abs(d)/pr[3])
    y0 = equilibrium()
    while True:  # only setpoints reachable with the available inputs are accepted
        tm = [U(1, 2), U(6, 7), U(13, 14)]; ua = 2.092*U(.95, 1.05); d1, d2 = U(.03, .15), U(-6, 3); td = U(9.5, 11)
        ca = [y0[0] + U(-.13, -.04), y0[0] + U(-.02, .08)]; T = [y0[1] + U(2, 10), y0[1] + U(-5, 2)]
        seg = [(ca[0], y0[1], 0, 0), (ca[0], T[0], 0, 0), (ca[0], T[0], d1, d2), (ca[1], T[1], d1, d2)]
        us = np.array([CSTR.steady_u(c, x, ua, p, q) for c, x, p, q in seg])
        if (us > ULO + [8, 6]).all() and (us < UHI - [15, 6]).all(): break
    r = np.stack([steps(t, [tm[0], tm[2]], ca, y0[0]), steps(t, tm[1:], T, y0[1])], 1)
    nz = np.stack([rng.normal(0, .0025, n), rng.normal(0, .12, n)], 1)
    return dict(r=r, d=np.stack([steps(t, [td], [d1]), steps(t, [td], [d2])], 1), noise=nz, par=[ua],
                iae0=(np.abs(np.diff(r, axis=0))/YS).sum()*S["tc"], tv0=(np.abs(np.diff(np.vstack([U0, us]), axis=0))/US).sum())


# ============================ SIMULATION AND METRICS ==========================
def simulate(name, build, params, sc, lag=0):
    """params: dict of vectors (C,); sc: list of S scenarios -> results (C, S)."""
    S = SCEN[name]; n, ts = S["n"], S["ts"]; C, m = len(next(iter(params.values()))), len(sc)
    p = {k: np.repeat(v, m) for k, v in params.items()}
    st = lambda key: np.tile(np.stack([s[key] for s in sc]), (C,) + (1,)*sc[0][key].ndim)
    r, d, nz = st("r"), st("d"), st("noise"); par = [np.tile([s["par"][i] for s in sc], C).astype(float) for i in range(len(sc[0]["par"]))]
    B = C*m; ctl = build(p)
    with np.errstate(all="ignore"):
        if name == "cstr":
            y0 = equilibrium(); pl = CSTR(ts, np.full(B, y0[0]), np.full(B, y0[1]), par[0])
            Y, U = np.zeros((B, n, 2)), np.zeros((B, n, 2)); y = np.tile(y0, (B, 1))
            for k in range(n):
                Y[:, k] = y; u = ctl.step(k, r[:, k], y + nz[:, k]); U[:, k] = u
                y = pl.step(u[:, 0], u[:, 1], d[:, k, 0], d[:, k, 1])
            e, du = (r - Y)/YS, np.diff(U, axis=1)/US
            M = dict(iae=np.abs(e).sum((1, 2))*ts, ise=(e**2).sum((1, 2))*ts, tv=np.abs(du).sum((1, 2)),
                     iae_ca=np.abs(e[:, :, 0]).sum(1)*ts*YS[0], iae_t=np.abs(e[:, :, 1]).sum(1)*ts*YS[1], peak=Y[:, :, 1].max(1))
        else:
            if name == "s1": pl = Linear2(ts, par[:3])
            elif name == "s2": pl = TanhPlant(ts, *par)
            elif name == "thermal": pl = Thermal(ts, *par)
            else: pl = Linear2(ts, par[:3], par[3:], 200, 2)
            Y, U = np.zeros((B, n)), np.zeros((B, n)); y = pl.y; q = Q12 if name == "thermal" else (lambda x: x)
            for k in range(n):
                Y[:, k] = y; ym = Y[:, max(k - lag, 0)] if lag else y
                U[:, k] = ctl.step(k, r[:, k], q(ym + nz[:, k]), U); y = pl.step(k, U, d[:, k])
            e, du = r - Y, np.diff(U, axis=1); h = {"thermal": 300}.get(name, 200)
            M = dict(iae=np.abs(e).sum(1)*ts, ise=(e**2).sum(1)*ts, tv=np.abs(du).sum(1), durms=np.sqrt((du**2).mean(1)),
                     iae_post=np.abs(e[:, h:]).sum(1)*ts, tv_post=np.abs(np.diff(U[:, h:], axis=1)).sum(1), emax=np.abs(e).max(1))
    M = {k: np.nan_to_num(v, nan=1e6, posinf=1e6).reshape(C, m) for k, v in M.items()}
    return M, dict(Y=Y, U=U, r=r, J=np.stack(ctl.log, 1) if getattr(ctl, "log", None) else None)


def cost(M, sc, goal):
    J = np.minimum(M["iae"]/np.array([s["iae0"] for s in sc]), 1e3)
    if goal == "balanced": J = J + LAMBDA_TV*np.minimum(M["tv"]/np.array([s["tv0"] for s in sc]), 1e4)
    return J.mean(1)


def decode(space, x):
    out = {}
    for i, (k, (lo, hi, lg, _)) in enumerate(space.items()):
        out[k] = np.exp(np.log(lo) + x[:, i]*np.log(hi/lo)) if lg else lo + x[:, i]*(hi - lo)
    return out


def encode0(space):
    return np.array([np.log(v/lo)/np.log(hi/lo) if lg else (v - lo)/(hi - lo) for lo, hi, lg, v in space.values()])


def tune(name, space, build, sc, goal, rs, pen=None):
    """One independent tuning: ROUNDS x POP evaluations (half global, half local)."""
    rng = np.random.default_rng([7, rs]); X, F = np.zeros((0, len(space))), np.zeros(0)
    for rd in range(ROUNDS):
        if rd < ROUNDS//2:
            x = rng.random((POP, len(space)))
            if rd == 0: x[0] = encode0(space)
        else:
            top = X[np.argsort(F)[:5]]; sg = [.12, .08, .05, .03][rd - ROUNDS//2]
            x = clip(top[rng.integers(0, 5, POP)] + rng.normal(0, sg, (POP, len(space))), 0, 1)
        M, _ = simulate(name, build, decode(space, x), sc)
        c = cost(M, sc, goal) + (pen(decode(space, x)) if pen else 0)   # pen: optional penalty (robustness constraint)
        X, F = np.vstack([X, x]), np.append(F, c)
    i = int(np.argmin(F))
    return {k: float(v[0]) for k, v in decode(space, X[i][None]).items()}, float(F[i])


def scenarios(name):
    base = "drift" if name == "drift_blind" else name; code = list(SCEN).index(base)
    tr, te = np.random.default_rng([1000, code]), np.random.default_rng([3000, code])
    return ([make(name, tr, drift=name != "drift_blind") for _ in range(N_TRAIN)], [make(name, te) for _ in range(N_TEST)])


def _job(a):
    name, goal, cn, rs = a
    space, build = SCEN[name]["ctrl"][cn]; train, test = scenarios(name)
    if goal == "published": p, f = {k: float(v[3]) for k, v in space.items()}, 0.0
    else: p, f = tune(name, space, build, train, goal, rs)
    M, _ = simulate(name, build, {k: np.array([v]) for k, v in p.items()}, test)
    return p, f, {k: v[0].tolist() for k, v in M.items()}


def run(name, workers=9, only=None):  # only: substrings separated by |; tunes those controllers and keeps the rest
    hit = lambda c: not only or any(q in c for q in only.split("|"))
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    jobs = [(name, g, c, rs) for g in ("published", "error", "balanced") for c in SCEN[name]["ctrl"] if hit(c)
            for rs in range(1 if g == "published" else RESTARTS)]
    with Pool(workers) as pool: out = pool.map(_job, jobs, chunksize=1)
    res = json.load(open(os.path.join(OUT, f"{name}.json"))) if only else {}
    for g in ("published", "error", "balanced"):
        for c, (space, _) in SCEN[name]["ctrl"].items():
            if not hit(c): continue
            o = [x for j, x in zip(jobs, out) if j[1:3] == (g, c)]
            p, f, te = o[int(np.argmin([x[1] for x in o]))]
            x = encode0({k: (lo, hi, lg, p[k]) for k, (lo, hi, lg, _) in space.items()})
            edge = [k for k, v in zip(space, x) if g != "published" and not .01 < v < .99]
            allm = [float(np.mean(q[2]["iae"])) for q in o]; allt = [float(np.mean(q[2]["tv"])) for q in o]
            res[f"{g}|{c}"] = dict(params=p, train_cost=f, evals=0 if g == "published" else len(o)*POP*ROUNDS, at_bound=edge,
                                   test=te, all_train=[q[1] for q in o], all_test_iae=allm, all_test_tv=allt, all_params=[q[0] for q in o])
            i, tv = np.array(te["iae"]), np.array(te["tv"])
            print(f"{name:11s} {g:9s} {c:18s} IAE {i.mean():7.2f} sd {i.std():6.2f} TV {tv.mean():8.2f} | 10 sint.: med {np.median(allm):7.2f} "
                  f"[{min(allm):.2f}, {max(allm):.2f}] TV med {np.median(allt):.1f} limite {edge}")
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)


# ============================ VALIDATION AGAINST THE INITIAL CODE =============
def nominal(name):
    """Single scenario of the initial version of the study."""
    S = SCEN[name]; n, ts = S["n"], S["ts"]; t = np.arange(n)*ts
    if name in ("s1", "s2"):
        g = np.random.default_rng(42); a, b = g.normal(0, .02, n), g.normal(0, .02, n)
        if name == "s1": return dict(r=steps(t, [2, 16, 32], [2, 3.5, 1.5]), d=steps(t, [23], [-.8]), noise=a, par=[1.5, 1.2, .7], iae0=1, tv0=1)
        return dict(r=steps(t, [2, 16, 32], [1, 6.5, 2]), d=steps(t, [23], [-1.2]), noise=b, par=[6.5, .85], iae0=1, tv0=1)
    if name.startswith("drift"):
        return dict(r=steps(t, [2, 11, 23, 39], [2, 3.5, 1.5, 3]), d=steps(t, [34], [-.7]), noise=np.random.default_rng(7).normal(0, .02, n),
                    par=[1.2, 1.3, .75, 3.4, 1.6, .55], iae0=1, tv0=1)
    if name == "thermal":
        return dict(r=steps(t, [5, 45, 85], [50, 65, 45], 25.), d=np.where((t >= 95) & (t <= 105), -.6, 0.),
                    noise=np.random.default_rng(99).normal(0, .08, n), par=[18., .045, 10.5, .072], iae0=1, tv0=1)
    y0 = equilibrium(); g = np.random.default_rng(2026); nz = np.stack([g.normal(0, .0025, n), g.normal(0, .12, n)], 1)
    r = np.stack([steps(t, [1.5, 13.5], [y0[0] - .12, y0[0] + .08], y0[0]), steps(t, [6.5, 13.5], [y0[1] + 10, y0[1] - 4], y0[1])], 1)
    return dict(r=r, d=np.stack([steps(t, [10], [.15]), steps(t, [10], [-6.])], 1), noise=nz, par=[2.092], iae0=1, tv0=1)


def validate():
    ref = {("s1", "PID"): ("iae", 10.4006), ("s1", "NR-PD"): ("iae", 20.3684), ("s2", "PID"): ("iae", 22.7185), ("s2", "NR-PD"): ("iae", 28.2570),
           ("drift", "PID"): ("iae_post", 126.2900), ("drift", "MRAC-MIT"): ("iae_post", 35.8563), ("drift", "NR-PD (ARX-RLS)"): ("iae_post", 27.6203),
           ("thermal", "PID"): ("iae_post", 138.43), ("thermal", "NR-PD (ARX-RLS)"): ("iae_post", 389.63),
           ("cstr", "PID (F-CA, Tc-T)"): ("iae", 5.9502), ("cstr", "MFAC"): ("iae", 21.1485), ("cstr", "Linearized MPC"): ("iae", 11.0537),
           ("cstr", "NR-PD"): ("iae", 6.1676)}
    ok = True
    for (nm, cn), (key, val) in ref.items():
        sp, build = SCEN[nm]["ctrl"][cn]; p = {k: np.array([float(v[3])]) for k, v in sp.items()}
        x = simulate(nm, build, p, [nominal(nm)], lag=1 if nm in ("s1", "s2") else 0)[0][key][0, 0]
        good = abs(x - val) < 6e-3*max(1, val)/1; ok &= good
        print(f"{nm:8s} {cn:18s} publicado {val:9.4f} vectorizado {x:9.4f} {'OK' if good else 'DIFERENTE'}")
    print("VALIDACION", "OK" if ok else "FALLIDA")


if __name__ == "__main__":
    validate() if sys.argv[1] == "validate" else run(sys.argv[2], only=sys.argv[3] if len(sys.argv) > 3 else None)
