"""Numerical verification of Theorem 1 (regional stability of the NR-PD loop).

State z = [x~, e_f(k-1), u~(k-1), ..., u~(k-d)] (deviations from the equilibrium).
SISO:  A(kappa) = A0 + kappa*B1*H is affine in kappa = s*alpha*J/(J^2+eps); the LMI at two vertices is enough.
MIMO:  A(K) = A0 + B1*(K0 + D)*H with ||D||_2 <= delta; LMI by the S-lemma.
The LMIs are solved with a barrier method written here (NumPy only), and each certificate
is then checked independently with eigenvalues.
"""
import json
import os
import sys

import numpy as np

import fair_benchmark as fb

R = {s: json.load(open(os.path.join(fb.OUT, f"{s}.json"))) for s in fb.SCEN}
S_MIN = 0.5  # smallest admitted factor of the slew-rate limiter
sr = lambda A: np.abs(np.linalg.eigvals(A)).max()


# ------------------------------ LMI solution ---------------------------------
def dlyap(A, Q):
    n = len(A); return np.linalg.solve(np.eye(n*n) - np.kron(A.T, A.T), Q.ravel()).reshape(n, n)


def solve_lmi(n, blocks, extra=0, lo=1e-3, hi=1e3, iters=60):
    """min t s.t. blocks(P, tau) <= t I, lo I <= P <= hi I, tau > 0. Returns (P, tau, t)."""
    E = []
    for i in range(n):
        for j in range(i, n):
            M = np.zeros((n, n)); M[i, j] = M[j, i] = 1; E.append(M)
    m = len(E); N = m + extra + 1; x = np.zeros(N)
    x[[k for k, M in enumerate(E) if np.trace(M)]] = 1.0; x[m:m+extra] = 1.0
    P_ = lambda v: sum(a*M for a, M in zip(v[:m], E))
    Z = np.zeros((n, n)); base = [[np.array(b) for b in blocks(M, np.zeros(extra))] for M in E]
    base += [[np.array(b) for b in blocks(Z, np.eye(extra)[i])] for i in range(extra)]
    nb = len(base[0]); D = []
    for b in range(nb): D.append(np.array([-g[b] for g in base] + [np.eye(len(base[0][b]))]))
    D.append(np.array(E + [Z]*(extra + 1))); D.append(-D[-1])
    if extra:
        q = np.zeros((N, extra, extra))
        for i in range(extra): q[m+i, i, i] = 1
        D.append(q)
    C = [np.zeros_like(d[0]) for d in D]; C[nb] = -lo*np.eye(n); C[nb+1] = hi*np.eye(n)
    F = lambda v: [c + np.tensordot(v, d, 1) for c, d in zip(C, D)]
    x[-1] = max(np.linalg.eigvalsh(np.tensordot(x[:-1], -d[:-1], 1)).max() for d in D[:nb]) + 1.0
    mu = 1.0
    for _ in range(iters):
        for _ in range(12):
            g = np.zeros(N); g[-1] = 1/mu; H = np.zeros((N, N))
            for f, d in zip(F(x), D):
                W = np.linalg.solve(f, d.transpose(1, 0, 2).reshape(len(f), -1)).reshape(len(f), N, len(f)).transpose(1, 0, 2)
                g -= np.trace(W, axis1=1, axis2=2); H += np.einsum("aij,bji->ab", W, W)
            dx = -np.linalg.solve(H + 1e-12*np.eye(N), g); dec = -g @ dx; a = 1.0
            while a > 1e-10 and min(np.linalg.eigvalsh((f + f.T)/2).min() for f in F(x + a*dx)) <= 0: a *= .5
            x = x + (a if a == 1 else .9*a)*dx
            if dec < 1e-3: break
        if x[-1] < -1e-7 or mu < 1e-9: break
        mu *= .3
    return P_(x), x[m:m+extra], x[-1]


def certify(As):
    """Common P for a list of matrices (or None) and rate rho checked with eigenvalues."""
    if max(sr(A) for A in As) >= 1: return None
    n = len(As[0]); Pm = dlyap(np.mean(As, 0), np.eye(n)) if sr(np.mean(As, 0)) < 1 else sum(dlyap(A, np.eye(n)) for A in As)
    Pm = Pm/np.trace(Pm)*n; T = np.linalg.cholesky(Pm).T; Ti = np.linalg.inv(T); B = [T @ A @ Ti for A in As]
    P, _, t = solve_lmi(n, lambda P, _: [M.T @ P @ M - P for M in B])
    if t >= 0: return None
    P = T.T @ P @ T; L = np.linalg.cholesky(P).T; Li = np.linalg.inv(L)
    rho = max(np.linalg.norm(L @ A @ Li, 2) for A in As)
    return (P, rho) if rho < 1 and np.linalg.eigvalsh(P).min() > 0 else None


# ------------------------------ SISO models -----------------------------------
def siso(A, B, Cc, d, p):
    """A0, B1, H with u(k) = u(k-1) + kappa*H z and x(k+1) = A x + B u(k-d), d >= 1."""
    nx = len(A); n = nx + 1 + d; be, kd = p["be"], p["kd"]; c = np.zeros(n); c[:nx] = -Cc
    H = (1 + kd)*(1 - be)*c; H[nx] += (1 + kd)*be - kd
    A0 = np.zeros((n, n)); A0[:nx, :nx] = A; A0[:nx, nx + d] = B          # u(k-d) = last delay state
    A0[nx] = (1 - be)*c; A0[nx, nx] += be; A0[nx+1, nx+1] = 1
    for j in range(1, d): A0[nx+1+j, nx+j] = 1
    B1 = np.zeros(n); B1[nx+1] = 1
    return A0, B1, H


def lin2(g, w, z, ts=.1):
    P, Q, U = fb.Linear2._map(ts, *(np.array([v]) for v in (g, w, z)))
    return np.array([[P[0][0], Q[0][0]], [P[1][0], Q[1][0]]]), np.array([U[0][0], U[1][0]]), np.array([1., 0.])


def first(pole, gain, ts):
    a = np.exp(-pole*ts); return np.array([[a]]), np.array([(1 - a)*gain]), np.array([1.])


def interval(p, cfg):
    f = lambda J: J/(J*J + p["eps"]); a, b = cfg["jmin"], cfg["jmax"]; s = np.sqrt(p["eps"])
    return p["alpha"]*min(f(a), f(b)), p["alpha"]*(f(s) if a <= s <= b else max(f(a), f(b)))


def crit(M):
    A0, B1, H = M; k = np.geomspace(1e-5, 20, 6000); i = np.argmax([sr(A0 + x*np.outer(B1, H)) >= 1 for x in k]); return k[i]


def max_cert(M, lo, kc):
    A0, B1, H = M; V = lambda x: A0 + x*np.outer(B1, H); a, b = lo, kc; best = certify([V(lo), V(lo*1.0001)])
    if best is None: return None, None
    for _ in range(11):
        m = (a + b)/2; c = certify([V(lo), V(m)])
        if c: a, best = m, c
        else: b = m
    return a, best


def region_step(M, cert, K, nx, d, dumax, margin, kmax):
    """Largest setpoint step (from rest) inside the certified invariant set."""
    A0, B1, H = M; P, rho = cert; Pi = np.linalg.inv(P); n = len(A0); eu = np.zeros(n); eu[nx+1] = 1
    c = min((dumax/S_MIN/kmax)**2/(H @ Pi @ H), margin**2/(eu @ Pi @ eu))
    z = np.zeros(n); z[0] = -1.0; z[nx+1:] = -1.0/K
    return np.sqrt(c/(z @ P @ z))


def noise_bound(M, cert, k0, k1, be, kd, nx, dumax, margin):
    """Largest constant |noise| that keeps Omega_c invariant: wbar <= (1 - rho)*c with c compatible with the limiters."""
    A0, B1, H = M; P, rho = cert; Pi = np.linalg.inv(P); eu = np.eye(len(P))[nx+1]; h = (1 + kd)*(1 - be); w = 0
    for k in (k0, k1):
        N = np.zeros(len(P)); N[nx] = -(1 - be); N[nx+1] = -k*h; w = max(w, np.sqrt(N @ P @ N))
    sH, sU = np.sqrt(H @ Pi @ H), np.sqrt(eu @ Pi @ eu)
    return min((1 - rho)*margin/sU/w, (1 - rho)*(dumax/S_MIN/k1)/sH/(w + (1 - rho)*h/sH))


def coverage():
    """Number of test plants (out of 50) with a certificate for every admissible estimate."""
    out = {}
    for s, cn, cfg, d in (("s1", "NR-PD", fb.CF1, 3), ("s2", "NR-PD", fb.CF2, 2), ("drift", "NR-PD (ARX-RLS)", fb.CF4, 2),
                          ("drift_blind", "NR-PD (ARX-RLS)", fb.CF4, 2), ("thermal", "NR-PD (ARX-RLS)", fb.CF5, 2)):
        T = [t["par"] for t in fb.scenarios(s)[1]]
        if s == "s1": L = {"": [lin2(*x) for x in T]}
        elif s == "s2": L = {u: [first(x[1], (x[0]*.4/np.cosh(.4*u)**2 + .15)/x[1], .1) for x in T] for u in (.4, 2.7)}
        elif s == "thermal": L = {"before": [first(1/x[0], x[0]*x[1], .2) for x in T], "after": [first(1/x[2], x[2]*x[3], .2) for x in T]}
        else: L = {"before": [lin2(*x[:3]) for x in T], "after": [lin2(*x[3:]) for x in T]}
        for g in ("error", "balanced"):
            p = R[s][f"{g}|{cn}"]["params"]; k0, k1 = interval(p, cfg)
            for l, X in L.items():
                n = 0
                for x in X:
                    M = siso(*x, d, p); n += k1 < crit(M) and certify([M[0] + k*np.outer(M[1], M[2]) for k in (S_MIN*k0, k1)]) is not None
                out[f"{s}|{l}|{g}"] = int(n); print("cobertura", s, l, g, n, flush=True)
    json.dump(out, open(os.path.join(fb.OUT, "stability_cover.json"), "w"), indent=1)


def main(part):
    out = {}; rng = np.random.default_rng(5)
    cases = [("s1", "SISO linear", "NR-PD", fb.CF1, lin2(1.5, 1.2, .7), 3, 1.5, 6.5)]
    for u in (.4, 2.7):
        g = 6.5*.4/np.cosh(.4*u)**2 + .15; cases.append(("s2", f"SISO nonlinear, u*={u}", "NR-PD", fb.CF2, first(.85, g/.85, .1), 2, g/.85, 10 - u))
    cases += [("drift", "Drift plant, before", "NR-PD (ARX-RLS)", fb.CF4, lin2(1.2, 1.3, .75), 2, 1.2, 5.5),
              ("drift", "Drift plant, after", "NR-PD (ARX-RLS)", fb.CF4, lin2(3.4, 1.6, .55), 2, 3.4, 7.5),
              ("thermal", "Thermal, before", "NR-PD (ARX-RLS)", fb.CF5, first(1/18., .81, .2), 2, .81, 20.),
              ("thermal", "Thermal, after", "NR-PD (ARX-RLS)", fb.CF5, first(1/10.5, .756, .2), 2, .756, 20.)]
    cases += [("drift_blind", "Blind drift, before", *cases[3][2:]), ("drift_blind", "Blind drift, after", *cases[4][2:])]
    print(f"{'caso':28s} {'obj':9s} {'k_min':>8s} {'k_max':>8s} {'k_cert':>8s} {'k_crit':>8s} {'rho':>8s} total  escalon  J minimo admisible / K")
    for s, lab, cn, cfg, (A, B, C), d, K, mar in (cases if part == "siso" else []):
        for g in ("error", "balanced"):
            p = R[s][f"{g}|{cn}"]["params"]; M = siso(A, B, C, d, p); k0, k1 = interval(p, cfg); kc = crit(M)
            hi, ce = max_cert(M, S_MIN*k0, kc); full = certify([M[0] + x*np.outer(M[1], M[2]) for x in (S_MIN*k0, k1)]) if k1 < kc else None
            use, ku = (full, k1) if full else (ce, hi)
            # direct check: arbitrary sequences of kappa in the certified interval
            P, rho = use; z = rng.normal(size=(2000, len(P))); worst = 0
            for _ in range(200):
                V0 = np.einsum("bi,ij,bj->b", z, P, z); k = np.where(rng.random(2000) < .5, rng.choice([S_MIN*k0, ku], 2000), rng.uniform(S_MIN*k0, ku, 2000))
                z = z @ M[0].T + (k*(z @ M[2]))[:, None]*M[1]; worst = max(worst, np.sqrt((np.einsum("bi,ij,bj->b", z, P, z)/V0).max())); z /= np.abs(z).max(1)[:, None]
            # smallest estimate that keeps kappa <= k_cert
            Js = np.linspace(cfg["jmin"], cfg["jmax"], 4000); ok = p["alpha"]*Js/(Js**2 + p["eps"]) <= hi; Jl = Js[np.argmax(ok)] if ok.any() else np.nan
            st = region_step(M, use, K, len(A), d, cfg["dumax"], mar, ku)
            nb = noise_bound(M, full, S_MIN*k0, k1, p["be"], p["kd"], len(A), cfg["dumax"], mar) if full else None
            print("   ruido admisible", nb)
            out[f"{lab}|{g}"] = dict(noise=nb, kmin=k0, kmax=k1, kcert=hi, kcrit=kc, rho=rho, full=bool(full), step=st, Jlow=Jl, Jlow_ratio=Jl/K, worst=worst)
            print(f"{lab:28s} {g:9s} {k0:8.4f} {k1:8.4f} {hi:8.4f} {kc:8.4f} {rho:8.5f} {'SI ' if full else 'no '} {st:8.3f} {Jl:7.3f} / {Jl/K:.2f}   V peor caso {worst:.5f}")

    # boundary of the (alpha, eps) map: frozen loop with J = K
    p = R["drift"]["error|NR-PD (ARX-RLS)"]["params"]; kc = crit(siso(*lin2(3.4, 1.6, .55), 2, p))
    b = [kc*(3.4**2 + e)/3.4 for e in (1e-3, 1.)]; out["map"] = dict(alpha_crit=b); print("frontera predicha alpha (eps=1e-3, 1):", b)
    if part == "siso":  # final value of J near the simulated boundary (200 s, no noise)
        n0 = fb.SCEN["drift"]["n"]; fb.SCEN["drift"]["n"] = 2000; sc = fb.nominal("drift"); sc["noise"] = np.zeros(2000)
        for al in (.12, .16, .19, .22, .28):
            q = {k: np.array([v]) for k, v in dict(p, alpha=al).items()}; _, tr = fb.simulate("drift", fb.SCEN["drift"]["ctrl"]["NR-PD (ARX-RLS)"][1], q, [sc]); J = tr["J"][0, -200:]
            print(f"  alpha {al}: J final {J.min():.2f}-{J.max():.2f} (K=3.4), kappa/kcrit {al*J.mean()/(J.mean()**2+p['eps'])/kc:.2f}, |e| final {np.abs(tr['r']-tr['Y'])[0, -200:].max():.4f}")
            out[f"map|{al}"] = dict(J=float(J.mean()))
        fb.SCEN["drift"]["n"] = n0

    # test scenarios with drift: time inside the certified interval
    for s in (("drift", "drift_blind") if part == "time" else ()):
        test = fb.scenarios(s)[1]
        for g in ("error", "balanced"):
            p = R[s][f"{g}|NR-PD (ARX-RLS)"]["params"]; k0, _ = interval(p, fb.CF4)
            _, tr = fb.simulate(s, fb.SCEN[s]["ctrl"]["NR-PD (ARX-RLS)"][1], {k: np.array([v]) for k, v in p.items()}, test)
            J = tr["J"][:, 200:]; ka = p["alpha"]*J/(J**2 + p["eps"]); fr = []; fc = []
            for i, q in enumerate(test):
                M = siso(*lin2(*q["par"][3:]), 2, p); kc = crit(M); hi, _ = max_cert(M, S_MIN*k0, kc)
                fr.append((ka[i] <= hi).mean() if hi else 0.0); fc.append((ka[i] <= kc).mean())
            out[f"time|{s}|{g}"] = dict(cert=float(np.mean(fr)), cert_min=float(np.min(fr)), sub=float(np.mean(fc)))
            print("tiempo certificado tras la deriva", s, g, out[f"time|{s}|{g}"])

    # CSTR: discrete linearization at operating points, uncertainty ||K - K0|| <= delta
    J0 = fb.J0(); y0 = fb.equilibrium(); test = fb.scenarios("cstr")[1]
    def cstr_lin(ca, T, d1=0., d2=0.):
        F, Tc = fb.CSTR.steady_u(ca, T, 2.092, d1, d2); st = lambda c, t, f, tc: fb.CSTR(.05, np.array([c]), np.array([t]), np.array([2.092])).step(np.array([f]), np.array([tc]), d1, d2)[0]
        h = [1e-5, 1e-3, 1e-2, 1e-3]; v = np.array([ca, T, F, Tc]); G = np.array([(st(*(v + np.eye(4)[i]*h[i])) - st(*(v - np.eye(4)[i]*h[i])))/(2*h[i]) for i in range(4)]).T
        return G[:, :2]*fb.YS[None, :]/fb.YS[:, None], G[:, 2:]*fb.US[None, :]/fb.YS[:, None], (F, Tc)
    for g in (("error", "balanced") if part == "cstr" else ()):
        for cn in ("NR-PD", "NR-PD, fixed J0"):
            p = R["cstr"][f"{g}|{cn}"]["params"]; W2 = np.diag([p["w1"]**2, p["w2"]**2]); be, kd = p["be"], p["kd"]
            gain = lambda J: p["alpha"]*np.linalg.solve(J.T @ W2 @ J + p["eps"]*np.eye(2), J.T @ W2); K0 = gain(J0); I = np.eye(2); O = np.zeros((2, 2))
            for lab, op in (("nominal", (y0[0], y0[1])), ("CA-0.12", (y0[0] - .12, y0[1])), ("CA-0.12,T+10", (y0[0] - .12, y0[1] + 10)), ("+carga", (y0[0] - .12, y0[1] + 10, .15, -6.)), ("CA+.08,T-4,+carga", (y0[0] + .08, y0[1] - 4, .15, -6.))):
                Ph, Ga, us = cstr_lin(*op); H = np.hstack([-(1 + kd)*(1 - be)*I, ((1 + kd)*be - kd)*I, O])
                A0 = np.block([[Ph, O, Ga], [-(1 - be)*I, be*I, O], [O, O, I]]); B1 = np.vstack([Ga, O, I]); Ac = A0 + B1 @ K0 @ H; delta = 0.0
                if sr(Ac) < 1:
                    Pm = dlyap(Ac, np.eye(6)); Pm *= 6/np.trace(Pm); T = np.linalg.cholesky(Pm).T; Ti = np.linalg.inv(T); a, b, c = T @ Ac @ Ti, T @ B1, H @ Ti
                    def feas(dl):
                        sc = np.linalg.norm(b, 2)
                        bl = lambda P, t: [np.block([[a.T @ P @ a - P + (t[0]*dl**2)*c.T @ c, a.T @ P @ b/sc], [b.T @ P @ a/sc, b.T @ P @ b/sc**2 - t[0]/sc**2*np.eye(2)]])]
                        return solve_lmi(6, bl, 1, iters=30)[2] < 0
                    lo, hi = 0., 5.
                    for _ in range(12):
                        m = (lo + hi)/2
                        if feas(m): lo = m
                        else: hi = m
                    delta = lo; rg = np.random.default_rng(1)   # check: perturbations of norm delta
                    for _ in range(2000):
                        a_, b_ = rg.normal(size=2), rg.normal(size=2); D_ = delta*np.outer(a_, b_)/np.linalg.norm(a_)/np.linalg.norm(b_)
                        assert sr(A0 + B1 @ (K0 + D_) @ H) < 1
                out[f"cstr|{g}|{cn}|{lab}"] = dict(sr_open=sr(Ph), sr=sr(Ac), delta=delta, K0norm=np.linalg.norm(K0, 2))
                print(f"CSTR {g:9s} {cn:16s} {lab:18s} u*=({us[0]:.0f},{us[1]:.0f}) lazo abierto {sr(Ph):.4f} cerrado(J0) {sr(Ac):.4f} radio delta {delta:.4f} ||K0|| {np.linalg.norm(K0, 2):.3f}", flush=True)
            if cn == "NR-PD":
                q = {k: np.full(50, v) for k, v in p.items()}; c = fb.NRMIMO(q, J0); r, d, nz = (np.stack([s[k] for s in test]) for k in ("r", "d", "noise"))
                pl = fb.CSTR(.05, np.full(50, y0[0]), np.full(50, y0[1]), np.array([s["par"][0] for s in test])); y = np.tile(y0, (50, 1)); D = []
                for k in range(360):
                    u = c.step(k, r[:, k], y + nz[:, k]); y = pl.step(u[:, 0], u[:, 1], d[:, k, 0], d[:, k, 1]); D.append([np.linalg.norm(gain(j) - K0, 2) for j in c.J])
                D = np.array(D); out[f"cstr|{g}|dist"] = dict(med=float(np.median(D)), p95=float(np.percentile(D, 95))); dn = min(v["delta"] for k, v in out.items() if k.startswith(f"cstr|{g}|NR-PD|"))
                out[f"cstr|{g}|dist"]["within"] = float((D <= dn).mean()); print("  ||K-K0|| en pruebas", out[f"cstr|{g}|dist"], "radio minimo", dn)
    json.dump(out, open(os.path.join(fb.OUT, f"stability_{part}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":  # python stability_verification.py siso | time | cstr | cover
    coverage() if sys.argv[1] == "cover" else main(sys.argv[1])
