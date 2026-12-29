"""Two checks on "when to estimate", with all controllers tuned WITHOUT knowledge of the drift:
  1) sweep of the gain change factor (only the gain changes; the dynamics are kept);
  2) fixed PID tuned with a maximum sensitivity constraint Ms <= 2.0 or 1.4 on the nominal plant.
Evaluation: 10 tunings per controller in 50 new scenarios (seed 6000).
Usage: robustness.py [run]  -> results/robustness.json, results/tables/robust.tex, figures/gain_sweep.png
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import fair_benchmark as fb

C = fb.SCEN["drift"]["ctrl"]; GOALS = ("error", "balanced"); MS = (2.0, 1.4)
FAC = (.3, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 3.5)
F = os.path.join(fb.OUT, "robustness.json"); NOM = (1.2, 1.3, .75)
W = np.exp(1j*np.geomspace(1e-3, np.pi, 1500))


def ms(p, gain=1.0):
    """Maximum sensitivity of the discrete loop PID + nominal plant (two samples of delay), without saturation."""
    co = fb.NRFLOW({"alpha": np.ones(1), "N": np.ones(1), "be": np.zeros(1)}, fb.CF4, .1, NOM).co
    P = gain*(co[2]*W**-3 + co[3]*W**-4)/(1 - co[0]/W - co[1]/W**2); g = lambda k: np.asarray(p[k], float)[:, None]
    af = .1/(np.maximum(g("tf"), .1) + .1)
    K = g("kp") + g("ki")*.1/(W - 1) + g("kd")*af*(1 - 1/W)/.1/(1 - (1 - af)/W)
    return (1/np.abs(1 + P*K)).max(1)


def poles(p, gain=1.0):
    """Spectral radius of the same loop (one tuning), to discard unstable loops with a small apparent Ms."""
    co = fb.NRFLOW({"alpha": np.ones(1), "N": np.ones(1), "be": np.zeros(1)}, fb.CF4, .1, NOM).co; out = []
    for kp, ki, kd, tf in zip(*(np.asarray(p[k], float) for k in ("kp", "ki", "kd", "tf"))):
        af = .1/(max(tf, .1) + .1); i, d = np.array([1, -1.]), np.array([1, -(1 - af)])   # in z^-1
        nk = np.polyadd(np.polyadd(kp*np.convolve(i, d), np.convolve([0, ki*.1], d)), np.convolve(kd*af/.1*np.array([1, -1.]), i))
        den = np.convolve(np.convolve([1, -co[0], -co[1]], i), d); num = gain*np.convolve([0, 0, 0, co[2], co[3]], nk)
        n = max(len(den), len(num)); q = np.pad(den, (0, n - len(den))) + np.pad(num, (0, n - len(num))); out.append(np.abs(np.roots(q)).max())
    return np.array(out)


def pen(m):
    return lambda p: np.where((ms(p) > m) | (poles(p) >= 1), 1e3, 0.0)


def fresh(f=None, drift=True):
    g = np.random.default_rng([6000, 0]); sc = [fb.make("drift", g) for _ in range(fb.N_TEST)]
    if f is not None: sc = [{**s, "par": s["par"][:3] + [s["par"][0]*f] + s["par"][1:3]} for s in sc]
    return sc if drift else [{**s, "par": s["par"][:3]*2} for s in sc]


def tune_job(a):
    g, m, r = a; sp, bd = C["PID"]; return fb.tune("drift", sp, bd, fb.scenarios("drift_blind")[0], g, r, pen(m))


def eval_job(a):
    c, ps, k = a; sc = fresh(drift=False) if k == "none" else fresh() if k == "drift" else fresh(k)
    M, _ = fb.simulate("drift", C[c][1], {q: np.array([p[q] for p in ps]) for q in ps[0]}, sc); return M["iae"].tolist(), M["tv_post"].mean(1).tolist()


def run():
    D = json.load(open(os.path.join(fb.OUT, "drift_blind.json"))); A = json.load(open(os.path.join(fb.OUT, "drift.json"))); T = [(g, m, r) for g in GOALS for m in MS for r in range(fb.RESTARTS)]
    with Pool(9) as P:
        o = P.map(tune_job, T, chunksize=1); S = {}
        for g in GOALS:
            for c in C: S[g, c] = (c, D[f"{g}|{c}"]["all_params"], D[f"{g}|{c}"]["all_train"])
            for m in MS: q = [x for t, x in zip(T, o) if t[:2] == (g, m)]; S[g, f"PID, Ms {m}"] = ("PID", [x[0] for x in q], [x[1] for x in q])
            S[g, "PID, drift anticipated"] = ("PID", A[f"{g}|PID"]["all_params"], A[f"{g}|PID"]["all_train"])
        J = [(v[0], v[1], k) for v in S.values() for k in ("none", "drift", *FAC)]; e = P.map(eval_job, J, chunksize=1); i = 0; out = {}
    for (g, n), v in S.items():
        d = dict(all_params=v[1], all_train=v[2], iae={}, tv={})
        if v[0] == "PID": d["ms"] = ms({q: [p[q] for p in v[1]] for q in v[1][0]}).tolist()
        for k in ("none", "drift", *FAC): d["iae"][str(k)], d["tv"][str(k)] = e[i]; i += 1
        out[f"{g}|{n}"] = d
    json.dump(out, open(F, "w"))


FIX = [("PID", "PID"), ("PID, Ms 2.0", r"PID, $M_s \le 2.0$"), ("PID, Ms 1.4", r"PID, $M_s \le 1.4$"), ("NR-PD, fixed gain", "NR-PD, fixed gain"),
       ("IMC-PID, fixed model", "IMC-PID, fixed model"), ("NR flow, nominal model", "NR flow, nominal model")]
ADA = [("MRAC-MIT", "MRAC-MIT"), ("NR-PD (ARX-RLS)", "NR-PD (ARX-RLS)"), ("Self-tuning PID", "Self-tuning PID"), ("NR flow, ARX-RLS model", "NR flow, ARX-RLS model")]


def outputs(D):
    from estimation_effect import ratio
    A = lambda g, c, k: np.array(D[f"{g}|{c}"]["iae"][str(k)]); med = lambda g, c, k: float(np.median(A(g, c, k).mean(1)))
    f = lambda v: f"{v:.2f}" if v < 100 else f"{v:.1f}"; allc = [c for c, _ in FIX + ADA]; r = []
    val = {(c, g, k): med(g, c, k) if k != "tv" else float(np.median(D[f"{g}|{c}"]["tv"]["drift"])) for c in allc + ["PID, drift anticipated"] for g in GOALS for k in ("none", "drift", "tv")}
    def row(c, l, bold=True):
        x = [rf"\textbf{{{f(val[c, g, k])}}}" if bold and val[c, g, k] == min(val[q, g, k] for q in allc) else f(val[c, g, k]) for g in GOALS for k in ("none", "drift", "tv")]
        return f"{l} & " + " & ".join(x) + r" \\"
    r = [r"\multicolumn{7}{@{}l}{\emph{Fixed}} \\"] + [row(*c) for c in FIX] + [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{With online estimation or adaptation}} \\"] + [row(*c) for c in ADA]
    r += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Reference: drift included in the tuning scenarios}} \\", row("PID, drift anticipated", "PID", False)]
    open(os.path.join(fb.OUT, "tables", "robust.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(r) + "\n"); print("\n".join(r))
    for c in ("NR-PD (ARX-RLS)", "Self-tuning PID", "NR flow, ARX-RLS model"):
        for k in ("none", "drift", .3, 1.5, 3.5): print(f"{c} vs PID Ms 1.4, {k}:", *["%+.1f [%+.1f, %+.1f]" % ratio(A(g, "PID, Ms 1.4", k), A(g, c, k)) for g in GOALS])
    for a, b in (("NR-PD, fixed gain", "NR-PD (ARX-RLS)"), ("IMC-PID, fixed model", "Self-tuning PID"), ("NR flow, nominal model", "NR flow, ARX-RLS model")):
        for g in GOALS: print("estimar", b, g, " ".join(f"{k}: %+.0f [%+.0f, %+.0f];" % ratio(A(g, a, k), A(g, b, k)) for k in FAC))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for a, g, t in zip(ax, GOALS, ("Error-priority", "Balanced")):
        for c, l, col, st in (("PID", "PID", "#f47230", "--"), ("PID, Ms 1.4", r"PID, $M_s \leq 1.4$", "#191919", "--"), ("NR-PD, fixed gain", "NR-PD, fixed gain", "#257de0", "--"), ("NR-PD (ARX-RLS)", "NR-PD (ARX-RLS)", "#257de0", "-"),
                              ("IMC-PID, fixed model", "IMC-PID, fixed model", "#d6408a", "--"), ("Self-tuning PID", "Self-tuning PID", "#d6408a", "-"), ("NR flow, nominal model", "NR flow, nominal model", "#c98a00", "--"), ("NR flow, ARX-RLS model", "NR flow, ARX-RLS model", "#c98a00", "-")):
            a.plot(FAC, [med(g, c, k) for k in FAC], st, color=col, lw=1.8, marker="o", ms=4, label=l)
        a.axvline(1, color="#999999", ls=":", lw=1); a.set_title(t, fontsize=10); a.set_yscale("log"); a.set_yticks([7, 10, 15, 20, 30, 50, 80], ["7", "10", "15", "20", "30", "50", "80"]); a.minorticks_off(); a.set_xlabel("Gain after the change / gain before the change")
    ax[0].set_ylabel("Median IAE (log scale)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, fontsize=8.5, loc="upper center"); fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(os.path.join(fb.ROOT, "figures", "gain_sweep.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    if "run" in sys.argv: run()
    D = json.load(open(F))
    for k, d in D.items():
        q = lambda x: float(np.median(np.mean(d["iae"][x], 1)))
        print(f"{k:34s} sin deriva {q('none'):6.2f} con deriva {q('drift'):6.2f} TVpost {np.median(d['tv']['drift']):6.1f} | " + " ".join(f"{q(str(f)):6.1f}" for f in FAC) + (f" | Ms {np.median(d['ms']):.2f}" if "ms" in d else ""))
    outputs(D)
