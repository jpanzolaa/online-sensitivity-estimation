"""What each element adds when the estimate is used: estimated time constant, derivative action and prediction.

All variants share the ARX(1)-RLS estimator, ranges, limiters and budget (10 tunings of 400 evaluations).
They are evaluated in 50 NEW scenarios (seed 5000), different from the tuning ones and from those of the rest of the paper.
Usage: how_decomposition.py [run]  -> results/how.json;  without 'run' it only summarizes.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import fair_benchmark as fb
from estimation_effect import ratio

T0 = {"tau0": (.2, 5., 1, 1.15)}
SP = fb.SCEN["drift"]["ctrl"]["Self-tuning PID"][0]; SF = fb.SCEN["drift"]["ctrl"]["NR flow, ARX-RLS model"][0]; SN = {k: v for k, v in SF.items()}
NEW = {"PI, gain": ({**SP, **T0}, lambda p: fb.STPID(p, fb.CF4, .1, False, False)),
       "PID, gain": ({**SP, **T0}, lambda p: fb.STPID(p, fb.CF4, .1, False, True)),
       "PI, gain+tau": (SP, lambda p: fb.STPID(p, fb.CF4, .1, True, False)),
       "Flow, gain": ({**SF, **T0}, lambda p: fb.NRFLOW(p, fb.CF4, .1, tau_est=False)),
       "Flow, no prediction": (SN, lambda p: fb.NRFLOW(p, fb.CF4, .1, pred=False))}
OLD = {"NR-PD": "NR-PD (ARX-RLS)", "PID, gain+tau": "Self-tuning PID", "Flow, gain+tau": "NR flow, ARX-RLS model",
       "Fixed PID": "PID"}
REG, GOALS = ("drift", "drift_blind"), ("error", "balanced")
F = os.path.join(fb.OUT, "how.json")


def fresh():
    g = np.random.default_rng([5000, 0]); return [fb.make("drift", g) for _ in range(fb.N_TEST)]


def evaluate(build, ps):
    M, _ = fb.simulate("drift", build, {k: np.array([p[k] for p in ps]) for k in ps[0]}, fresh())
    return {k: M[k].tolist() for k in ("iae", "tv", "iae_post", "tv_post")}


def job(a):
    s, g, c, rs = a; return fb.tune(s, *NEW[c], fb.scenarios(s)[0], g, rs)


def run():
    js = [(s, g, c, r) for c in ("Flow, gain", "Flow, no prediction", "PI, gain", "PID, gain", "PI, gain+tau") for s in REG for g in GOALS for r in range(fb.RESTARTS)]
    with Pool(9) as P: o = P.map(job, js, chunksize=1)
    out = {}
    for s in REG:
        ex = json.load(open(os.path.join(fb.OUT, f"{s}.json")))
        for g in GOALS:
            for c in NEW:
                q = [x for j, x in zip(js, o) if j[:3] == (s, g, c)]; ps, cost = [x[0] for x in q], [x[1] for x in q]
                out[f"{s}|{g}|{c}"] = dict(all_params=ps, all_train=cost, sel=int(np.argmin(cost)), test=evaluate(NEW[c][1], ps))
            for c, k in OLD.items():
                e = ex[f"{g}|{k}"]
                out[f"{s}|{g}|{c}"] = dict(all_params=e["all_params"], all_train=e["all_train"], sel=int(np.argmin(e["all_train"])),
                                           test=evaluate(fb.SCEN["drift"]["ctrl"][k][1], e["all_params"]))
    json.dump(out, open(F, "w"), indent=1)


def summary():
    D = json.load(open(F)); B = np.random.default_rng(0).integers(0, 50, (10000, 50))
    for s in REG:
        for g in GOALS:
            I = {c: np.array(D[f"{s}|{g}|{c}"]["test"]["iae"]) for c in (*OLD, *NEW)}; sel = {c: I[c][D[f"{s}|{g}|{c}"]["sel"]] for c in I}
            for c in I:
                m = I[c].mean(1); tv = np.array(D[f"{s}|{g}|{c}"]["test"]["tv_post"]); d = sel[c] - sel["NR-PD"]; ci = np.percentile(d[B].mean(1), [2.5, 97.5])
                print(f"{s:11s} {g:8s} {c:20s} costo {min(D[f'{s}|{g}|{c}']['all_train']):6.3f} IAE {sel[c].mean():6.2f} | 10 sint. {np.median(m):6.2f} [{m.min():.2f}, {m.max():.2f}] "
                      f"TVpost {tv[D[f'{s}|{g}|{c}']['sel']].mean():6.2f} med {np.median(tv.mean(1)):6.2f} | vs NR-PD {d.mean():6.2f} [{ci[0]:.2f}, {ci[1]:.2f}] {(d < 0).sum()}")


LAB = {"NR-PD": "NR-PD", "PI, gain": "Self-tuning PI, gain only", "PI, gain+tau": "Self-tuning PI, gain and time constant",
       "PID, gain": "Self-tuning PID, gain only", "PID, gain+tau": "Self-tuning PID, gain and time constant",
       "Flow, no prediction": "NR flow without prediction, gain and time constant", "Flow, gain": "NR flow, gain only",
       "Flow, gain+tau": "NR flow, gain and time constant", "Fixed PID": "Fixed PID"}
CON = [("Derivative action, gain only", "PI, gain", "PID, gain"), ("Derivative action, gain and time constant", "PI, gain+tau", "PID, gain+tau"),
       ("Output prediction", "Flow, no prediction", "Flow, gain+tau"), ("Estimated time constant, PI", "PI, gain", "PI, gain+tau"),
       ("Estimated time constant, PID", "PID, gain", "PID, gain+tau"), ("Estimated time constant, NR flow", "Flow, gain", "Flow, gain+tau")]


def table():
    """(a) median [min, max] of the mean IAE over 10 tunings; (b) % change of the median IAE of the 10 tunings when each element is added.
    95% CI: bootstrap that resamples the tunings of each variant and the (paired) scenarios."""
    D = json.load(open(F)); cols = [(s, q) for s in REG for q in GOALS]
    I = {(c, *k): np.array(D[f"{k[0]}|{k[1]}|{c}"]["test"]["iae"]) for c in LAB for k in cols}
    f = lambda v: f"{v:.2f}" if v < 100 else f"{v:.1f}"; best = {k: min(np.median(I[(c, *k)].mean(1)) for c in LAB) for k in cols}; r = []
    for c, l in LAB.items():
        x = []
        for k in cols:
            m = I[(c, *k)].mean(1); t = f"{f(np.median(m))} [{f(m.min())}, {f(m.max())}]"; x.append(rf"\textbf{{{t}}}" if np.median(m) == best[k] else t)
        r.append(f"{l} & " + " & ".join(x) + r" \\")
    r += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{(b) Change in median IAE (\%) when each element is added [95\% CI]}} \\"]
    for l, a, b in CON:
        x = []
        for k in cols:
            v, lo, hi = ratio(I[(a, *k)], I[(b, *k)]); x.append(f"${v:+.1f}$ $[{lo:+.1f}, {hi:+.1f}]$")
        r.append(f"{l} & " + " & ".join(x) + r" \\")
    open(os.path.join(fb.OUT, "tables", "how.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(r) + "\n"); print("\n".join(r))


if __name__ == "__main__":
    if "run" in sys.argv: run()
    summary(); table()
