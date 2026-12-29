"""Effect of online estimation: change of the median IAE (10 tunings) with respect to the fixed version of the same law.
95% CI: bootstrap that resamples the tunings of each version and the (paired) scenarios. Nothing is tuned: the 10 stored
tunings are evaluated again in the 50 test scenarios. Writes results/tables/estimation_effect.tex and results/effect.json."""
import json
import os

import numpy as np

import fair_benchmark as fb

FG, AR = "NR-PD, fixed gain", "NR-PD (ARX-RLS)"
ST, FL = ("IMC-PID, fixed model", "Self-tuning PID"), ("NR flow, nominal model", "NR flow, ARX-RLS model")
ROWS = [("SISO linear", "NR-PD", "s1", FG, "NR-PD"), ("SISO nonlinear", "NR-PD", "s2", FG, "NR-PD"),
        ("MIMO CSTR", "NR-PD", "cstr", "NR-PD, fixed J0", "NR-PD"), ("MIMO CSTR", "MFAC, FFDL", "cstr", "MFAC-FFDL, fixed model", "MFAC-FFDL"),
        ("Quantized thermal", "NR-PD", "thermal", FG, AR)]
for n_, s_ in (("Drift, anticipated", "drift"), ("Drift, not anticipated", "drift_blind")):
    ROWS += [(n_, "NR-PD", s_, FG, AR), (n_, "Self-tuning PID", s_, *ST), (n_, "NR flow", s_, *FL)]
VS = [(s, a, b) for s in ("drift", "drift_blind") for a, b in ((AR, "Self-tuning PID"), (AR, FL[1]), (AR, "MRAC-MIT"), ("PID", AR), ("PID", "Self-tuning PID"), ("PID", FL[1]))]
N = 10000


def runs(D, s, g, c, te):
    ps = D[f"{g}|{c}"]["all_params"]; M, _ = fb.simulate(s, fb.SCEN[s]["ctrl"][c][1], {k: np.array([p[k] for p in ps]) for k in ps[0]}, te)
    assert np.allclose(M["iae"].mean(1), D[f"{g}|{c}"]["all_test_iae"], rtol=1e-3), (s, g, c); return M["iae"]


def ratio(a, b, seed=1):
    """100*(median_b/median_a - 1) and 95% CI."""
    g = np.random.default_rng(seed); cnt = lambda m: np.stack([np.bincount(i, minlength=m) for i in g.integers(0, m, (N, m))]).astype(float)
    ws = cnt(a.shape[1])/a.shape[1]; pick = lambda X: np.median(np.take_along_axis(ws @ X.T, g.integers(0, len(X), (N, len(X))), 1), 1)
    q = 100*(pick(b)/pick(a) - 1); return (100*(np.median(b.mean(1))/np.median(a.mean(1)) - 1), *np.percentile(q, [2.5, 97.5]))


if __name__ == "__main__":
    z = lambda v: f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"; I, out, J = {}, [], {}
    for s in dict.fromkeys([r[2] for r in ROWS]):
        D = json.load(open(os.path.join(fb.OUT, f"{s}.json"))); te = fb.scenarios(s)[1]
        for c in dict.fromkeys([c for r in ROWS if r[2] == s for c in r[3:]] + [c for r in VS if r[0] == s for c in r[1:]]):
            for g in ("error", "balanced"): I[s, g, c] = runs(D, s, g, c, te)
    for n, law, s, a, b in ROWS:
        r = [ratio(I[s, g, a], I[s, g, b]) for g in ("error", "balanced")]; J[f"{s}|{law}"] = r
        out.append(f"{n} & {law} & " + " & ".join(f"${z(x)}$ $[{z(l)}, {z(h)}]$" for x, l, h in r) + r" \\")
    for s, a, b in VS: J[f"{s}|{b} vs {a}"] = [ratio(I[s, g, a], I[s, g, b]) for g in ("error", "balanced")]
    open(os.path.join(fb.OUT, "tables", "estimation_effect.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    json.dump(J, open(os.path.join(fb.OUT, "effect.json"), "w"), indent=1)
    for k, v in J.items(): print(f"{k:55s}", *[f"{x:+6.1f} [{l:+.1f}, {h:+.1f}]" for x, l, h in v])
