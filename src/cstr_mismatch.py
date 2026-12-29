"""CSTR with a wrong nominal model: each element of J0 (NR-PD) and of Phi_u(0) (MFAC-FFDL) is multiplied by 1 + m*e, e uniform in [-1, 1].
No retuning. 10 tunings per controller, 50 new scenarios (seed 6000) and 12 random errors per level (the same for all).
Level 0: check in new scenarios. Writes results/cstr_mismatch.json."""
import json
import os
from multiprocessing import Pool

import numpy as np

import fair_benchmark as fb
from estimation_effect import ratio

LEV, NE = (0., .15, .3, .5), 12
PAIRS = (("NR-PD, fixed J0", "NR-PD"), ("MFAC-FFDL, fixed model", "MFAC-FFDL"))
EXTRA = ("PID (F-CA, Tc-T)", "PID matched (F-CA, Tc-T)", "Linearized MPC")


def job(a):
    g, c, m, i = a; ps = json.load(open(os.path.join(fb.OUT, "cstr.json")))[f"{g}|{c}"]["all_params"]
    E = 1 + m*np.random.default_rng([77, i]).uniform(-1, 1, (2, 2)); J = fb.J0()*E; A, B = fb.AB0()
    bd = {"NR-PD": lambda p: fb.NRMIMO(p, J), "NR-PD, fixed J0": lambda p: fb.NRMIMO(p, J, False), "MFAC-FFDL": lambda p: fb.MFACFF(p, (A, B*E)),
          "MFAC-FFDL, fixed model": lambda p: fb.MFACFF(p, (A, B*E), False)}.get(c, fb.SCEN["cstr"]["ctrl"][c][1])
    rg = np.random.default_rng([6000, 1]); sc = [fb.make("cstr", rg) for _ in range(fb.N_TEST)]
    return fb.simulate("cstr", bd, {k: np.array([p[k] for p in ps]) for k in ps[0]}, sc)[0]["iae"].tolist()


if __name__ == "__main__":
    js = [(g, c, m, i) for g in ("error", "balanced") for m in LEV for q in PAIRS for c in q for i in range(NE if m else 1)] + [(g, c, 0., 0) for g in ("error", "balanced") for c in EXTRA]
    with Pool(9) as P: o = P.map(job, js, chunksize=1)
    out = {}
    for j, x in zip(js, o): out.setdefault(f"{j[0]}|{j[1]}|{j[2]}", []).append(x)
    json.dump({k: np.round(v, 5).tolist() for k, v in out.items()}, open(os.path.join(fb.OUT, "cstr_mismatch.json"), "w"))
    X = {k: np.array(v) for k, v in out.items()}   # (errors, tunings, scenarios)
    for g in ("error", "balanced"):
        for c in EXTRA: print(g, c, "mediana", np.median(X[f"{g}|{c}|0.0"][0].mean(1)).round(3))
        for m in LEV:
            for a, b in PAIRS:
                A, B = X[f"{g}|{a}|{m}"], X[f"{g}|{b}|{m}"]; ma, mb = np.median(A.mean(2), 1), np.median(B.mean(2), 1)
                print(f"{g:8s} {m:4} {b:10s} fijo {np.median(ma):.3f} (peor {ma.max():.2f}) estimado {np.median(mb):.3f} (peor {mb.max():.2f}) gana estimado {(mb < ma).sum()}/{len(ma)}", "efecto %+.1f [%+.1f, %+.1f]" % ratio(A[0], B[0]) if m == 0 else "")
