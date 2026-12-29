"""Ablation of the orientation projection of the MIMO NR-PD (CSTR), without retuning: 10 tunings x 50 new scenarios (seed 6000),
with exact J0 and with wrong J0 (same errors as cstr_mismatch.py). Writes results/projection.json."""
import json
import os
from multiprocessing import Pool

import numpy as np

import fair_benchmark as fb
from estimation_effect import ratio


class NoProj(fb.NRMIMO):
    TH, RJ = -np.inf, np.inf


def job(a):
    g, pr, m, i = a; ps = json.load(open(os.path.join(fb.OUT, "cstr.json")))[f"{g}|NR-PD"]["all_params"]
    J = fb.J0()*(1 + m*np.random.default_rng([77, i]).uniform(-1, 1, (2, 2))); C = fb.NRMIMO if pr else NoProj
    rg = np.random.default_rng([6000, 1]); sc = [fb.make("cstr", rg) for _ in range(fb.N_TEST)]
    M, _ = fb.simulate("cstr", lambda p: C(p, J), {k: np.array([p[k] for p in ps]) for k in ps[0]}, sc); return M["iae"].tolist()


if __name__ == "__main__":
    js = [(g, pr, m, i) for g in ("error", "balanced") for m in (0., .3, .5) for i in range(12 if m else 1) for pr in (True, False)]
    with Pool(9) as P: o = dict(zip(js, P.map(job, js, chunksize=1)))
    out = {}
    for g in ("error", "balanced"):
        for m in (0., .3, .5):
            A, B = (np.array([o[g, pr, m, i] for i in range(12 if m else 1)]) for pr in (True, False)); med = lambda X: np.median(X.mean(2), 1)
            out[f"{g}|{m}"] = d = dict(con=med(A).tolist(), sin=med(B).tolist(), malas_con=float((A > 5).mean()), malas_sin=float((B > 5).mean()), distintas=float((np.abs(A - B) > 1e-9).mean()))
            print(g, m, f"con {np.median(d['con']):.3f} (peor {max(d['con']):.2f}) sin {np.median(d['sin']):.3f} (peor {max(d['sin']):.2f}) | IAE>5: con {d['malas_con']:.2%} sin {d['malas_sin']:.2%} | distintas {d['distintas']:.1%}", "efecto de quitarla %+.1f [%+.1f, %+.1f]" % ratio(A[0], B[0]) if m == 0 else "")
    json.dump(out, open(os.path.join(fb.OUT, "projection.json"), "w"))
