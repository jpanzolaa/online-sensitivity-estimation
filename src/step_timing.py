"""Computing time per step of NR-PD (ARX-RLS) and PID in the thermal case, with scalar Python.

It first checks that these scalar versions reproduce fair_benchmark.py and then times only the control step.
"""
import gc
import json
import os
import platform
import time

import numpy as np

import fair_benchmark as fb

R = json.load(open(os.path.join(fb.OUT, "thermal.json"))); C = fb.CF5; TS = .2
lim = lambda x, a, b: a if x < a else b if x > b else x
q10 = lambda u: round(lim(u/100, 0., 1.)*1023)/1023*100


class NR:
    def __init__(s, p):
        s.al, s.kd, s.eps, s.lam, s.bt, s.be = (p[k] for k in ("alpha", "kd", "eps", "lam", "beta", "be")); s.de = int(round(p["delay"]))
        s.J, (s.a, s.b) = C["j0"], C["th"]; s.p11 = s.p22 = 5.; s.p12 = s.dy = s.du = s.u = 0.; s.yp = None; s.h = [0.]*(s.de + 2)

    def step(s, r, y):
        e = r - y
        if s.yp is None: s.ef = e
        else:
            x = s.dy; s.dy = s.bt*x + (1 - s.bt)*(y - s.yp); s.du = w = s.bt*s.du + (1 - s.bt)*(s.h[-s.de] - s.h[-s.de - 1])
            if abs(w) >= C["dz"] or abs(x) >= C["dz2"]:
                q1 = s.p11*x + s.p12*w; q2 = s.p12*x + s.p22*w; D = s.lam + x*q1 + w*q2; k1 = q1/D; k2 = q2/D
                er = s.dy - x*s.a - w*s.b; s.a = lim(s.a + k1*er, *C["ab"]); s.b = lim(s.b + k2*er, *C["bb"])
                s.p11 = lim((s.p11 - k1*q1)/s.lam, -1e3, 1e3); s.p12 = lim((s.p12 - k1*q2)/s.lam, -1e3, 1e3); s.p22 = lim((s.p22 - k2*q2)/s.lam, -1e3, 1e3)
                s.J = lim(s.b/(1 - s.a), C["jmin"], C["jmax"])
        pr = s.ef; s.ef = s.be*pr + (1 - s.be)*e
        du = lim(s.al*s.J/(s.J*s.J + s.eps)*(s.ef + s.kd*(s.ef - pr)), -C["dumax"], C["dumax"])
        s.u = q10(lim(s.u + du, 0., 100.)); s.yp = y; s.h.append(s.u); del s.h[0]
        return s.u


class PID:
    def __init__(s, p): s.kp, s.ki, s.kd = p["kp"], p["ki"], p["kd"]; s.a = TS/(max(p["tf"], TS) + TS); s.I = s.D = 0.; s.yp = None

    def step(s, r, y):
        if s.yp is None: s.yp = y
        e = r - y; s.D = (1 - s.a)*s.D - s.a*s.kd*(y - s.yp)/TS; v = s.kp*e + s.I + s.D; u = lim(v, 0., 100.)
        s.I += (s.ki*e + .5*(u - v))*TS; s.yp = y
        return q10(u)


if __name__ == "__main__":
    test = fb.scenarios("thermal")[1]; out = {"cpu": platform.processor(), "python": platform.python_version()}; clk = time.perf_counter_ns
    for nm, key, cl in (("NR-PD", "NR-PD (ARX-RLS)", NR), ("PID", "PID", PID)):
        p = R[f"balanced|{key}"]["params"]; _, tr = fb.simulate("thermal", fb.SCEN["thermal"]["ctrl"][key][1], {k: np.array([v]) for k, v in p.items()}, test)
        ym = fb.Q12(tr["Y"] + np.stack([s["noise"] for s in test])).tolist(); r = tr["r"].tolist(); err, T = 0., []
        gc.disable()
        for rep in range(20):
            for i in range(50):
                c = cl(p); us = []
                for a, b in zip(r[i], ym[i]):
                    t = clk(); u = c.step(a, b); T.append(clk() - t); us.append(u)
                if rep == 0: err = max(err, float(np.abs(np.array(us) - tr["U"][i]).max()))
        gc.enable(); T = np.array(T)/1e3
        t = clk(); [clk() for _ in range(100000)]; ov = (clk() - t)/1e8
        out[nm] = dict(max_dif=err, n=len(T), mean=T.mean(), median=float(np.median(T)), p99=float(np.percentile(T, 99)), max=T.max(), reloj=ov)
        print(nm, out[nm]); assert err < 1e-9
    json.dump(out, open(os.path.join(fb.OUT, "timing.json"), "w"), indent=1); print(out["cpu"], out["python"])
