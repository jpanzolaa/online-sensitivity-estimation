"""LaTeX tables, paired statistics, ablation, map and figures from results/*.json.

Requires the results of fair_benchmark.py run for every benchmark.
Writes: results/tables/*.tex, results/summary.json and figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fair_benchmark as fb

TAB, FIG = os.path.join(fb.OUT, "tables"), os.path.join(fb.ROOT, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
R = {s: json.load(open(os.path.join(fb.OUT, f"{s}.json"))) for s in fb.SCEN}
NR = {"s1": "NR-PD", "s2": "NR-PD", "cstr": "NR-PD", "drift": "NR-PD (ARX-RLS)", "drift_blind": "NR-PD (ARX-RLS)", "thermal": "NR-PD (ARX-RLS)"}
GOALS = (("error", "Error-priority"), ("balanced", "Balanced"))
COL = {"IMC-PID, fixed model": "#f7c1d8", "Self-tuning PID": "#ee7fac", "NR flow, nominal model": "#8a8a8a", "NR flow, ARX-RLS model": "#f2a600",
       "PID": "#f47230", "PID (F-CA, Tc-T)": "#f47230", "PID (F-T, Tc-CA)": "#f2a600", "PID matched (F-CA, Tc-T)": "#f2a600", "MRAC-MIT": "#00b894", "MFAC-FFDL": "#ee7fac",
       "Linearized MPC": "#00b894", "NR-PD": "#257de0", "NR-PD (ARX-RLS)": "#257de0", "NR-PD, fixed gain": "#6a4ce2", "NR-PD, fixed J0": "#6a4ce2"}
TEX = {"MFAC": "MFAC, CFDL", "MFAC-FFDL": "MFAC, FFDL", "MFAC-FFDL, fixed model": "MFAC, FFDL, fixed model",
       "PID matched (F-CA, Tc-T)": r"PID, matched ($F$--$C_A$, $T_c$--$T$)", "PID matched (F-T, Tc-CA)": r"PID, matched ($F$--$T$, $T_c$--$C_A$)",
       "PID (F-CA, Tc-T)": r"PID ($F$--$C_A$, $T_c$--$T$)", "PID (F-T, Tc-CA)": r"PID ($F$--$T$, $T_c$--$C_A$)", "NR-PD, fixed J0": r"NR-PD, fixed $J_0$"}
tex = lambda c: TEX.get(c, c)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False})


def num(v):
    return f"{v:.2f}" if abs(v) < 100 else f"{v:.1f}"


def pm(x):
    return rf"{num(np.mean(x))} $\pm$ {num(np.std(x))}"


def bold(cells, vals):
    i = int(np.argmin(vals)); return [rf"\textbf{{{c}}}" if j == i else c for j, c in enumerate(cells)]


def write(name, rows):
    open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(rows) + "\n")


# ---------------------------- paired statistics -------------------------------
summary = {}
rng = np.random.default_rng(0); B = rng.integers(0, fb.N_TEST, (10000, fb.N_TEST))
for s in fb.SCEN:
    for g in ("published", "error", "balanced"):
        a = np.array(R[s][f"{g}|{NR[s]}"]["test"]["iae"])
        for c in fb.SCEN[s]["ctrl"]:
            o = R[s][f"{g}|{c}"]; b = np.array(o["test"]["iae"]); d = b - a; ci = np.percentile(d[B].mean(1), [2.5, 97.5])
            summary[f"{s}|{g}|{c}"] = dict(iae=b.mean(), sd=b.std(), tv=float(np.mean(o["test"]["tv"])), nr_wins=int((a < b).sum()),
                                           diff=d.mean(), ci=ci.tolist(), med=float(np.median(o["all_test_iae"])), lo=min(o["all_test_iae"]),
                                           hi=max(o["all_test_iae"]), tvmed=float(np.median(o["all_test_tv"])))
            if c != NR[s] and g != "published":
                print(f"{s:11s} {g:9s} NR-PD vs {c:18s} gana {(a < b).sum():2d}/50 dif {d.mean():8.3f} IC95 [{ci[0]:.3f}, {ci[1]:.3f}]")


# ---------------------------- performance tables ------------------------------
def table(fname, scen, metrics):
    rows = []
    for g, lab in GOALS:
        rows.append(rf"\multicolumn{{{1+len(metrics)}}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        cs = list(fb.SCEN[scen]["ctrl"]); cols = []
        for m in metrics:
            x = [R[scen][f"{g}|{c}"]["test"][m] for c in cs]; cols.append(bold([pm(v) for v in x], [np.mean(v) for v in x]))
        rows += [" & ".join([tex(c)] + [k[i] for k in cols]) + r" \\" for i, c in enumerate(cs)]
        rows.append(r"\midrule")
    write(fname, rows[:-1])


table("siso_lin", "s1", ["iae", "ise", "tv"]); table("siso_nl", "s2", ["iae", "ise", "tv"])
table("cstr", "cstr", ["iae", "ise", "iae_ca", "iae_t", "tv"])
table("drift", "drift", ["iae", "iae_post", "tv_post"]); table("drift_blind", "drift_blind", ["iae", "iae_post", "tv_post"])
table("thermal", "thermal", ["iae", "iae_post", "tv"])

rows = []
for s, lab in (("s1", "SISO linear"), ("s2", "SISO nonlinear"), ("cstr", "MIMO CSTR"), ("drift", "Drift, anticipated"), ("drift_blind", "Drift, not anticipated"), ("thermal", "Quantized thermal")):
    rows.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{lab}}}}} \\"); cs = list(fb.SCEN[s]["ctrl"]); cols = []
    for g, _ in GOALS:
        q = [summary[f"{s}|{g}|{c}"] for c in cs]
        cols.append(bold([f"{num(v['med'])} [{num(v['lo'])}, {num(v['hi'])}]" for v in q], [v["med"] for v in q]))
    rows += [f"{tex(c)} & {cols[0][i]} & {cols[1][i]} \\\\" for i, c in enumerate(cs)] + [r"\midrule"]
write("repeatability", rows[:-1])

SYM = {"tau0": r"\tau_0", "lc": r"\lambda_c", "th": r"\theta_a", "N": "N", "kp": "K_p", "ki": "K_i", "kd": "K_d", "tf": "T_f", "alpha": r"\alpha", "eps": r"\epsilon", "lam": r"\lambda", "beta": r"\beta", "be": r"\beta_e",
       "delay": "d_e", "tau_m": r"\tau_m", "gamma": r"\gamma_{\text{mit}}", "r1": r"\rho_1", "rho": r"\rho_u", "lu": r"\lambda_u", "eta": r"\eta", "mu": r"\mu", "R": "r_u", "a": "a_p", "q2": "q_2",
       "w1": "w_1", "w2": "w_2", "kp1": "K_{p1}", "kp2": "K_{p2}", "ki1": "K_{i1}", "ki2": "K_{i2}", "kd1": "K_{d1}", "kd2": "K_{d2}"}
rows = []
for s, lab in (("s1", "SISO linear"), ("s2", "SISO nonlinear"), ("cstr", "MIMO CSTR"), ("drift", "Drift, anticipated"), ("drift_blind", "Drift, not anticipated"), ("thermal", "Quantized thermal")):
    for c in fb.SCEN[s]["ctrl"]:
        p = R[s][f"balanced|{c}"]["params"]; it = []
        for k, v in p.items():
            sy = r"K_d^{\text{nr}}" if k == "kd" and c.startswith("NR") else SYM[k]
            if c == "NR-PD, fixed J0" and k in ("lam", "beta"): continue
            val = f"{int(np.rint(v))}" if k in ("delay", "N") else f"{v:.3g}"
            if "e" in val: m_, e_ = val.split("e"); val = rf"{m_}\times10^{{{int(e_)}}}"
            it.append(f"{sy}={val}")
        rows.append(f"{lab} & {tex(c)} & ${',\\; '.join(it)}$ \\\\"); lab = ""
    rows.append(r"\midrule")
write("params", rows[:-1])

# ---------------------------- ablation ----------------------------------------
_, test = fb.scenarios("drift"); base = R["drift"]["error|NR-PD (ARX-RLS)"]["params"]; abl = {}
for nm, ch, mode, cf in (("Full NR-PD", {}, "arx", {}), (r"w/o PD term ($K_d^{\text{nr}}=0$)", {"kd": 0.0}, "arx", {}),
                         ("Scalar RLS instead of ARX-RLS", {}, "rls", {}), (r"No adaptation ($\hat{J}=1$)", {}, "arx", {"dz": 1e9, "dz2": 1e9}),
                         (r"w/o dead zone ($\delta_{\min}=0$)", {}, "arx", {"dz": 0.0, "dz2": 0.0}), (r"w/o LM term ($\epsilon=10^{-9}$)", {"eps": 1e-9}, "arx", {})):
    cfg = dict(fb.CF4, **cf); p = {k: np.array([v]) for k, v in dict(base, **ch).items()}
    M, _ = fb.simulate("drift", lambda q: fb.NRPD(q, mode, cfg), p, test); abl[nm] = {k: v[0] for k, v in M.items()}
f0 = abl["Full NR-PD"]["iae"]; rows = []
for nm, M in abl.items():
    d = M["iae"] - f0; ci = np.percentile(d[B].mean(1), [2.5, 97.5])
    dc = "--" if nm == "Full NR-PD" else f"{d.mean():+.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    rows.append(f"{nm} & {pm(M['iae'])} & {dc} & {pm(M['tv'])} \\\\"); summary["abl|" + nm] = dict(iae=M["iae"].mean(), sd=M["iae"].std(), diff=d.mean(), ci=ci.tolist(), tv=M["tv"].mean())
    print("ablacion", rows[-1])
write("ablation", rows)

# ---------------------------- estimator quality -------------------------------
for s in ("drift", "drift_blind"):
    for g in ("published", "error", "balanced"):
        sp, bd = fb.SCEN[s]["ctrl"][NR[s]]
        _, tr = fb.simulate(s, bd, {k: np.array([v]) for k, v in R[s][f"{g}|{NR[s]}"]["params"].items()}, fb.scenarios(s)[1])
        K = np.array([q["par"][3] for q in fb.scenarios(s)[1]])[:, None]; J = tr["J"][:, 200:]
        summary[f"est|{s}|{g}"] = dict(within20=float((np.abs(J/K - 1) < .2).mean()), at_limit=float(((J >= 9.999) | (J <= .4001)).mean()))
        print("estimador", s, g, summary[f"est|{s}|{g}"])


# ---------------------------- figures -----------------------------------------
def nominal_runs(s, g="balanced"):
    sc = [fb.nominal(s)]
    return sc[0], {c: fb.simulate(s, bd, {k: np.array([v]) for k, v in R[s][f"{g}|{c}"]["params"].items()}, sc)[1] for c, (_, bd) in fb.SCEN[s]["ctrl"].items()}


def siso_fig(s, fname, marks, yl, ul, jl, truth=None, order=None, ylim=None):
    sc, T = nominal_runs(s); t = np.arange(fb.SCEN[s]["n"])*fb.SCEN[s]["ts"]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.4, 1.0]})
    ax[0].plot(t, sc["r"], color="#191919", ls="--", lw=1.2, label="Reference")
    for c in order or T:
        ax[0].plot(t, T[c]["Y"][0], color=COL[c], lw=1.8, label=c); ax[1].plot(t, T[c]["U"][0], color=COL[c], lw=1.4)
    if ylim: ax[0].set_ylim(*ylim)
    if truth is not None: ax[2].plot(t, truth(t), color="#191919", ls="--", lw=1.2, label="True static gain")
    ax[2].plot(t, T[NR[s]]["J"][0], color=COL[NR[s]], lw=1.6, label=r"$\hat{J}(k)$")
    for a in ax:
        for x, _ in marks: a.axvline(x, color="#999999", ls=":", lw=1.1)
    for x, l in marks: ax[1].annotate(l, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", fontsize=8, color="#666666", va="bottom", ha="center")
    ax[0].set_ylabel(yl); ax[1].set_ylabel(ul); ax[2].set_ylabel(jl); ax[2].set_xlabel("Time (s)")
    ax[0].legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax[2].legend(fontsize=8, loc="best", ncol=2)
    fig.align_ylabels(ax); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=300); plt.close(fig)


siso_fig("s1", "comparativa_planta_lineal.png", [(23, "load step")], "$y$", "$u$", "Gain", lambda t: np.full_like(t, 1.5))
siso_fig("s2", "comparativa_planta_no_lineal.png", [(23, "load step")], "$y$", "$u$", "Gain")
siso_fig("drift_blind", "comparativa_adaptativa_caja_negra.png", [(20, "gain drift"), (34, "load step")], "$y$", "$u$", "Gain",
         lambda t: np.where(t < 20, 1.2, 3.4), ["PID", "MRAC-MIT", "Self-tuning PID", "NR flow, ARX-RLS model", "NR-PD (ARX-RLS)"], (-8, 12))
siso_fig("thermal", "hil_embedded_validation.png", [(60, "convection change"), (95, "cooling")], r"Temperature ($^\circ$C)", "PWM (%)", r"Gain ($^\circ$C/%)",
         lambda t: np.where(t < 60, .81, .756))

sc, T = nominal_runs("cstr"); t = np.arange(360)*.05; fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for j in range(2): ax[0, j].plot(t, sc["r"][:, j], color="#191919", ls="--", lw=1.2, label="Reference")
for c in ("PID matched (F-CA, Tc-T)", "MFAC-FFDL", "Linearized MPC", "PID (F-CA, Tc-T)", "NR-PD, fixed J0", "NR-PD"):
    lb = c.replace("MFAC-", "MFAC, ").replace("PID matched", "PID, matched").replace("CA", "$C_A$").replace("Tc", "$T_c$").replace("F-", "$F$-").replace("J0", "$J_0$")
    for j in range(2): ax[0, j].plot(t, T[c]["Y"][0][:, j], color=COL[c], lw=1.6, label=lb); ax[1, j].plot(t, T[c]["U"][0][:, j], color=COL[c], lw=1.3)
for a in ax.flat: a.axvline(10, color="#999999", ls=":", lw=1.1)
ax[0, 0].set_ylabel("$C_A$ (mol/L)"); ax[0, 1].set_ylabel("$T$ (K)"); ax[1, 0].set_ylabel("$F$ (L/min)"); ax[1, 1].set_ylabel("$T_c$ (K)")
ax[0, 0].set_ylim(.55, 1.12); ax[0, 1].set_ylim(305, 360)
for a in ax[1]: a.set_xlabel("Time (min)")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, fontsize=8.5, loc="upper center"); fig.tight_layout(rect=(0, 0, 1, .92))
fig.savefig(os.path.join(FIG, "comparativa_cstr_mimo.png"), dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True)
def post(s, c):  # per scenario: median of the 10 tunings
    ps = R[s][f"error|{c}"]["all_params"]
    return np.median(fb.simulate(s, fb.SCEN[s]["ctrl"][c][1], {k: np.array([p[k] for p in ps]) for k in ps[0]}, fb.scenarios(s)[1])[0]["iae_post"], 0)


for a, s, ti in zip(ax, ("drift", "drift_blind"), ("Drift anticipated", "Drift not anticipated")):
    cs = list(fb.SCEN[s]["ctrl"]); bp = a.boxplot([post(s, c) for c in cs], patch_artist=True, widths=.5, medianprops=dict(color="#191919"),
                                                  flierprops=dict(marker="o", ms=3, mfc="#999999", mec="none"))
    for q, c in zip(bp["boxes"], cs): q.set_facecolor(COL[c]); q.set_edgecolor("#666666")
    a.set_xticks(range(1, len(cs) + 1), cs, fontsize=8.5, rotation=35, ha="right", rotation_mode="anchor"); a.set_title(ti, fontsize=10); a.set_yscale("log"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Post-drift IAE (log scale)"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "monte_carlo_robustness.png"), dpi=300); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.1), sharey=True); nm = list(abl); yy = np.arange(len(nm))[::-1]
for a, k, lb in zip(ax, ("iae", "tv"), ("Global IAE (mean, SD)", "Control TV (mean, SD)")):
    m = [abl[n_][k].mean() for n_ in nm]; a.barh(yy, m, xerr=[abl[n_][k].std() for n_ in nm], color="#257de0", height=.55, error_kw=dict(ecolor="#666666", lw=1))
    a.set_xlabel(lb); a.set_xlim(left=0); a.grid(axis="y", visible=False)
ax[0].set_yticks(yy, [n_.replace(r"\text{nr}", "nr") for n_ in nm]); fig.tight_layout(); fig.savefig(os.path.join(FIG, "ablation_study.png"), dpi=300); plt.close(fig)

# Map: 200 s without noise; "settled" if |e| < 2% of the setpoint in the last 20 s
al, ep = np.geomspace(.01, 3, 25), np.geomspace(1e-3, 1, 13); A, E = np.meshgrid(al, ep); n0 = fb.SCEN["drift"]["n"]; fb.SCEN["drift"]["n"] = 2000
sc = fb.nominal("drift"); sc["noise"] = np.zeros(2000); p = {k: np.full(A.size, v) for k, v in base.items()}; p["alpha"], p["eps"] = A.ravel(), E.ravel()
M, tr = fb.simulate("drift", fb.SCEN["drift"]["ctrl"]["NR-PD (ARX-RLS)"][1], p, [sc]); fb.SCEN["drift"]["n"] = n0
tail = np.abs(tr["r"] - tr["Y"])[:, -200:].max(1).reshape(A.shape); ok = tail < .02*3; iae48 = (np.abs(tr["r"] - tr["Y"])[:, :480].sum(1)*.1).reshape(A.shape)
summary["map"] = dict(settled=int(ok.sum()), total=int(ok.size), alpha_max_all=float(al[ok.all(0)].max()) if ok.all(0).any() else None, alpha_min_fail=float(al[(~ok).any(0)].min()) if (~ok).any() else None)
print("mapa", summary["map"])
fig, ax = plt.subplots(figsize=(6.6, 3.8)); im = ax.pcolormesh(al, ep, np.where(ok, iae48, np.nan), cmap="Blues", shading="nearest"); ax.set_facecolor("#d9d9d9")
ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(False); ax.set_xlabel(r"Damping factor $\alpha$"); ax.set_ylabel(r"Regularization $\epsilon$")
ax.plot(base["alpha"], base["eps"], "o", ms=8, mfc="#f47230", mec="white", label="Tuned setting")
ax.plot([], [], "s", color="#d9d9d9", ms=9, label="Not settled after 200 s"); ax.legend(ncol=2, fontsize=8.5, loc="lower center", bbox_to_anchor=(.5, 1.0))
fig.colorbar(im, label="IAE over 48 s"); fig.tight_layout(); fig.savefig(os.path.join(FIG, "stability_region_map.png"), dpi=300); plt.close(fig)
json.dump(summary, open(os.path.join(fb.OUT, "summary.json"), "w"), indent=1)
