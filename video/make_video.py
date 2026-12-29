"""Builds the video that presents the results of the study (no audio, 1920x1080, 25 fps).
  python video/make_video.py OUT cards | c1..c6 [--still K] | join   [--doi DOI]
Every curve is simulated again with the stored parameters and must give the stored IAE; every number is read from the results."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, FancyArrow
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R/'src'))
import fair_benchmark as fb, robustness as rb
from estimation_effect import ratio
RES = Path(fb.OUT)
BG, INK, SEC, EST, FIX = '#f2f2f2', '#191919', '#555555', '#006c68', '#b34520'
W, H, DPI, FPS = 1920, 1080, 100, 25
MONO, B = dict(family='DejaVu Sans Mono'), dict(weight='bold')
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
ENC = ['-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
p = argparse.ArgumentParser(); p.add_argument('out', type=Path); p.add_argument('part'); p.add_argument('--still', type=int); p.add_argument('--doi')
a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
load = lambda n: json.load(open(RES/f'{n}.json'))
G = 'balanced'; NF, NE, ST, FL = 'NR-PD, fixed gain', 'NR-PD (ARX-RLS)', 'Self-tuning PID', 'NR flow, ARX-RLS model'
# file, title, subtitle, benchmark, (key, label, estimates?) x 2
CLIPS = {
 'c1': ('02', '1 · No gain change: estimation hardly changes the error', 'Linear plant with delay, noise and a load step. Newton-Raphson PD law, same tuning budget', 's1', (NF, 'Fixed sensitivity', 0), ('NR-PD', 'Sensitivity estimated online', 1)),
 'c2': ('03', '2 · Reactor with a good nominal model: the fixed Jacobian is better', 'Exothermic reactor, two inputs and two outputs, with setpoint changes and a feed disturbance', 'cstr', ('NR-PD, fixed J0', 'Fixed Jacobian', 0), ('NR-PD', 'Jacobian estimated online', 1)),
 'c3': ('04', '3 · The gain rises and nobody expected it: estimation helps', 'The plant gain rises at t = 20 s and its dynamics change. The tuning scenarios did not include this drift', 'drift_blind', (NF, 'Fixed sensitivity', 0), (NE, 'Sensitivity estimated online', 1)),
 'c4': ('05', '4 · But a cautious fixed PID gives a similar error', 'Same unexpected drift, new scenarios. The PID was tuned with a limit on its maximum sensitivity (Ms ≤ 1.4)', 'robust', ('PID, Ms 1.4', 'Fixed PID, robust tuning', 0), (NE, 'NR-PD, sensitivity estimated online', 1)),
 'c5': ('06', '5 · How the estimate is used matters', 'Same unexpected drift. Both controllers estimate online; the right one also predicts the output with the estimated model', 'drift_blind', (NE, 'NR-PD', 1), (FL, 'Newton-Raphson flow with prediction', 1)),
 'c6': ('07', '6 · If the drift is expected, a fixed PID is enough', 'The same kind of drift, now included in the tuning scenarios', 'drift', ('PID', 'Fixed PID', 0), (ST, 'Self-tuning PID', 1))}


def data(c):
    _, _, _, s, A, C = CLIPS[c]
    if s == 'robust':
        D, sim, sc = load('robustness'), 'drift', rb.fresh(); means = lambda k: np.array(D[f'{G}|{k}']['iae']['drift']).mean(1); ctl = lambda k: rb.C['PID' if k.startswith('PID') else k][1]
        ch = ratio(np.array(D[f'{G}|{A[0]}']['iae']['drift']), np.array(D[f'{G}|{C[0]}']['iae']['drift']))
    else:
        D, sim, sc = load(s), s, fb.scenarios(s)[1]; means = lambda k: np.array(D[f'{G}|{k}']['all_test_iae']); ctl = lambda k: fb.SCEN[s]['ctrl'][k][1]
        ch = load('effect')[{'c1': 's1|NR-PD', 'c2': 'cstr|NR-PD', 'c3': 'drift_blind|NR-PD', 'c5': f'drift_blind|{FL} vs {NE}', 'c6': f'drift|{ST} vs PID'}[c]][1]
    med = lambda k: np.median(means(k)); near = lambda k: int(np.argmin(abs(means(k) - med(k))))   # tuning nearest to the median
    par = lambda k: D[f'{G}|{k}']['all_params'][near(k)]; x = []
    for k in (A[0], C[0]):
        v = fb.simulate(sim, ctl(k), {n: np.array([w]) for n, w in par(k).items()}, sc)[0]['iae'][0]; x.append(v)
        assert abs(v.mean() - means(k)[near(k)]) < 1e-3*means(k)[near(k)], (c, k)   # reproduces the stored mean
    i = int(np.argmin(sum(abs(q/med(k) - 1) for q, k in zip(x, (A[0], C[0])))))   # scenario nearest to the medians
    out = []
    for (k, lab, e), q in zip((A, C), x):
        M, T = fb.simulate(sim, ctl(k), {n: np.array([v]) for n, v in par(k).items()}, [sc[i]])
        assert abs(M['iae'][0, 0] - q[i]) < 1e-3*max(1, q[i]), (c, k, M['iae'], q[i])
        J = T['J'][0] if e and T['J'] is not None and s != 'cstr' else None
        out.append(dict(lab=lab, est=e, Y=T['Y'][0], U=T['U'][0], J=J, med=float(med(k)), iae=float(M['iae'][0, 0])))
    return sim, sc[i], i, out, ch


def duo(c):
    name, head, sub, s, *_ = CLIPS[c]; sim, sc, idx, S, ch = data(c); ts = fb.SCEN[sim]['ts']; n = fb.SCEN[sim]['n']; t = np.arange(n)*ts
    mimo = sim == 'cstr'; un = 'min' if mimo else 's'; N = 500; K = np.linspace(0, n - 1, N).astype(int)
    fig = plt.figure(figsize=(W/DPI, H/DPI), dpi=DPI, facecolor=BG); U = []
    fig.text(.012, .965, head, fontsize=24, va='center', **B); fig.text(.012, .925, sub, fontsize=14.5, va='center', color='#333')
    clock = fig.text(.988, .965, '', fontsize=20, ha='right', va='center', **MONO); speed = t[-1]*(60 if mimo else 1)/(N/FPS)
    if mimo:
        rows = [('Concentration (mol/L)', lambda d: d['Y'][:, 0], sc['r'][:, 0]), ('Temperature (K)', lambda d: d['Y'][:, 1], sc['r'][:, 1]), ('Feed flow (L/min)', lambda d: d['U'][:, 0], None), ('Coolant temp. (K)', lambda d: d['U'][:, 1], None)]
        box = [(.655, .185), (.435, .185), (.27, .13), (.105, .13)]; ev = [(float(t[np.argmax(sc['d'][:, 0] != 0)]), 'feed disturbance')]
    else:
        g = sc['par']; true = np.full(n, g[0]) if sim == 's1' else np.where(np.arange(n) < 200, g[0], g[3])
        rows = [('Output', lambda d: d['Y'], sc['r']), ('Control input', lambda d: d['U'], None), ('Plant gain', lambda d: d['J'], true)]
        box = [(.5, .335), (.3, .16), (.105, .155)]; ev = ([] if sim == 's1' else [(20., 'gain drift')]) + [(float(t[np.argmax(sc['d'] != 0)]), 'load step')]
    lim = []
    for (l, f, r) in rows:
        v = [x for x in (*map(f, S), r) if x is not None]; lo, hi = min(q.min() for q in v), max(q.max() for q in v)
        if l == 'Output': lo, hi = max(lo, -4), min(hi, 9)
        if l == 'Plant gain': lo, hi = 0, max(true.max(), *(q.max() for q in v))
        lim.append((lo - (.2 if r is not None and l != 'Plant gain' and not lim else .07)*(hi - lo), hi + (.42 if l == 'Plant gain' else .1)*(hi - lo)))
    for q, d in enumerate(S):
        x = .008 + q*.5; col = EST if d['est'] else FIX
        fig.text(x + .242, .887, d['lab'], fontsize=19, ha='center', va='center', color=col, **B); L = []
        for j, ((l, f, r), (y0, h)) in enumerate(zip(rows, box)):
            ax = fig.add_axes([x + .145, y0, .335, h]); ax.set_xlim(0, t[-1]); ax.set_ylim(*lim[j]); ax.grid(axis='y', color='#ddd', lw=.6); ax.tick_params(labelsize=11, labelbottom=j == len(rows) - 1)
            ax.text(.006, 1.02, l, transform=ax.transAxes, fontsize=12.5, va='bottom', **B)
            for e, w in ev:
                ax.axvline(e, color='#999', ls=':', lw=1.3)
                if j == 0: ax.text(e, 1.02, w, transform=ax.get_xaxis_transform(), fontsize=11, color=SEC, ha='center', va='bottom')
            if r is not None: ax.plot(t, r, color=INK, ls='--', lw=1.3, label='true static gain' if l == 'Plant gain' else 'setpoint')
            v = f(d); ln = None
            if v is not None: ln = ax.plot([], [], color=col, lw=2.2, label='estimate used by the controller' if l == 'Plant gain' else 'plant' if r is not None else None)[0]
            else: ax.text(.99, .87, 'not estimated: the controller does not see it', transform=ax.transAxes, fontsize=12, color=FIX, ha='right', va='center')
            if (r is not None and j == 0) or l == 'Plant gain': ax.legend(frameon=False, fontsize=11, loc='upper left' if l == 'Plant gain' else 'lower right', ncol=2, borderpad=.1)
            if j == len(rows) - 1: ax.set_xlabel(f'time ({un})', fontsize=12, labelpad=1)
            L.append((ln, v))
        ax = fig.add_axes([x, .44, .118, .4]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
        ax.text(.5, 1.0, 'Reactor (schematic)' if mimo else 'Output now', ha='center', fontsize=12.5, va='bottom', **B); A = {}
        if mimo:
            ax.add_patch(Rectangle((.17, .2), .66, .6, fc='white', ec=INK, lw=2)); A['jack'] = ax.add_patch(Rectangle((.2, .22), .6, .56, fc='w', lw=0)); A['liq'] = ax.add_patch(Rectangle((.3, .3), .4, .42, fc='w', ec=INK, lw=1.5))
            ax.plot([.5, .5], [.42, .93], color=INK, lw=2.5); ax.plot([.4, .6], [.42, .42], color=INK, lw=5); A['T'] = ax.text(.5, .6, '', ha='center', va='center', fontsize=14, bbox=dict(fc='w', ec='none', alpha=.8, pad=2), **B)
            A['F'] = ax.text(.5, .12, '', ha='center', va='center', fontsize=11.5); A['C'] = ax.text(.5, .04, '', ha='center', va='center', fontsize=11.5); ax.text(.5, -.05, 'colour: temperature, 280–360 K', ha='center', fontsize=10, color=SEC)
        else:
            ax.add_patch(Rectangle((.34, .02), .32, .94, fc='white', ec=INK, lw=1.6)); z0 = (0 - lim[0][0])/(lim[0][1] - lim[0][0]); A['bar'] = ax.add_patch(Rectangle((.34, .02 + .94*z0), .32, 0, fc=col, lw=0))
            A['ref'] = ax.plot([], [], color=INK, lw=3)[0]; A['rt'] = ax.text(.7, 0, '', fontsize=11, va='center'); ax.text(.31, .02 + .94*z0, '0', fontsize=11, ha='right', va='center', color=SEC)
        A['iae'] = fig.text(x + .059, .335, '', ha='center', va='center', fontsize=26, color=col, **B); fig.text(x + .059, .385, 'Error so far', ha='center', fontsize=13); fig.text(x + .059, .295, 'accumulated |error|\n(IAE' + (', normalized)' if mimo else ')'), ha='center', va='center', fontsize=10.5, color=SEC)
        A['msg'] = fig.text(x + .059, .2, '', ha='center', va='center', fontsize=13, color=SEC, linespacing=1.4)
        e = abs((sc['r'] - d['Y'])/(fb.YS if mimo else 1)); cum = np.cumsum(e.sum(1) if mimo else e)*ts; assert abs(cum[-1] - d['iae']) < 1e-6*max(1, d['iae'])
        U.append((d, L, A, cum))
    foot = fig.text(.5, .025, '', ha='center', va='center', fontsize=15.5, **B); cm = plt.get_cmap('coolwarm')
    verb = 'not significant' if ch[1] < 0 < ch[2] else 'significant'
    end = f'All tests, median IAE (left | right): {S[0]["med"]:.2f} | {S[1]["med"]:.2f}.   Right vs left: {ch[0]:+.1f}%  [95% CI {ch[1]:+.1f}, {ch[2]:+.1f}], {verb}'.replace('-', '−')
    mid = f'Both controllers face the same scenario: number {idx + 1} of 50, with tunings and errors near the medians'
    def draw(f):
        fin = f >= N; k = K[min(f, N - 1)]; clock.set_text(f't = {t[k]:4.1f} {un}   (×{speed:.3g})')
        for d, L, A, cum in U:
            for ln, v in L:
                if ln is not None: ln.set_data(t[:k + 1], v[:k + 1])
            A['iae'].set_text(f'{cum[k]:.2f}' if cum[k] < 100 else f'{cum[k]:.0f}')
            if mimo:
                T, Tc = d['Y'][k, 1], d['U'][k, 1]; A['liq'].set_fc(cm((T - 280)/80)); A['jack'].set_fc(cm((Tc - 280)/80)); A['T'].set_text(f'{T:.1f} K'); A['F'].set_text(f'feed {d["U"][k, 0]:.0f} L/min, coolant {Tc:.0f} K'); A['C'].set_text(f'concentration {d["Y"][k, 0]:.3f} mol/L')
            else:
                z = lambda v: .02 + .94*np.clip((v - lim[0][0])/(lim[0][1] - lim[0][0]), 0, 1); A['bar'].set_height(z(d['Y'][k]) - z(0)); r = z(sc['r'][k]); A['ref'].set_data([.27, .73], [r, r]); A['rt'].set_position((.75, r)); A['rt'].set_text('setpoint')
                if len(ev) == 2: A['msg'].set_text(f'true gain\n{true[k]:.2f}' + (f'\nestimate\n{d["J"][k]:.2f}' if d['J'] is not None else ''))
        foot.set_text(end if fin else mid)
    if a.still is not None: draw(a.still); fig.savefig(a.out/f'{name}_{a.still}.png', dpi=DPI, facecolor=BG); print(c, 'scenario', idx + 1, [(d['lab'], round(d['iae'], 2), round(d['med'], 2)) for d in S], end); return
    P = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-threads', '2', *ENC, str(a.out/f'{name}.mp4')], stdin=subprocess.PIPE)
    for f in range(N + 1):
        draw(f); fig.canvas.draw(); b = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        for _ in range(7*FPS if f == N else 1): P.stdin.write(b)
    P.stdin.close(); assert P.wait() == 0; print('ok', name, flush=True)


def card(name, lines, secs, extra=None):
    fig = plt.figure(figsize=(W/DPI, H/DPI), dpi=DPI, facecolor=BG)
    for x, y, s, kw in lines: fig.text(x, y, s, **{**dict(ha='center', va='center', fontsize=23, linespacing=1.45, color=INK), **kw})
    if extra: extra(fig)
    f = a.out/f'{name}.png'; fig.savefig(f, dpi=DPI, facecolor=BG); plt.close(fig)
    if a.still is not None: return
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-i', str(f), '-t', str(secs), '-r', str(FPS), '-vf', f'fade=in:0:10,fade=out:st={secs-.4}:d=0.4', *ENC, str(a.out/f'{name}.mp4')], check=True)


def forest(fig):
    E = load('effect'); rows = [('No drift', [('Linear plant · NR-PD', 's1|NR-PD'), ('Nonlinear plant · NR-PD', 's2|NR-PD'), ('Thermal · NR-PD', 'thermal|NR-PD'), ('Reactor · NR-PD', 'cstr|NR-PD'), ('Reactor · MFAC', 'cstr|MFAC, FFDL')]),
                                ('Drift expected in the tuning', [(f'{l}', f'drift|{l}') for l in ('NR-PD', 'Self-tuning PID', 'NR flow')]), ('Drift not expected', [(f'{l}', f'drift_blind|{l}') for l in ('NR-PD', 'Self-tuning PID', 'NR flow')])]
    ax = fig.add_axes([.27, .2, .67, .62]); y = 0; tk = []
    for g, rr in rows:
        ax.text(-.36, y, g, transform=ax.get_yaxis_transform(), fontsize=16.5, va='center', **B); y -= .9
        for l, k in rr:
            for (m, lo, hi), dy, mk, fc in zip(E[k], (.17, -.17), 'os', (EST, 'white')): ax.plot([lo, hi], [y + dy]*2, color=EST, lw=2.4); ax.plot(m, y + dy, mk, ms=9, mfc=fc, mec=EST, mew=2, label={'o': 'Error-priority tuning', 's': 'Balanced tuning'}[mk] if not tk else None)
            tk.append((y, l)); y -= 1
        y -= .25
    ax.axvline(0, color=INK, lw=1.4); ax.set_yticks([q[0] for q in tk], [q[1] for q in tk], fontsize=15); ax.set_ylim(y + .4, .6); ax.set_xlim(-80, 40); ax.grid(axis='x', color='#ddd'); ax.tick_params(axis='x', labelsize=14); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('change in median error (IAE) when the sensitivity is estimated online (%), with 95% confidence interval', fontsize=15); ax.legend(frameon=False, fontsize=14, loc='upper left', bbox_to_anchor=(0, 1.0))
    ax.text(-1.5, 1.0, '← estimation is better', transform=ax.get_xaxis_transform(), ha='right', va='bottom', fontsize=14, color=EST); ax.text(1.5, 1.0, 'estimation is worse →', transform=ax.get_xaxis_transform(), va='bottom', fontsize=14, color=FIX)


def sweep(fig):
    D = load('robustness'); m = lambda c: [np.median(np.array(D[f'{G}|{c}']['iae'][str(k)]).mean(1)) for k in rb.FAC]
    for i, (t, f, e) in enumerate((('NR-PD', NF, NE), ('Self-tuning PID', 'IMC-PID, fixed model', ST), ('Newton-Raphson flow', 'NR flow, nominal model', FL))):
        ax = fig.add_axes([.07 + i*.31, .27, .27, .5]); ax.plot(rb.FAC, m(f), 's--', color=FIX, lw=2.4, ms=8, label='fixed'); ax.plot(rb.FAC, m(e), 'o-', color=EST, lw=2.4, ms=8, label='estimated online'); ax.axvline(1, color='#999', ls=':')
        ax.set_yscale('log'); ax.set_ylim(9, 110); ax.set_yticks([10, 20, 50, 100], ['10', '20', '50', '100']); ax.minorticks_off(); ax.grid(axis='y', color='#ddd'); ax.set_title(t, fontsize=18); ax.set_xlabel('gain after / gain before the change', fontsize=14.5); ax.tick_params(labelsize=13); ax.legend(frameon=False, fontsize=14.5, loc='upper left')
        if i == 0: ax.set_ylabel('median IAE (log scale)', fontsize=14.5)
        print(t, [f'{k}: {100*(y/x-1):+.0f}%' for k, x, y in zip(rb.FAC, m(f), m(e))])


def cards():
    card('00', [(.5, .68, 'When and How to Use Online Sensitivity Estimation\nin Newton-Raphson and PID Control', dict(fontsize=36, **B)), (.5, .52, 'A comparative simulation study', dict(fontsize=26)), (.5, .43, 'Supplementary video', dict(fontsize=22)), (.5, .32, 'John Petearson Anzola Anzola', {}), (.5, .27, 'Fundación Universitaria Los Libertadores, Bogotá, Colombia', dict(fontsize=18, color=SEC)), (.5, .12, 'All results are numerical simulations. No physical plant was used.', dict(fontsize=18, color=SEC))], 6)
    card('01', [(.5, .89, 'What the video shows', dict(fontsize=34, **B)), (.5, .49, 'A controller needs to know how strongly the plant reacts to its input: the sensitivity, or gain.\nIt can use a fixed value or estimate it online from the measured data.\n\nWhen does online estimation pay off, and how should the estimate be used?\n\nEvery controller was tuned with the same budget: 10 independent tunings of 400 evaluations.\nAll were tested on 50 scenarios that were not used for tuning.\n\nEach comparison shows two controllers in the same scenario: same setpoints, noise and disturbances.\nThe tunings and the scenario are those nearest to the medians. The final line gives the result of all tests.', {}), (.5, .1, 'Clips show the balanced tuning (error and control effort).', dict(fontsize=18, color=SEC))], 17)
    card('08', [(.5, .92, 'When to estimate: all the cases', dict(fontsize=32, **B)), (.5, .07, 'Each law is compared with its own fixed version. Medians of 10 tunings, 50 test scenarios.', dict(fontsize=17, color='#333'))], 14, forest)
    card('09', [(.5, .9, 'How large must the gain change be?', dict(fontsize=32, **B)), (.5, .13, 'Only the gain changes, by the factor on the axis, and no controller was tuned for it. Balanced tuning, 50 new scenarios.', dict(fontsize=17, color='#333'))], 13, sweep)
    card('10', [(.5, .87, 'What the results say', dict(fontsize=34, **B)), (.5, .5, TAKE, dict(linespacing=1.5))], 15)
    card('11', [(.5, .68, 'Code and results', dict(fontsize=30, **B)), (.5, .57, 'github.com/jpanzolaa/online-sensitivity-estimation', dict(fontsize=24, **MONO))] + ([(.5, .5, 'doi:' + a.doi, dict(fontsize=24, **MONO))] if a.doi else []) + [(.5, .28, 'The evidence is numerical. The conclusions on how to use the estimate\ncome from one family of second-order plants.', dict(fontsize=19, color=SEC))], 8)


TAKE = ('Estimate online when the plant gain may rise a lot and this was not considered in the tuning.\n\nWithout a large gain change, or with a good nominal model, a fixed value is as good or better.\n\nBefore adding an estimator, try a fixed PID with a robustness limit:\nit gave an error similar to that of the adaptive NR-PD.\nOnly the self-tuning PID and the Newton-Raphson flow did better.\n\nIf you estimate, combine the estimate with derivative action or output prediction.')
if a.part == 'cards': cards()
elif a.part == 'join':
    f = a.out/'list.txt'; f.write_text(''.join(f"file '{i:02d}.mp4'\n" for i in range(12)))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(f), '-c', 'copy', '-movflags', '+faststart', str(a.out/'supplementary_video.mp4')], check=True)
else: duo(a.part)
