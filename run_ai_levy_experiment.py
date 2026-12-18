# -*- coding: utf-8 -*-
"""AI rent levy experiment (CE v2, Section 7.4 / Table 10).

Adds an optional levy on the automated share of capital income,

    levy_t = ai_levy * (I_t / N_t) * max(GDP_t - w_{t-1} L^D_t, 0),

which enters the general fiscal gate with the same one-period lag as tax.
The default ai_levy=0 reproduces the published E1 main table exactly.

For each fiscal setting x regime x levy rate we first run a 31-point
monotonicity check on [0, 0.30], then locate the largest g_A at which the
path stays smooth by 20 bisection iterations.
Outputs: outputs/ai_levy_critical.csv
"""
import csv
import os

import numpy as np

import china_macro_model as m

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTDIR, exist_ok=True)

COMMON = dict(tau=0.15, chi_endog=False)

SPACES = {
    'S1_no_space': dict(land0=0.0, dCap=0.0, B_gov0=0.0),
    'S3_china': dict(land0=0.036, dCap=0.73),
}
REGIMES = {
    'workfare': dict(sCap=0.0),
    'production_hard': dict(sCap=0.12, softRatio=0.0),
}
LEVIES = [0.0, 0.05, 0.10, 0.20, 0.30]


def run(g, space, regime, levy):
    kw = dict(COMMON)
    kw.update(SPACES[space])
    kw.update(REGIMES[regime])
    kw['ai_levy'] = levy
    kw['gA'] = g
    return m.simulate_china(m.ChinaParams(**kw))


def check_monotonic(space, regime, levy):
    grid = np.linspace(0.0, 0.30, 31)
    flags = [run(float(g), space, regime, levy)['outcome'] == 'smooth' for g in grid]
    transitions = sum(1 for i in range(1, len(flags)) if flags[i] != flags[i - 1])
    if transitions != 1 or not flags[0]:
        raise RuntimeError('non-monotonic: %s %s levy=%s flags=%s'
                           % (space, regime, levy, flags))
    return transitions


def critical(space, regime, levy, iters=20):
    check_monotonic(space, regime, levy)
    lo, hi = 0.0, 0.30
    last = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        r = run(mid, space, regime, levy)
        if r['outcome'] == 'smooth':
            lo, last = mid, r
        else:
            hi = mid
    fail = run(hi, space, regime, levy)
    return {
        'g_star': lo,
        'minC_at_gstar': last['minC'] if last else None,
        'fail_crash_type': fail['crash_type'],
    }


rows = []
for sp in SPACES:
    for rg in REGIMES:
        for lev in LEVIES:
            c = critical(sp, rg, lev)
            row = {'space': sp, 'regime': rg, 'ai_levy': lev}
            row.update(c)
            rows.append(row)
            print('%-13s %-16s tauA=%.2f g*=%.6f minC=%.4f fail=%s'
                  % (sp, rg, lev, c['g_star'],
                     c['minC_at_gstar'] if c['minC_at_gstar'] is not None else float('nan'),
                     c['fail_crash_type']), flush=True)

path = os.path.join(OUTDIR, 'ai_levy_critical.csv')
with open(path, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print('saved', path)

# Revenue-base diagnostics at the S1 workfare boundary with tau_A=0.10.
g05 = next(r['g_star'] for r in rows
           if r['space'] == 'S1_no_space' and r['regime'] == 'workfare'
           and abs(r['ai_levy'] - 0.05) < 1e-9)
g10 = next(r['g_star'] for r in rows
           if r['space'] == 'S1_no_space' and r['regime'] == 'workfare'
           and abs(r['ai_levy'] - 0.10) < 1e-9)
r = run(g10, 'S1_no_space', 'workfare', 0.10)
ratio = r['levy'][1:] / r['GDP'][1:]
print('S1 W tau=.10 at g*=%.4f: levy/GDP t10=%.4f t20=%.4f auto t10=%.3f t20=%.3f'
      % (g10, ratio[9], ratio[19], r['auto_task_share'][10], r['auto_task_share'][20]))

w0 = next(r['g_star'] for r in rows
          if r['space'] == 'S1_no_space' and r['regime'] == 'workfare' and r['ai_levy'] == 0.0)
p0 = next(r['g_star'] for r in rows
          if r['space'] == 'S1_no_space' and r['regime'] == 'production_hard' and r['ai_levy'] == 0.0)
closure = (g05 - w0) / (p0 - w0)
print('closure at 5%% levy: %.4f (w0=%.6f g05=%.6f p0=%.6f)' % (closure, w0, g05, p0))
