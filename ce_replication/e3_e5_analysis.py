# -*- coding: utf-8 -*-
"""E3-E5 for the P2 restructure. Same procedure as E1/E2: tau=0.15, fixed
discount, 31-point monotonicity check on [0, 0.30], bisection.

E3  gate sensitivity of the fiscal-capacity curve
    early_labor_floor x early_window x horizon T, over six fiscal settings
E4  reattachment coefficients gamma_S, gamma_W (2-D grid), zero space and
    the calibrated China setting
E5  emerging-economy comparison configuration (public-data medians)
"""
import csv
import importlib.util
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, 'china_macro_model.py')
OUTDIR = os.path.join(HERE, 'results')
os.makedirs(OUTDIR, exist_ok=True)
spec = importlib.util.spec_from_file_location('m', CODE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NSIM = 0


def run(kw, g):
    global NSIM
    NSIM += 1
    return m.simulate_china(m.ChinaParams(**dict(kw, gA=float(g))))


def critical(kw, iters=16):
    flags = [run(kw, g)['outcome'] == 'smooth' for g in np.linspace(0.0, 0.30, 31)]
    transitions = sum(1 for i in range(1, 31) if flags[i] != flags[i - 1])
    if transitions != 1 or not flags[0]:
        return float('nan'), transitions, None
    lo, hi = 0.0, 0.30
    for _ in range(iters):
        mid = (lo + hi) / 2
        if run(kw, mid)['outcome'] == 'smooth':
            lo = mid
        else:
            hi = mid
    return lo, transitions, run(kw, hi)['crash_type']


COMMON = dict(tau=0.15, chi_endog=False, land0=0.0)
FISCAL = {
    'F0_zero': dict(dCap=0.0, B_gov0=0.0),
    'F20': dict(dCap=0.20, B_gov0=0.20),
    'F25': dict(dCap=0.25, B_gov0=0.25),
    'F30': dict(dCap=0.30, B_gov0=0.30),
    'F73': dict(dCap=0.73, B_gov0=0.73),
    'CN_china': dict(land0=0.036, dCap=0.73, B_gov0=0.685),
}
WORKFARE = {'sCap': 0.0}
PRODUCTION = {'softRatio': 0.0}


def write(name, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUTDIR, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


t0 = time.time()


def critical_ext(kw, iters=16):
    """E3 procedure: [0, 0.30] first; if smooth throughout, extend to [0, 0.60]."""
    grid = list(np.linspace(0.0, 0.30, 31))
    flags = [run(kw, g)['outcome'] == 'smooth' for g in grid]
    if all(flags):
        hi = 0.60
        for g in np.linspace(0.32, 0.60, 15):
            grid.append(float(g))
            flags.append(run(kw, g)['outcome'] == 'smooth')
        status = 'extended'
    else:
        hi = 0.30
        status = 'standard'
    transitions = sum(1 for i in range(1, len(flags)) if flags[i] != flags[i - 1])
    if transitions != 1 or not flags[0]:
        return (float('nan'), transitions, None, 'infeasible_or_nonmonotonic',
                ''.join('S' if x else 'X' for x in flags))
    lo, hi = 0.0, hi
    for _ in range(iters):
        mid = (lo + hi) / 2
        if run(kw, mid)['outcome'] == 'smooth':
            lo = mid
        else:
            hi = mid
    return lo, transitions, run(kw, hi)['crash_type'], status, ''


# ---------------- E3 ----------------
e3 = []
for T in (60, 80, 100):
    for win in (5, 10, 15):
        for floor in (0.40, 0.50, 0.60):
            for fname, fk in FISCAL.items():
                kw = dict(COMMON, **dict(fk, T=T, early_window=win, early_labor_floor=floor))
                w, tw, cw, sw, fw = critical_ext(dict(kw, **WORKFARE))
                p, tp, cp, sp, fp = critical_ext(dict(kw, **PRODUCTION))
                ok = not (math.isnan(w) or math.isnan(p))
                e3.append(dict(T=T, early_window=win, early_labor_floor=floor, fiscal=fname,
                               g_workfare=w, g_production=p,
                               advantage_pct=100 * (p - w) / w if ok else float('nan'),
                               transitions_w=tw, transitions_p=tp, crash_w=cw, crash_p=cp,
                               status_w=sw, status_p=sp, flags_w=fw, flags_p=fp))
    print('E3 T=%d done, %.0fs, %d sims' % (T, time.time() - t0, NSIM), flush=True)
write('e3_gate_sensitivity.csv', e3)

# ---------------- E4 ----------------
e4 = []
GS = (0.0, 2.0, 4.0, 6.0, 8.0)
GW = (0.0, 2.0, 4.5, 7.0, 9.0)
for fname in ('F0_zero', 'CN_china'):
    fk = FISCAL[fname]
    for gw in GW:
        kw = dict(COMMON, **dict(fk, gamma_S=0.0, gamma_W=gw, **WORKFARE))
        g, tr, ct = critical(kw)
        e4.append(dict(fiscal=fname, gamma_S=0.0, gamma_W=gw, g_workfare=g,
                       transitions=tr, crash=ct))
    for gs in GS:
        for gw in GW:
            kw = dict(COMMON, **dict(fk, gamma_S=gs, gamma_W=gw, **PRODUCTION))
            g, tr, ct = critical(kw)
            e4.append(dict(fiscal=fname, gamma_S=gs, gamma_W=gw, g_reservoir=g,
                           transitions=tr, crash=ct))
    print('E4 %s done, %.0fs, %d sims' % (fname, time.time() - t0, NSIM), flush=True)
write('e4_gamma_grid.csv', e4)

# ---------------- E5 ----------------
EM = dict(COMMON, dCap=0.55, B_gov0=0.50, sCap=0.08, softRatio=0.50, chi_S0=0.30)
e5 = []


def e5_row(label, kw):
    g, tr, ct = critical(kw)
    r10 = run(kw, 0.10)
    row = dict(case=label, g_star=g, transitions=tr, crash=ct,
               minC_at_gstar=run(kw, g)['minC'], outcome_g10=r10['outcome'],
               max_Urem_g10=float(np.max(r10['Urem'][1:])))
    e5.append(row)
    print('E5 %-28s g*=%.6f crash=%s' % (label, g, ct), flush=True)
    return row


base = e5_row('R1_workfare', dict(EM, sCap=0.0))
e5_row('R2_container', dict(EM, chi_S0=1.0, softRatio=0.0))
prod = e5_row('R3_production_hard', dict(EM, softRatio=0.0))
e5_row('R4_full_soft', dict(EM))
for sc in (0.06, 0.12):
    e5_row('R3_sCap_%.2f' % sc, dict(EM, softRatio=0.0, sCap=sc))
for chi in (0.15, 0.45):
    e5_row('R3_chi_%.2f' % chi, dict(EM, softRatio=0.0, chi_S0=chi))
for hr in (0.0, 0.015):
    e5_row('R3_headroom_%.3f' % hr, dict(EM, softRatio=0.0, B_gov0=round(0.55 - hr, 4)))
write('e5_comparison.csv', e5)
print('ALL done %.0fs %d sims | E5 workfare %.6f production %.6f adv %+.2f%%'
      % (time.time() - t0, NSIM, base['g_star'], prod['g_star'],
         100 * (prod['g_star'] - base['g_star']) / base['g_star']))
