# -*- coding: utf-8 -*-
"""Characterise how the reservoir advantage depends on fiscal space.

Question: does the advantage rise smoothly as fiscal space shrinks, or does it
only appear when the government cannot hold any debt (dCap = 0)?

Runs: workfare (sCap = 0) and production reservoir (softRatio = 0) under the
E1/E2 procedure (tau = 0.15, fixed discount, 31-point monotonicity check,
bisection on [0, 0.30]).
"""
import csv
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, 'china_macro_model.py')
OUTDIR = os.path.join(HERE, 'results')
os.makedirs(OUTDIR, exist_ok=True)
spec = importlib.util.spec_from_file_location('m', CODE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

COMMON = dict(tau=0.15, chi_endog=False, land0=0.0)


def run(kw, g):
    return m.simulate_china(m.ChinaParams(**dict(kw, gA=float(g))))


def critical(kw, iters=18):
    flags = [run(kw, g)['outcome'] == 'smooth' for g in np.linspace(0.0, 0.30, 31)]
    transitions = sum(1 for i in range(1, 31) if flags[i] != flags[i - 1])
    if transitions != 1 or not flags[0]:
        return None, transitions, None
    lo, hi = 0.0, 0.30
    for _ in range(iters):
        mid = (lo + hi) / 2
        if run(kw, mid)['outcome'] == 'smooth':
            lo = mid
        else:
            hi = mid
    return lo, transitions, run(kw, hi)['crash_type']


rows = []
cases = []
# A. debt stock held at its cap, land revenue removed
for stock in (0.0, 0.001, 0.01, 0.03, 0.10, 0.20, 0.25, 0.30, 0.354, 0.55, 0.73):
    cases.append(('A_debt_at_cap', dict(COMMON, dCap=stock, B_gov0=stock)))
# B. land revenue only, no debt allowed
for land in (0.01, 0.036):
    cases.append(('B_land_only', dict(COMMON, dCap=0.0, B_gov0=0.0, land0=land)))

for family, kw in cases:
    w, tw, cw = critical(dict(kw, sCap=0.0))
    p, tp, cp = critical(dict(kw, softRatio=0.0))
    row = dict(family=family, land0=kw['land0'], dCap=kw['dCap'], B_gov0=kw['B_gov0'],
               g_workfare=w, g_production=p, transitions_w=tw, transitions_p=tp,
               crash_w=cw, crash_p=cp,
               advantage_pct=None if w in (None, 0) else round(100 * (p - w) / w, 2))
    rows.append(row)
    print('%-13s land=%.3f dCap=%.3f B0=%.3f | W %s P %s | adv %s%% | tr %d/%d %s/%s'
          % (family, kw['land0'], kw['dCap'], kw['B_gov0'],
             '%.6f' % w if w is not None else None, '%.6f' % p if p is not None else None,
             row['advantage_pct'], tw, tp, cw, cp))

with open(os.path.join(OUTDIR, 'fiscal_corner_sweep.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)

# C. E2-style feasibility cells under positive fiscal space (China baseline S3)
print('--- feasibility cells, S3 baseline space (land0=0.036, dCap=0.73, B0=0.685)')
s3 = dict(tau=0.15, chi_endog=False, land0=0.036, dCap=0.73, B_gov0=0.685, softRatio=0.0)
cells = []
for chi in (0.0, 0.5, 0.9, 1.0):
    for ws in (0.80, 0.85):
        g, tr, ct = critical(dict(s3, sCap=0.12, chi_S0=chi, wS=ws))
        r10 = run(dict(s3, sCap=0.12, chi_S0=chi, wS=ws), 0.10)
        cells.append(dict(chi_S0=chi, wS=ws, g_star=g, crash=ct,
                          outcome_g10=r10['outcome'], max_unfin_gap_10=float(np.max(r10['unfin_gap'][1:]))))
        print('chi=%.1f wS=%.2f g*=%s crash=%s outcome@0.10=%s gap=%.1e'
              % (chi, ws, '%.6f' % g if g is not None else None, ct, r10['outcome'], cells[-1]['max_unfin_gap_10']))
with open(os.path.join(OUTDIR, 'feasibility_cells_positive_space.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(cells[0]))
    wr.writeheader()
    wr.writerows(cells)
