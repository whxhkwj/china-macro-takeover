# -*- coding: utf-8 -*-
"""Overlay the model's fiscal-capacity advantage curve on the empirical
distribution of general government debt across 122 non-high-income economies
(IMF DataMapper, 2024). Model curve: family A_debt_at_cap in fiscal_corner_sweep.
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SWEEP = os.path.join(HERE, 'results', 'fiscal_corner_sweep.csv')
DEBT_JSON = os.path.join(ROOT, 'empirical_replication', 'results',
                         'debt_distribution.json')
OUT = os.path.join(ROOT, 'outputs', 'fig6_corner_relevance.png')

# empirical quantiles of gross government debt/GDP, 2024, n=122
with open(DEBT_JSON, encoding='utf-8') as f:
    _debt = json.load(f)
QUANTILES = [('P10', _debt['p10']), ('P25', _debt['p25']),
             ('Median', _debt['median']), ('P75', _debt['p75']),
             ('P90', _debt['p90'])]
P10 = _debt['p10']

dcap, adv = [], []
with open(SWEEP, newline='') as f:
    for r in csv.DictReader(f):
        if r['family'] == 'A_debt_at_cap':
            dcap.append(float(r['dCap']))
            adv.append(float(r['advantage_pct']))
order = np.argsort(dcap)
dcap = np.array(dcap)[order]
adv = np.array(adv)[order]

plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
fig, ax = plt.subplots(figsize=(7.2, 4.3))

ax.plot(dcap, adv, '-o', color='#1f4e79', lw=1.8, ms=4,
        label='Model advantage curve')
ax.fill_between(dcap, 0, adv, color='#1f4e79', alpha=0.08)

# empirical quantile markers
cmap = plt.cm.copper
for i, (name, q) in enumerate(QUANTILES):
    ax.axvline(q, ls='--', lw=1.1, color=cmap(0.25 + 0.13 * i),
               alpha=0.85)
    ax.annotate('%s\n%.1f%%' % (name, 100 * q), xy=(q, 0.965),
                xycoords=('data', 'axes fraction'), ha='center', va='top',
                fontsize=7.5, color='#5a3a1b')

# advantage at the empirical P10 (interpolated)
adv_p10 = float(np.interp(P10, dcap, adv))
ax.plot([P10], [adv_p10], marker='D', color='#c0392b', ms=6, zorder=5)
ax.annotate('At P10 debt: advantage %.1f%%' % adv_p10,
            xy=(P10, adv_p10), xytext=(0.30, 30),
            arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1),
            fontsize=8, color='#c0392b')

ax.annotate('Zero-capacity corner: 46.0%', xy=(0, 46), xytext=(0.05, 42),
            fontsize=8, color='#1f4e79')
ax.axhline(0, color='black', lw=0.8)

ax.set_xlim(0, 1.0)
ax.set_ylim(0, 50)
ax.set_xlabel('Debt ceiling $d^{Cap}$ (gross government debt / GDP)')
ax.set_ylabel('Reservoir advantage over workfare (%)')
ax.set_title('Model advantage curve against the 2024 cross-country debt distribution',
             fontsize=9.5)
ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=300)
fig.savefig(os.path.splitext(OUT)[0] + '.pdf')
print('saved', OUT)
