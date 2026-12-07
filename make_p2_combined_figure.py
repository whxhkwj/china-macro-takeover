# -*- coding: utf-8 -*-
"""
P2 正文组合图：D1 内生折价、D2 僵尸临界、D3 挤出净就业与门槛稳健性
2x2 多面板，始终输出 PDF（矢量）与 PNG 到代码包 outputs/；存在相邻论文目录时再同步。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTFIG = os.path.join(HERE, 'outputs')
P2FIG = os.path.abspath(os.path.join(HERE, '..', 'p2_paper', 'figures'))
os.makedirs(OUTFIG, exist_ok=True)
plt.rcParams.update({'font.size': 8.5, 'axes.grid': True,
                     'grid.alpha': 0.3, 'figure.dpi': 150})
C = {'china': '#1f4e79', 'soft': '#c0392b', 'hard': '#2e7d32',
     'grey': '#7f8c8d', 'purple': '#8e44ad'}
WORKFARE = 0.1402  # workfare-only threshold at the China baseline (same fiscal setting)


def run(gA, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, chi_endog=True,
                      chi_model='experience', **kw)
    return p, m.simulate_china(p)


def critical(**kw):
    lo, hi = 0.005, 0.25
    for _ in range(18):
        mid = (lo + hi) / 2
        _, r = run(mid, **kw)
        if float(np.min(r['C'][1:])) >= 0.30 and r['outcome'] == 'smooth':
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


fig, ax = plt.subplots(2, 2, figsize=(9.0, 6.4))

# (a) D1 内生折价 U 型
a = ax[0, 0]
for g, col in [(0.05, C['china']), (0.10, C['soft']), (0.14, C['hard'])]:
    _, r = run(g)
    a.plot(r['chi_S'], color=col, lw=1.6, label='$g_A=%.2f$' % g)
a.axhline(0.10, ls='--', color=C['grey'], lw=1)
a.set_xlabel('time'); a.set_ylabel('discount $\\chi$')
a.set_title('(a) Endogenous discount: learning then soft-budget reversal')
a.legend(frameon=False, fontsize=7.5)

# (b) D2 coverage 临界
a = ax[0, 1]
p, r = run(0.10)
wcrit = p.wS / (1 - p.chi_floor)
best = (1 - p.chi_floor) * r['w_real'] / p.wS
a.plot(r['coverage'], color=C['soft'], lw=1.6, label='actual coverage')
a.plot(best, color=C['hard'], lw=1.4, ls='--', label='best achievable')
a.axhline(1.0, color=C['grey'], lw=1)
a.axvline(7, color=C['purple'], lw=1.2, ls=':')
a.text(8, 0.95, 'irreversibility t=7', fontsize=7.5, color=C['purple'])
a.set_xlabel('time'); a.set_ylabel('cash-flow coverage')
a.set_title('(b) Zombie lock-in below the self-funding threshold')
a.legend(frameon=False, fontsize=7.5)

# (c) D3 净就业路径
a = ax[1, 0]
for cr, col in [(0.0, C['china']), (0.15, C['hard']), (0.30, C['soft'])]:
    _, r = run(0.10, crowd_elasticity=cr)
    a.plot(r['net_EP'], color=col, lw=1.6,
           label='net, cr=%.2f' % cr)
    a.plot(r['EP'], color=col, lw=0.9, ls=':')
a.set_xlabel('time'); a.set_ylabel('public employment')
a.set_title('(c) Gross (dotted) vs net (solid) employment')
a.legend(frameon=False, fontsize=7.5)

# (d) D3 门槛对照
a = ax[1, 1]
labels = ['baseline', 'crowd\n0.30', 'stigma\n2.0', 'crowd0.30\n+stigma2']
vals = [critical(), critical(crowd_elasticity=0.30),
        critical(stigma_rate=2.0),
        critical(crowd_elasticity=0.30, stigma_rate=2.0)]
bars = a.bar(range(4), vals, color=C['china'], width=0.6)
a.axhline(WORKFARE, ls='--', color=C['soft'], lw=1.2,
          label='workfare only, same fiscal setting: %.4f' % WORKFARE)
a.set_xticks(range(4)); a.set_xticklabels(labels, fontsize=7.5)
a.set_ylabel('critical $g_A^*$'); a.set_ylim(0.085, 0.152)
for b, v in zip(bars, vals):
    a.text(b.get_x() + b.get_width() / 2, v + 0.0015, '%.4f' % v,
           ha='center', fontsize=7)
a.set_title('(d) Threshold against the workfare-only level')
a.legend(frameon=False, fontsize=7.5)

fig.tight_layout()
for ext in ['pdf', 'png']:
    filename = 'fig5_endogenous_mechanisms.' + ext
    fig.savefig(os.path.join(OUTFIG, filename))
    if os.path.isdir(P2FIG):
        fig.savefig(os.path.join(P2FIG, filename))
print('saved fig5_endogenous_mechanisms')
print('thresholds:', [round(v, 4) for v in vals])
