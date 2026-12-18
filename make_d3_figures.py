# -*- coding: utf-8 -*-
"""
D3 深化配图：门槛对照、挤出×污名二维相图、净就业路径、蒙特卡洛分布
输出 PDF（矢量）与 PNG（查看）到 outputs/。
"""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTPUTS = m.OUTPUTS
plt.rcParams.update({'font.size': 9, 'axes.grid': True,
                     'grid.alpha': 0.3, 'figure.dpi': 140})
C = {'china': '#1f4e79', 'soft': '#c0392b', 'hard': '#2e7d32',
     'grey': '#7f8c8d', 'purple': '#8e44ad'}
WORKFARE = 0.1402  # workfare-only threshold at the China baseline (same fiscal setting)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS, name + '.pdf'))
    fig.savefig(os.path.join(OUTPUTS, name + '.png'))
    plt.close(fig)
    print('  saved %s' % name)


def run(gA, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, chi_endog=True,
                      chi_model='experience', **kw)
    return p, m.simulate_china(p)


def load_csv(name):
    with open(os.path.join(OUTPUTS, name), encoding='utf-8') as f:
        return list(csv.reader(f))


# ---- 图1：门槛 gA* 对照 ----
def fig1():
    rows = load_csv('d3_f1_critical.csv')[1:]
    labels = [r[0] for r in rows]
    vals = [float(r[1]) for r in rows]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    colors = [C['china'] if v >= 0.142 else C['soft'] for v in vals]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62)
    ax.axhline(WORKFARE, ls='--', color=C['grey'], lw=1.2,
               label='workfare only, same fiscal setting: gA*=%.4f' % WORKFARE)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=7.5)
    ax.set_ylabel('critical threshold  $g_A^*$')
    ax.set_ylim(0.085, 0.152)
    ax.set_title('Threshold under crowd-out and stigma: small downward shift')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0012, '%.4f' % v,
                ha='center', fontsize=7)
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'figd3_1_critical')


# ---- 图2：挤出×污名二维相图 ----
def fig2():
    gmat = np.load(os.path.join(OUTPUTS, 'd3_f2_gstar.npy'))
    nmat = np.load(os.path.join(OUTPUTS, 'd3_f2_netratio.npy'))
    crowds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    stigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, mat, ttl, cmap in [
            (axes[0], gmat, 'critical $g_A^*$', 'Blues'),
            (axes[1], nmat, 'net employment ratio', 'Greens')]:
        im = ax.imshow(mat.T, origin='lower', aspect='auto', cmap=cmap)
        ax.set_xticks(range(len(crowds)))
        ax.set_xticklabels(['%.2f' % c for c in crowds], fontsize=7)
        ax.set_yticks(range(len(stigmas)))
        ax.set_yticklabels(['%.2f' % s for s in stigmas], fontsize=7)
        ax.set_xlabel('crowd-out elasticity')
        ax.set_ylabel('stigma rate')
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, 'figd3_2_phase')


# ---- 图3：净就业时间路径 ----
def fig3():
    z = np.load(os.path.join(OUTPUTS, 'd3_f3_paths.npz'))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax = axes[0]
    for name, col in [('crowd0', C['china']), ('crowd015', C['hard']),
                      ('crowd030', C['soft'])]:
        ax.plot(z[name + '_net_EP'], color=col, lw=1.6,
                label='net EP, %s' % name.replace('crowd', 'cr='))
        ax.plot(z[name + '_EP'], color=col, lw=1, ls=':')
    ax.set_xlabel('time'); ax.set_ylabel('public employment')
    ax.set_title('Gross (dotted) vs net (solid) public employment')
    ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    for name, col in [('crowd0', C['china']), ('crowd015', C['hard']),
                      ('crowd030', C['soft'])]:
        ax.plot(z[name + '_wf_spell'], color=col, lw=1.6,
                label=name.replace('crowd', 'cr='))
    ax.set_xlabel('time'); ax.set_ylabel('workfare spell intensity')
    ax.set_title('Workfare lock-in state')
    ax.legend(frameon=False, fontsize=7.5)
    save(fig, 'figd3_3_paths')


# ---- 图4：蒙特卡洛分布 ----
def fig4():
    with open(os.path.join(OUTPUTS, 'd3_f4_montecarlo.json'),
              encoding='utf-8') as f:
        res = json.load(f)
    rows = load_csv('d3_f4_samples.csv')[1:]
    gstars = np.array([float(r[3]) for r in rows])
    netr = np.array([float(r[4]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axes[0]
    ax.hist(gstars, bins=28, color=C['china'], alpha=0.85)
    ax.axvline(WORKFARE, ls='--', color=C['soft'], lw=1.3,
               label='workfare only, same fiscal setting: %.4f' % WORKFARE)
    ax.set_xlabel('$g_A^*$'); ax.set_ylabel('count')
    ax.set_title('Monte Carlo threshold (n=400)')
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.hist(netr, bins=28, color=C['hard'], alpha=0.85)
    ax.axvline(0.5, ls='--', color=C['soft'], lw=1.3,
               label='Net-employment threshold $0.5$')
    ax.set_xlabel('net employment ratio'); ax.set_ylabel('count')
    ax.set_title('Net employment ratio distribution')
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'figd3_4_montecarlo')


def main():
    fig1(); fig2(); fig3(); fig4()
    print('\nD3 FIGURES DONE -> %s' % OUTPUTS)


if __name__ == '__main__':
    main()
