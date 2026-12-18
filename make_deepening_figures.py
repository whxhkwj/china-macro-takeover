# -*- coding: utf-8 -*-
"""
D1+D2 深化配图：U 型折价、临界工资、二维相图、蒙特卡洛、政策对照、财政受限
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
     'anchor': '#8e44ad', 'grey': '#7f8c8d'}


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


# ---- 图1：D1 内生折价 U 型路径 ----
def fig1():
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    path_rows = []
    for g in [0.05, 0.10, 0.14]:
        p, r = run(g)
        ax.plot(r['chi_S'], label=r'$g_A=%.2f$' % g, lw=1.6)
        bill = p.wS * r['ES']
        soft_dep = np.divide(r['soft_credit'], bill,
                             out=np.zeros_like(bill), where=bill > 0)
        for t in range(p.T):
            path_rows.append([g, t, r['chi_S'][t], r['u'][t],
                              soft_dep[t], r['ES'][t], 'experience'])
    with open(os.path.join(OUTPUTS, 'chi_endog_path_experience.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 't', 'chi_S', 'u', 'soft_dep', 'ES', 'chi_model'])
        w.writerows(path_rows)
    ax.axhline(0.10, ls='--', color=C['grey'], lw=1, label='learning floor')
    ax.set_xlabel('time'); ax.set_ylabel('SOE TFP discount  $\\chi$')
    ax.set_title('Endogenous discount: learning decline then soft-budget reversal')
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'figd1_chi_path')


# ---- 图2：D2 临界工资与 coverage 锁定 ----
def fig2():
    p, r = run(0.10)
    wcrit = p.wS / (1 - p.chi_floor)
    cov_best = (1 - p.chi_floor) * r['w_real'] / p.wS
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(r['coverage'], color=C['soft'], lw=1.6, label='actual coverage')
    ax.plot(cov_best, color=C['hard'], lw=1.4, ls='--',
            label='best achievable at the learning floor')
    ax.axhline(1.0, color=C['grey'], lw=1)
    tz = int(np.argmax(r['w_real'] < wcrit))
    ax.axvline(tz, color=C['anchor'], lw=1.2, ls=':')
    ax.annotate(r'Irreversibility point, $t=%d$' % tz, xy=(tz, 0.95),
                xytext=(tz + 6, 0.9), fontsize=8, color=C['anchor'])
    ax.set_xlabel('time'); ax.set_ylabel('cash-flow coverage')
    ax.set_ylim(0, 1.15)
    ax.set_title('Zombie lock-in: coverage stays below self-funding threshold')
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    save(fig, 'figd2_coverage')


# ---- 图3：二维相图（gA × softRatio）----
def fig3():
    gAs = np.round(np.arange(0.05, 0.17, 0.01), 3)
    srs = [0.0, 0.1, 0.25, 0.5, 0.75]
    smooth = np.zeros((len(srs), len(gAs)))
    cov = np.zeros((len(srs), len(gAs)))
    for i, sr in enumerate(srs):
        for j, g in enumerate(gAs):
            _, r = run(g, softRatio=sr)
            smooth[i, j] = 1 if r['outcome'] == 'smooth' else 0
            cov[i, j] = r['coverage_end']
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, mat, title in zip(
            axes, [smooth, cov], ['Smooth/crash outcome', 'Terminal coverage']):
        im = ax.imshow(mat, aspect='auto', origin='lower', cmap='RdYlGn',
                       extent=[gAs[0], gAs[-1], 0, len(srs) - 1])
        ax.set_yticks(range(len(srs))); ax.set_yticklabels(srs)
        ax.set_xlabel(r'Displacement speed $g_A$'); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel('Soft-credit ratio')
    fig.colorbar(im, ax=axes, fraction=0.04)
    save(fig, 'figd2_phase')


# ---- 图4：蒙特卡洛分布 ----
def fig4():
    with open(os.path.join(OUTPUTS, 'deep_e4_montecarlo.json')) as f:
        mc = json.load(f)
    rows = []
    with open(os.path.join(OUTPUTS, 'deep_e4_samples.csv')) as f:
        rd = csv.DictReader(f)
        for d in rd:
            rows.append(d)
    gA = np.array([float(d['gA_star']) for d in rows])
    tz = np.array([float(d['t_zom']) for d in rows if float(d['t_zom']) >= 0])
    ch = np.array([float(d['chi_end']) for d in rows])
    cv = np.array([float(d['cov_end']) for d in rows])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for a, x, t in zip(ax.flat, [gA, tz, ch, cv],
                       ['critical gA*', 'zombie t', 'terminal chi',
                        'terminal coverage']):
        a.hist(x, bins=24, color=C['china'], alpha=0.8)
        a.set_title(t, fontsize=9)
    save(fig, 'figd4_montecarlo')


# ---- 图5：政策对照（固定/硬化/锚定）----
def fig5():
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    cases = [('fixed soft credit', dict(), C['soft']),
             ('hardened (softRatio=0)', dict(softRatio=0.0), C['hard']),
             ('wage anchor', dict(wS_anchor=True), C['anchor'])]
    for name, kw, col in cases:
        p, r = run(0.10, **kw)
        ax.plot(r['coverage'], lw=1.6, color=col, label=name)
    ax.axhline(1.0, color=C['grey'], lw=1)
    ax.set_xlabel('time'); ax.set_ylabel('coverage')
    ax.set_title('Policy comparison: only wage anchor restores full self-funding')
    ax.legend(frameon=False, fontsize=8)
    save(fig, 'figd5_policy')


# ---- 图6：财政受限失业峰值 ----
def fig6():
    dcaps = [0.685, 0.69, 0.70, 0.73]
    lands = [0.0, 0.02, 0.036]
    peak = np.zeros((len(dcaps), len(lands)))
    for i, dc in enumerate(dcaps):
        for j, ld in enumerate(lands):
            _, r = run(0.10, dCap=dc, land0=ld, hCap=0.005)
            peak[i, j] = np.max(r['Urem'])
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    im = ax.imshow(peak, aspect='auto', origin='lower', cmap='OrRd',
                   extent=[0, len(lands) - 1, dcaps[0], dcaps[-1]])
    ax.set_xticks(range(len(lands))); ax.set_xticklabels(lands)
    ax.set_xlabel('land revenue/GDP'); ax.set_ylabel('dCap')
    ax.set_title('Unemployment peak under constrained fiscal space')
    fig.colorbar(im, ax=ax, fraction=0.05)
    save(fig, 'figd6_constrained')


def main():
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print('\nALL DEEPENING FIGURES DONE')


if __name__ == '__main__':
    main()
