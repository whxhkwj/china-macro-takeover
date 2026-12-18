# -*- coding: utf-8 -*-
"""
项目 1 配图：分岔对照、中国版时间路径、参数扫描
输出 PDF（矢量）与 PNG（查看）到 outputs/。
"""
import os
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
unified = m.unified
OUTPUTS = m.OUTPUTS
plt.rcParams.update({'font.size': 9, 'axes.grid': True,
                     'grid.alpha': 0.3, 'figure.dpi': 140})


def p2_params(**kw):
    """正文图1–图4的固定折价基准；扩展图显式覆盖。"""
    kw.setdefault('chi_endog', False)
    return m.ChinaParams(tau=0.15, **kw)


def engine_reg(regime, gA):
    common = dict(tau=0.15, eta=0.40, mu_TM=0.50, gA=gA,
                  wP_mode='fixed', wage_slack='market')
    if regime == 'workfare':
        p = unified.Params(pe_policy='full_absorption', phi_max=0.02, **common)
    elif regime == 'transfer':
        p = unified.Params(pe_policy='fixed', pE=0.0, phi_max=0.65, **common)
    else:
        p = unified.Params(pe_policy='fixed', pE=0.0, phi_max=0.02,
                           phi_base=0.02, **common)
    return unified.simulate_unified(p)


# ---------- 图1：分岔对照 ----------
gA_fine = np.linspace(0.005, 0.20, 40)
curves = {}
for reg in ['none', 'transfer', 'workfare']:
    curves[reg] = [np.min(engine_reg(reg, g)['C'][1:]) for g in gA_fine]
curves['china'] = [np.min(m.simulate_china(p2_params(gA=g))['C'][1:])
                   for g in gA_fine]
with open(os.path.join(OUTPUTS, 'critical_gA.json'), encoding='utf-8') as f:
    crit = json.load(f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
colors = {'none': '#7f7f7f', 'transfer': '#d62728',
          'workfare': '#1f77b4', 'china': '#2ca02c'}
for reg, vals in curves.items():
    ax1.plot(gA_fine, vals, label=reg, color=colors[reg], lw=1.8)
ax1.axhline(0.30, color='k', ls='--', lw=1)
ax1.text(0.135, 0.31, 'consumption floor', fontsize=8)
ax1.set_xlabel('displacement speed $g_A$'); ax1.set_ylabel('minimum consumption')
ax1.set_title('(a) Fiscal gate: min consumption vs displacement speed')
ax1.legend(frameon=False)

regs = list(crit.keys())
ax2.bar(regs, [crit[r] for r in regs],
        color=[colors[r] for r in regs], width=0.6)
for i, r in enumerate(regs):
    label = r'$\leq$0.005' if r in ('none', 'transfer') else '%.3f' % crit[r]
    ax2.text(i, crit[r] + 0.003, label, ha='center', fontsize=8)
ax2.set_ylabel('critical $g_A^*$')
ax2.set_title('(b) Critical displacement speed by regime')
fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig1_bifurcation.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig1_bifurcation.png'))
plt.close(fig)

# ---------- 图2：中国版时间路径 ----------
r = m.simulate_china(p2_params(gA=0.10))
t = np.arange(len(r['C']))
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))

ax[0].plot(t, r['LD'], label='market LD', color='#1f77b4')
ax[0].plot(t, r['ES'], label='SOE buffer ES', color='#2ca02c')
ax[0].plot(t, r['EW'], label='workfare EW', color='#ff7f0e')
ax[0].plot(t, r['Urem'], label='residual Urem', color='#d62728')
ax[0].set_xlabel('period'); ax[0].set_ylabel('share of labor force')
ax[0].set_title('(a) Dual-channel employment')
ax[0].legend(frameon=False, fontsize=7)

ax[1].plot(t, r['C'], color='#1f77b4', label='consumption C')
ax[1].axhline(0.30, color='k', ls='--', lw=1, label='floor')
ax[1].set_xlabel('period'); ax[1].set_ylabel('consumption')
ax[1].set_title('(b) Consumption stays above floor')
ax[1].legend(frameon=False, fontsize=7)

debtR = r['B_gov'] / r['GDP']
ax[2].plot(t, debtR, color='#9467bd', label='explicit debt/GDP')
ax[2].axhline(0.73, color='#9467bd', ls='--', lw=1)
ax[2].plot(t, r['H_debt'] / r['GDP'], color='#8c564b', label='hidden debt/GDP')
ax[2].axhline(0.05, color='#8c564b', ls='--', lw=1)
ax[2].set_xlabel('period'); ax[2].set_ylabel('debt ratio')
ax[2].set_title('(c) Fiscal debt and caps')
ax[2].legend(frameon=False, fontsize=7)

ax[3].plot(t, r['Y_S'], color='#2ca02c', label='SOE output $Y_S$')
ax[3].plot(t, r['eff_loss'], color='#d62728', label='efficiency loss')
ax[3].set_xlabel('period'); ax[3].set_ylabel('output / loss')
ax[3].set_title('(d) SOE output and efficiency loss')
ax[3].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig2_china_paths.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig2_china_paths.png'))
plt.close(fig)

# ---------- 图3：参数扫描 ----------
sweeps = {
    'sCap': [0.0, 0.15, 0.30, 0.45],
    'softRatio': [0.0, 0.25, 0.50, 0.75],
    'hCap': [0.15, 0.30, 0.45],
    'landDecay': [0.0, 0.03, 0.06],
    'dCap': [0.50, 0.73, 1.00],
}
fig, ax = plt.subplots(1, 5, figsize=(13, 2.8))
param_labels = {
    'sCap': r'Reservoir capacity $\bar{s}$',
    'softRatio': r'Soft-credit ratio $\rho^{soft}$',
    'hCap': r'Hidden-debt ceiling $h^{cap}$',
    'landDecay': r'Land revenue decay $\delta^{land}$',
    'dCap': r'Debt ceiling $d^{cap}$',
}
for k, (pname, vals) in enumerate(sweeps.items()):
    mc = [m.simulate_china(p2_params(gA=0.10, **{pname: v}))['minC']
          for v in vals]
    ax[k].plot(vals, mc, marker='o', ms=3, color='#2ca02c')
    ax[k].axhline(0.30, color='k', ls='--', lw=0.8)
    ax[k].set_xlabel(param_labels[pname])
    if k == 0:
        ax[k].set_ylabel('Minimum consumption')
fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig3_sensitivity.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig3_sensitivity.png'))
plt.close(fig)

# ---------- 图4：方向 A 国企生产化专题 ----------
def _smooth(gA, **kw):
    rr = m.simulate_china(p2_params(gA=gA, **kw))
    return float(np.min(rr['C'][1:])) >= 0.30 and rr['outcome'] == 'smooth'


def crit_sCap(gA):
    if _smooth(gA, sCap=0.0):
        return 0.0
    if not _smooth(gA, sCap=0.50):
        return np.nan
    lo, hi = 0.0, 0.50
    for _ in range(16):
        mid = (lo + hi) / 2
        if _smooth(gA, sCap=mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def crit_gA_state(**kw):
    lo, hi = 0.005, 0.25
    for _ in range(16):
        mid = (lo + hi) / 2
        if _smooth(mid, **kw):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


fig, ax = plt.subplots(2, 2, figsize=(11, 7))

# (a) 临界 sCap 政策曲线
gA_s = [0.12, 0.13, 0.14, 0.142, 0.144, 0.145, 0.148]
sc = [crit_sCap(g) for g in gA_s]
gax = [g for g, v in zip(gA_s, sc) if not np.isnan(v)]
sax = [v for v in sc if not np.isnan(v)]
ax[0, 0].plot(gax, sax, marker='o', ms=4, color='#2ca02c')
ax[0, 0].axhline(0.12, color='k', ls=':', lw=1)
ax[0, 0].text(0.122, 0.125, 'anchored sCap=0.12', fontsize=8)
ax[0, 0].set_xlabel('automation speed $g_A$')
ax[0, 0].set_ylabel('critical SOE capacity $sCap^*$')
ax[0, 0].set_title('(a) Critical SOE capacity policy curve')

# (b) chi_S 对临界 gA
chis = [0.0, 0.15, 0.30, 0.50]
cga = [crit_gA_state(chi_endog=False, chi_S0=c) for c in chis]
ax[0, 1].plot(chis, cga, marker='s', ms=4, color='#1f77b4')
container_g = crit_gA_state(chi_endog=False, chi_S0=1.0)
ax[0, 1].axhline(container_g, color='k', ls=':', lw=1)
ax[0, 1].text(0.02, container_g + 0.0004,
              'container baseline %.4f' % container_g, fontsize=8)
ax[0, 1].set_xlabel('SOE TFP discount $\\chi_S$')
ax[0, 1].set_ylabel('critical $g_A^*$')
ax[0, 1].set_title('(b) TFP discount vs bifurcation threshold')

# (c) 国企融资构成路径（gA=.10）
rs = m.simulate_china(p2_params(gA=0.10))
ps = p2_params(gA=0.10)
bill = ps.wS * rs['ES']
self_f = np.minimum(bill, rs['Y_S'])
fiscal = bill - self_f - rs['soft_credit']
ax[1, 0].plot(t, self_f, label='self-finance (output)', color='#2ca02c')
ax[1, 0].plot(t, rs['soft_credit'], label='soft credit', color='#ff7f0e')
ax[1, 0].plot(t, fiscal, label='general budget', color='#1f77b4')
ax[1, 0].set_xlabel('period'); ax[1, 0].set_ylabel('financing per period')
ax[1, 0].set_title('(c) SOE wage-bill financing composition')
ax[1, 0].legend(frameon=False, fontsize=8)

# (d) 国企产出 vs 市场 GDP（对数）
ax[1, 1].semilogy(t, rs['GDP'], color='#1f77b4', label='market output $Y_M$')
ax[1, 1].semilogy(t, rs['GDP_total'], color='#9467bd', label='total GDP')
ax[1, 1].semilogy(t, np.maximum(rs['Y_S'], 1e-6), color='#2ca02c',
                  label='SOE output $Y_S$')
ax[1, 1].set_xlabel('period'); ax[1, 1].set_ylabel('output (log scale)')
ax[1, 1].set_title('(d) SOE output share stays small as frontier grows')
ax[1, 1].legend(frameon=False, fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig4_state_production.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig4_state_production.png'))
plt.close(fig)

# ---------- 图5：内生 chi_S 专题（学习 vs 僵尸化） ----------
def _dep(par, rr):
    bill = par.wS * rr['ES']
    return np.divide(rr['soft_credit'], bill,
                     out=np.zeros_like(bill), where=bill > 0)


fig, ax = plt.subplots(2, 2, figsize=(11, 7))
gA_list = [0.05, 0.10, 0.14]
cmap5 = {0.05: '#7f7f7f', 0.10: '#1f77b4', 0.14: '#d62728'}

# (a) 折价 U 型路径，叠加市场消亡（u 虚线）
for g in gA_list:
    rr = m.simulate_china(m.ChinaParams(tau=0.15, gA=g, chi_endog=True))
    ax[0, 0].plot(t, rr['chi_S'], color=cmap5[g], label='$g_A$=%.2f' % g)
ax[0, 0].plot(t, rr['u'], color='k', ls='--', lw=1, label='unemployment $u$')
ax[0, 0].axhline(0.30, color='#ff7f0e', ls=':', lw=1, label='initial 0.30')
ax[0, 0].set_xlabel('period'); ax[0, 0].set_ylabel('SOE TFP discount $\\chi_S$')
ax[0, 0].set_title('(a) U-shaped discount: learning then zombification')
ax[0, 0].legend(frameon=False, fontsize=7)

# (b) 软预算依赖路径与临界线
for g in gA_list:
    pp = m.ChinaParams(tau=0.15, gA=g, chi_endog=True)
    rr = m.simulate_china(pp)
    ax[0, 1].plot(t, _dep(pp, rr), color=cmap5[g], label='$g_A$=%.2f' % g)
ax[0, 1].axhline(0.25, color='k', ls='--', lw=1)
ax[0, 1].text(2, 0.27, 'critical dependence 0.25', fontsize=8)
ax[0, 1].set_xlabel('period'); ax[0, 1].set_ylabel('soft-budget dependence')
ax[0, 1].set_title('(b) Soft-budget dependence crosses the threshold')
ax[0, 1].legend(frameon=False, fontsize=7)

# (c) softRatio 政策杠杆：末期 chi 线性分岔
sr_grid = [0.0, 0.10, 0.25, 0.40, 0.50]
for g in [0.10, 0.14]:
    ends = [m.simulate_china(m.ChinaParams(
        tau=0.15, gA=g, chi_endog=True, softRatio=s))['chi_S_end']
        for s in sr_grid]
    ax[1, 0].plot(sr_grid, ends, marker='o', ms=4, color=cmap5[g],
                  label='$g_A$=%.2f' % g)
ax[1, 0].set_xlabel('soft credit ratio $softRatio$')
ax[1, 0].set_ylabel('terminal discount $\\chi_S$')
ax[1, 0].set_title('(c) Hard budget locks in the learning basin')
ax[1, 0].legend(frameon=False, fontsize=8)

# (d) 学习/僵尸化力量
z_grid = [0.0, 0.04, 0.08, 0.15]
z_ends = [m.simulate_china(m.ChinaParams(
    tau=0.15, gA=0.10, chi_endog=True, chi_zom=z))['chi_S_end']
    for z in z_grid]
l_grid = [0.05, 0.10, 0.20]
l_ends = [m.simulate_china(m.ChinaParams(
    tau=0.15, gA=0.10, chi_endog=True, chi_learn=l))['chi_S_end']
    for l in l_grid]
ax[1, 1].plot(z_grid, z_ends, marker='s', color='#d62728', label='$\\chi_{zom}$')
ax[1, 1].plot(l_grid, l_ends, marker='o', color='#2ca02c', label='$\\chi_{learn}$')
ax[1, 1].set_xlabel('force parameter')
ax[1, 1].set_ylabel('terminal discount $\\chi_S$')
ax[1, 1].set_title('(d) Zombification vs learning forces')
ax[1, 1].legend(frameon=False, fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig5_endogenous_chi.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig5_endogenous_chi.png'))
plt.close(fig)

# ---------- 图6：第二阶段配给通道化专题 ----------
fig, ax = plt.subplots(2, 2, figsize=(11, 7))

# (a) 配给覆盖率路径（gA=.10，默认 approp=.50）
p6 = m.ChinaParams(tau=0.15, gA=0.10)
r6 = m.simulate_china(p6)
ax[0, 0].semilogy(t, r6['cov_floor'], color='#1f77b4',
                   label='vs subsistence floor')
ax[0, 0].semilogy(t, r6['cov_actual'], color='#d62728',
                   label='vs actual ration')
ax[0, 0].axhline(1.0, color='k', ls='--', lw=1)
ax[0, 0].set_xlabel('period'); ax[0, 0].set_ylabel('ration coverage ratio (log)')
ax[0, 0].set_title('(a) Ration coverage stays above unity')
ax[0, 0].legend(frameon=False, fontsize=8)

# (b) 可征用比例临界
ar_grid = np.linspace(0.05, 0.6, 12)
cam = [m.simulate_china(m.ChinaParams(
    tau=0.15, gA=0.10, approp_rate=a))['cov_actual_min'] for a in ar_grid]
ax[0, 1].plot(ar_grid, cam, color='#9467bd', marker='o', ms=3)
ax[0, 1].axhline(1.0, color='k', ls='--', lw=1)
ax[0, 1].axvline(0.193, color='#d62728', ls=':', lw=1)
ax[0, 1].text(0.20, 0.4, 'critical approp 0.19', fontsize=8)
ax[0, 1].set_xlabel('appropriation rate')
ax[0, 1].set_ylabel('minimum actual coverage')
ax[0, 1].set_title('(b) Feasibility requires ~20% appropriation')

# (c) 配给通道构成
ax[1, 0].plot(t, r6['ration_work'], color='#2ca02c', label='via work (SOE+workfare)')
ax[1, 0].plot(t, r6['ration_transfer'], color='#ff7f0e', label='via transfer')
ax[1, 0].set_xlabel('period'); ax[1, 0].set_ylabel('ration per period')
ax[1, 0].set_title('(c) Ration delivered through employment channels')
ax[1, 0].legend(frameon=False, fontsize=8)

# (d) 配给资源负担
paid = r6['ration_work'] + r6['ration_transfer']
burden = np.divide(paid, r6['AGI_surplus'],
                   out=np.zeros_like(paid), where=r6['AGI_surplus'] > 0)
ax[1, 1].plot(t, burden, color='#8c564b', marker='o', ms=3)
ax[1, 1].set_xlabel('period'); ax[1, 1].set_ylabel('ration / AGI output')
ax[1, 1].set_title('(d) Real resource burden peaks near 19%, then fades')

fig.tight_layout()
fig.savefig(os.path.join(OUTPUTS, 'fig6_ration_phase2.pdf'))
fig.savefig(os.path.join(OUTPUTS, 'fig6_ration_phase2.png'))
plt.close(fig)

print('figures written to', OUTPUTS)
for f in sorted(os.listdir(OUTPUTS)):
    if f.endswith(('.pdf', '.png')):
        print(' ', f)
