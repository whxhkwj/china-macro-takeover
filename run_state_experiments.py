# -*- coding: utf-8 -*-
"""
方向 A 实验：国企生产化的效率代价、临界国企容量与分岔门槛
========================================================
实验 A1：效率代价与就业保障如何随自动化速度 gA 变化（含崩溃类型）。
实验 A2：临界国企容量 sCap* 政策曲线——给定 gA，守住平滑过渡所需的最小 sCap。
实验 A3：国企 TFP 折价 chi_S 如何移动分岔临界 gA*。
所有结果写入 outputs/（CSV + 汇总 TXT/JSON），逐例可复跑。
效率口径用人均 TFP 折价、国企亏损/账单、软债/GDP，避免在增长经济里被 GDP 稀释。
"""
import os
import csv
import json
import numpy as np
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTPUTS = m.OUTPUTS
FLOOR = 0.30
SCAP_MAX = 0.50


def china_case(gA, **kw):
    # 正文 A1/A2 与固定折价 A3 使用同一固定折价基准。
    kw.setdefault('chi_endog', False)
    p = m.ChinaParams(tau=0.15, gA=gA, **kw)
    return p, m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


def loss_metrics(par, r):
    bill = par.wS * r['ES']
    self_f = np.minimum(bill, r['Y_S'])
    loss = bill - self_f
    loss_ratio = float(np.max((loss[1:] / np.maximum(bill[1:], 1e-12))))
    soft_gdp = float(np.max(r['H_debt'][1:] / r['GDP'][1:]))
    return loss_ratio, soft_gdp


def critical_gA(**kw):
    lo, hi = 0.005, 0.25
    for _ in range(16):
        mid = (lo + hi) / 2
        _, r = china_case(mid, **kw)
        if is_smooth(r):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def critical_sCap(gA):
    """最小 sCap：从 crash 转 smooth。None 表示 sCap 上限内不可行。"""
    _, r0 = china_case(gA, sCap=0.0)
    if is_smooth(r0):
        return 0.0
    _, rh = china_case(gA, sCap=SCAP_MAX)
    if not is_smooth(rh):
        return None
    lo, hi = 0.0, SCAP_MAX
    for _ in range(16):
        mid = (lo + hi) / 2
        _, r = china_case(gA, sCap=mid)
        if is_smooth(r):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    # ---- A1：gA 权衡 ----
    say('=' * 104)
    say('实验 A1：效率代价与就业保障随 gA 变化（tau=.15）')
    say('-' * 104)
    gA_grid = [0.01, 0.05, 0.08, 0.10, 0.12, 0.14, 0.145, 0.15, 0.20]
    a1 = []
    say('%-6s %-7s %-6s %-6s %-6s %-7s %-9s %-9s %-7s %-7s' %
        ('gA', 'outcome', 'crash', 'ES', 'EW', 'Y_S', '亏损/账单',
         '软债/GDP', 'state%', 'debtR'))
    for g in gA_grid:
        p, r = china_case(g)
        loss_ratio, soft_gdp = loss_metrics(p, r)
        row = [g, r['outcome'], r['crash_type'], round(r['ES'][-1], 4),
               round(r['EW'][-1], 4), round(r['Y_S_end'], 4),
               round(loss_ratio, 4), round(soft_gdp, 4),
               round(r['state_share_gdp'], 4), round(r['debt_ratio_end'], 4),
               round(r['h_debt_end'], 4)]
        a1.append(row)
        say('%-6.3f %-7s %-6s %-6.3f %-6.3f %-7.3f %-9.3f %-9.3f %-7.3f %-7.3f'
            % (g, r['outcome'], r['crash_type'], r['ES'][-1], r['EW'][-1],
               r['Y_S_end'], loss_ratio, soft_gdp,
               r['state_share_gdp'], r['debt_ratio_end']))

    # ---- A2：临界 sCap 政策曲线 ----
    say('')
    say('=' * 104)
    say('实验 A2：临界国企容量 sCap* 政策曲线（守住平滑过渡所需最小 sCap，bisection）')
    say('-' * 104)
    gA_for_s = [0.12, 0.13, 0.14, 0.142, 0.144, 0.145, 0.148, 0.15]
    a2 = []
    for g in gA_for_s:
        cs = critical_sCap(g)
        a2.append([g, 'infeasible' if cs is None else round(cs, 4)])
        say('  gA=%.3f  sCap* = %s' %
            (g, 'infeasible(>%.2f)' % SCAP_MAX if cs is None else '%.4f' % cs))
    # 宽松条件下完整 sCap 扫描
    say('  -- gA=.10 完整 sCap 扫描（资源宽松，全部 smooth）--')
    for s in [0.0, 0.12, 0.25, 0.40]:
        _, r = china_case(0.10, sCap=s)
        say('     sCap=%.2f %-7s minC=%.3f Urem=%.3f'
            % (s, r['outcome'], r['minC'], r['Urem_end']))

    # ---- A3：chi_S 对分岔门槛 ----
    say('')
    say('=' * 104)
    say('实验 A3：国企 TFP 折价 chi_S 对临界 gA* 的影响（bisection）')
    say('-' * 104)
    a3 = []
    for c in [0.0, 0.15, 0.30, 0.50]:
        cg = critical_gA(chi_endog=False, chi_S0=c)
        a3.append([c, round(cg, 4)])
        say('  chi_S=%.2f  gA* = %.4f' % (c, cg))
    container_g = critical_gA(chi_endog=False, chi_S0=1.0)
    say('  纯容器（chi_S=1，零产出、固定比例软融资）gA* = %.4f' % container_g)

    # ---- 落盘 ----
    with open(os.path.join(OUTPUTS, 'state_gA_tradeoff.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 'outcome', 'crash_type', 'ES', 'EW', 'Y_S',
                    'loss_per_bill', 'soft_debt_gdp', 'state_share', 'debtR',
                    'H_debt_end'])
        w.writerows(a1)

    with open(os.path.join(OUTPUTS, 'state_sCap_critical.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 'critical_sCap'])
        w.writerows(a2)

    with open(os.path.join(OUTPUTS, 'state_chiS_critical.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['chi_S', 'critical_gA'])
        w.writerows(a3)

    feasible = [row for row in a2 if row[1] != 'infeasible']
    summary = {
        'container_baseline_gA': round(container_g, 4),
        'anchored_chiS_gA': dict(a3),
        'sCap_critical_curve': a2,
        'max_gA_feasible': max((row[0] for row in feasible), default=None),
    }
    with open(os.path.join(OUTPUTS, 'state_experiment_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUTS, 'state_experiment_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))

    say('')
    say('结果已写入 %s' % OUTPUTS)
    print('\nDONE')


if __name__ == '__main__':
    main()
