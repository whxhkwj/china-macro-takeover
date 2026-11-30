# -*- coding: utf-8 -*-
"""
内生 chi_S 实验：学习 vs 软预算僵尸化，接管后的二次崩溃
=====================================================
B1：内生 vs 固定折价的临界 gA* 与 gA 网格对照。
B2：内生折价的 U 型时间路径（含市场消亡与僵尸化反转）。
B3：政策杠杆 softRatio 扫描——软预算硬度决定末期折价与盆地归属。
B4：学习/僵尸化力量（chi_learn、chi_zom）扫描。
结果写入 outputs/chi_endog_*，逐例可复跑。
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


def china_case(gA, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, **kw)
    return p, m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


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


def soft_dep_series(par, r):
    bill = par.wS * r['ES']
    return np.divide(r['soft_credit'], bill,
                     out=np.zeros_like(bill), where=bill > 0)


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    # ---- B1：内生 vs 固定临界 gA ----
    say('=' * 100)
    say('B1：内生 vs 固定折价的临界 gA*（tau=.15）')
    say('-' * 100)
    g_endog = critical_gA(chi_endog=True)
    g_fixed = critical_gA(chi_endog=False)
    say('  endogenous chi_S  gA* = %.4f' % g_endog)
    say('  fixed chi_S=.30   gA* = %.4f' % g_fixed)
    say('  workfare engine   gA* = 0.0965')

    b1 = []
    say('  -- gA 网格：内生 vs 固定的 minC / outcome / 末期 chi --')
    say('  %-6s %-26s %-26s %-10s' % ('gA', 'endog', 'fixed', 'chi U 型'))
    for g in [0.01, 0.05, 0.10, 0.12, 0.14, 0.145]:
        _, re_ = china_case(g, chi_endog=True)
        _, rf = china_case(g, chi_endog=False)
        b1.append([g, re_['outcome'], round(re_['minC'], 4),
                   round(re_['chi_S_end'], 4), rf['outcome'],
                   round(rf['minC'], 4)])
        say('  %-6.3f %-12s minC=%.3f chi=%.3f  %-12s minC=%.3f   '
            '[%.2f->%.2f->%.2f]'
            % (g, re_['outcome'], re_['minC'], re_['chi_S_end'],
               rf['outcome'], rf['minC'], re_['chi_S'][0],
               re_['chi_S_min'], re_['chi_S_end']))

    # ---- B2：折价 U 型时间路径 ----
    say('')
    say('=' * 100)
    say('B2：内生折价 U 型路径与市场消亡、软依赖（每 5 期）')
    say('-' * 100)
    path_rows = []
    for g in [0.05, 0.10, 0.14]:
        p, r = china_case(g, chi_endog=True)
        dep = soft_dep_series(p, r)
        say('  gA=%.2f' % g)
        for t in range(0, p.T, 5):
            path_rows.append([g, t, round(r['chi_S'][t], 4),
                              round(r['u'][t], 4), round(dep[t], 4),
                              round(r['ES'][t], 4)])
        say('    chi : ' + ' '.join('%.2f' % r['chi_S'][t]
                                    for t in range(0, p.T, 10)))
        say('    u   : ' + ' '.join('%.2f' % r['u'][t]
                                    for t in range(0, p.T, 10)))

    # ---- B3：softRatio 政策杠杆 ----
    say('')
    say('=' * 100)
    say('B3：软预算硬度 softRatio 决定末期折价与盆地（gA=.10/.14）')
    say('-' * 100)
    b3 = []
    say('  %-6s %-9s %-8s %-8s %-9s %-9s %-9s'
        % ('gA', 'softRatio', 'chi_end', 'chi_min', 'ES_end',
           'debtR', 'Hdebt/GDP'))
    for g in [0.10, 0.14]:
        for sr in [0.0, 0.10, 0.25, 0.40, 0.50]:
            p, r = china_case(g, chi_endog=True, softRatio=sr)
            hgdp = float(r['H_debt'][-1] / r['GDP'][-1])
            b3.append([g, sr, round(r['chi_S_end'], 4),
                       round(r['chi_S_min'], 4), round(r['ES'][-1], 4),
                       round(r['debt_ratio_end'], 4), round(hgdp, 4)])
            say('  %-6.2f %-9.2f %-8.3f %-8.3f %-9.3f %-9.3f %-9.3f'
                % (g, sr, r['chi_S_end'], r['chi_S_min'], r['ES'][-1],
                   r['debt_ratio_end'], hgdp))

    # ---- B4：学习/僵尸化力量 ----
    say('')
    say('=' * 100)
    say('B4：学习与僵尸化力量对末期折价（gA=.10）')
    say('-' * 100)
    b4 = []
    for z in [0.0, 0.04, 0.08, 0.15]:
        p, r = china_case(0.10, chi_endog=True, chi_zom=z)
        b4.append(['chi_zom', z, round(r['chi_S_end'], 4)])
        say('  chi_zom=%.2f  chi_end=%.3f' % (z, r['chi_S_end']))
    for lr in [0.05, 0.10, 0.20]:
        p, r = china_case(0.10, chi_endog=True, chi_learn=lr)
        b4.append(['chi_learn', lr, round(r['chi_S_end'], 4)])
        say('  chi_learn=%.2f  chi_end=%.3f' % (lr, r['chi_S_end']))

    # ---- 落盘 ----
    with open(os.path.join(OUTPUTS, 'chi_endog_compare.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 'endog_outcome', 'endog_minC', 'chi_end',
                    'fixed_outcome', 'fixed_minC'])
        w.writerows(b1)
    with open(os.path.join(OUTPUTS, 'chi_endog_path.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 't', 'chi_S', 'u', 'soft_dep', 'ES'])
        w.writerows(path_rows)
    with open(os.path.join(OUTPUTS, 'chi_endog_softRatio.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 'softRatio', 'chi_end', 'chi_min', 'ES',
                    'debtR', 'Hdebt_gdp'])
        w.writerows(b3)
    with open(os.path.join(OUTPUTS, 'chi_endog_forces.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['param', 'value', 'chi_end'])
        w.writerows(b4)

    # Store computed diagnostics rather than legacy hard-coded values.
    g10_rows = [row for row in b3 if row[0] == 0.10]
    hard = next(row for row in g10_rows if row[1] == 0.0)
    soft05 = next(row for row in g10_rows if row[1] == 0.5)
    crossing = None
    for a, b in zip(g10_rows[:-1], g10_rows[1:]):
        if (a[2] - 0.30) * (b[2] - 0.30) <= 0 and a[2] != b[2]:
            crossing = a[1] + (0.30-a[2]) * (b[1]-a[1]) / (b[2]-a[2])
            break
    summary = {
        'critical_gA_endog': round(g_endog, 4),
        'critical_gA_fixed': round(g_fixed, 4),
        'hard_budget_chi_end': hard[2],
        'soft_budget_chi_end_0_5': soft05[2],
        'soft_dependence_slope_0_to_0_5': (soft05[2]-hard[2])/0.5,
        'initial_discount_crossing_softRatio': crossing,
    }
    with open(os.path.join(OUTPUTS, 'chi_endog_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUTS, 'chi_endog_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))
    say('')
    say('结果已写入 %s' % OUTPUTS)
    print('\nDONE')


if __name__ == '__main__':
    main()
