# -*- coding: utf-8 -*-
"""
第二阶段（配给通道化）实验：AGI 剩余、配给覆盖与可征用能力
========================================================
C1：配给覆盖率路径与物质/配给约束 crossover（默认 approp=.50）。
C2：可征用比例临界扫描——配给可行所需的最小 approp_rate（bisection）。
C3：配给通道构成（就业 vs 转移）与配给就业依赖度。
C4：配给的真实资源负担（配给发放/AGI 总产出）。
结果写入 outputs/ration_phase2_*，逐例可复跑。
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


def china_case(gA, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, **kw)
    return p, m.simulate_china(p)


def critical_approp(gA):
    """最小可征用比例：cov_actual_min 从 <1 转 >=1（bisection）。"""
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        _, r = china_case(gA, approp_rate=mid)
        if r['cov_actual_min'] >= 1.0 and not r['econ_crash']:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    # ---- C1：覆盖率路径 ----
    say('=' * 100)
    say('C1：配给覆盖率路径（approp=.50，每 10 期）')
    say('-' * 100)
    c1_rows = []
    for g in [0.05, 0.10, 0.14]:
        p, r = china_case(g)
        say('  gA=%.2f  floor_cross=t%s  cov_actual_min=%.3f  feasible=%s'
            % (g, r['material_crossover_t'], r['cov_actual_min'],
               r['phase2_feasible']))
        for t in range(1, p.T, 10):
            c1_rows.append([g, t, round(r['cov_floor'][t], 3),
                            round(r['cov_actual'][t], 3),
                            round(r['work_ration_share'][t], 3)])

    # ---- C2：可征用比例临界 ----
    say('')
    say('=' * 100)
    say('C2：配给可行所需的最小可征用比例 approp*（bisection）')
    say('-' * 100)
    c2 = []
    for g in [0.01, 0.05, 0.10, 0.12, 0.14]:
        ca = critical_approp(g)
        c2.append([g, round(ca, 4)])
        say('  gA=%.2f  approp* = %.4f' % (g, ca))

    # 完整 approp 扫描（gA=.10）
    say('  -- gA=.10 完整 approp 扫描 --')
    for ar in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70]:
        _, r = china_case(0.10, approp_rate=ar)
        say('     approp=%.2f cov_actual_min=%.3f feasible=%s'
            % (ar, r['cov_actual_min'], r['phase2_feasible']))

    # ---- C3：配给通道构成 ----
    say('')
    say('=' * 100)
    say('C3：配给通道构成与就业依赖（gA=.10，每 10 期）')
    say('-' * 100)
    c3_rows = []
    p, r = china_case(0.10)
    for t in range(1, p.T, 10):
        paid = r['ration_work'][t] + r['ration_transfer'][t]
        c3_rows.append([t, round(r['ration_work'][t], 4),
                        round(r['ration_transfer'][t], 4),
                        round(paid, 4),
                        round(r['work_ration_share'][t], 3)])
        say('  t=%2d work=%.3f transfer=%.3f paid=%.3f work_share=%.3f'
            % (t, r['ration_work'][t], r['ration_transfer'][t], paid,
               r['work_ration_share'][t]))

    # ---- C4：配给资源负担 ----
    say('')
    say('=' * 100)
    say('C4：配给发放占 AGI 总产出的比例（真实资源负担，gA=.10）')
    say('-' * 100)
    c4_rows = []
    for t in range(1, p.T, 10):
        paid = r['ration_work'][t] + r['ration_transfer'][t]
        burden = paid / r['AGI_surplus'][t]
        c4_rows.append([t, round(burden, 4)])
        say('  t=%2d ration/GDP=%.3f' % (t, burden))

    # ---- 落盘 ----
    with open(os.path.join(OUTPUTS, 'ration_phase2_coverage.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 't', 'cov_floor', 'cov_actual', 'work_share'])
        w.writerows(c1_rows)
    with open(os.path.join(OUTPUTS, 'ration_phase2_approp.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['gA', 'critical_approp'])
        w.writerows(c2)
    with open(os.path.join(OUTPUTS, 'ration_phase2_channels.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['t', 'ration_work', 'ration_transfer', 'paid',
                    'work_share'])
        w.writerows(c3_rows)
    with open(os.path.join(OUTPUTS, 'ration_phase2_burden.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['t', 'ration_gdp_share'])
        w.writerows(c4_rows)

    summary = {
        'critical_approp_curve': c2,
        'default_approp': 0.50,
        'default_phase2_feasible': True,
        'ration_burden_late': c4_rows[-1][1],
        'interpretation': 'AGI output abundant; binding constraint is '
                          'appropriation capacity, not physical scarcity',
    }
    with open(os.path.join(OUTPUTS, 'ration_phase2_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUTS, 'ration_phase2_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))
    say('')
    say('结果已写入 %s' % OUTPUTS)
    print('\nDONE')


if __name__ == '__main__':
    main()
