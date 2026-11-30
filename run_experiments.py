# -*- coding: utf-8 -*-
"""
项目 1 实验：分岔门槛对照 + 中国版关键参数扫描
================================================
实验 1：统一参数（tau=.15）下，四制度的临界自动化速度 gA*（财政门），bisection。
实验 2：中国版在 gA 网格上的 minC，与单通道工赈对照。
实验 3：中国制度参数（sCap/softRatio/hCap/landDecay/dCap）单因素扫描。
所有结果写入 outputs/（CSV + 汇总 TXT），逐例可复跑。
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
unified = m.unified
OUTPUTS = m.OUTPUTS
FLOOR = 0.30


def engine_case(regime, gA):
    common = dict(tau=0.15, eta=0.40, mu_TM=0.50, gA=gA,
                  wP_mode='fixed', wage_slack='market')
    if regime == 'workfare':
        p = unified.Params(pe_policy='full_absorption', phi_max=0.02, **common)
    elif regime == 'transfer':
        p = unified.Params(pe_policy='fixed', pE=0.0, phi_max=0.65, **common)
    else:  # none：转移压到最小
        p = unified.Params(pe_policy='fixed', pE=0.0, phi_max=0.02,
                           phi_base=0.02, **common)
    return unified.simulate_unified(p)


def china_case(gA, **kw):
    # P2 正文基准：固定 30% 折价；内生机制仅在 D1/D2/D3 脚本开启。
    kw.setdefault('chi_endog', False)
    p = m.ChinaParams(tau=0.15, gA=gA, **kw)
    return m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


def critical_gA(runner):
    lo, hi = 0.005, 0.25
    for _ in range(16):
        mid = (lo + hi) / 2
        r = runner(mid)
        if is_smooth(r):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    say('=' * 88)
    say('实验 1：四制度临界自动化速度 gA*（tau=.15，bisection，成功判据 minC>=.30 smooth）')
    say('-' * 88)
    runners = {
        'none': lambda g: engine_case('none', g),
        'transfer': lambda g: engine_case('transfer', g),
        'workfare': lambda g: engine_case('workfare', g),
        'china': lambda g: china_case(g),
    }
    crit = {}
    for name, fn in runners.items():
        crit[name] = critical_gA(fn)
        say('  %-9s gA* = %.4f' % (name, crit[name]))

    say('')
    say('=' * 88)
    say('实验 2：gA 网格上的 minC 对照（同 tau=.15）')
    say('-' * 88)
    gA_grid = [0.01, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
    grid_rows = []
    header = ['gA'] + [f'{n}_minC' for n in runners] + [f'{n}_out' for n in runners]
    say('  gA    ' + ''.join(f'{n:>14}' for n in runners))
    for g in gA_grid:
        row = [g]
        cells = []
        for name, fn in runners.items():
            r = fn(g)
            row.append(round(float(np.min(r['C'][1:])), 4))
            cells.append('%8.3f %s' % (np.min(r['C'][1:]), r['outcome'][:4]))
        for name, fn in runners.items():
            row.append(fn(g)['outcome'])
        grid_rows.append(row)
        say('  %-5.2f ' % g + ''.join(f'{c:>14}' for c in cells))

    say('')
    say('=' * 88)
    say('实验 3：中国制度参数单因素扫描（gA=.10，看 minC / outcome / debtR / Hdebt）')
    say('-' * 88)
    base_gA = 0.10
    sweeps = {
        'sCap': [0.0, 0.15, 0.30, 0.45],
        'softRatio': [0.0, 0.25, 0.50, 0.75],
        'hCap': [0.15, 0.30, 0.45],
        'landDecay': [0.0, 0.03, 0.06],
        'dCap': [0.50, 0.73, 1.00],
    }
    sweep_rows = []
    for pname, vals in sweeps.items():
        say('  -- %s --' % pname)
        for v in vals:
            r = china_case(base_gA, **{pname: v})
            sweep_rows.append([pname, v, round(r['minC'], 4), r['outcome'],
                               round(r['debt_ratio_end'], 4),
                               round(r['h_debt_end'], 4),
                               round(r['ES'][-1], 4), round(r['EW'][-1], 4)])
            say('    %s=%-5.2f minC=%.3f %-8s debtR=%.3f Hdebt=%.3f ES=%.3f EW=%.3f'
                % (pname, v, r['minC'], r['outcome'], r['debt_ratio_end'],
                   r['h_debt_end'], r['ES'][-1], r['EW'][-1]))

    # ---- 落盘 ----
    with open(os.path.join(OUTPUTS, 'critical_gA.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['regime', 'critical_gA'])
        for k, v in crit.items():
            w.writerow([k, round(v, 4)])

    with open(os.path.join(OUTPUTS, 'gA_grid.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header)
        w.writerows(grid_rows)

    with open(os.path.join(OUTPUTS, 'param_sweep.csv'), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['param', 'value', 'minC', 'outcome', 'debtR', 'Hdebt',
                    'ES_end', 'EW_end'])
        w.writerows(sweep_rows)

    with open(os.path.join(OUTPUTS, 'experiment_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))

    with open(os.path.join(OUTPUTS, 'critical_gA.json'), 'w',
              encoding='utf-8') as f:
        json.dump(crit, f, ensure_ascii=False, indent=2)

    say('')
    say('结果已写入 %s' % OUTPUTS)
    print('\nDONE')


if __name__ == '__main__':
    main()
