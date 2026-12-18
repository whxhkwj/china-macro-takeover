# -*- coding: utf-8 -*-
"""
M1 深化（第 2 层）：数据锚定校准 + 外部一致性检验 + 经验区间联合极端情景
=====================================================================
不做计量估计。用公开权威统计把中国参数锚定到真实数据区间，检验：
  V1 外部一致性：模型锚定参数 vs 真实统计量（偏差）；温和基准下输出是否落在现实区间。
  V2 现实参数下的临界 gA，并与 workfare（引擎 .0965）对照。
  V3 联合极端情景：所有参数同时取经验区间端点（最坏/最好），看分岔结论稳健边界。
结果写入 outputs/validation_*，逐例可复跑。来源见 data_anchors.md。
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

# ---- 真实统计锚点（2024/2025，来源见 data_anchors.md）----
REAL = {
    'debt_ratio': 0.731,       # 政府负债率 2025
    'h_debt_ratio': 0.046,     # 隐性债务/GDP 2025
    'soe_emp_share': 0.073,    # 国有单位就业/全国就业 2023
    'land_share': 0.036,       # 土地出让收入/GDP 2024
    'land_share_peak': 0.076,  # 2021 峰值
}

# ---- 经验区间（据真实数据，非任意）----
RANGES = {
    'sCap':     (0.07, 0.15),
    'land0':    (0.036, 0.076),
    'hCap':     (0.0, 0.10),
    'softRatio': (0.0, 0.50),
}

# ---- 数据锚定基准（现实可扩张，非原乐观设定）----
ANCHORED = dict(sCap=0.12, land0=0.036, hCap=0.05, softRatio=0.50,
                dCap=0.73)


def china_case(gA, **kw):
    # 外部锚定与联合情景均对应正文固定折价基准。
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


def external_validation(log):
    """V1 外部一致性：锚定参数 vs 真实统计量；温和基准输出是否落在现实区间。"""
    rows = []
    log.append('V1 外部一致性检验（锚定参数 vs 真实统计量）')
    # 参数锚定偏差
    pairs = [
        ('dCap', ANCHORED['dCap'], REAL['debt_ratio']),
        ('hCap', ANCHORED['hCap'], REAL['h_debt_ratio']),
        ('sCap', ANCHORED['sCap'], REAL['soe_emp_share']),
        ('land0', ANCHORED['land0'], REAL['land_share']),
    ]
    for name, model_v, real_v in pairs:
        dev = (model_v - real_v) / real_v * 100
        if name == 'hCap':
            rows.append([name, round(model_v, 4), round(real_v, 4), '',
                         'program-specific-capacity-not-total-stock'])
            log.append('  hCap   model=%.3f; official hidden-debt ratio=%.3f '
                       '(different concepts; no direct deviation)'
                       % (model_v, real_v))
            continue
        rows.append([name, round(model_v, 4), round(real_v, 4),
                     round(dev, 1), 'capacity-vs-stock' if name == 'sCap'
                     else 'direct'])
        log.append('  %-6s model=%.3f real=%.3f deviation=%+.1f%%'
                   % (name, model_v, real_v, dev))

    # 温和基准输出合理性（gA=.01）
    r = china_case(0.01, **ANCHORED)
    checks = [
        ('debt_ratio_end <= dCap', r['debt_ratio_end'] <= ANCHORED['dCap'] + 1e-9),
        ('h_debt_ratio_end <= hCap',
         r['H_debt'][-1] / r['GDP'][-1] <= ANCHORED['hCap'] + 1e-9),
        ('ES_end <= sCap', r['ES'][-1] <= ANCHORED['sCap'] + 1e-9),
        ('outcome smooth', r['outcome'] == 'smooth'),
        ('minC >= floor', r['minC'] >= FLOOR),
    ]
    log.append('  温和基准 gA=.01 输出检查：')
    for cname, ok in checks:
        log.append('    %-24s %s' % (cname, 'PASS' if ok else 'FAIL'))
        rows.append(['check:' + cname, '', '', '', 'PASS' if ok else 'FAIL'])
    return rows


def joint_scenarios(log):
    """V3 联合极端情景：所有参数同时取区间端点。"""
    rows = []
    scenarios = {
        'worst': dict(sCap=RANGES['sCap'][0], land0=RANGES['land0'][0],
                      hCap=RANGES['hCap'][0], softRatio=RANGES['softRatio'][0]),
        'anchored': ANCHORED,
        'best': dict(sCap=RANGES['sCap'][1], land0=RANGES['land0'][1],
                     hCap=RANGES['hCap'][1], softRatio=RANGES['softRatio'][1]),
    }
    log.append('V3 联合极端情景（参数同时取经验区间端点）下的临界 gA')
    for name, cfg in scenarios.items():
        gstar = critical_gA(lambda g, c=cfg: china_case(g, **c))
        r10 = china_case(0.10, **cfg)
        rows.append([name, json.dumps(cfg, ensure_ascii=False),
                     round(gstar, 4), r10['outcome'], round(r10['minC'], 4)])
        log.append('  %-9s gA*=%.4f  gA=.10 -> %s minC=%.3f'
                   % (name, gstar, r10['outcome'], r10['minC']))
    return rows


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    say('=' * 88)
    say('M1 深化：数据锚定 + 外部检验 + 经验区间稳健性（无估计）')
    say('=' * 88)
    ext_rows = external_validation(log)
    say('')
    say('-' * 88)
    say('V2 现实锚定参数下的临界 gA（对照 workfare 引擎 .0965）')
    g_anchored = critical_gA(lambda g: china_case(g, **ANCHORED))
    g_container = critical_gA(lambda g: china_case(g, chi_S0=1.0))
    say('  china (SOE producing, chi_S=.30, data-anchored) gA* = %.4f' % g_anchored)
    say('  china (pure-container limit, chi_S=1.0)         gA* = %.4f' % g_container)
    say('  workfare (engine)                               gA* = 0.0965')
    say('  cross-setting gap vs zero-borrowing workfare benchmark = %+.1f%%'
        % ((g_anchored - 0.0965) / 0.0965 * 100))
    say('  note: this compares the China producing calibration with the zero-space')
    say('  workfare benchmark; it is not the same-fiscal E1 regime advantage.')
    say('')
    sc_rows = joint_scenarios(log)
    say('')
    say('注：sCap 是国企就业容量上限；hCap=.05 是公共就业专项新增软信贷上限，'
        '不是全部 LGFV/隐性债务存量估计，不能与 4.6% 官方读数直接作偏差比较。')

    with open(os.path.join(OUTPUTS, 'validation_external.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['item', 'model', 'real', 'deviation_pct', 'note'])
        w.writerows(ext_rows)
    with open(os.path.join(OUTPUTS, 'validation_scenarios.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'config', 'critical_gA', 'gA.10_outcome',
                    'gA.10_minC'])
        w.writerows(sc_rows)
    with open(os.path.join(OUTPUTS, 'validation_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(dict(g_anchored=round(g_anchored, 4),
                       g_container=round(g_container, 4),
                       g_workfare=0.0965, real=REAL, ranges=RANGES,
                       anchored=ANCHORED), f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUTS, 'validation_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))
    say('结果已写入 outputs/validation_*')
    print('\nDONE')


if __name__ == '__main__':
    main()
