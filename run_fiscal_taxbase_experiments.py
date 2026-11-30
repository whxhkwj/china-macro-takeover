# -*- coding: utf-8 -*-
"""E1：自动化下可征税资本/AGI 收益捕获率与新税种补偿。

基准税收仍为 tau * capital_income，不把它误写成劳动所得税。
tax_capture_t = 1 - erosion * (1-replacement) * automated_task_share_t
tax_t = tau * capital_income_t * tax_capture_t

erosion=replacement=0 严格退回原模型。所有 erosion/replacement 都是情景设定，
不是对中国税制或 AGI 所有权的结构估计。
"""
import csv
import json
import os
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
OUTPUTS = m.OUTPUTS
FLOOR = 0.30
SCENARIOS = [
    ('baseline', 0.0, 0.0, 'Current taxable-capital-income closure'),
    ('erosion', 0.50, 0.0, '50% maximum capture erosion; no replacement'),
    ('partial_replacement', 0.50, 0.50, '50% maximum erosion; 50% replaced'),
    ('full_replacement', 0.50, 1.0, '50% maximum erosion; fully replaced'),
]


def china_case(gA, erosion=0.0, replacement=0.0):
    p = m.ChinaParams(tau=0.15, gA=gA, chi_endog=False,
                      tax_capture_erosion=erosion,
                      tax_replacement=replacement)
    return p, m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


def critical_gA(erosion, replacement):
    lo, hi = 0.005, 0.25
    _, rlo = china_case(lo, erosion, replacement)
    if not is_smooth(rlo):
        return 0.005, True, rlo
    for _ in range(16):
        mid = (lo + hi) / 2
        _, r = china_case(mid, erosion, replacement)
        if is_smooth(r):
            lo = mid
        else:
            hi = mid
    g = (lo + hi) / 2
    _, r = china_case(g, erosion, replacement)
    return g, False, r


def first_gate_time(par, r):
    candidates = []
    ew = par.early_window
    path = np.where(r['sL'][1:ew] < par.early_labor_floor)[0]
    if len(path):
        candidates.append(('path', int(path[0] + 1)))
    econ = np.where(r['C'][1:] < r['Cmin'])[0]
    if len(econ):
        candidates.append(('econ', int(econ[0] + 1)))
    b_ratio = r['B_gov'] / r['GDP']
    h_ratio = r['H_debt'] / r['GDP']
    debt = np.where((b_ratio > par.dCap + 1e-8) |
                    (h_ratio > par.hCap + 1e-8))[0]
    if len(debt):
        candidates.append(('debt', int(debt[0])))
    if not candidates:
        return '', None
    gate, t = min(candidates, key=lambda x: x[1])
    return gate, t


def row_for(name, erosion, replacement, gA, critical=False):
    p, r = china_case(gA, erosion, replacement)
    gate, gate_t = first_gate_time(p, r)
    return {
        'scenario': name,
        'erosion': erosion,
        'replacement': replacement,
        'gA': float(gA),
        'critical_input': bool(critical),
        'outcome': r['outcome'],
        'crash_type': r['crash_type'],
        'minC': float(r['minC']),
        'max_Urem': float(np.max(r['Urem'])),
        'Urem_end': float(r['Urem'][-1]),
        'B_end_over_GDP': float(r['B_gov'][-1] / r['GDP'][-1]),
        'H_end_over_GDP': float(r['H_debt'][-1] / r['GDP'][-1]),
        'B_max_over_GDP': float(np.max(r['B_gov'] / r['GDP'])),
        'H_max_over_GDP': float(np.max(r['H_debt'] / r['GDP'])),
        'tax_capture_min': float(np.min(r['tax_capture'])),
        'tax_capture_end': float(r['tax_capture'][-1]),
        'automated_task_share_end': float(r['auto_task_share'][-1]),
        'max_unfin_gap': float(np.max(r['unfin_gap'][1:])),
        'first_gate': gate,
        'first_gate_t': gate_t,
    }


def main():
    os.makedirs(OUTPUTS, exist_ok=True)
    rows = []
    summary = {}
    for name, erosion, replacement, description in SCENARIOS:
        g, lower_bound, rc = critical_gA(erosion, replacement)
        critical_row = row_for(name, erosion, replacement, g, critical=True)
        critical_row['critical_gA'] = g
        critical_row['critical_is_upper_bound'] = bool(lower_bound)
        summary[name] = {
            'description': description,
            'erosion': erosion,
            'replacement': replacement,
            'critical_gA': g,
            'critical_is_upper_bound': lower_bound,
            'critical_outcome': rc['outcome'],
            'critical_crash_type': rc['crash_type'],
            'critical_minC': float(rc['minC']),
        }
        for grid_g in [0.10, 0.14, 0.145]:
            rows.append(row_for(name, erosion, replacement, grid_g))
        rows.append(critical_row)
        print('%-20s gA*=%.12f minC(gA=.10)=%.12f capture_end=%.6f' %
              (name, g, rows[-4]['minC'], rows[-4]['tax_capture_end']))

    # Full replacement must reproduce the baseline exactly, not merely approximately
    # at the reported threshold.
    _, rb = china_case(0.10, 0.0, 0.0)
    _, rf = china_case(0.10, 0.50, 1.0)
    for key in ['C', 'tax', 'B_gov', 'H_debt', 'ES', 'EW', 'Urem']:
        assert np.allclose(rb[key], rf[key], rtol=0.0, atol=1e-12), key
    assert abs(summary['baseline']['critical_gA'] -
               summary['full_replacement']['critical_gA']) < 1e-12

    with open(os.path.join(OUTPUTS, 'fiscal_taxbase_scenarios.csv'), 'w',
              newline='', encoding='utf-8') as f:
        fields = list(rows[0].keys()) + ['critical_gA', 'critical_is_upper_bound']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary['identity_full_replacement_max_abs_tax_error'] = float(
        np.max(np.abs(rb['tax'] - rf['tax'])))
    with open(os.path.join(OUTPUTS, 'fiscal_taxbase_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('WROTE', os.path.join(OUTPUTS, 'fiscal_taxbase_scenarios.csv'))
    print('DONE')


if __name__ == '__main__':
    main()
