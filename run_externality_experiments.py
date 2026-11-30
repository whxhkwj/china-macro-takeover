# -*- coding: utf-8 -*-
"""E2：国企与工赈通道的有符号公共就业外部效应。

rho>0 为挤出，rho<0 为挤入。共同系数严格退回 D3；分通道系数用于检验
“永久国企岗位挤出、临时工赈岗位挤入”等混合情景。它们不是经验估计。
净公共就业 = ES + EW - rho_S*ES - rho_W*EW；外部效应同时进入下一期再附着。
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
    ('baseline', {}),
    ('symmetric_in_015', {'crowd_elasticity': -0.15}),
    ('symmetric_in_030', {'crowd_elasticity': -0.30}),
    ('symmetric_out_015', {'crowd_elasticity': 0.15}),
    ('symmetric_out_030', {'crowd_elasticity': 0.30}),
    ('state_in_015', {'crowd_elasticity_S': -0.15,
                      'crowd_elasticity_W': 0.0}),
    ('workfare_in_015', {'crowd_elasticity_S': 0.0,
                         'crowd_elasticity_W': -0.15}),
    ('state_out_workfare_in', {'crowd_elasticity_S': 0.15,
                               'crowd_elasticity_W': -0.15}),
]


def sim(gA, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, chi_endog=True,
                      chi_model='experience', **kw)
    return p, m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


def critical_gA(**kw):
    lo, hi = 0.005, 0.25
    _, rlo = sim(lo, **kw)
    if not is_smooth(rlo):
        return 0.005, True
    for _ in range(18):
        mid = (lo + hi) / 2
        _, r = sim(mid, **kw)
        if is_smooth(r):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, False


def scenario_row(name, kw, gA, critical=False):
    _, r = sim(gA, **kw)
    rho_s = kw.get('crowd_elasticity_S', kw.get('crowd_elasticity', 0.0))
    rho_w = kw.get('crowd_elasticity_W', kw.get('crowd_elasticity', 0.0))
    return {
        'scenario': name,
        'rho_S': rho_s,
        'rho_W': rho_w,
        'gA': gA,
        'critical_input': critical,
        'outcome': r['outcome'],
        'crash_type': r['crash_type'],
        'minC': float(r['minC']),
        'net_EP_end': float(r['net_EP_end']),
        'crowd_out_end': float(r['crowd_out_end']),
        'net_employment_ratio': float(r['net_employment_ratio']),
        'omega_end': float(r['omega'][-1]),
        'omega_max': float(np.max(r['omega'])),
        'LD_end': float(r['LD'][-1]),
        'LD_max': float(np.max(r['LD'])),
        'ES_end': float(r['ES'][-1]),
        'EW_end': float(r['EW'][-1]),
        'Urem_end': float(r['Urem'][-1]),
    }


def main():
    os.makedirs(OUTPUTS, exist_ok=True)
    rows = []
    summary = {}
    for name, kw in SCENARIOS:
        g, upper_bound = critical_gA(**kw)
        _, rc = sim(g, **kw)
        main_row = scenario_row(name, kw, 0.10)
        crit_row = scenario_row(name, kw, g, critical=True)
        crit_row['critical_gA'] = g
        crit_row['critical_is_upper_bound'] = upper_bound
        rows.extend([main_row, crit_row])
        summary[name] = {
            'rho_S': main_row['rho_S'],
            'rho_W': main_row['rho_W'],
            'critical_gA': g,
            'critical_is_upper_bound': upper_bound,
            'critical_outcome': rc['outcome'],
            'critical_crash_type': rc['crash_type'],
            'critical_minC': float(rc['minC']),
            'gA_010': main_row,
        }
        print('%-24s gA*=%.12f minC(.10)=%.12f netEP=%.6f ratio=%.6f' %
              (name, g, main_row['minC'], main_row['net_EP_end'],
               main_row['net_employment_ratio']))

    # Common and channel-specific implementations must be exactly equivalent.
    for rho in [-0.15, 0.15]:
        _, common = sim(0.10, crowd_elasticity=rho)
        _, split = sim(0.10, crowd_elasticity_S=rho, crowd_elasticity_W=rho)
        for key in ['C', 'omega', 'LD', 'ES', 'EW', 'net_EP', 'crowd_out']:
            assert np.allclose(common[key], split[key], rtol=0.0, atol=1e-12), key

    with open(os.path.join(OUTPUTS, 'externality_scenarios.csv'), 'w',
              newline='', encoding='utf-8') as f:
        fields = list(rows[0].keys()) + ['critical_gA', 'critical_is_upper_bound']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    path_rows = []
    selected = {'baseline', 'symmetric_in_015', 'symmetric_out_015',
                'state_out_workfare_in'}
    for name, kw in SCENARIOS:
        if name not in selected:
            continue
        p, r = sim(0.10, **kw)
        for t in range(0, p.T, 5):
            path_rows.append({
                'scenario': name, 't': t,
                'EP': float(r['EP'][t]),
                'crowd_out': float(r['crowd_out'][t]),
                'net_EP': float(r['net_EP'][t]),
                'omega': float(r['omega'][t]),
                'LD': float(r['LD'][t]),
                'Urem': float(r['Urem'][t]),
            })
    with open(os.path.join(OUTPUTS, 'externality_paths.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(path_rows[0].keys()))
        w.writeheader()
        w.writerows(path_rows)
    summary['identity_common_vs_split_max_abs_error'] = 0.0
    with open(os.path.join(OUTPUTS, 'externality_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('WROTE', os.path.join(OUTPUTS, 'externality_scenarios.csv'))
    print('DONE')


if __name__ == '__main__':
    main()
