# -*- coding: utf-8 -*-
"""Consumption-accounting sensitivity: do not count self-financing SOE output twice."""
import importlib.util
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('m', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def run(g):
    p = m.ChinaParams(tau=0.15, gA=g, chi_endog=False, chi_S0=0.30)
    r = m.simulate_china(p)
    self_financing = np.minimum(p.wS * r['ES'], r['Y_S'])
    c_alt = r['C'] - self_financing
    ew = p.early_window
    econ_alt = bool(np.min(c_alt[ew:]) < p.q * p.w * p.LS or
                    np.min(c_alt[1:ew]) < p.q * p.w * p.LS)
    smooth_alt = bool(r['reached'] and not r['social_crash'] and
                      not r['early_collapse'] and not econ_alt and r['debt_ceiling_respected'])
    return p, r, c_alt, smooth_alt


def critical_alt():
    lo, hi = 0.005, 0.25
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if run(mid)[3]:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    p, r, c_alt, smooth_alt = run(0.10)
    out = {
        'interpretation': 'C_alt = C_reported - min(wS*ES,Y_S); diagnostic only',
        'baseline_gA_0_10': {
            'reported_minC': float(np.min(r['C'])),
            'reported_argmin_t': int(np.argmin(r['C'])),
            'alternative_minC': float(np.min(c_alt)),
            'alternative_argmin_t': int(np.argmin(c_alt)),
            'reported_minC_post_early': float(np.min(r['C'][p.early_window:])),
            'alternative_minC_post_early': float(np.min(c_alt[p.early_window:])),
            'self_financing_at_reported_argmin': float(np.minimum(p.wS*r['ES'],r['Y_S'])[np.argmin(r['C'])]),
            'reported_smooth': r['outcome'] == 'smooth',
            'alternative_smooth': smooth_alt,
        },
        'critical_gA_reported': 0.14423122406005864,
        'critical_gA_alternative_consumption': critical_alt(),
    }
    path = os.path.join(HERE, 'outputs', 'consumption_accounting_sensitivity.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
