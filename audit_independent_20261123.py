# -*- coding: utf-8 -*-
"""Additional independent audit for the 2026-11-23 P2 review."""
import importlib.util
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('m', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def sim(g=0.10, **kw):
    kw.setdefault('chi_endog', False)
    kw.setdefault('tau', 0.15)
    p = m.ChinaParams(gA=g, **kw)
    return p, m.simulate_china(p)


def smooth(r):
    return r['outcome'] == 'smooth' and np.min(r['C'][1:]) >= 0.30


def critical(glo=0.005, ghi=0.25, **kw):
    lo, hi = glo, ghi
    for _ in range(18):
        mid = (lo + hi) / 2
        _, rr = sim(mid, chi_endog=True, chi_model='experience', **kw)
        if smooth(rr):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    out = {}
    p, r = sim()
    out['baseline'] = {
        'outcome': r['outcome'],
        'reached': r['reached'],
        'sL_end': r['sL_end'],
        'Urem_end': r['Urem_end'],
        'term_thresh': p.term_thresh,
        'reached_by_market_share_definition': bool(r['sL_end'] < p.term_thresh),
        'reached_by_residual_definition': bool(r['Urem_end'] < p.term_thresh),
        'state_share_end': r['state_share_gdp'],
        'state_share_max': float(np.max(r['Y_S'][1:] / r['GDP_total'][1:])),
        'state_share_peak_t': int(np.argmax(r['Y_S'] / r['GDP_total'])),
        'eff_loss_peak_t': int(np.argmax(r['eff_loss'])),
        'debt_ceiling_respected': r['debt_ceiling_respected'],
        'max_population_error': float(np.max(np.abs(r['LD'] + r['ES'] + r['EW'] + r['Urem'] - p.LS))),
        'max_unfin_gap': float(np.max(r['unfin_gap'][1:])),
    }

    # Verify whether the code's smooth flag can coexist with a debt-ceiling breach.
    counterexamples = []
    for h_amort in [0.1, 0.25, 0.5, 0.75, 1.0]:
        for hcap in [0.05, 0.10, 0.25, 0.50]:
            for tau in [0.0, 0.05, 0.15]:
                p2, r2 = sim(h_amort=h_amort, hCap=hcap, tau=tau,
                             chi_endog=True, chi_model='experience')
                if r2['outcome'] == 'smooth' and not r2['debt_ceiling_respected']:
                    counterexamples.append({
                        'h_amort': h_amort, 'hCap': hcap, 'tau': tau,
                        'outcome': r2['outcome'],
                        'debt_ratio_max': r2['debt_ratio_max'], 'dCap': p2.dCap,
                        'h_debt_ratio_max': r2['h_debt_ratio_max'],
                        'max_unfin_gap': float(np.max(r2['unfin_gap'][1:])),
                    })
    out['smooth_with_debt_breach_counterexamples'] = counterexamples

    # A binding ceiling must now be classified as a crash rather than smooth.
    forced_debt = {}
    for name, kwargs in [('explicit', {'dCap': 0.68}),
                         ('hidden', {'hCap': 0.0, 'h_amort': 0.0})]:
        _, rd = sim(**kwargs)
        forced_debt[name] = {'outcome': rd['outcome'], 'crash_type': rd['crash_type'],
                             'debt_ceiling_respected': rd['debt_ceiling_respected']}
    out['forced_debt_ceiling_classification'] = forced_debt

    # First-period comparative statics hold the entering state and current output fixed.
    first_period = {}
    for ceiling, values in [('dCap', np.linspace(0.685, 0.73, 10)),
                            ('hCap', np.linspace(0.0, 0.10, 11))]:
        ep0 = []
        for value in values:
            _, rx = sim(**{ceiling: float(value)})
            ep0.append(float(rx['EP'][1]))
        first_period[ceiling] = {'EP_t1': ep0,
                                 'min_step_change': float(np.min(np.diff(ep0)))}
    out['first_period_financed_headcount'] = first_period

    # Monotonicity of total financed public employment over ceilings.
    monotonic_failures = []
    for ceiling, values in [('dCap', np.linspace(0.685, 0.73, 10)),
                            ('hCap', np.linspace(0.0, 0.10, 11))]:
        for g in [0.05, 0.10, 0.14, 0.145]:
            paths = []
            for value in values:
                _, rx = sim(g, **{ceiling: float(value)})
                paths.append(rx['EP'])
            paths = np.asarray(paths)
            delta = np.diff(paths, axis=0)
            if np.min(delta) < -1e-10:
                monotonic_failures.append({'ceiling': ceiling, 'gA': g,
                                           'min_step_change': float(np.min(delta))})
    out['financed_headcount_monotonicity_declared_ranges'] = {
        'cases': 8, 'failures': monotonic_failures}

    # Check the single-crossing assumption behind critical-gA bisection.
    g_results = []
    for g in np.linspace(0.13, 0.16, 121):
        _, rg = sim(float(g))
        g_results.append((float(g), smooth(rg)))
    transitions = []
    for (g0, s0), (g1, s1) in zip(g_results[:-1], g_results[1:]):
        if s0 != s1:
            transitions.append([g0, g1, s0, s1])
    out['gA_dense_scan'] = {'points': len(g_results), 'transitions': transitions,
                            'smooth_points': int(sum(s for _, s in g_results))}

    # Check the minimum-capacity curve without relying on bisection monotonicity.
    cap_results = {}
    for g in [0.142, 0.144, 0.145, 0.148, 0.150]:
        vals = np.linspace(0.0, 0.50, 251)
        flags = []
        for cap in vals:
            _, rc = sim(g, sCap=float(cap))
            flags.append(smooth(rc))
        transitions = []
        for i in range(1, len(vals)):
            if flags[i] != flags[i-1]:
                transitions.append([float(vals[i-1]), float(vals[i]),
                                    flags[i-1], flags[i]])
        smooth_caps = vals[np.asarray(flags, dtype=bool)]
        cap_results[str(g)] = {
            'first_smooth_grid_capacity': float(smooth_caps[0]) if len(smooth_caps) else None,
            'transitions': transitions,
        }
    out['sCap_dense_scan'] = cap_results

    # Analytical soft-credit PV formula, checked by direct summation.
    x, i_s, i_g, h = 1.0, 0.04, 0.02, 0.10
    q = (1 + i_s) * (1 - h) / (1 + i_g)
    direct = sum(h * x * (1 + i_s)**k * (1 - h)**(k-1) / (1 + i_g)**k
                 for k in range(1, 10000))
    formula = x * h * (1 + i_s) / (h * (1 + i_s) - (i_s - i_g))
    out['soft_credit_pv'] = {'direct_sum': direct, 'formula': formula,
                             'abs_error': abs(direct-formula), 'q': q}

    # E1: capture formula, default parity, and full-replacement identity.
    p0, base = sim()
    _, eroded = sim(tax_capture_erosion=0.5, tax_replacement=0.0)
    _, partial = sim(tax_capture_erosion=0.5, tax_replacement=0.5)
    _, replaced = sim(tax_capture_erosion=0.5, tax_replacement=1.0)
    a = eroded['auto_task_share']
    q_expected = 1.0 - 0.5 * a
    tax_expected = p0.tau * np.maximum(eroded['cap_inc'], 0.0) * q_expected
    identity_keys = ['C', 'tax', 'B_gov', 'H_debt', 'ES', 'EW', 'Urem', 'LD']
    out['E1_taxbase_capture'] = {
        'baseline_capture_is_one': bool(np.allclose(base['tax_capture'], 1.0,
                                                    rtol=0.0, atol=1e-12)),
        'capture_formula_max_error': float(np.max(np.abs(
            eroded['tax_capture'] - q_expected))),
        'tax_formula_max_error': float(np.max(np.abs(
            eroded['tax'] - tax_expected))),
        'full_replacement_max_errors': {
            k: float(np.max(np.abs(base[k] - replaced[k]))) for k in identity_keys},
        'erosion_gA010': {'outcome': eroded['outcome'],
                          'crash_type': eroded['crash_type'],
                          'minC': eroded['minC'],
                          'first_gate_t': int(np.where(
                              eroded['C'][1:] < eroded['Cmin'])[0][0] + 1)
                          if np.any(eroded['C'][1:] < eroded['Cmin']) else None},
        'partial_gA010': {'outcome': partial['outcome'], 'minC': partial['minC']},
    }

    # E2: common/split parity, net-employment identity, and threshold ordering.
    split_parity = {}
    for rho in [-0.15, 0.15]:
        _, common = sim(chi_endog=True, chi_model='experience',
                        crowd_elasticity=rho)
        _, split = sim(chi_endog=True, chi_model='experience',
                       crowd_elasticity_S=rho, crowd_elasticity_W=rho)
        split_parity[str(rho)] = max(float(np.max(np.abs(common[k] - split[k])))
                                     for k in ['C', 'omega', 'LD', 'ES', 'EW',
                                               'net_EP', 'crowd_out'])
    _, mixed = sim(chi_endog=True, chi_model='experience',
                   crowd_elasticity_S=0.15, crowd_elasticity_W=-0.15)
    net_expected = mixed['EP'] - 0.15 * mixed['ES'] + 0.15 * mixed['EW']
    ext_thresholds = {}
    for rho in [-0.30, -0.15, 0.0, 0.15, 0.30]:
        ext_thresholds[str(rho)] = critical(crowd_elasticity=rho)
    threshold_values = list(ext_thresholds.values())
    out['E2_signed_externalities'] = {
        'common_split_max_errors': split_parity,
        'mixed_net_employment_max_error': float(np.max(np.abs(
            mixed['net_EP'] - net_expected))),
        'mixed_net_ratio_end': mixed['net_employment_ratio'],
        'critical_by_rho': ext_thresholds,
        'critical_decreases_as_rho_increases': bool(np.all(
            np.diff(threshold_values) < 0)),
    }

    assert out['E1_taxbase_capture']['baseline_capture_is_one']
    assert out['E1_taxbase_capture']['capture_formula_max_error'] < 1e-12
    assert out['E1_taxbase_capture']['tax_formula_max_error'] < 1e-12
    assert max(out['E1_taxbase_capture']['full_replacement_max_errors'].values()) < 1e-12
    assert out['E1_taxbase_capture']['erosion_gA010']['first_gate_t'] == 22
    assert max(out['E2_signed_externalities']['common_split_max_errors'].values()) < 1e-12
    assert out['E2_signed_externalities']['mixed_net_employment_max_error'] < 1e-12
    assert out['E2_signed_externalities']['critical_decreases_as_rho_increases']

    target = os.path.join(HERE, 'outputs', 'independent_deep_audit_20261123.json')
    with open(target, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=lambda o: o.item())
    print(json.dumps(out, ensure_ascii=False, indent=2, default=lambda o: o.item()))


if __name__ == '__main__':
    main()
