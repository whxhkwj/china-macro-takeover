# -*- coding: utf-8 -*-
"""Independent P2 numerical, accounting, and deterministic-rerun audit.

python audit_p2.py           # quick cross-checks
python audit_p2.py --repeat  # also repeat D1/D2 and D3 and compare file hashes
"""
import csv
import glob
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, 'outputs')
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
CHECKS = []


def check(name, ok, observed=None, expected=None):
    CHECKS.append({'name': name, 'pass': bool(ok),
                   'observed': observed, 'expected': expected})
    print('[%s] %s | observed=%s expected=%s' %
          ('PASS' if ok else 'FAIL', name, observed, expected), flush=True)


def load_json(name):
    with open(os.path.join(OUTPUTS, name), encoding='utf-8') as f:
        return json.load(f)


def load_csv(name):
    with open(os.path.join(OUTPUTS, name), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def close(a, b, tol=0.00015):
    return abs(float(a) - float(b)) <= tol


def run_fixed(g, **kw):
    kw.setdefault('chi_endog', False)
    return m.ChinaParams(tau=0.15, gA=g, **kw)


def numerical_checks():
    critical = load_json('critical_gA.json')
    for regime, target in [('none', 0.005), ('transfer', 0.005),
                           ('workfare', 0.0965), ('china', 0.1442)]:
        check('critical_' + regime, close(critical[regime], target),
              critical[regime], target)

    check('engine_parity', m.test_parity(), 'max|diff|<1e-8', 'PASS')
    p = run_fixed(0.10)
    r = m.simulate_china(p)
    check('baseline_minC', close(r['minC'], 0.4207), round(r['minC'], 6), 0.4207)
    check('baseline_YS_end', close(r['Y_S_end'], 0.0294), r['Y_S_end'], 0.0294)
    check('baseline_H_end', close(r['h_debt_end'], 0.7049), r['h_debt_end'], 0.7049)
    check('baseline_eff_peak', close(r['eff_loss_peak'], 0.0358),
          r['eff_loss_peak'], 0.0358)
    check('baseline_eff_end', close(r['eff_loss_end'], 0.0126),
          r['eff_loss_end'], 0.0126)
    check('population_partition',
          np.max(np.abs(r['LD'] + r['ES'] + r['EW'] + r['Urem'] - p.LS)) < 1e-8)
    check('fiscal_closure', np.max(r['unfin_gap'][1:]) < 1e-8,
          float(np.max(r['unfin_gap'][1:])), '<1e-8')
    check('baseline_debt_ceilings', r['debt_ceiling_respected'],
          [r['debt_ratio_max'], r['h_debt_ratio_max']], [p.dCap, p.hCap])
    bill = p.wS * r['ES']
    loss = bill - np.minimum(bill, r['Y_S'])
    loss_peak = np.max(loss[1:] / np.maximum(bill[1:], 1e-12))
    check('loss_to_bill_peak', close(loss_peak, 0.6938), loss_peak, 0.6938)
    soft_peak = np.max(r['H_debt'][1:] / r['GDP'][1:])
    check('soft_debt_to_gdp_peak', close(soft_peak, 0.0460), soft_peak, 0.0460)

    r145 = m.simulate_china(run_fixed(0.145))
    check('boundary_path_gate', r145['early_collapse'] and not r145['econ_crash']
          and not r145['social_crash'], r145['crash_type'], 'path')
    check('boundary_minC', close(r145['minC'], 0.399, 0.001),
          r145['minC'], 'about 0.399')
    check('boundary_stress', close(r145['stress_peak'], 0.310, 0.001),
          r145['stress_peak'], 'about 0.310')

    scenarios = {x['scenario']: x for x in load_csv('validation_scenarios.csv')}
    for name, g, mc in [('worst', 0.1423, 0.4059),
                        ('anchored', 0.1442, 0.4207), ('best', 0.1476, 0.4530)]:
        check('scenario_' + name,
              close(scenarios[name]['critical_gA'], g)
              and close(scenarios[name]['gA.10_minC'], mc),
              [scenarios[name]['critical_gA'], scenarios[name]['gA.10_minC']], [g, mc])
    external = load_csv('validation_external.csv')
    check('external_validation_all_pass',
          all(x['note'] == 'PASS' for x in external if x['item'].startswith('check:')))

    e1 = {x['config']: float(x['gA_star']) for x in load_csv('deep_e1_critical.csv')}
    for name, target in [('fixed_simple', 0.1442), ('endog_simple', 0.1445),
                         ('endog_experience', 0.1444), ('experience_hard', 0.1443),
                         ('experience_anchor', 0.1453)]:
        check('D1_' + name, close(e1[name], target), e1[name], target)

    d2crit = load_csv('d2_critical.csv')
    check('D2_irreversibility_t7', all(int(x['cross_t']) == 7 for x in d2crit),
          [x['cross_t'] for x in d2crit], [7, 7, 7])
    d2anchor = load_csv('d2_anchor.csv')
    check('D2_anchor_terminal_coverage',
          all(close(x['anchor_cov'], 1.0, 0.001) for x in d2anchor))
    check('D2_anchor_transitional_zombie_periods',
          [int(x['anchor_zom']) for x in d2anchor] == [19, 17, 15],
          [x['anchor_zom'] for x in d2anchor], [19, 17, 15])

    d3 = {x['config']: float(x['gA_star']) for x in load_csv('d3_f1_critical.csv')}
    for name, target in [('baseline', 0.1444), ('crowd_0.15', 0.1426),
                         ('crowd_0.30', 0.1410), ('stigma_0.5', 0.1440),
                         ('stigma_1.0', 0.1436), ('stigma_2.0', 0.1429),
                         ('crowd0.15_stigma1', 0.1419), ('crowd0.30_stigma2', 0.1399)]:
        check('D3_' + name, close(d3[name], target), d3[name], target)
    mc = load_json('d3_f4_montecarlo.json')
    check('D3_MC_threshold_stats', mc['n'] == 400
          and close(mc['gA_star']['mean'], 0.1420)
          and close(mc['gA_star']['p05'], 0.1403)
          and close(mc['gA_star']['p95'], 0.1436), mc['gA_star'])
    samples = load_csv('d3_f4_samples.csv')
    check('D3_sample_decay_recorded',
          sum(float(x['spell_decay']) > 0 for x in samples) == 400)
    check('D3_net_ratio_identity',
          all(close(1 - float(x['crowd']), float(x['net_ratio']), 0.00025)
              for x in samples))

    fiscal = load_json('fiscal_taxbase_summary.json')
    for name, target in [('baseline', 0.14423122406005864),
                         ('erosion', 0.07096599578903526),
                         ('partial_replacement', 0.1439396286006868),
                         ('full_replacement', 0.14423122406005864)]:
        check('E1_critical_' + name,
              close(fiscal[name]['critical_gA'], target, 1e-8),
              fiscal[name]['critical_gA'], target)
    check('E1_full_replacement_identity',
          fiscal['identity_full_replacement_max_abs_tax_error'] < 1e-12,
          fiscal['identity_full_replacement_max_abs_tax_error'], 0.0)
    fiscal_rows = [x for x in load_csv('fiscal_taxbase_scenarios.csv')
                   if x['critical_input'] == 'False']
    for name, outcome, minc in [('baseline', 'smooth', 0.42067492945174845),
                                ('erosion', 'crash', 0.2682048309021989),
                                ('partial_replacement', 'smooth', 0.3541973178437328),
                                ('full_replacement', 'smooth', 0.42067492945174845)]:
        row = next(x for x in fiscal_rows if x['scenario'] == name
                   and close(x['gA'], 0.10, 1e-10))
        check('E1_gA010_' + name,
              row['outcome'] == outcome and close(row['minC'], minc, 1e-10),
              [row['outcome'], row['minC']], [outcome, minc])

    ext = load_json('externality_summary.json')
    ext_targets = {'baseline': 0.14440365791320803,
                   'symmetric_in_015': 0.14646445274353032,
                   'symmetric_in_030': 0.14881684303283693,
                   'symmetric_out_015': 0.14260268211364746,
                   'symmetric_out_030': 0.14103348731994625,
                   'state_out_workfare_in': 0.14457749366760259}
    check('E2_critical_thresholds',
          all(close(ext[k]['critical_gA'], v, 1e-8)
              for k, v in ext_targets.items()),
          {k: ext[k]['critical_gA'] for k in ext_targets}, ext_targets)
    mixed = ext['state_out_workfare_in']['gA_010']
    check('E2_mixed_channel_net_employment',
          close(mixed['net_employment_ratio'], 1.114, 1e-10)
          and close(mixed['minC'], 0.4273551375930998, 1e-10),
          [mixed['net_employment_ratio'], mixed['minC']], [1.114, 0.4273551375930998])
    check('E2_common_split_identity',
          ext['identity_common_vs_split_max_abs_error'] < 1e-12,
          ext['identity_common_vs_split_max_abs_error'], 0.0)

    constrained = run_fixed(0.10, hCap=0.0, land0=0.0, dCap=0.685)
    rc = m.simulate_china(constrained)
    check('hcap_hit_diagnostic_updates_after_debt', np.any(rc['hcap_hit'] > 0),
          int(np.sum(rc['hcap_hit'])), '>0')
    anchor = m.ChinaParams(tau=0.15, gA=0.10, chi_endog=True,
                           chi_model='experience', wS_anchor=True)
    ra = m.simulate_china(anchor)
    check('anchor_terminal_state', close(ra['coverage_end'], 1.0, 0.001)
          and not ra['zombie_end'], [ra['coverage_end'], ra['zombie_end']], [1.0, False])


def debt_ceiling_sweep():
    """Check both stock ceilings on every representative reported scenario."""
    cases = []

    def add(name, gA, **kw):
        cases.append((name, gA, kw))

    for g in (0.01, 0.05, 0.08, 0.10, 0.12, 0.14, 0.1442, 0.145, 0.15, 0.20):
        add('fixed_g%.4f' % g, g, chi_endog=False)
    for chi in (0.0, 0.15, 0.30, 0.50, 1.0):
        add('fixed_chi%.2f' % chi, 0.1442, chi_endog=False, chi_S0=chi)
    for name, cfg in [
        ('worst', dict(sCap=0.07, land0=0.036, hCap=0.0, softRatio=0.0)),
        ('anchored', dict(sCap=0.12, land0=0.036, hCap=0.05,
                          softRatio=0.50, dCap=0.73)),
        ('best', dict(sCap=0.15, land0=0.076, hCap=0.10, softRatio=0.50))]:
        add('scenario_' + name, 0.10, chi_endog=False, **cfg)
        add('scenario_' + name + '_threshold', 0.145, chi_endog=False, **cfg)
    for dcap in (0.685, 0.69, 0.70, 0.73):
        for land0 in (0.0, 0.02, 0.036):
            add('constrained_d%.3f_l%.3f' % (dcap, land0), 0.10,
                chi_endog=True, chi_model='experience', dCap=dcap,
                land0=land0, hCap=0.005)
    for name, g, kw in [
        ('fixed_simple', 0.1442, dict(chi_endog=False)),
        ('endog_simple', 0.1445, dict(chi_endog=True, chi_model='simple')),
        ('endog_experience', 0.1444, dict(chi_endog=True, chi_model='experience')),
        ('experience_hard', 0.1443, dict(chi_endog=True, chi_model='experience',
                                         softRatio=0.0)),
        ('experience_anchor', 0.1453, dict(chi_endog=True, chi_model='experience',
                                           wS_anchor=True))]:
        add('D1_' + name, g, **kw)
    for g in (0.05, 0.10, 0.14):
        add('D2_fixed_%.2f' % g, g, chi_endog=True, chi_model='experience')
        add('D2_anchor_%.2f' % g, g, chi_endog=True, chi_model='experience',
            wS_anchor=True)
    for name, g, crowd, stigma in [
        ('baseline', 0.1444, 0.0, 0.0), ('crowd15', 0.1426, 0.15, 0.0),
        ('crowd30', 0.1410, 0.30, 0.0), ('stigma05', 0.1440, 0.0, 0.5),
        ('stigma10', 0.1436, 0.0, 1.0), ('stigma20', 0.1429, 0.0, 2.0),
        ('joint15_1', 0.1419, 0.15, 1.0), ('joint30_2', 0.1399, 0.30, 2.0)]:
        add('D3_' + name, g, chi_endog=True, chi_model='experience',
            crowd_elasticity=crowd, stigma_rate=stigma)
    samples = load_csv('d3_f4_samples.csv')
    for label, sample in [('min_g', min(samples, key=lambda x: float(x['gA_star']))),
                          ('max_g', max(samples, key=lambda x: float(x['gA_star'])))]:
        add('D3_MC_' + label, float(sample['gA_star']), chi_endog=True,
            chi_model='experience', crowd_elasticity=float(sample['crowd']),
            stigma_rate=float(sample['stigma']),
            spell_decay=float(sample['spell_decay']))

    for name, erosion, replacement in [('baseline', 0.0, 0.0),
                                       ('erosion', 0.5, 0.0),
                                       ('partial', 0.5, 0.5),
                                       ('full', 0.5, 1.0)]:
        add('E1_' + name, 0.10, chi_endog=False,
            tax_capture_erosion=erosion, tax_replacement=replacement)
    for name, kw in [
            ('symmetric_in', dict(crowd_elasticity=-0.30)),
            ('symmetric_out', dict(crowd_elasticity=0.30)),
            ('mixed', dict(crowd_elasticity_S=0.15, crowd_elasticity_W=-0.15))]:
        add('E2_' + name, 0.10, chi_endog=True, chi_model='experience', **kw)

    failures = []
    for name, g, kw in cases:
        p = m.ChinaParams(tau=0.15, gA=g, **kw)
        r = m.simulate_china(p)
        if not r['debt_ceiling_respected']:
            failures.append({'case': name,
                             'debt_ratio_max': r['debt_ratio_max'], 'dCap': p.dCap,
                             'h_debt_ratio_max': r['h_debt_ratio_max'], 'hCap': p.hCap})
    check('debt_ceiling_scan_%d_cases' % len(cases), not failures, failures, [])
    return len(cases)


def numeric_hashes():
    files = []
    for pattern in ('d3_*.csv', 'd3_*.json', 'd3_*.npy', 'd3_*.npz',
                    'deep_*.csv', 'deep_*.json', 'deep_*.npy',
                    'fiscal_taxbase_*.csv', 'fiscal_taxbase_*.json',
                    'externality_*.csv', 'externality_*.json'):
        files.extend(glob.glob(os.path.join(OUTPUTS, pattern)))
    return {os.path.basename(path): hashlib.sha256(
        open(path, 'rb').read()).hexdigest() for path in sorted(set(files))}


def repeat_check():
    before = numeric_hashes()
    for script in ('run_deepening_simulations.py', 'run_d3_simulations.py',
                   'run_fiscal_taxbase_experiments.py',
                   'run_externality_experiments.py'):
        proc = subprocess.run([sys.executable, os.path.join(HERE, script)],
                              cwd=HERE, capture_output=True, text=True,
                              encoding='utf-8', timeout=1800)
        check('repeat_exit_' + script, proc.returncode == 0, proc.returncode, 0)
        if proc.returncode != 0:
            print(proc.stdout[-2000:]); print(proc.stderr[-2000:])
    after = numeric_hashes()
    changed = [name for name in before if before[name] != after.get(name)]
    check('deterministic_D1_D2_D3_E1_E2_file_hashes', not changed, changed, [])


def main():
    numerical_checks()
    debt_ceiling_sweep()
    if '--repeat' in sys.argv:
        repeat_check()
    failures = [x['name'] for x in CHECKS if not x['pass']]
    report = {'checks': len(CHECKS), 'failures': failures, 'results': CHECKS}
    with open(os.path.join(OUTPUTS, 'p2_audit_checks.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('AUDIT CHECKS=%d FAILURES=%d' % (len(CHECKS), len(failures)))
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
