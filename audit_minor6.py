# -*- coding: utf-8 -*-
"""Targeted closure audit for the six presentation/traceability fixes.

Checks both the generated CSV archives and, when the adjacent paper directory is
present, the corresponding manuscript statements. No model parameters are changed.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, 'outputs')
PAPER = os.path.abspath(os.path.join(HERE, '..', 'p2_paper', 'manuscript.tex'))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
RESULTS = []


def check(name, condition, detail=''):
    RESULTS.append({'name': name, 'pass': bool(condition), 'detail': detail})


def read_csv(name):
    with open(os.path.join(OUTPUTS, name), newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def audit_state_archive():
    rows = read_csv('state_gA_tradeoff.csv')
    expected = {
        0.01: 0.4746, 0.05: 0.6335, 0.08: 0.6876, 0.10: 0.7049,
        0.12: 0.7153, 0.14: 0.7219, 0.15: 0.7244, 0.20: 0.7320,
    }
    check('state_archive_has_debt_stock', bool(rows) and 'H_debt_end' in rows[0])
    for row in rows:
        g = float(row['gA'])
        if g in expected:
            check('table3_H_end_gA_%.2f' % g,
                  abs(float(row['H_debt_end']) - expected[g]) < 5e-5,
                  row['H_debt_end'])
    check('table3_state_output_is_level',
          all(abs(float(row['Y_S']) - 0.0294) < 5e-5 for row in rows))
    check('hidden_debt_ratio_cap_applies_to_ratio',
          all(float(row['soft_debt_gdp']) <= 0.05 + 1e-8 for row in rows))


def audit_experience_archive():
    rows = read_csv('chi_endog_path_experience.csv')
    check('experience_archive_model_label',
          bool(rows) and {row['chi_model'] for row in rows} == {'experience'})
    check('experience_archive_complete_paths', len(rows) == 3 * 80,
          'rows=%d' % len(rows))
    max_diff = 0.0
    for g in (0.05, 0.10, 0.14):
        p = m.ChinaParams(tau=0.15, gA=g, chi_endog=True,
                          chi_model='experience')
        r = m.simulate_china(p)
        selected = [row for row in rows if float(row['gA']) == g]
        check('experience_periods_gA_%.2f' % g,
              [int(row['t']) for row in selected] == list(range(p.T)))
        bill = p.wS * r['ES']
        dep = np.divide(r['soft_credit'], bill, out=np.zeros_like(bill),
                        where=bill > 0)
        for t, row in enumerate(selected):
            observed = np.array([float(row[k]) for k in
                                 ('chi_S', 'u', 'soft_dep', 'ES')])
            expected = np.array([r['chi_S'][t], r['u'][t], dep[t], r['ES'][t]])
            max_diff = max(max_diff, float(np.max(np.abs(observed - expected))))
    check('experience_archive_matches_engine', max_diff < 1e-12,
          'max_abs_diff=%.3g' % max_diff)


def audit_manuscript():
    if not os.path.isfile(PAPER):
        check('manuscript_text_audit_skipped_standalone', True,
              'No adjacent manuscript; use --paper to include text checks')
        return
    with open(PAPER, encoding='utf-8') as f:
        text = f.read()
    required = {
        'omega_effective_capture': r'effective labor capture is $\omega_t\sigma_{t-1}$',
        'definition_terminal_time': r'at $t=T$',
        'definition_no_legacy_finite_time': None,
        'calibration_consumption_floor': r'$c_0$ (\texttt{q} in code)',
        'calibration_early_window': r'Early window & $10$ periods',
        'calibration_early_floor': r'Early market-employment floor',
        'calibration_social_threshold': r'Social-pressure threshold',
        'calibration_social_duration': r'Social-pressure duration',
        'table3_output_level': r'terminal state-sector output level in model units',
        'table3_debt_stock': r'terminal hidden-debt stock in model units rather than a debt/GDP ratio',
        'd1_experience_main': r"The paths and thresholds in this subsection use the experience-based specification",
        'd1_experience_caption': r"Endogenous discount path under the experience-based learning",
        'd1_experience_archive_reference': r'\texttt{chi\_endog\_path\_experience.csv}',
    }
    for name, needle in required.items():
        if name == 'definition_no_legacy_finite_time':
            check(name, 'in finite time' not in text)
        else:
            check(name, needle in text, needle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', default=None,
                        help='Path to manuscript.tex; text checks are skipped if absent')
    args = parser.parse_args()
    global PAPER
    if args.paper:
        PAPER = os.path.abspath(args.paper)
    audit_state_archive()
    audit_experience_archive()
    audit_manuscript()
    failures = [row['name'] for row in RESULTS if not row['pass']]
    report = {'checks': len(RESULTS), 'failures': failures, 'results': RESULTS}
    target = os.path.join(OUTPUTS, 'minor6_audit.json')
    with open(target, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('MINOR6 AUDIT CHECKS=%d FAILURES=%d' % (len(RESULTS), len(failures)))
    if failures:
        print('\n'.join(failures))
        sys.exit(1)


if __name__ == '__main__':
    main()
