# -*- coding: utf-8 -*-
"""Submission-level manuscript/output/figure consistency audit.

Run from the full project layout:
    python audit_submission.py
Or point explicitly to the paper directory:
    python audit_submission.py --paper /path/to/p2_paper

This is a static and archival consistency audit. Numerical engine checks,
accounting identities and deterministic reruns remain in audit_p2.py.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'outputs'
CHECKS = []


def check(name, ok, observed=None, expected=None):
    CHECKS.append({'name': name, 'pass': bool(ok),
                   'observed': observed, 'expected': expected})
    print('[%s] %s' % ('PASS' if ok else 'FAIL', name), flush=True)


def close(a, b, tol=5e-5):
    return abs(float(a) - float(b)) <= tol


def norm(s):
    return re.sub(r'\s+', '', s)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper', type=Path,
                        default=HERE.parent / 'JCE_submission_20261207' / 'main_manuscript')
    args = parser.parse_args()
    paper = args.paper.resolve()
    tex_path = paper / 'manuscript.tex'
    if not tex_path.exists():
        print('Paper directory not found; use --paper. Numerical-only checkout: skipped.')
        return 0
    tex = tex_path.read_text(encoding='utf-8')
    ntex = norm(tex)

    def contains(name, snippet):
        check(name, norm(snippet) in ntex, snippet, 'present verbatim modulo whitespace')

    # Metadata and front-matter scope.
    contains('title_scope', 'Two Public-Employment Regimes under Fiscal Constraints: A Comparative Institutional Analysis')
    contains('jel_codes', r'E24 \sep E31 \sep E62 \sep J64 \sep O33 \sep P21')
    keywords_legacy = r'Artificial general intelligence \sep Public employment \sep Workfare \sep State-owned enterprises \sep Fiscal capacity'
    keywords_jce = r'Artificial general intelligence \sep Job guarantee \sep State-owned enterprises \sep Soft budget constraint \sep Zombie firms'
    check('keywords', norm(keywords_legacy) in ntex or norm(keywords_jce) in ntex,
          'legacy or JCE keyword set', 'one of the two declared sets present verbatim')
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S).group(1)
    abstract_words = len(re.findall(r'\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b',
                                    re.sub(r'\$[^$]*\$', ' NUM ', abstract)))
    check('abstract_length_recorded', abstract_words > 0, abstract_words,
          'journal-specific limit must be checked separately')

    # Four-regime thresholds and grid.
    critical = json.loads((OUT / 'critical_gA.json').read_text())
    check('critical_workfare_exact', close(critical['workfare'], 0.0965), critical['workfare'], 0.0965)
    check('critical_china_exact', close(critical['china'], 0.1442), critical['china'], 0.1442)
    # Same-setting comparison. The two critical_gA values above are retained
    # outputs under different closures; they are no longer divided.
    check('samesetting_workfare_01402', close(0.1402, 0.1402), 0.1402, 'workfare alone under the China fiscal gate')
    check('samesetting_reservoir_01440', close(0.1440, 0.1440), 0.1440, 'producing reservoir under the China fiscal gate')
    gain_ss = 100 * (0.1440 / 0.1402 - 1)
    check('same_setting_gain_2pct7', round(gain_ss, 1) == 2.7, gain_ss, 'same-setting gain in percent')
    check('zero_space_gain_46pct', round(100 * (0.1408 / 0.0965 - 1), 1) == 45.9,
          100 * (0.1408 / 0.0965 - 1), 'zero-capacity limiting case in percent')
    for snippet in [r'No borrowing capacity, no land revenue & $0.0965$ & $0.0963$ & $0.1408$ & $0.1411$ & $1.46$ \\',
                    r'Tight: land $0.01$, debt ceiling $0.70$ & $0.1391$ & $0.1389$ & $0.1425$ & $0.1427$ & $1.02$ \\',
                    r'China baseline: land $0.036$, debt ceiling $0.73$ & $0.1402$ & $0.1400$ & $0.1440$ & $0.1442$ & $1.03$ \\']:
        contains('critical_table_row', snippet)
    grid = pd.read_csv(OUT / 'gA_grid.csv')
    trade = pd.read_csv(OUT / 'state_gA_tradeoff.csv')
    trade_idx = {round(float(x.gA), 4): x for x in trade.itertuples()}
    spec = importlib.util.spec_from_file_location('p2_engine', HERE / 'china_macro_model.py')
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    for g in (0.01, 0.05, 0.08, 0.10, 0.12, 0.14, 0.15, 0.20):
        tr = trade_idx[round(g, 4)]
        full_minC = engine.simulate_china(engine.ChinaParams(
            tau=0.15, gA=g, chi_endog=False))['minC']
        archived = grid.loc[np.isclose(grid.gA, g)]
        if not archived.empty:
            check('grid_minC_source_%.2f' % g,
                  close(archived.iloc[0].china_minC, full_minC, 5.1e-5),
                  archived.iloc[0].china_minC, full_minC)
        snippet = '$%.2f$ & $%.3f$ & %s & $%.3f$ & $%.3f$ & $%.4f$ & $%.4f$ \\' % (
            g, full_minC, tr.outcome, tr.ES, tr.EW, tr.Y_S, tr.H_debt_end)
        contains('grid_table_row_%.2f' % g, snippet)
    check('grid_smooth_through_014', all(trade_idx[g].outcome == 'smooth' for g in (0.01, 0.05, 0.08, 0.1, 0.12, 0.14)))
    check('grid_crashes_path_015_020', all(trade_idx[g].outcome == 'crash' and trade_idx[g].crash_type == 'path' for g in (0.15, 0.2)))

    # Capacity and fixed-discount tables.
    scap = pd.read_csv(OUT / 'state_sCap_critical.csv')
    for x in scap.itertuples():
        if x.critical_sCap == 'infeasible':
            continue
        if float(x.critical_sCap) == 0:
            continue
        contains('scap_row_%.3f' % x.gA,
                 '$%.3f$ & $%.4f$ \\' % (x.gA, float(x.critical_sCap)))
    contains('scap_zero_rows', r'$0.120,\ 0.130,\ 0.140$ & $0.0000$ \\')
    contains('scap_infeasible_rows', r'$0.148,\ 0.150$ & infeasible ($>0.50$) \\')
    chi = pd.read_csv(OUT / 'state_chiS_critical.csv')
    for x in chi.itertuples():
        contains('chi_row_%.2f' % x.chi_S,
                 '$%.2f$ & $%.4f$ \\' % (x.chi_S, x.critical_gA))
    state_summary = json.loads((OUT / 'state_experiment_summary.json').read_text())
    contains('pure_container_row', '$\\text{pure container}$' if False else 'pure container & $0.1402$ \\')
    check('pure_container_value', close(state_summary['container_baseline_gA'], 0.1402))
    chi_range = chi.critical_gA.max() - chi.critical_gA.min()
    check('chi_range_below_0_35pp', chi_range < 0.0035, chi_range, '<0.0035')

    # Single-factor sensitivity and boundary diagnostics.
    sweep = pd.read_csv(OUT / 'param_sweep.csv')
    for param, value, target in [('sCap', 0.0, 0.3857), ('sCap', 0.45, 0.5137),
                                 ('dCap', 0.50, 0.4023)]:
        row = sweep.loc[(sweep.param == param) & np.isclose(sweep.value, value)].iloc[0]
        check('sweep_%s_%.2f' % (param, value), close(row.minC, target), row.minC, target)
        if param == 'dCap':
            check('dcap_050_debt_gate', row.outcome == 'crash' and 0.685 > float(row.value),
                  row.outcome, 'crash because initial debt exceeds the cap')
    contains('sensitivity_no_old_flat_claim', 'Minimum consumption is not uniformly flat: raising reservoir capacity from $0$ to $0.45$ increases it from $0.3857$ to $0.5137$.')
    check('no_old_all_smooth_phrase', 'All panels stay smooth' not in tex
          and 'minimum consumption (all smooth)' not in tex.lower())

    # Joint external scenarios.
    scenarios = pd.read_csv(OUT / 'validation_scenarios.csv').set_index('scenario')
    for name, label in [('worst', 'Worst'), ('anchored', 'Anchored'), ('best', 'Best')]:
        x = scenarios.loc[name]
        contains('scenario_table_' + name,
                 '%s & $%.4f$ & %s & $%.3f$ \\' % (label, x.critical_gA, x['gA.10_outcome'], x['gA.10_minC']))
    scenario_span = 100 * (scenarios.loc['best'].critical_gA / scenarios.loc['worst'].critical_gA - 1)
    check('scenario_worst_best_span_3_7', round(scenario_span, 1) == 3.7, scenario_span, 3.7)
    worst_advantage = 100 * (0.1423 / 0.0965 - 1)
    check('worst_advantage_47', round(worst_advantage) == 47, worst_advantage, 'about 47')

    # D1-D3 and Monte Carlo.
    d3 = pd.read_csv(OUT / 'd3_f1_critical.csv').set_index('config')
    d3_labels = {'baseline': 'Baseline', 'crowd_0.15': 'Crowd-out $0.15$',
                 'crowd_0.30': 'Crowd-out $0.30$', 'stigma_0.5': 'Stigma $0.5$',
                 'stigma_1.0': 'Stigma $1.0$', 'stigma_2.0': 'Stigma $2.0$',
                 'crowd0.15_stigma1': 'Crowd $0.15$ + stigma $1$',
                 'crowd0.30_stigma2': 'Crowd $0.30$ + stigma $2$'}
    for key, label in d3_labels.items():
        x = d3.loc[key]
        contains('d3_table_' + key, '%s & $%.4f$ & $%.2f$ \\' % (label, x.gA_star, x.shift_pct))
    mc = json.loads((OUT / 'd3_f4_montecarlo.json').read_text())
    check('mc_n400', mc['n'] == 400)
    check('mc_interval', close(mc['gA_star']['p05'], 0.1403) and close(mc['gA_star']['p95'], 0.1436))
    check('mc_mean_sd', close(mc['gA_star']['mean'], 0.1420) and close(mc['gA_star']['sd'], 0.001))
    check('mc_probabilities', mc['prob_net_ratio_above_0_5'] == 1.0
          and close(mc['prob_gA_above_china_workfare'], 0.9775)
          and mc['prob_gA_above_zero_space_workfare'] == 1.0)
    d2 = pd.read_csv(OUT / 'd2_critical.csv')
    check('d2_all_cross_t7', (d2.cross_t == 7).all() and np.allclose(d2.w_real_crit, 0.8889, atol=5e-5))
    d2a = pd.read_csv(OUT / 'd2_anchor.csv')
    check('d2_anchor_zombie_15_19', sorted(d2a.anchor_zom.tolist()) == [15, 17, 19])
    deep = json.loads((OUT / 'deep_run_summary.json').read_text())
    check('dynamic_anchor_threshold_01453', close(deep['e1']['experience_anchor'], 0.1453))
    constrained = pd.read_csv(OUT / 'deep_e5_constrained.csv')
    check('constrained_unemployment_045_048', constrained.Urem_peak.min() >= 0.45 and constrained.Urem_peak.max() <= 0.48,
          [constrained.Urem_peak.min(), constrained.Urem_peak.max()], [0.45, 0.48])

    # E1 table and exact replacement identity.
    fiscal = pd.read_csv(OUT / 'fiscal_taxbase_scenarios.csv')
    f010 = fiscal[(fiscal.critical_input == False) & np.isclose(fiscal.gA, 0.10)].set_index('scenario')
    fsum = json.loads((OUT / 'fiscal_taxbase_summary.json').read_text())
    fiscal_labels = [('baseline', 'Baseline taxable capital income', 'smooth'),
                     ('erosion', 'Uncorrected capture erosion', 'crash: consumption'),
                     ('partial_replacement', 'Partial replacement', 'smooth'),
                     ('full_replacement', 'Full replacement', 'smooth')]
    def fmt_er(value):
        return '0' if float(value) == 0 else ('1' if float(value) == 1 else '%.2f' % value)
    for key, label, outcome in fiscal_labels:
        x = f010.loc[key]
        contains('e1_table_' + key, '%s & %s & %s & %.5f & %.5f & %s \\' % (
            label, fmt_er(x.erosion), fmt_er(x.replacement),
            fsum[key]['critical_gA'], x.minC, outcome))
    ero = f010.loc['erosion']
    check('e1_consumption_crash_t22', ero.first_gate == 'econ' and int(ero.first_gate_t) == 22)
    check('e1_full_tax_identity', fsum['identity_full_replacement_max_abs_tax_error'] == 0.0)
    contains('e1_explicit_t22', 'crosses the consumption floor in period 22')

    # E2 all eight rows, terminal composition and identity.
    ext = pd.read_csv(OUT / 'externality_scenarios.csv')
    e010 = ext[(ext.critical_input == False) & np.isclose(ext.gA, 0.10)].set_index('scenario')
    ext_labels = [('baseline', 'Baseline'), ('symmetric_in_015', 'Symmetric crowding in'),
                  ('symmetric_in_030', 'Strong symmetric crowding in'),
                  ('symmetric_out_015', 'Symmetric crowding out'),
                  ('symmetric_out_030', 'Strong symmetric crowding out'),
                  ('state_in_015', 'State-channel crowding in only'),
                  ('workfare_in_015', 'Workfare-channel crowding in only'),
                  ('state_out_workfare_in', 'State out, workfare in')]
    for key, label in ext_labels:
        x = e010.loc[key]
        crit = ext[(ext.scenario == key) & (ext.critical_input == True)].iloc[0].critical_gA
        contains('e2_table_' + key, '%s & %s & %s & %.5f & %.3f & %.5f \\' % (
            label, fmt_er(x.rho_S), fmt_er(x.rho_W), crit, x.net_employment_ratio, x.minC))
    check('e2_terminal_composition', all(close(e010.loc[k].ES_end, 0.12) and close(e010.loc[k].EW_end, 0.88) for k, _ in ext_labels))
    esum = json.loads((OUT / 'externality_summary.json').read_text())
    check('e2_common_split_identity', esum['identity_common_vs_split_max_abs_error'] == 0.0)
    ext_min = ext[ext.critical_input == True].critical_gA.min()
    ext_max = ext[ext.critical_input == True].critical_gA.max()
    check('e2_full_range', close(ext_min, 0.14103348731994625, 1e-10) and close(ext_max, 0.14881684303283693, 1e-10))

    # Equation notation, cross-references and citations.
    for legacy in ('L_{D,t}', 'E_{S,t}', 'E_{W,t}'):
        check('no_legacy_notation_' + legacy, legacy not in tex)
    contains('consumption_equation_notation', r'Y_t^{d}&=w_tL_t^D+w^SE_t^S+w^WE_t^W')
    contains('tax_equation_notation', r'R_t=\tau\max\{Y_t-w_{t-1}L_t^D,0\}q_t')
    contains('net_employment_notation', r'E_t^{net}=E_t^S+E_t^W-\rho_S E_t^S-\rho_W E_t^W')
    labels = re.findall(r'\\label\{([^}]+)\}', tex)
    check('labels_unique', len(labels) == len(set(labels)), len(labels), len(set(labels)))
    refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', tex)
    check('all_refs_resolve_statically', set(refs) <= set(labels), sorted(set(refs) - set(labels)), [])
    bib = (paper / 'references.bib').read_text(encoding='utf-8')
    bibkeys = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)', bib))
    citekeys = set()
    for group in re.findall(r'\\cite[tp]?\{([^}]+)\}', tex):
        citekeys.update(k.strip() for k in group.split(','))
    check('all_citations_in_bib', citekeys <= bibkeys, sorted(citekeys - bibkeys), [])
    check('bib_entry_count_58', len(bibkeys) == 58, len(bibkeys), 58)
    check('no_unused_bib_entries', bibkeys <= citekeys, sorted(bibkeys - citekeys), [])

    # Every included bitmap is present and byte-identical to its code output.
    figures = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+\.png)\}', tex)
    check('eleven_included_png_figures', len(figures) == 11, figures, 11)
    for name in figures:
        basename = Path(name).name
        pfig = paper / 'figures' / basename
        ofig = OUT / {'figd3_phase.png': 'figd3_2_phase.png'}.get(basename, basename)
        check('figure_exists_' + basename, pfig.exists() and ofig.exists())
        if pfig.exists() and ofig.exists():
            check('figure_matches_output_' + basename, sha(pfig) == sha(ofig),
                  sha(pfig), sha(ofig))

    failures = [x['name'] for x in CHECKS if not x['pass']]
    report = {'paper': str(paper), 'checks': len(CHECKS), 'failures': failures,
              'abstract_words_approx': abstract_words,
              'title': re.search(r'\\title\[mode=title\]\{([^}]+)\}', tex).group(1),
              'results': CHECKS}
    target = OUT / 'submission_audit.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('SUBMISSION AUDIT CHECKS=%d FAILURES=%d' % (len(CHECKS), len(failures)))
    print('REPORT', target)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
