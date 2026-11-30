# -*- coding: utf-8 -*-
"""P2 全量跨平台复跑：正文基准、D1/D2/D3、E1/E2、图表与论文图片同步。

用法：python rerun_all.py
解释器：当前运行本脚本的 Python（需 numpy、matplotlib）。
第二阶段配给脚本不属于本版 P2 正文，不纳入默认管线。
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(HERE, 'outputs')
PAPER_FIG = os.path.abspath(os.path.join(
    HERE, '..', 'p2_paper', 'figures'))
LOGDIR = os.path.join(OUTPUTS, 'repro_logs')

SCRIPTS = [
    'china_macro_model.py',
    'run_experiments.py',
    'run_state_experiments.py',
    'run_chi_endog_experiments.py',
    'run_validation.py',
    'run_deepening_simulations.py',
    'd2_zombie_critical.py',
    'run_d3_simulations.py',
    'run_fiscal_taxbase_experiments.py',
    'run_externality_experiments.py',
    'make_figures.py',
    'make_deepening_figures.py',
    'make_d3_figures.py',
    'make_p2_combined_figure.py',
]

FIGURES = {
    'fig1_bifurcation': 'fig1_bifurcation',
    'fig2_china_paths': 'fig2_china_paths',
    'fig3_sensitivity': 'fig3_sensitivity',
    'fig4_state_production': 'fig4_state_production',
    'figd1_chi_path': 'figd1_chi_path',
    'figd2_coverage': 'figd2_coverage',
    'figd2_phase': 'figd2_phase',
    'figd3_2_phase': 'figd3_phase',
    'figd3_4_montecarlo': 'figd3_4_montecarlo',
}


def main():
    os.makedirs(LOGDIR, exist_ok=True)
    results = []
    for script in SCRIPTS:
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, script)], cwd=HERE,
            capture_output=True, text=True, encoding='utf-8',
            errors='strict', timeout=1800)
        stem = os.path.splitext(script)[0]
        with open(os.path.join(LOGDIR, stem + '.log'), 'w',
                  encoding='utf-8') as f:
            f.write(proc.stdout)
            if proc.stderr:
                f.write('\n--- STDERR ---\n' + proc.stderr)
        results.append((script, proc.returncode))
        print('[%s] %s' % ('OK' if proc.returncode == 0 else 'FAIL', script),
              flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            print(proc.stderr[-3000:])
            break

    if all(code == 0 for _, code in results) and len(results) == len(SCRIPTS):
        if os.path.isdir(PAPER_FIG):
            for source, target in FIGURES.items():
                for ext in ('pdf', 'png'):
                    shutil.copy2(os.path.join(OUTPUTS, source + '.' + ext),
                                 os.path.join(PAPER_FIG, target + '.' + ext))
            print('PAPER FIGURES SYNCHRONIZED', flush=True)
        else:
            print('PAPER FIGURES SKIPPED (separate paper directory not present)',
                  flush=True)

    print('-' * 60)
    if all(code == 0 for _, code in results) and len(results) == len(SCRIPTS):
        print('ALL %d SCRIPTS PASSED' % len(results))
    else:
        print('PIPELINE FAILED')
        sys.exit(1)


if __name__ == '__main__':
    main()
