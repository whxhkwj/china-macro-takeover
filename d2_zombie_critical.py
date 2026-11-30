# -*- coding: utf-8 -*-
"""
D2 僵尸临界模型：永久冲击下国企部门的可判定锁定与政策规避
=========================================================
本脚本不重写引擎，只读加载 china_macro_model.simulate_china，建立三类可判定结果：

1. 僵尸不可逆临界（解析 + 数值验证）
   经营自付条件 coverage = (1-chi)*w_real/wS >= 1。学习可达最优折价 chi_floor，
   故 coverage 上界 = (1-chi_floor)*w_real/wS。当
       w_real < wS/(1-chi_floor) = w_real^crit，
   任何学习都无法让国企自付，部门永久依赖外部融资（僵尸锁定）。
   永久冲击下 w_real 趋势下降，必越此临界，故僵尸化是内生可判定结果。

2. 硬预算 vs 软信贷分岔
   softRatio=0（硬预算）：无软信贷滚动，H=0，缺口由显性财政承担，不形成僵尸信贷。
   softRatio>0（软信贷）：软债跨期滚动，僵尸存续。AGI 产出爆炸使政府融资不约束时，
   二者宏观等价，差异在融资口径与激励扭曲（通过 chi_zom 进入折价）。

3. 政策规避菜单及代价
   a) 软信贷硬化 softRatio->0：切断 evergreening，基准下零成本（财政空间充足）。
   b) 工资锚定 wS_anchor=True：工资随可实现产出调整，完全自付，消除僵尸，
      就业/消费不变，代价是国企工资不再固定、随市场下降。
   c) 退出 sCap 收缩：减少僵尸岗位，代价是失业上升、社会门压力。

结果写入 outputs/d2_*，逐例可复跑。
"""
import os
import csv
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTPUTS = m.OUTPUTS


def run(gA=0.10, **kw):
    p = m.ChinaParams(tau=0.15, gA=gA, chi_endog=True,
                      chi_model='experience', **kw)
    return p, m.simulate_china(p)


def critical_wage(p):
    return p.wS / (1.0 - p.chi_floor)


def first_cross(p, r):
    wcrit = critical_wage(p)
    below = r['w_real'] < wcrit
    return int(np.argmax(below)) if np.any(below) else None


def main():
    log = []
    def say(s):
        print(s); log.append(s)

    # ---- 1. 不可逆临界：解析临界工资与实际跌破时点 ----
    say('=' * 100)
    say('D2-1 僵尸不可逆临界：w_real^crit = wS/(1-chi_floor)')
    say('-' * 100)
    crit_rows = []
    for g in [0.05, 0.10, 0.14]:
        p, r = run(g)
        wcrit = critical_wage(p)
        tcross = first_cross(p, r)
        cov_best_end = (1 - p.chi_floor) * r['w_real'][-1] / p.wS
        crit_rows.append([g, round(wcrit, 4), tcross,
                          round(r['w_real'][tcross], 4),
                          round(cov_best_end, 4), r['zombie_periods']])
        say('  gA=%.2f  w_real^crit=%.3f  跌破 t=%s (w=%.3f)  '
            '末期最优 coverage=%.3f  僵尸期数=%d'
            % (g, wcrit, tcross, r['w_real'][tcross],
               cov_best_end, r['zombie_periods']))

    # ---- 2. 硬预算 vs 软信贷分岔 ----
    say('')
    say('=' * 100)
    say('D2-2 硬预算 vs 软信贷分岔（softRatio 扫描）')
    say('-' * 100)
    hard_rows = []
    say('  %-6s %-9s %-8s %-9s %-9s %-9s %-9s'
        % ('gA', 'softRatio', 'minC', 'zom_per', 'H/GDP', 'soft_dep', 'debtR'))
    for g in [0.05, 0.10, 0.14]:
        for sr in [0.0, 0.10, 0.25, 0.50]:
            p, r = run(g, softRatio=sr)
            hgdp = r['H_debt'][-1] / r['GDP'][-1]
            hard_rows.append([g, sr, round(r['minC'], 4),
                              r['zombie_periods'], round(hgdp, 4),
                              round(r['soft_dep_end'], 4),
                              round(r['debt_ratio_end'], 4)])
            say('  %-6.2f %-9.2f %-8.3f %-9d %-9.3f %-9.3f %-9.3f'
                % (g, sr, r['minC'], r['zombie_periods'], hgdp,
                   r['soft_dep_end'], r['debt_ratio_end']))

    # ---- 3a. 工资锚定（硬预算企业化）----
    say('')
    say('=' * 100)
    say('D2-3a 工资锚定规避：固定工资 vs 动态锚定')
    say('-' * 100)
    anchor_rows = []
    for g in [0.05, 0.10, 0.14]:
        p_fix, r_fix = run(g)
        p_anc, r_anc = run(g, wS_anchor=True)
        anchor_rows.append([g, round(r_fix['coverage_end'], 4),
                            r_fix['zombie_periods'],
                            round(r_anc['coverage_end'], 4),
                            r_anc['zombie_periods'],
                            round(r_anc['minC'], 4),
                            round(r_anc['Urem_end'], 4)])
        say('  gA=%.2f  固定: cov=%.3f zom=%d  |  锚定: cov=%.3f zom=%d '
            'minC=%.3f Urem=%.3f'
            % (g, r_fix['coverage_end'], r_fix['zombie_periods'],
               r_anc['coverage_end'], r_anc['zombie_periods'],
               r_anc['minC'], r_anc['Urem_end']))

    # ---- 3b. 退出：sCap 收缩的失业代价 ----
    say('')
    say('=' * 100)
    say('D2-3b 退出政策：sCap 收缩的失业与社会门代价（gA=.10）')
    say('-' * 100)
    exit_rows = []
    say('  %-8s %-8s %-9s %-9s %-9s %-9s'
        % ('sCap', 'ES_end', 'EW_end', 'Urem_end', 'stressPk', 'zom_per'))
    for sc in [0.0, 0.03, 0.06, 0.09, 0.12]:
        p, r = run(0.10, sCap=sc)
        exit_rows.append([sc, round(r['ES'][-1], 4), round(r['EW'][-1], 4),
                          round(r['Urem_end'], 4), round(r['stress_peak'], 4),
                          r['zombie_periods']])
        say('  %-8.2f %-8.3f %-9.3f %-9.3f %-9.3f %-9d'
            % (sc, r['ES'][-1], r['EW'][-1], r['Urem_end'],
               r['stress_peak'], r['zombie_periods']))

    # ---- 落盘 ----
    def dump(name, header, rows):
        with open(os.path.join(OUTPUTS, name), 'w', newline='',
                  encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    dump('d2_critical.csv',
         ['gA', 'w_real_crit', 'cross_t', 'w_at_cross',
          'cov_best_end', 'zombie_periods'], crit_rows)
    dump('d2_hard_soft.csv',
         ['gA', 'softRatio', 'minC', 'zombie_periods', 'H_gdp',
          'soft_dep_end', 'debtR'], hard_rows)
    dump('d2_anchor.csv',
         ['gA', 'fixed_cov', 'fixed_zom', 'anchor_cov', 'anchor_zom',
          'anchor_minC', 'anchor_Urem'], anchor_rows)
    dump('d2_exit.csv',
         ['sCap', 'ES_end', 'EW_end', 'Urem_end', 'stress_peak',
          'zombie_periods'], exit_rows)
    with open(os.path.join(OUTPUTS, 'd2_summary.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log))
    say('')
    say('结果已写入 %s' % OUTPUTS)
    print('\nDONE')


if __name__ == '__main__':
    main()
