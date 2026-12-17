# -*- coding: utf-8 -*-
"""
D3 深化仿真：公共就业挤出、工赈污名与锁定
==========================================
只读加载 china_macro_model，不重写引擎。全部结果落 outputs/d3_*，逐例可复跑。

F1 临界 gA* 对照：基准 / 单独挤出 / 单独污名 / 联合（bisection 18 次）。
F2 二维相图：crowd_elasticity × stigma_rate，记录 gA*、净就业比率、smooth。
F3 净就业路径：gA=.10 下 EP/crowd_out/net_EP/wf_spell 的时间路径。
F4 蒙特卡洛：声明区间随机抽样，gA* 分布与净就业比率。
净就业比率按定义为 1-crowd_elasticity；蒙特卡洛检验的是门槛稳健性，
不是把恒等式当作独立实证发现。

参数口径：挤出系数采用声明区间 0--0.30，污名速率取 0.5/1.0/2.0，
均为简约式情景参数而非结构估计；不对未核实文献赋予具体数值。第三阶段概念继续冻结。
"""
import os
import csv
import json
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm', os.path.join(HERE, 'china_macro_model.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
OUTPUTS = m.OUTPUTS
FLOOR = 0.30
RNG = np.random.default_rng(20261118)


def make_p(gA, **kw):
    return m.ChinaParams(tau=0.15, gA=gA, chi_endog=True,
                         chi_model='experience', **kw)


def sim(gA, **kw):
    p = make_p(gA, **kw)
    return p, m.simulate_china(p)


def is_smooth(r):
    return float(np.min(r['C'][1:])) >= FLOOR and r['outcome'] == 'smooth'


def critical_gA(**kw):
    lo, hi = 0.005, 0.25
    for _ in range(18):
        mid = (lo + hi) / 2
        _, r = sim(mid, **kw)
        if is_smooth(r):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def dump(name, header, rows):
    with open(os.path.join(OUTPUTS, name), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def f1():
    print('F1 临界 gA* 对照 ...')
    configs = [
        ('baseline', dict()),
        ('crowd_0.15', dict(crowd_elasticity=0.15)),
        ('crowd_0.30', dict(crowd_elasticity=0.30)),
        ('stigma_0.5', dict(stigma_rate=0.5)),
        ('stigma_1.0', dict(stigma_rate=1.0)),
        ('stigma_2.0', dict(stigma_rate=2.0)),
        ('crowd0.15_stigma1', dict(crowd_elasticity=0.15, stigma_rate=1.0)),
        ('crowd0.30_stigma2', dict(crowd_elasticity=0.30, stigma_rate=2.0)),
    ]
    base = critical_gA()
    rows = []
    for name, kw in configs:
        g = critical_gA(**kw)
        shift = (g - base) / base * 100.0
        rows.append([name, round(g, 4), round(shift, 2)])
        print('  %-20s gA*=%.4f  shift=%+.2f%%' % (name, g, shift))
    dump('d3_f1_critical.csv', ['config', 'gA_star', 'shift_pct'], rows)
    return base


def f2():
    print('F2 二维相图 crowd × stigma ...')
    crowds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    stigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    gmat = np.zeros((len(crowds), len(stigmas)))
    nmat = np.zeros((len(crowds), len(stigmas)))
    smat = np.zeros((len(crowds), len(stigmas)), dtype=int)
    for i, cr in enumerate(crowds):
        for j, st in enumerate(stigmas):
            g = critical_gA(crowd_elasticity=cr, stigma_rate=st)
            gmat[i, j] = g
            # 固定 gA=.10 评估净就业与结局
            _, r = sim(0.10, crowd_elasticity=cr, stigma_rate=st)
            nmat[i, j] = r['net_employment_ratio']
            smat[i, j] = 1 if is_smooth(r) else 0
        print('  crowd=%.2f row done' % cr)
    rows = []
    for i, cr in enumerate(crowds):
        rows.append([cr] + [round(gmat[i, j], 4) for j in range(len(stigmas))])
    dump('d3_f2_gstar.csv', ['crowd'] + ['stg%s' % s for s in stigmas], rows)
    rows = []
    for i, cr in enumerate(crowds):
        rows.append([cr] + [round(nmat[i, j], 3) for j in range(len(stigmas))])
    dump('d3_f2_netratio.csv', ['crowd'] + ['stg%s' % s for s in stigmas],
         rows)
    np.save(os.path.join(OUTPUTS, 'd3_f2_gstar.npy'), gmat)
    np.save(os.path.join(OUTPUTS, 'd3_f2_netratio.npy'), nmat)
    return crowds, stigmas, gmat, nmat


def f3():
    print('F3 净就业路径 ...')
    scenarios = [
        ('crowd0', dict(crowd_elasticity=0.0)),
        ('crowd015', dict(crowd_elasticity=0.15)),
        ('crowd030', dict(crowd_elasticity=0.30)),
    ]
    paths = {}
    rows = []
    for name, kw in scenarios:
        _, r = sim(0.10, **kw)
        paths[name] = dict(EP=r['EP'], crowd_out=r['crowd_out'],
                           net_EP=r['net_EP'], wf_spell=r['wf_spell'],
                           EW=r['EW'], Urem=r['Urem'])
        rows.append([name, round(r['net_EP_end'], 4),
                     round(r['crowd_out_end'], 4),
                     round(r['wf_spell_peak'], 4),
                     round(float(np.sum(r['net_EP'][1:])), 2)])
    dump('d3_f3_summary.csv',
         ['scenario', 'netEP_end', 'crowd_end', 'wfspell_peak', 'netEP_cum'],
         rows)
    np.savez(os.path.join(OUTPUTS, 'd3_f3_paths.npz'),
             **{k + '_' + f: v for k, d in paths.items() for f, v in d.items()})
    print('  net_EP_end: crowd0=%.3f crowd015=%.3f crowd030=%.3f'
          % (paths['crowd0']['net_EP'][-1],
             paths['crowd015']['net_EP'][-1],
             paths['crowd030']['net_EP'][-1]))
    return paths


def f4(n=400):
    print('F4 蒙特卡洛 n=%d ...' % n)
    rng = np.random.default_rng(20261118)
    gstars, netratios, crowds, stigmas, decays = [], [], [], [], []
    for _ in range(n):
        cr = rng.uniform(0.0, 0.30)
        st = rng.uniform(0.0, 2.0)
        sd = rng.uniform(0.6, 0.9)
        kw = dict(crowd_elasticity=cr, stigma_rate=st, spell_decay=sd)
        g = critical_gA(**kw)
        _, r = sim(0.10, **kw)
        gstars.append(g); netratios.append(r['net_employment_ratio'])
        crowds.append(cr); stigmas.append(st); decays.append(sd)
    gstars = np.array(gstars); netratios = np.array(netratios)
    # The MC uses the China fiscal configuration. The relevant workfare
    # comparator is 0.1402; 0.0965 is the separate zero-fiscal-space corner.
    china_workfare_gA = 0.1402
    zero_space_workfare_gA = 0.0965
    prob_above_china = round(float(np.mean(gstars > china_workfare_gA)), 4)
    res = {
        'n': n,
        'gA_star': _stats(gstars),
        'net_employment_ratio': _stats(netratios),
        'prob_net_ratio_above_0_5': round(float(np.mean(netratios > 0.5)), 4),
        'workfare_comparator_gA': china_workfare_gA,
        'prob_gA_above_workfare': prob_above_china,
        'prob_gA_above_china_workfare': prob_above_china,
        'prob_gA_above_zero_space_workfare': round(
            float(np.mean(gstars > zero_space_workfare_gA)), 4),
    }
    with open(os.path.join(OUTPUTS, 'd3_f4_montecarlo.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    dump('d3_f4_samples.csv',
         ['crowd', 'stigma', 'spell_decay', 'gA_star', 'net_ratio'],
         [[round(crowds[i], 4), round(stigmas[i], 4), round(decays[i], 4),
           round(gstars[i], 4), round(netratios[i], 4)]
          for i in range(n)])
    print('  gA* mean=%.4f [%.4f,%.4f]'
          % (res['gA_star']['mean'], res['gA_star']['p05'],
             res['gA_star']['p95']))
    print('  P(net ratio>0.5)=%.3f  P(gA*>workfare)=%.3f'
          % (res['prob_net_ratio_above_0_5'], res['prob_gA_above_workfare']))
    return res


def _stats(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=round(float(np.mean(x)), 4),
                sd=round(float(np.std(x)), 4),
                p05=round(float(np.percentile(x, 5)), 4),
                p50=round(float(np.percentile(x, 50)), 4),
                p95=round(float(np.percentile(x, 95)), 4),
                min=round(float(np.min(x)), 4),
                max=round(float(np.max(x)), 4))


def main():
    base = f1()
    f2()
    f3()
    f4()
    print('\nD3 SIMULATIONS DONE -> %s' % OUTPUTS)


if __name__ == '__main__':
    main()
