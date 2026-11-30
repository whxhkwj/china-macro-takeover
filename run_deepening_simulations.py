# -*- coding: utf-8 -*-
"""
D1+D2 大量仿真：临界门槛、二维相图、僵尸临界时点、蒙特卡洛
=========================================================
只读加载 china_macro_model，不重写引擎。全部结果落 outputs/deep_*，逐例可复跑。

E1 临界 gA*（bisection）：simple/experience × 固定/内生 × softRatio。
E2 二维相图：gA × softRatio、gA × chi_zom、gA × dCap（smooth/crash + 僵尸锁定）。
E3 僵尸临界时点 t_zom 随 gA、wS、chi_floor。
E4 蒙特卡洛：经验/锚定区间随机抽样，gA*、t_zom、chi_end、coverage_end 分布。
E5 财政受限情景的失业峰值扫描。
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
    kw.setdefault('chi_endog', True)
    return m.ChinaParams(tau=0.15, gA=gA, **kw)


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


def t_zom(p, r):
    wcrit = p.wS / (1.0 - p.chi_floor)
    below = r['w_real'] < wcrit
    return int(np.argmax(below)) if np.any(below) else None


def dump(name, header, rows):
    with open(os.path.join(OUTPUTS, name), 'w', newline='',
              encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def e1():
    print('E1 临界 gA* ...')
    rows = []
    configs = [
        ('fixed_simple', dict(chi_endog=False, chi_model='simple')),
        ('endog_simple', dict(chi_endog=True, chi_model='simple')),
        ('endog_experience', dict(chi_endog=True, chi_model='experience')),
        ('experience_hard', dict(chi_endog=True, chi_model='experience',
                                 softRatio=0.0)),
        ('experience_anchor', dict(chi_endog=True, chi_model='experience',
                                   wS_anchor=True)),
    ]
    out = {}
    for name, kw in configs:
        g = critical_gA(**kw)
        out[name] = round(g, 4)
        rows.append([name, round(g, 4)])
        print('  %-20s gA*=%.4f' % (name, g))
    dump('deep_e1_critical.csv', ['config', 'gA_star'], rows)
    return out


def grid2(xname, xs, gAs, **base):
    """二维网格：每点记录 smooth(1/0)、僵尸末期、coverage_end、minC。"""
    data = []
    for x in xs:
        row = []
        for g in gAs:
            kw = dict(base); kw[xname] = x
            _, r = sim(g, **kw)
            row.append((1 if is_smooth(r) else 0,
                        r['zombie_end'], round(r['coverage_end'], 3),
                        round(r['minC'], 3)))
        data.append(row)
    return data


def e2():
    print('E2 二维相图 ...')
    gAs = np.round(np.arange(0.05, 0.17, 0.01), 3)
    grids = {
        'softRatio': [0.0, 0.1, 0.25, 0.5, 0.75],
        'chi_zom': [0.0, 0.04, 0.08, 0.15],
        'dCap': [0.69, 0.70, 0.71, 0.73],
    }
    flat = {}
    for xname, xs in grids.items():
        data = grid2(xname, list(xs), list(gAs), chi_model='experience')
        # 落 CSV：每行一个 x，列为各 gA 的 smooth 标记
        rows = []
        for i, x in enumerate(xs):
            rows.append([x] + [data[i][j][0] for j in range(len(gAs))]
                        + [data[i][j][2] for j in range(len(gAs))])
        hdr = ([xname] + ['smooth_g%s' % g for g in gAs]
               + ['cov_g%s' % g for g in gAs])
        dump('deep_e2_%s.csv' % xname, hdr, rows)
        flat[xname] = {'xs': list(xs), 'gAs': list(gAs), 'data': data}
        print('  %s grid %dx%d done' % (xname, len(xs), len(gAs)))
    return flat


def e3():
    print('E3 僵尸临界时点 ...')
    rows = []
    for g in [0.03, 0.05, 0.08, 0.10, 0.12, 0.14]:
        p, r = sim(g, chi_model='experience')
        tz = t_zom(p, r)
        rows.append([g, tz, r['soft_sat_first'], r['zombie_periods'],
                     round(r['coverage_end'], 3)])
        print('  gA=%.2f t_zom=%s soft_sat=%s zom_per=%d'
              % (g, tz, r['soft_sat_first'], r['zombie_periods']))
    dump('deep_e3_tzom.csv',
         ['gA', 't_zom', 'soft_sat_t', 'zombie_periods', 'cov_end'], rows)
    return rows


def e4(n=400):
    print('E4 蒙特卡洛 n=%d ...' % n)
    rng = np.random.default_rng(20261118)
    gstars, tzoms, chi_ends, cov_ends = [], [], [], []
    for _ in range(n):
        kw = dict(
            chi_model='experience',
            i_soft=rng.uniform(0.027, 0.047),
            land0=rng.uniform(0.036, 0.076),
            sCap=rng.uniform(0.07, 0.15),
            softRatio=rng.uniform(0.0, 0.75),
            chi_learn=rng.uniform(0.06, 0.16),
            chi_zom=rng.uniform(0.04, 0.14),
            chi_floor=rng.uniform(0.06, 0.14),
        )
        g = critical_gA(**kw)
        p, r = sim(g, **kw)
        gstars.append(g); tzoms.append(t_zom(p, r))
        chi_ends.append(r['chi_S_end']); cov_ends.append(r['coverage_end'])
    tz_arr = np.array([t if t is not None else -1 for t in tzoms])
    res = {
        'n': n,
        'gA_star': _stats(gstars),
        't_zom': _stats(tz_arr[tz_arr >= 0]),
        'chi_end': _stats(chi_ends),
        'cov_end': _stats(cov_ends),
    }
    with open(os.path.join(OUTPUTS, 'deep_e4_montecarlo.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    # 原始样本
    dump('deep_e4_samples.csv', ['gA_star', 't_zom', 'chi_end', 'cov_end'],
         list(zip(gstars, tzoms, chi_ends, cov_ends)))
    print('  gA* mean=%.4f [%.4f,%.4f]'
          % (res['gA_star']['mean'], res['gA_star']['p05'],
             res['gA_star']['p95']))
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


def e5():
    print('E5 财政受限失业峰值 ...')
    rows = []
    for dcap in [0.685, 0.69, 0.70, 0.73]:
        for land0 in [0.0, 0.02, 0.036]:
            p, r = sim(0.10, chi_model='experience', dCap=dcap,
                       land0=land0, hCap=0.005)
            rows.append([dcap, land0, round(float(np.max(r['Urem'])), 4),
                         round(r['stress_peak'], 4), round(r['minC'], 4),
                         round(r['EW'][np.argmax(r['Urem'])], 4)])
    dump('deep_e5_constrained.csv',
         ['dCap', 'land0', 'Urem_peak', 'stress_peak', 'minC', 'EW_at_peak'],
         rows)
    print('  max Urem peak=%.3f' % max(row[2] for row in rows))
    return rows


def main():
    res = {}
    res['e1'] = e1()
    res['e2'] = 'grids saved'
    e2()
    res['e3'] = 'saved'
    e3()
    res['e4'] = e4()
    res['e5'] = 'saved'
    e5()
    with open(os.path.join(OUTPUTS, 'deep_run_summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=str)
    print('\nALL SIMULATIONS DONE -> %s' % OUTPUTS)


if __name__ == '__main__':
    main()
