# -*- coding: utf-8 -*-
"""E1/E2 正式分析：统一口径下的临界速度主表与零空间可行性网格。

口径声明：
- 全部调用 china_macro_model.simulate_china，固定折价口径 chi_endog=False，tau=0.15。
- 临界速度 g*：[0, 0.30] 区间二分 20 次，取最后一个 outcome=='smooth' 的速度。
- 先做 31 点单调性检查，确认每个配置只有一次 smooth->crash 转换，否则报错。
- E1：三种财政空间 × 四种体制，共 12 格。
- E2：零空间（S1）下，自融资账单比例 chi_S0 × 蓄水池工资 wS 网格，硬预算 softRatio=0。
"""
import csv
import hashlib
import importlib.util
import json
import os
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CODE = os.path.join(ROOT, 'china_macro_model.py')
OUTDIR = os.path.join(HERE, 'results')
os.makedirs(OUTDIR, exist_ok=True)

spec = importlib.util.spec_from_file_location('m', CODE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

COMMON = dict(tau=0.15, chi_endog=False)

SPACES = {
    'S1_no_space': dict(land0=0.0, dCap=0.0, B_gov0=0.0),
    'S2_tight': dict(land0=0.01, dCap=0.70),
    'S3_baseline': dict(land0=0.036, dCap=0.73),
}
REGIMES = {
    'R1_workfare': dict(sCap=0.0),
    'R2_container': dict(sCap=0.12, softRatio=0.0, chi_S0=1.0),
    'R3_production_hard': dict(sCap=0.12, softRatio=0.0),
    'R4_full_soft': dict(sCap=0.12),
}


def run(g, space, regime):
    kw = dict(COMMON)
    kw.update(SPACES[space])
    kw.update(REGIMES[regime])
    kw['gA'] = g
    return m.simulate_china(m.ChinaParams(**kw))


def check_monotonic(space, regime):
    grid = np.linspace(0.0, 0.30, 31)
    flags = [run(float(g), space, regime)['outcome'] == 'smooth' for g in grid]
    transitions = sum(1 for i in range(1, len(flags)) if flags[i] != flags[i - 1])
    if transitions != 1 or not flags[0]:
        raise RuntimeError('non-monotonic: %s %s flags=%s' % (space, regime, flags))
    return transitions


def critical(space, regime, iters=20):
    check_monotonic(space, regime)
    lo, hi = 0.0, 0.30
    last_smooth = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        r = run(mid, space, regime)
        if r['outcome'] == 'smooth':
            lo = mid
            last_smooth = r
        else:
            hi = mid
    fail = run(hi, space, regime)
    return {
        'g_star': lo,
        'minC_at_gstar': last_smooth['minC'],
        'fail_speed': hi,
        'fail_crash_type': fail['crash_type'],
        'minC_at_fail': fail['minC'],
    }


# ---------------- E1 ----------------
e1_rows = []
for sname in SPACES:
    for rname in REGIMES:
        c = critical(sname, rname)
        row = {'space': sname, 'regime': rname}
        row.update(c)
        e1_rows.append(row)
        print('%-13s %-19s g*=%.6f minC=%.4f crash=%s'
              % (sname, rname, c['g_star'], c['minC_at_gstar'], c['fail_crash_type']))

with open(os.path.join(OUTDIR, 'e1_critical_speeds.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(e1_rows[0].keys()))
    w.writeheader()
    for r in e1_rows:
        w.writerow(r)

# 宽表（论文主表口径，4 位小数）
with open(os.path.join(OUTDIR, 'e1_critical_speeds_wide.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['space'] + list(REGIMES.keys()))
    for sname in SPACES:
        row = [sname]
        for rname in REGIMES:
            g = next(x['g_star'] for x in e1_rows if x['space'] == sname and x['regime'] == rname)
            row.append('%.4f' % g)
        w.writerow(row)

# ---------------- E2 ----------------
chi_grid = [round(x, 2) for x in np.arange(0.0, 1.01, 0.1)]
w_grid = [round(x, 2) for x in np.arange(0.60, 0.91, 0.05)]

e2_long = []
e2_wide = [['chi_S0 \\ wS'] + ['%.2f' % w for w in w_grid]]
for chi in chi_grid:
    wide_row = ['%.2f' % chi]
    for wv in w_grid:
        kw = dict(COMMON)
        kw.update(SPACES['S1_no_space'])
        kw.update(dict(sCap=0.12, softRatio=0.0, chi_S0=chi, wS=wv))
        # 先看 g=0 是否可行
        r0 = m.simulate_china(m.ChinaParams(**dict(kw, gA=0.0)))
        if r0['outcome'] != 'smooth':
            gstar, minc, crash = 0.0, r0['minC'], r0['crash_type']
        else:
            # 单调性检查 + 二分
            flags = []
            for g in np.linspace(0.0, 0.30, 31):
                rr = m.simulate_china(m.ChinaParams(**dict(kw, gA=float(g))))
                flags.append(rr['outcome'] == 'smooth')
            transitions = sum(1 for i in range(1, len(flags)) if flags[i] != flags[i - 1])
            if transitions != 1:
                raise RuntimeError('E2 non-monotonic chi=%s w=%s' % (chi, wv))
            lo, hi = 0.0, 0.30
            last = r0
            for _ in range(20):
                mid = (lo + hi) / 2
                rr = m.simulate_china(m.ChinaParams(**dict(kw, gA=mid)))
                if rr['outcome'] == 'smooth':
                    lo, last = mid, rr
                else:
                    hi = mid
            fail = m.simulate_china(m.ChinaParams(**dict(kw, gA=hi)))
            gstar, minc, crash = lo, last['minC'], fail['crash_type']
        e2_long.append({'chi_S0': chi, 'wS': wv, 'g_star': gstar,
                        'minC_at_gstar': minc, 'fail_crash_type': crash})
        wide_row.append('%.4f' % gstar)
    e2_wide.append(wide_row)

with open(os.path.join(OUTDIR, 'e2_feasibility_grid_long.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(e2_long[0].keys()))
    w.writeheader()
    w.writerows(e2_long)

with open(os.path.join(OUTDIR, 'e2_feasibility_grid_wide.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerows(e2_wide)

# ---------------- 元数据 ----------------
with open(CODE, 'rb') as f:
    code_hash = hashlib.sha256(f.read()).hexdigest()
meta = {
    'run_time': datetime.now().isoformat(timespec='seconds'),
    'code_file': os.path.relpath(CODE, ROOT),
    'code_sha256': code_hash,
    'common_settings': COMMON,
    'bisection_iters': 20,
    'search_range': [0.0, 0.30],
    'e1_cells': len(e1_rows),
    'e2_cells': len(e2_long),
}
with open(os.path.join(OUTDIR, 'e1_e2_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print('E1 cells=%d, E2 cells=%d, outputs in %s' % (len(e1_rows), len(e2_long), OUTDIR))
