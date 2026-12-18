# -*- coding: utf-8 -*-
"""Upgraded design: SOE (public-corporation) employment share and debt headroom
(the direct analog of the model's dCap), with linear, quadratic and zero-headroom
corner specifications, for recession events and the COVID common shock."""
import csv
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

EMP = os.path.abspath(os.path.dirname(__file__))
RAW = os.path.join(EMP, 'raw')
RES = os.path.join(EMP, 'results')
os.makedirs(RES, exist_ok=True)
DREF = 0.70                       # EM debt reference (fraction of GDP)


def annual_csv(name):
    d = {}
    for r in csv.DictReader(open(os.path.join(RAW, name + '.csv'))):
        y = r['TIME_PERIOD']
        if len(y) == 4 and y.isdigit() and r['OBS_VALUE']:
            d[(r['REF_AREA'], int(y))] = float(r['OBS_VALUE'])
    return d


emp = annual_csv('emp_count')                 # thousands
unemp = annual_csv('unemp_rate')              # percent
# SOE (public corporation) employment, thousands
soe = {}
for r in csv.DictReader(open(os.path.join(RAW, 'xpse_national_accounts.csv'))):
    if r['GOV'] == 'GOV_LVL_PUBCORP' and r['OBS_VALUE']:
        soe[(r['REF_AREA'], int(r['TIME_PERIOD']))] = float(r['OBS_VALUE'])

imf = json.load(open(os.path.abspath(os.path.join(
    EMP, 'raw',
    'imf_ggxwdg_ngdp_full.json'))))['values']['GGXWDG_NGDP']


def wb(name):
    return {(r['iso3'], r['year']): r['value']
            for r in json.load(open(os.path.join(RAW, name + '.json')))}


gdp_pc, trade = wb('gdp_pc'), wb('trade')

rows = []
for (iso3, year), n_soe in soe.items():
    n_emp = emp.get((iso3, year))
    debt = imf.get(iso3, {}).get(str(year))
    if n_emp and debt is not None:
        debt_f = debt / 100.0
        rows.append({
            'iso3': iso3, 'year': year,
            'soe_share': 100 * n_soe / n_emp,
            'unemp': unemp.get((iso3, year)),
            'headroom': 100 * max(0.0, DREF - debt_f),   # percent points
            'no_headroom': int(debt_f >= DREF),
            'log_gdp': np.log(gdp_pc.get((iso3, year)))
            if gdp_pc.get((iso3, year)) else None,
            'trade': trade.get((iso3, year)),
        })
d = pd.DataFrame(rows)
d = d.sort_values(['iso3', 'year'])
d['unemp_lag'] = d.groupby('iso3')['unemp'].shift(1)
d['du'] = d['unemp'] - d['unemp_lag']
for c in ['soe_share', 'headroom', 'log_gdp', 'trade', 'no_headroom']:
    d[c + '_lag'] = d.groupby('iso3')[c].shift(1)
d['headroom_lag2'] = d['headroom_lag'] ** 2
d['growth'] = d['iso3'].map(lambda x: None)   # placeholder; growth read below
gr = wb('gdp_growth')
d['growth'] = [gr.get((a, y)) for a, y in zip(d['iso3'], d['year'])]

# center
d['SOE'] = d['soe_share_lag'] - d['soe_share_lag'].mean()
d['HR'] = d['headroom_lag'] - d['headroom_lag'].mean()
d['HR2'] = d['headroom_lag2'] - d['headroom_lag2'].mean()

rec = d[(d['growth'] < 0) & d['du'].notna() & d['SOE'].notna()
        & d['HR'].notna()].dropna(subset=['log_gdp_lag', 'trade_lag']
        ).reset_index(drop=True)

specs = {
    'linear': 'du ~ SOE * HR + log_gdp_lag + trade_lag + C(year)',
    'quadratic': 'du ~ SOE * (HR + HR2) + log_gdp_lag + trade_lag + C(year)',
    'corner': 'du ~ SOE * no_headroom_lag + log_gdp_lag + trade_lag + C(year)',
    'corner_contemporaneous': 'du ~ SOE * no_headroom + log_gdp_lag + trade_lag + C(year)',
}
out = []
models = {}
for label, f in specs.items():
    m = smf.ols(f, data=rec).fit(cov_type='cluster',
                                 cov_kwds={'groups': rec['iso3']})
    models[label] = m
    for k in m.params.index:
        if k.startswith('SOE') or k in ('no_headroom', 'no_headroom_lag'):
            out.append({'sample': 'recession', 'spec': label, 'term': k,
                        'coef': round(m.params[k], 4), 'p': round(m.pvalues[k], 4)})

# COVID cross-section
d19 = d[d['year'] == 2019].set_index('iso3')
d20 = d[d['year'] == 2020].set_index('iso3')
cov = pd.DataFrame({'du20': d20['unemp'] - d19['unemp'],
                    'soe': d19['soe_share'], 'hr': d19['headroom'],
                    'no_headroom': d19['no_headroom'],
                    'lgdp': d19['log_gdp'], 'trade': d19['trade']}
                   ).dropna(subset=['du20', 'soe', 'hr', 'lgdp', 'trade'])
cov['SOE'] = cov['soe'] - cov['soe'].mean()
cov['HR'] = cov['hr'] - cov['hr'].mean()
for label, f in {
        'linear': 'du20 ~ SOE * HR + lgdp + trade',
        'corner': 'du20 ~ SOE * no_headroom + lgdp + trade'}.items():
    m = smf.ols(f, data=cov).fit()
    for k in m.params.index:
        if k.startswith('SOE') or k in ('no_headroom', 'no_headroom_lag'):
            out.append({'sample': 'covid', 'spec': label, 'term': k,
                        'coef': round(m.params[k], 4), 'p': round(m.pvalues[k], 4)})

t = pd.DataFrame(out)
t.to_csv(os.path.join(RES, 'upgraded_regressions.csv'), index=False)
print(t.to_string(index=False))
print('\nrecession events %d across %d countries; COVID n=%d'
      % (len(rec), rec['iso3'].nunique(), len(cov)))
print('no-headroom share in recession sample (t-1): %.2f' % rec['no_headroom_lag'].mean())
