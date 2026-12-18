# -*- coding: utf-8 -*-
"""Refinements that match the model's non-linear curve: non-high-income sample,
constrained-tail test, and quadratic interaction."""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

EMP = os.path.abspath(os.path.dirname(__file__))
OUT = os.path.join(EMP, 'results')

df = pd.read_csv(os.path.join(EMP, 'panel.csv'))
df = df[df['iso3'].str.len() == 3].copy()
df['log_gdp_pc'] = np.log(df['gdp_pc'])
cls = json.load(open(os.path.abspath(os.path.join(
    EMP, 'raw',
    'wb_country_classification.json'))))[1]
income = {c['id']: c['incomeLevel']['value'] for c in cls if c.get('incomeLevel')}
df['income'] = df['iso3'].map(income)
df = df.sort_values(['iso3', 'year'])
for c in ['pse_share', 'tax', 'unemp', 'debt', 'log_gdp_pc', 'trade']:
    df[c + '_lag'] = df.groupby('iso3')[c].shift(1)
df['du'] = df['unemp'] - df['unemp_lag']

rec = df[(df['growth'] < 0) & df['pse_share_lag'].notna()
         & df['tax_lag'].notna() & df['du'].notna()
         & (df['pse_share'] < 60)].dropna(
         subset=['log_gdp_pc_lag', 'trade_lag']).reset_index(drop=True)
rec['PSE'] = rec['pse_share_lag'] - rec['pse_share_lag'].mean()
rec['F'] = rec['tax_lag'] - rec['tax_lag'].mean()
rec['F2'] = rec['F'] ** 2
nonhi = rec[rec['income'] != 'High income'].reset_index(drop=True)

# constrained tail: bottom quartile of tax capacity
cut = rec['tax_lag'].quantile(0.25)
rec['lowcap'] = (rec['tax_lag'] <= cut).astype(int)

specs = {
    'non-high-income': 'du ~ PSE * F + log_gdp_pc_lag + trade_lag + C(year)',
    'quadratic': 'du ~ PSE * (F + F2) + log_gdp_pc_lag + trade_lag + C(year)',
    'tail test': 'du ~ PSE * lowcap + log_gdp_pc_lag + trade_lag + C(year)',
}
out = []
for label, f in specs.items():
    frame = nonhi if label == 'non-high-income' else rec
    m = smf.ols(f, data=frame).fit(cov_type='cluster',
                                   cov_kwds={'groups': frame['iso3']})
    for k in m.params.index:
        if k.startswith('PSE') or k == 'lowcap':
            out.append({'spec': label, 'term': k,
                        'coef': round(m.params[k], 4),
                        'p': round(m.pvalues[k], 4)})

# simple group means: PSE-unemployment correlation in low vs high capacity
low = rec[rec['lowcap'] == 1]
high = rec[rec['lowcap'] == 0]
corr = {'lowcap_corr': round(low['du'].corr(low['PSE']), 3),
        'highcap_corr': round(high['du'].corr(high['PSE']), 3),
        'lowcap_n': len(low), 'highcap_n': len(high),
        'nonhi_n': len(nonhi)}

res = pd.DataFrame(out)
res.to_csv(os.path.join(OUT, 'refinements.csv'), index=False)
json.dump(corr, open(os.path.join(OUT, 'refinements_summary.json'), 'w'), indent=2)
print(res.to_string(index=False))
print('\n', corr)
