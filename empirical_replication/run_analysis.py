# -*- coding: utf-8 -*-
"""Empirical tests of the substitutes hypothesis.

(1) Recession-event panel: unemployment response in negative-growth years.
(2) COVID-19 common-shock event study (cross-section, 2019->2020).
The model predicts public employment (PSE) blunts the labor-market hit, and
that this buffer weakens as fiscal capacity rises (PSE x F interaction offsets
the negative PSE effect).
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

EMP = os.path.abspath(os.path.dirname(__file__))
OUT = os.path.join(EMP, 'results')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(EMP, 'panel.csv'))
df = df[df['iso3'].str.len() == 3].copy()
df['log_gdp_pc'] = np.log(df['gdp_pc'])

# region map from the WB classification
cls = json.load(open(os.path.abspath(os.path.join(
    EMP, 'raw',
    'wb_country_classification.json'))))[1]
region = {c['id']: c['region']['value'] for c in cls if c.get('region')}
df['region'] = df['iso3'].map(region)

# lagged (pre-shock) values
df = df.sort_values(['iso3', 'year'])
for c in ['pse_share', 'tax', 'unemp', 'debt', 'log_gdp_pc', 'trade']:
    df[c + '_lag'] = df.groupby('iso3')[c].shift(1)
df['du'] = df['unemp'] - df['unemp_lag']

# ---------------------------------------------------------------------------
# 1. Recession-event panel (negative growth years)
rec = df[(df['growth'] < 0) & df['pse_share_lag'].notna()
         & df['tax_lag'].notna() & df['du'].notna()
         & (df['pse_share'] < 60)].copy()
rec = rec.dropna(subset=['log_gdp_pc_lag', 'trade_lag']).reset_index(drop=True)
# center for interaction interpretation
rec['PSE'] = rec['pse_share_lag'] - rec['pse_share_lag'].mean()
rec['F'] = rec['tax_lag'] - rec['tax_lag'].mean()

f1 = ('du ~ PSE * F + log_gdp_pc_lag + trade_lag + C(year)')
m1 = smf.ols(f1, data=rec).fit(cov_type='cluster',
                               cov_kwds={'groups': rec['iso3']})
f1b = f1 + ' + C(region)'
m1b = smf.ols(f1b, data=rec).fit(cov_type='cluster',
                                 cov_kwds={'groups': rec['iso3']})

# debt-based fiscal measure (high debt = constrained -> use headroom = -debt)
rec_d = rec[rec['debt_lag'].notna()].reset_index(drop=True).copy()
rec_d['H'] = -rec_d['debt_lag'] - (-rec_d['debt_lag']).mean()
m1d = smf.ols('du ~ PSE * H + log_gdp_pc_lag + trade_lag + C(year)',
              data=rec_d).fit(cov_type='cluster',
                              cov_kwds={'groups': rec_d['iso3']})

# ---------------------------------------------------------------------------
# 2. COVID event study (cross-section)
d19 = df[df['year'] == 2019].set_index('iso3')
d20 = df[df['year'] == 2020].set_index('iso3')
cov = pd.DataFrame({
    'du20': d20['unemp'] - d19['unemp'],
    'g20': d20['growth'],
    'pse': d19['pse_share'], 'tax': d19['tax'], 'debt': d19['debt'],
    'lgdp': d19['log_gdp_pc'], 'trade': d19['trade'],
}).dropna(subset=['du20', 'pse', 'tax', 'lgdp', 'trade'])
cov = cov[cov['pse'] < 60].reset_index()
cov['PSE'] = cov['pse'] - cov['pse'].mean()
cov['F'] = cov['tax'] - cov['tax'].mean()

m2 = smf.ols('du20 ~ PSE * F + lgdp + trade', data=cov).fit()
m2g = smf.ols('g20 ~ PSE * F + lgdp + trade', data=cov).fit()
cov['H'] = -cov['debt'] - (-cov['debt']).mean()
m2d = smf.ols('du20 ~ PSE * H + lgdp + trade',
              data=cov.dropna(subset=['H']).reset_index(drop=True)).fit()


def table():
    keep = ['PSE', 'F', 'H', 'PSE:F', 'PSE:H', 'Intercept']
    rows = []
    for label, m in [('Recession panel', m1), ('Recession + region', m1b),
                     ('Recession (debt)', m1d), ('COVID event', m2),
                     ('COVID (GDP outcome)', m2g), ('COVID (debt)', m2d)]:
        for k in keep:
            if k in m.params.index:
                rows.append({'model': label, 'term': k,
                             'coef': round(m.params[k], 4),
                             'se': round(m.bse[k], 4),
                             'p': round(m.pvalues[k], 4)})
    return pd.DataFrame(rows)


tbl = table()
tbl.to_csv(os.path.join(OUT, 'regression_table.csv'), index=False)

# marginal effect of PSE at low/mean/high fiscal capacity (recession panel)
b1, b3 = m1.params['PSE'], m1.params['PSE:F']
me = []
for q in [0.10, 0.50, 0.90]:
    fq = rec['tax_lag'].quantile(q) - rec['tax_lag'].mean()
    me.append({'tax_quantile': q, 'marginal_PSE_effect': round(b1 + b3 * fq, 4)})
pd.DataFrame(me).to_csv(os.path.join(OUT, 'marginal_effects.csv'), index=False)

summary = {
    'recession_events': int(len(rec)), 'recession_countries': int(rec['iso3'].nunique()),
    'covid_n': int(len(cov)),
    'm1_PSE': m1.params['PSE'], 'm1_PSE_p': m1.pvalues['PSE'],
    'm1_interaction': m1.params['PSE:F'], 'm1_interaction_p': m1.pvalues['PSE:F'],
    'm2_PSE': m2.params['PSE'], 'm2_PSE_p': m2.pvalues['PSE'],
    'm2_interaction': m2.params['PSE:F'], 'm2_interaction_p': m2.pvalues['PSE:F'],
}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=2)

print(tbl.to_string(index=False))
print('\nmarginal effects (recession panel):')
print(pd.DataFrame(me).to_string(index=False))
print('\nsample: recession events %d across %d countries; COVID n=%d'
      % (len(rec), rec['iso3'].nunique(), len(cov)))
