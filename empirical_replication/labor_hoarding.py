# -*- coding: utf-8 -*-
"""Direction 2 mechanism test: SOE labor hoarding. Public-corporation employment
should be less cyclical and less volatile than private employment."""
import csv
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

EMP = os.path.abspath(os.path.dirname(__file__))
RAW, RES = os.path.join(EMP, 'raw'), os.path.join(EMP, 'results')

# public-corporation and private employment (thousands)
ser = {'soe': {}, 'priv': {}}
for r in csv.DictReader(open(os.path.join(RAW, 'xpse_national_accounts.csv'))):
    if r['GOV'] == 'GOV_LVL_PUBCORP' and r['OBS_VALUE']:
        ser['soe'][(r['REF_AREA'], int(r['TIME_PERIOD']))] = float(r['OBS_VALUE'])
    if r['GOV'] == 'GOV_LVL_PRV' and r['OBS_VALUE']:
        ser['priv'][(r['REF_AREA'], int(r['TIME_PERIOD']))] = float(r['OBS_VALUE'])

gr = {(r['iso3'], r['year']): r['value']
      for r in json.load(open(os.path.join(RAW, 'gdp_growth.json')))}

records = []
for key in sorted(set(ser['soe']) & set(ser['priv'])):
    iso3, year = key
    records.append({'iso3': iso3, 'year': year,
                    'soe': ser['soe'][key], 'priv': ser['priv'][key],
                    'gdp_growth': gr.get(key)})
d = pd.DataFrame(records).sort_values(['iso3', 'year'])
for c in ['soe', 'priv']:
    d['dlog_' + c] = d.groupby('iso3')[c].transform(np.log).groupby(
        d['iso3']).diff()

long = pd.melt(d, id_vars=['iso3', 'year', 'gdp_growth'],
               value_vars=['dlog_soe', 'dlog_priv'],
               var_name='sector', value_name='emp_growth').dropna()
long['is_soe'] = (long['sector'] == 'dlog_soe').astype(int)

# cyclicality: interaction of GDP growth with SOE indicator
m = smf.ols('emp_growth ~ gdp_growth * is_soe + C(iso3)',
            data=long).fit(cov_type='cluster',
                           cov_kwds={'groups': long['iso3']})
# separate simple cyclicality coefficients
cyc = {}
for s, lab in [('dlog_priv', 'private'), ('dlog_soe', 'soe')]:
    mm = smf.ols('emp_growth ~ gdp_growth',
                 data=long[long['sector'] == s]).fit()
    cyc[lab] = round(mm.params['gdp_growth'], 4)

vol = long.groupby('sector')['emp_growth'].std().round(4)
res = {
    'cyclicality_private': cyc['private'], 'cyclicality_soe': cyc['soe'],
    'interaction_gdp_x_soe': round(m.params['gdp_growth:is_soe'], 4),
    'interaction_p': round(m.pvalues['gdp_growth:is_soe'], 4),
    'volatility_private': float(vol.get('dlog_priv')),
    'volatility_soe': float(vol.get('dlog_soe')),
    'n_obs': int(len(long)), 'n_countries': int(long['iso3'].nunique()),
}
json.dump(res, open(os.path.join(RES, 'labor_hoarding.json'), 'w'), indent=2)
print(json.dumps(res, indent=2))
print('\n', m.summary().tables[1].as_text()[:900])
