# -*- coding: utf-8 -*-
"""Fetch ILOSTAT annual panels (SDMX CSV via Accept header) and trim to the
total (SEX_T), 15+ working-age aggregate used in the paper."""
import csv
import io
import os
import urllib.request

BASE = 'https://sdmx.ilo.org/rest/data/ILO,{df},1.0/all'
RAW = os.path.abspath(os.path.join(os.path.dirname(__file__), 'raw'))
START, END = '2000', '2024'

DATASETS = {
    'pse_count': 'DF_EMP_PUBL_SEX_AGE_NB',      # public sector employment, NB
    'emp_count': 'DF_EMP_2EMP_SEX_AGE_NB',      # total employment, modelled
    'unemp_rate': 'DF_UNE_DEAP_SEX_AGE_RT',     # unemployment rate
    'emp_pop': 'DF_EMP_2WAP_SEX_AGE_RT',        # employment-to-population
}

# age codes that mean "15 and over" aggregate
AGE_15 = {'AGE_AGGREGATE_YGE15', 'AGE_YTHADULT_YGE15'}


def fetch(df):
    url = BASE.format(df=df) + '?startPeriod=%s&endPeriod=%s' % (START, END)
    req = urllib.request.Request(url, headers={
        'Accept': 'text/csv', 'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return io.StringIO(r.read().decode('utf-8'))


def main():
    for name, df in DATASETS.items():
        stream = fetch(df)
        kept, n_in = [], 0
        for r in csv.DictReader(stream):
            n_in += 1
            if r.get('SEX') == 'SEX_T' and r.get('AGE') in AGE_15:
                kept.append(r)
        out = os.path.join(RAW, name + '.csv')
        fields = ['REF_AREA', 'TIME_PERIOD', 'OBS_VALUE', 'OBS_STATUS',
                  'UNIT_MEASURE', 'UNIT_MULT', 'SOURCE']
        with open(out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(kept)
        countries = sorted(set(r['REF_AREA'] for r in kept))
        print('%-11s rows %6d -> %5d kept, countries %3d, years %s-%s'
              % (name, n_in, len(kept), len(countries),
                 min(r['TIME_PERIOD'] for r in kept),
                 max(r['TIME_PERIOD'] for r in kept)))


if __name__ == '__main__':
    main()
