# -*- coding: utf-8 -*-
"""Merge ILO + IMF + WB into a country-year analysis panel."""
import csv
import json
import os

EMP = os.path.abspath(os.path.dirname(__file__))
RAW = os.path.join(EMP, 'raw')
OUT = os.path.join(EMP, 'panel.csv')


def load_ilo(name):
    d = {}
    for r in csv.DictReader(open(os.path.join(RAW, name + '.csv'))):
        y = r['TIME_PERIOD']
        if len(y) != 4 or not y.isdigit() or not r['OBS_VALUE']:
            continue
        d[(r['REF_AREA'], int(y))] = float(r['OBS_VALUE'])
    return d


def load_wb(name):
    return {(r['iso3'], r['year']): r['value']
            for r in json.load(open(os.path.join(RAW, name + '.json')))}


def main():
    pse = load_ilo('pse_count')          # thousands of persons
    emp = load_ilo('emp_count')          # thousands
    unemp = load_ilo('unemp_rate')       # percent
    epop = load_ilo('emp_pop')           # percent

    imf = json.load(open(os.path.abspath(os.path.join(
        EMP, 'raw',
        'imf_ggxwdg_ngdp_full.json'))))['values']['GGXWDG_NGDP']

    tax = load_wb('tax_gdp')
    gdp_pc = load_wb('gdp_pc')
    growth = load_wb('gdp_growth')
    trade = load_wb('trade')
    pop = load_wb('pop')

    keys = set(pse) | set(emp) | set(unemp)
    rows = []
    for (iso3, year) in sorted(keys):
        n_pse, n_emp = pse.get((iso3, year)), emp.get((iso3, year))
        share = 100 * n_pse / n_emp if (n_pse and n_emp) else None
        debt = imf.get(iso3, {}).get(str(year))
        rows.append({
            'iso3': iso3, 'year': year,
            'pse_share': share,                              # percent
            'unemp': unemp.get((iso3, year)),                # percent
            'epop': epop.get((iso3, year)),                  # percent
            'debt': debt,                                    # percent of GDP
            'tax': tax.get((iso3, year)),                    # percent of GDP
            'gdp_pc': gdp_pc.get((iso3, year)),
            'growth': growth.get((iso3, year)),
            'trade': trade.get((iso3, year)),
            'pop': pop.get((iso3, year)),
        })

    fields = list(rows[0].keys())
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def have(col):
        return sum(1 for r in rows if r[col] is not None)
    print('total rows %d, countries %d' % (len(rows),
          len(set(r['iso3'] for r in rows))))
    for c in ['pse_share', 'tax', 'debt', 'unemp', 'growth']:
        print('%-10s non-missing %5d' % (c, have(c)))
    joint = [r for r in rows if all(r[c] is not None
            for c in ['pse_share', 'tax', 'unemp'])]
    print('joint pse+tax+unemp rows %d, countries %d'
          % (len(joint), len(set(r['iso3'] for r in joint))))


if __name__ == '__main__':
    main()
