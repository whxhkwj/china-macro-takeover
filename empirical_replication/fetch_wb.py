# -*- coding: utf-8 -*-
"""Fetch World Bank WDI annual indicators (2000-2024), keeping real countries."""
import json
import os
import urllib.request
import urllib.parse

RAW = os.path.abspath(os.path.join(os.path.dirname(__file__), 'raw'))
DATES = '2000:2024'
INDICATORS = {
    'tax_gdp': 'GC.TAX.TOTL.GD.ZS',       # tax revenue / GDP
    'gdp_pc': 'NY.GDP.PCAP.KD',           # GDP per capita, constant
    'gdp_growth': 'NY.GDP.MKTP.KD.ZG',    # real GDP growth
    'trade': 'NE.TRD.GNFS.ZS',            # trade openness
    'pop': 'SP.POP.TOTL',                 # population
}


def get_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode('utf-8'))


def main():
    cls = get_json(
        'https://api.worldbank.org/v2/country?format=json&per_page=400')
    real3 = {c['id'] for c in cls[1]
             if c.get('region', {}).get('value') != 'Aggregates'}
    iso2to3 = {c['iso2Code']: c['id'] for c in cls[1]}
    json.dump(iso2to3, open(os.path.join(RAW, 'iso2to3.json'), 'w'))
    json.dump(sorted(real3), open(os.path.join(RAW, 'real_iso3.json'), 'w'))

    for name, ind in INDICATORS.items():
        q = urllib.parse.urlencode({'format': 'json', 'per_page': 20000,
                                    'date': DATES})
        url = ('https://api.worldbank.org/v2/country/all/indicator/%s?%s'
               % (ind, q))
        _, records = get_json(url)
        clean = []
        for r in records:
            iso3 = r.get('countryiso3code')
            if iso3 in real3 and r['value'] is not None:
                clean.append({'iso3': iso3, 'year': int(r['date']),
                              'value': r['value']})
        json.dump(clean, open(os.path.join(RAW, name + '.json'), 'w'))
        print('%-10s %6d records, countries %3d'
              % (name, len(clean), len(set(r['iso3'] for r in clean))))


if __name__ == '__main__':
    main()
