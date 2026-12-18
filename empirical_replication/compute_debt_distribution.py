# -*- coding: utf-8 -*-
"""Compute the non-high-income government-debt distribution used in CE Section 7.3.

Inputs (archived, no network access required):
  raw/imf_ggxwdg_ngdp_full.json
  raw/wb_country_classification.json

The paper reports Python ``statistics.quantiles`` cut points (the "exclusive"
convention). For transparency, the output also stores the common linear
(numpy/pandas type-7) quantiles. The sample filter excludes World Bank
aggregate regions (region.id == "NA") and high-income economies.
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "results"
YEAR = "2024"
DEBT_CEILING = 0.73


def linear_quantile(values, p):
    """Numpy/pandas default linear interpolation quantile."""
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    h = (len(xs) - 1) * p
    lo = int(h)
    hi = min(lo + 1, len(xs) - 1)
    frac = h - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def main():
    wb = json.loads((RAW / "wb_country_classification.json").read_text())[1]
    debt = json.loads(
        (RAW / "imf_ggxwdg_ngdp_full.json").read_text()
    )["values"]["GGXWDG_NGDP"]

    eligible = {
        c["id"]
        for c in wb
        if c.get("region", {}).get("id") != "NA"
        and c.get("incomeLevel", {}).get("id") != "HIC"
    }

    values = []
    for iso in sorted(eligible):
        series = debt.get(iso)
        if series and series.get(YEAR) is not None:
            values.append(float(series[YEAR]) / 100.0)

    values.sort()
    quartiles = statistics.quantiles(values, n=4)
    deciles = statistics.quantiles(values, n=10)
    count_ge_ceiling = sum(v >= DEBT_CEILING for v in values)

    result = {
        "year": int(YEAR),
        "sample": "World Bank non-high-income economies with IMF GGXWDG_NGDP observation",
        "sample_size": len(values),
        "quantile_method": "Python statistics.quantiles exclusive cut points",
        "p10": deciles[0],
        "p25": quartiles[0],
        "median": statistics.median(values),
        "p75": quartiles[2],
        "p90": deciles[8],
        "mean": statistics.mean(values),
        "debt_ceiling": DEBT_CEILING,
        "count_ge_debt_ceiling": count_ge_ceiling,
        "share_ge_debt_ceiling": count_ge_ceiling / len(values),
        "linear_quantiles_for_reference": {
            "method": "numpy/pandas linear interpolation",
            "p10": linear_quantile(values, 0.10),
            "p25": linear_quantile(values, 0.25),
            "median": linear_quantile(values, 0.50),
            "p75": linear_quantile(values, 0.75),
            "p90": linear_quantile(values, 0.90),
        },
    }

    OUT.mkdir(exist_ok=True)
    out_path = OUT / "debt_distribution.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
