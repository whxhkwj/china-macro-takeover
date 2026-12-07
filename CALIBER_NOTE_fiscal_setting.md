# Caliber note: the four regimes in critical_gA.json are not at the same fiscal setting

`outputs/critical_gA.json` reports critical displacement speeds for four regimes:

| Regime | Closure used | g_A* |
|---|---|---|
| none, transfer | engine, balanced budget (current tax only; no borrowing, no land revenue) | <= 0.005 |
| workfare | engine, balanced budget (current tax only; no borrowing, no land revenue) | 0.0965 |
| china (reservoir + soft credit) | China fiscal gate (land revenue 0.036, debt ceiling 0.73, initial debt 0.685) | 0.1442 |

The first three rows have zero fiscal space. The fourth does not. The ratio
0.1442 / 0.0965 = 1.49 therefore mixes two fiscal settings and must not be read
as the reservoir's advantage.

## Same-setting comparison (capital tax 0.15, fixed productivity discount 0.30)

All rows below use the China fiscal gate.

| Regime | g_A* |
|---|---|
| workfare only (sCap = 0) | 0.1402 |
| non-producing container | 0.1400 |
| producing reservoir | 0.1440 |
| reservoir + soft credit | 0.1442 |

Reservoir gain at this setting: 2.7 percent.

With no borrowing capacity and no land revenue, the same comparison is
0.0965 (workfare) against 0.1408 (producing reservoir), a gain of 46 percent.
That case is a limiting case, not a calibration.

The `none` and `transfer` regimes cannot be run under the China fiscal gate
without changing the model: workfare is always active there and there is no
transfer channel. They are retained under the balanced-budget closure and are
not comparable with the reservoir rows.

Full grid: `../restructure_analysis/e1_critical_speeds.csv`.
