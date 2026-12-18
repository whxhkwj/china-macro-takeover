# CE restructuring replication

Scripts and derived tables for the restructuring analyses reported in the
Computational Economics submission (E1/E2 critical speeds and feasibility grid,
E3--E5 gate sensitivity, gamma grid, and the fiscal-corner sweep). All scripts
use paths relative to this repository and write to `ce_replication/results/`.

Run from the repository root:

```
python ce_replication/e1_e2_analysis.py
python ce_replication/e3_e5_analysis.py
python ce_replication/fiscal_corner_check.py
python ce_replication/make_corner_relevance_figure.py
```

`make_corner_relevance_figure.py` reads
`ce_replication/results/fiscal_corner_sweep.csv` and writes
`outputs/fig6_corner_relevance.png` and `.pdf`.

Outputs in `results/`:

- `e1_critical_speeds.csv`, `e1_critical_speeds_wide.csv`, `e1_e2_metadata.json`
- `e2_feasibility_grid_long.csv`, `e2_feasibility_grid_wide.csv`
- `e3_gate_sensitivity.csv`, `e4_gamma_grid.csv`, `e5_comparison.csv`
- `fiscal_corner_sweep.csv`, `feasibility_cells_positive_space.csv`

`e3_gate_sensitivity.csv` also contains horizon checks (`T=60,80,100`) and an
auxiliary `early_window=5` grid. Supplementary Table S1 and the main-text range
use only `early_window=10,15`; the reported 29 feasible cells and 1.3 percent
minimum advantage refer to that filter, not to the auxiliary `h=5` rows.

`python rerun_all.py` from the repository root runs these four scripts together
with the model, AI-levy, empirical, and figure pipelines.
