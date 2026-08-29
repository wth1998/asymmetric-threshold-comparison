#!/usr/bin/env python
import argparse, pathlib, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.config import SENSITIVITY_IRS, MAIN_THRESHOLD_GRID, EXPANDED_THRESHOLD_GRID
from atc.simulation import SimulationScenario, run_scenario, summarize_replicates

p = argparse.ArgumentParser()
p.add_argument("--reps", type=int, default=500)
p.add_argument("--output-dir", default="results/generated/sensitivity")
a = p.parse_args()
outdir = ROOT / a.output_dir
outdir.mkdir(parents=True, exist_ok=True)

# Score-structure sensitivity: n=5000, Delta AUC=0.
rows = []
for structure in ["equal_variance_normal", "heteroscedastic_normal", "beta_copula"]:
    for ir in SENSITIVITY_IRS:
        sc = SimulationScenario(n=5000, ir=ir, delta_auc=0.0, score_structure=structure)
        df = run_scenario(sc, reps=a.reps)
        rows.append({"analysis": "score_structure", "level": structure, "metric": "f1",
                     "objective": "composite", "ir": ir, **summarize_replicates(df)})
pd.DataFrame(rows).to_csv(outdir / "score_structure.csv", index=False)

# Threshold-objective sensitivity for F1, plus G-Mean evaluated at G-Mean-selected thresholds.
rows = []
for objective in ["composite", "f1", "gmean"]:
    for ir in SENSITIVITY_IRS:
        sc = SimulationScenario(n=5000, ir=ir, delta_auc=0.0, objective=objective, metric="f1")
        df = run_scenario(sc, reps=a.reps)
        rows.append({"analysis": "threshold_objective", "level": objective, "metric": "f1",
                     "objective": objective, "ir": ir, **summarize_replicates(df)})
for ir in SENSITIVITY_IRS:
    sc = SimulationScenario(n=5000, ir=ir, delta_auc=0.0, objective="gmean", metric="gmean")
    df = run_scenario(sc, reps=a.reps)
    rows.append({"analysis": "evaluation_metric", "level": "gmean", "metric": "gmean",
                 "objective": "gmean", "ir": ir, **summarize_replicates(df)})
pd.DataFrame(rows).to_csv(outdir / "threshold_objective.csv", index=False)

# Threshold-search boundary check at IR=20, Delta AUC=0.
rows = []
for n in [1500, 5000]:
    sc = SimulationScenario(n=n, ir=20, delta_auc=0.0)
    d1 = run_scenario(sc, reps=a.reps, grid=MAIN_THRESHOLD_GRID)
    d2 = run_scenario(sc, reps=a.reps, grid=EXPANDED_THRESHOLD_GRID)
    rows.append({
        "n": n,
        "ir": 20,
        "delta_auc": 0.0,
        "boundary_hit_rate_tau_b_main": (d1.tau_b == MAIN_THRESHOLD_GRID.min()).mean(),
        "mean_i_main": d1.i_m.mean(),
        "mean_i_expanded": d2.i_m.mean(),
        "difference": d2.i_m.mean() - d1.i_m.mean(),
    })
pd.DataFrame(rows).to_csv(outdir / "boundary_check.csv", index=False)
print(f"Wrote sensitivity outputs to {outdir}")
