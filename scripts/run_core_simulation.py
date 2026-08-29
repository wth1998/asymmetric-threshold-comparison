#!/usr/bin/env python
import argparse, pathlib, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.config import CORE_N, CORE_IRS, CORE_DELTA_AUCS
from atc.simulation import SimulationScenario, run_scenario, summarize_replicates

p = argparse.ArgumentParser()
p.add_argument("--reps", type=int, default=500)
p.add_argument("--output", default="results/generated/core_simulation.csv")
a = p.parse_args()
rows = []
for da in CORE_DELTA_AUCS:
    for ir in CORE_IRS:
        sc = SimulationScenario(n=CORE_N, ir=ir, delta_auc=da)
        df = run_scenario(sc, reps=a.reps)
        rows.append({"delta_auc": da, "ir": ir, "n": CORE_N, **summarize_replicates(df)})
out = pd.DataFrame(rows)
path = ROOT / a.output
path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(path, index=False)
print(out.to_string(index=False))
print(f"Wrote {path}")
