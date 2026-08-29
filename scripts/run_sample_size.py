#!/usr/bin/env python
import argparse, pathlib, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.config import SAMPLE_NS, SAMPLE_IRS, SAMPLE_DELTA_AUC
from atc.simulation import SimulationScenario, run_scenario, summarize_replicates

p = argparse.ArgumentParser()
p.add_argument("--reps", type=int, default=500)
p.add_argument("--output", default="results/generated/sample_size.csv")
a = p.parse_args()
rows = []
for ir in SAMPLE_IRS:
    for n in SAMPLE_NS:
        sc = SimulationScenario(n=n, ir=ir, delta_auc=SAMPLE_DELTA_AUC)
        df = run_scenario(sc, reps=a.reps)
        rows.append({"ir": ir, "n": n, "delta_auc": SAMPLE_DELTA_AUC, **summarize_replicates(df)})
out = pd.DataFrame(rows)
path = ROOT / a.output
path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(path, index=False)
print(out.to_string(index=False))
print(f"Wrote {path}")
