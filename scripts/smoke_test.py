#!/usr/bin/env python
import pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from atc.simulation import SimulationScenario, run_scenario, summarize_replicates

sc=SimulationScenario(n=1200,ir=10,delta_auc=0.0)
df=run_scenario(sc,reps=20)
s=summarize_replicates(df)
assert s["max_abs_identity_error"] < 1e-12
print("Smoke test: PASS")
print(s)
