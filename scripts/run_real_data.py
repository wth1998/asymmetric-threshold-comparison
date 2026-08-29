#!/usr/bin/env python
import argparse, pathlib, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.realdata import load_dataset, evaluate_dataset

p=argparse.ArgumentParser()
p.add_argument("--data-dir", default="data")
p.add_argument("--output", default="results/generated/real_data.csv")
p.add_argument("--fold-output", default="results/generated/real_data_folds.csv")
p.add_argument("--n-jobs", type=int, default=-1)
a=p.parse_args()
base=ROOT/a.data_dir
specs=[
    ("IBM", base/"WA_Fn-UseC_-HR-Employee-Attrition.csv"),
    ("Indian", base/"hr_attrition_indian.csv"),
]
all_s=[]; all_f=[]
for name,path in specs:
    if not path.exists():
        print(f"Skipping {name}: missing {path}")
        continue
    X,y,target=load_dataset(path)
    folds,summary=evaluate_dataset(X,y,dataset_name=name,n_jobs=a.n_jobs)
    summary["target_column"]=target
    all_s.append(summary); all_f.append(folds)
if not all_s:
    raise SystemExit("No datasets found. See data/README.md")
out=ROOT/a.output; out.parent.mkdir(parents=True,exist_ok=True)
pd.concat(all_s,ignore_index=True).to_csv(out,index=False)
pd.concat(all_f,ignore_index=True).to_csv(ROOT/a.fold_output,index=False)
print(pd.concat(all_s,ignore_index=True).to_string(index=False))
print(f"Wrote {out}")
