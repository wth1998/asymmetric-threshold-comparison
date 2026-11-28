#!/usr/bin/env python3
"""Evaluate both HR benchmarks with five repetitions of paired five-fold cross-validation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from importlib.metadata import version

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.benchmarks import (
    DATASETS,
    fold_metrics,
    load_dataset,
    outer_splits,
    predict_fold,
)


def fit_one(x, y, dataset, fold, train, test, seed, path):
    from os import replace

    predictions = predict_fold(x, y, dataset, fold, train, test, root_seed=seed)
    tmp = path.with_suffix(".tmp.gz")
    predictions.to_csv(tmp, index=False, compression="gzip")
    replace(tmp, path)
    print(f"{dataset} fold {fold + 1}/25", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/generated/benchmarks"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="concurrent outer folds; estimators use one thread",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", action="store_true", help="reuse fold files with matching manifest"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    pred = output / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    paths = {d: args.data_dir / spec[0] for d, spec in DATASETS.items()}
    files = [
        ROOT / "src/atc" / f"{n}.py"
        for n in (
            "benchmarks",
            "models",
            "preprocessing",
            "metrics",
            "thresholds",
            "config",
        )
    ]
    versions = {
        p: version(p)
        for p in (
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "imbalanced-learn",
            "xgboost",
            "lightgbm",
        )
    }
    manifest = {
        "seed": args.seed,
        "versions": versions,
        "data_sha256": {
            d: hashlib.sha256(p.read_bytes()).hexdigest() for d, p in paths.items()
        },
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    }
    stamp = output / "fit_manifest.json"
    if args.resume and (stamp.exists() or any(pred.glob("*.csv.gz"))):
        if not stamp.exists() or json.loads(stamp.read_text()) != manifest:
            raise ValueError(
                "Saved predictions differ in seed, data, software, or fit source. Use a fresh directory."
            )
    elif any(pred.glob("*.csv.gz")):
        raise ValueError("Predictions exist. Use --resume or a fresh directory.")
    stamp.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = []
    for dataset, source in paths.items():
        x, y = load_dataset(source, dataset)
        splits = list(outer_splits(x, y, args.seed))
        filenames = [pred / f"{dataset}_{i:02}.csv.gz" for i in range(len(splits))]
        Parallel(n_jobs=args.jobs)(
            delayed(fit_one)(x, y, dataset, i, tr, te, args.seed, filenames[i])
            for i, (tr, te) in enumerate(splits)
            if not filenames[i].exists()
        )
        for i, (_, te) in enumerate(splits):
            frame = pd.read_csv(filenames[i], float_precision="round_trip")
            if not (
                (frame.dataset == dataset).all()
                and (frame.fold == i).all()
                and frame.row.tolist() == te.tolist()
                and frame.y.tolist() == y[te].tolist()
            ):
                raise ValueError(f"Prediction rows do not match split {dataset} {i}")
            summary.append(fold_metrics(frame))
    from atc.stats import manuscript_tables

    folds = pd.DataFrame(summary)
    folds.to_csv(output / "fold_metrics.csv", index=False)
    for name, table in manuscript_tables(folds).items():
        table.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
