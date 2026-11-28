#!/usr/bin/env python3
"""Run the full Monte Carlo design and write manuscript table and figure data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atc.config import ROOT_SEED
from atc.simulation import scenarios, simulate, summarize


def run_one(args):
    s, seed = args
    draws = simulate(s, seed)
    result = summarize(s, draws)
    for key, value in asdict(s).items():
        draws[key] = value
    return result, draws


def write_tables(summary, output):
    gains = ["JA", "JA_sd", "JA_mcse", "JB", "JB_sd", "JB_mcse"]
    gaps = ["G00", "G11", "G10", "G01"]
    core = summary.loc[summary.study == "core"].sort_values(["delta_auc", "ir"])

    def save(name, frame, columns):
        frame[columns].to_csv(output / (name + ".csv"), index=False)

    save(
        "table2",
        core,
        ["delta_auc", "ir", "reps"] + [c for g in gaps for c in (g, g + "_mcse")],
    )
    save("figure2a", core.loc[core.delta_auc == 0], ["ir"] + gaps)
    save("figure2b", core.loc[core.delta_auc > 0], ["ir", "delta_auc"] + gains)
    size = summary.loc[summary.study == "total_size"].copy()
    size["n"] = size.n_v + size.n_t
    save("table_S1a", size, ["ir", "n", "n_v", "n_t", "reps"] + gains)
    size["JB_ci_low"] = size.JB - 1.96 * size.JB_mcse
    size["JB_ci_high"] = size.JB + 1.96 * size.JB_mcse
    save("figure3", size, ["ir", "n", "reps", "JB", "JB_ci_low", "JB_ci_high", "JB_sd"])
    save(
        "table_S1b",
        summary.loc[summary.study == "split_size"],
        ["ir", "n_v", "n_t", "reps"] + gains,
    )
    sensitivity = summary.loc[
        summary.study.isin(
            ["baseline_auc", "correlation", "calibration", "score_family"]
        )
    ].copy()
    binormal = core.loc[(core.delta_auc == 0) & core.ir.isin([2, 5, 10])].assign(
        study="score_family"
    )
    save(
        "table_S2b",
        pd.concat([sensitivity, binormal]),
        ["study", "ir", "auc_b", "delta_auc", "rho", "family", "shift", "reps"] + gains,
    )
    save(
        "table_S3",
        summary.loc[summary.study == "objective"],
        ["ir", "metric", "objective", "reps", "JB", "JB_mcse"],
    )
    save(
        "table_S4",
        summary.loc[summary.study == "reference"],
        ["ir", "reference", "reps"] + gains,
    )
    boundary = summary.loc[summary.study == "boundary"].copy()
    boundary["n"] = boundary.n_v + boundary.n_t
    main = boundary.loc[boundary.grid == "main"].set_index("n")
    main["JB_expanded"] = boundary.loc[boundary.grid == "expanded"].set_index("n").JB
    main["change"] = main.JB_expanded - main.JB
    save(
        "table_S6",
        main.reset_index(),
        [
            "n",
            "ir",
            "delta_auc",
            "reps",
            "tau_B_lower_hits",
            "JB",
            "JB_expanded",
            "change",
        ],
    )
    save(
        "figure_S1",
        summary.loc[summary.study == "threshold_distribution"],
        ["ir", "reps"] + [c for c in summary.columns if c.startswith("tau_")],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "generated" / "simulation"
    )
    parser.add_argument("--seed", type=int, default=ROOT_SEED)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or args.seed < 0:
        parser.error("jobs must be positive and seed must be nonnegative")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.seed) for s in scenarios()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows, frames = zip(*pool.map(run_one, jobs))
    summary = pd.DataFrame(rows).assign(root_seed=args.seed)
    summary.to_csv(output / "scenario_summary.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(
        output / "replicates.csv.gz", index=False
    )
    write_tables(summary, output)
    print(
        f"Wrote {len(rows)} scenarios and {sum(map(len, frames))} replications to {output}"
    )


if __name__ == "__main__":
    main()
