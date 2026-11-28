"""Plot the Monte Carlo and benchmark results from the generated tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#275f87", "#76a4c5", "#ca7422", "#dda96e")
MARKERS = ("o", "s", "D", "v")
GAPS = ("G00", "G11", "G10", "G01")


def panels():
    return plt.subplots(1, 2, figsize=(9, 4), layout="constrained")


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_simulation(source, output):
    gaps = pd.read_csv(source / "figure2a.csv").sort_values("ir")
    gains = pd.read_csv(source / "figure2b.csv").sort_values("ir")
    x = np.arange(len(gaps))
    fig, (a, b) = panels()
    for j, col in enumerate(GAPS):
        offset = (-0.055, 0.055, 0, 0)[j]
        a.plot(
            x + offset,
            gaps[col],
            color=COLORS[j],
            marker=MARKERS[j],
            linestyle=("none", "none", "-", "--")[j],
            markerfacecolor="white" if j < 2 else COLORS[j],
            label=rf"$G_{{{col[1:]}}}$",
        )
    a.axhline(0, lw=0.8, color="0.35", zorder=0)
    a.set(title="(a) Equal population AUCs", ylabel="Mean F1 gap")
    for delta, group in gains.groupby("delta_auc", sort=True):
        b.plot(x, group.JA, marker="o", label=rf"$J_A$, $\Delta$AUC = {delta:.2f}")
    common = gains.groupby("ir", sort=True).first()
    b.plot(
        x,
        common.JB,
        color="0.3",
        ls="--",
        marker="D",
        mfc="white",
        label=r"$J_B$, both settings",
    )
    b.set(title="(b) Unequal population AUCs", ylabel="Mean F1 tuning gain")
    for ax in (a, b):
        ax.set_xticks(x, [f"{ir}:1" for ir in gaps.ir])
        ax.set_xlabel("Class imbalance ratio")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)
    save(fig, output, "Figure2")

    fig, (a, b) = panels()
    sizes = pd.read_csv(source / "figure3.csv").sort_values("n")
    for ir, group in sizes.groupby("ir", sort=True):
        a.errorbar(
            group.n,
            group.JB,
            yerr=[group.JB - group.JB_ci_low, group.JB_ci_high - group.JB],
            marker="o",
            capsize=3,
            label=f"{ir}:1",
        )
        b.plot(group.n, group.JB_sd, marker="o", label=f"{ir}:1")
    a.set(title="(a) Mean and 95% Monte Carlo CI", ylabel=r"Mean $J_B$")
    b.set(title="(b) Between-replication variation", ylabel=r"SD of $J_B$")
    for ax in (a, b):
        ax.set_xlabel("Total sample size")
        ax.legend(title="IR", fontsize=8)
    save(fig, output, "Figure3")

    thresholds = pd.read_csv(source / "figure_S1.csv").sort_values("ir")
    fig, ax = plt.subplots(figsize=(6.6, 3.7), layout="constrained")
    y = np.arange(len(thresholds))
    for k, offset, color, marker in [
        ("A", 0.10, COLORS[0], "o"),
        ("B", -0.10, COLORS[2], "D"),
    ]:
        median = thresholds[f"tau_{k}_median"]
        bounds = [
            median - thresholds[f"tau_{k}_q25"],
            thresholds[f"tau_{k}_q75"] - median,
        ]
        ax.errorbar(
            median,
            y + offset,
            xerr=bounds,
            fmt=marker,
            color=color,
            capsize=3,
            label=f"Model {k}",
        )
    ax.axvline(0.50, color="0.4", ls="--", label="Reference threshold")
    ax.set_yticks(y, [f"{ir}:1" for ir in thresholds.ir])
    ax.invert_yaxis()
    ax.set(xlabel="Validation-selected F1 threshold", ylabel="Class imbalance ratio")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, output, "FigureS1")


def plot_benchmarks(source, output):
    data = pd.read_csv(source / "table4.csv").set_index("dataset")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained", sharey=True)
    for ax, dataset, title in zip(
        axes, ["IBM", "Indian"], ["(a) IBM HR Analytics", "(b) Indian HR Attrition"]
    ):
        row = data.loc[dataset]
        for j, col in enumerate(GAPS):
            value = row[col]
            ax.plot(
                j,
                value,
                ls="none",
                marker=MARKERS[j],
                color=COLORS[j],
                markerfacecolor="white" if j < 2 else COLORS[j],
            )
            ax.annotate(
                f"{value:.4f}",
                (j, value),
                xytext=(0, 9 if value >= 0 else -14),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=COLORS[j],
            )
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(
            range(4),
            [
                "Common\nreference",
                "Symmetric\ntuning",
                "Model A\nonly",
                "Model B\nonly",
            ],
        )
        ax.set(title=title, xlabel="Threshold protocol", xlim=(-0.5, 3.5))
    axes[0].set_ylabel("Mean outer-test F1 gap (A − B)")
    axes[0].margins(y=0.23)
    save(fig, output, "Figure4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis", choices=("all", "simulation", "benchmarks"), default="all"
    )
    parser.add_argument(
        "--simulation-dir", type=Path, default=ROOT / "results/generated/simulation"
    )
    parser.add_argument(
        "--benchmarks-dir", type=Path, default=ROOT / "results/generated/benchmarks"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    if args.analysis in ("all", "simulation"):
        plot_simulation(args.simulation_dir, args.output_dir)
    if args.analysis in ("all", "benchmarks"):
        plot_benchmarks(args.benchmarks_dir, args.output_dir)
