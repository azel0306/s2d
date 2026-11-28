"""
Count how many trials used each depth value.

Usage:
    python plot_depth_counts.py --run-dir trial_losses/20261110_102715
    python plot_depth_counts.py --run-dir trial_losses/20261110_102715 --save depth_counts.png
"""

import argparse
import os
import glob
import ast
import pandas as pd
import matplotlib.pyplot as plt


def load_depths(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "trial_*.csv")))
    if not files:
        raise FileNotFoundError(f"No trial_*.csv in {run_dir!r}")

    depths = []
    for f in files:
        df = pd.read_csv(f, nrows=1)                  # metadata is repeated; 1 row is enough
        params = ast.literal_eval(df["params"].iloc[0])  # str(dict) -> dict
        depths.append(params["depth"])
    return depths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--save", default=None)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()

    depths = load_depths(args.run_dir)

    # Count occurrences of each depth, sorted by depth value
    counts = pd.Series(depths).value_counts().sort_index()
    print("Depth counts:")
    print(counts.to_string())

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index.astype(str), counts.values,
                  color="tab:blue", edgecolor="k", linewidth=0.5)

    # Annotate each bar with its count
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(n), ha="center", va="bottom", fontsize=11)

    ax.set_xlabel("depth")
    ax.set_ylabel("Number of trials")
    ax.set_title(f"Trials per depth (total = {len(depths)})")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Saved -> {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()