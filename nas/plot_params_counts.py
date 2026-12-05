"""
Visualize the number of parameters per trial.

For each trial, reconstructs the architecture (depth + widths) from the
saved params and computes the total trainable parameter count.

Produces:
  [0] Histogram of param counts across trials
  [1] Param count vs. final val loss (scatter)
  [2] Param count per trial (bar, sorted by trial number)

Usage:
    python plot_params_counts.py --run-dir trial_losses/20261110_102715
    python plot_params_counts.py --run-dir trial_losses/20261124_194338 --save image/1000runs_params.png --no-show
"""

import argparse
import os
import glob
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_trial_summary(run_dir):
    """One row per trial: trial_number, value, duration_s, depth, width_0..."""
    files = sorted(glob.glob(os.path.join(run_dir, "trial_*.csv")))
    if not files:
        raise FileNotFoundError(f"No trial_*.csv in {run_dir!r}")

    rows = []
    for f in files:
        df = pd.read_csv(f, nrows=1)          # metadata is repeated; 1 row enough
        params = ast.literal_eval(df["params"].iloc[0])
        rows.append({
            "trial_number": int(df["trial_number"].iloc[0]),
            "value":        float(df["value"].iloc[0]),
            "duration_s":   float(df["duration_s"].iloc[0]),
            **params,
        })
    return pd.DataFrame(rows).sort_values("trial_number").reset_index(drop=True)


def count_params(depth, widths, in_features=1, out_features=1):
    """
    Reproduce the param count of build_model():
        for i in range(depth):
            Linear(in_features -> widths[i]) + ReLU
        Linear(widths[-1] -> out_features)
    """
    total = 0
    prev = in_features
    for w in widths:
        total += prev * w + w          # weight + bias
        prev = w
    total += prev * out_features + out_features
    return total


def compute_param_counts(summary):
    """Add a 'n_params' column computed from depth + width_i."""
    def _count(row):
        depth = int(row["depth"])
        widths = [int(row[f"width_{i}"]) for i in range(depth)]
        return count_params(depth, widths)

    summary = summary.copy()
    summary["n_params"] = summary.apply(_count, axis=1)
    return summary


def plot_param_counts(summary, save_path=None, show=True):
    n_trials = len(summary)
    print(f"\nParam count stats across {n_trials} trials:")
    print(summary["n_params"].describe().to_string())

    best = summary.loc[summary["value"].idxmin()]
    print(f"\nBest trial: {int(best['trial_number'])} "
          f"(val={best['value']:.6f}, params={int(best['n_params'])})")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # [0] Histogram of param counts
    ax = axes[0]
    ax.hist(summary["n_params"], bins=min(20, max(5, n_trials)),
            color="tab:blue", edgecolor="k", linewidth=0.5, alpha=0.8)
    ax.axvline(best["n_params"], color="red", ls="--", lw=1.5,
               label=f"Best trial ({int(best['n_params']):,} params)")
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Number of trials")
    ax.set_title("Distribution of param counts")
    ax.legend()
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # [1] Param count vs. val loss
    ax = axes[1]
    ax.scatter(summary["n_params"], summary["value"],
               s=50, alpha=0.75, edgecolor="k", linewidth=0.4,
               color="tab:orange")
    ax.scatter(best["n_params"], best["value"],
               s=120, color="red", zorder=5, marker="*",
               label=f"Best (trial {int(best['trial_number'])})")
    ax.set_xlabel("Number of parameters")
    ax.set_ylabel("Final val loss")
    ax.set_title("Param count vs. val loss")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    # [2] Param count per trial (bar)
    ax = axes[2]
    x = summary["trial_number"].values
    bars = ax.bar(x, summary["n_params"], color="tab:blue",
                  edgecolor="k", linewidth=0.4, alpha=0.8)
    # Highlight best trial's bar
    best_idx = summary["trial_number"].tolist().index(best["trial_number"])
    bars[best_idx].set_color("red")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Number of parameters")
    ax.set_title(f"Params per trial (red = best)")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    fig.suptitle(f"Model size across {n_trials} trials", fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure -> {save_path}")
    if show:
        plt.show()
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--save", default=None)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()

    print(f"Loading trials from {args.run_dir!r}")
    summary = load_trial_summary(args.run_dir)
    summary = compute_param_counts(summary)

    plot_param_counts(summary,
                      save_path=args.save,
                      show=not args.no_show)


if __name__ == "__main__":
    main()