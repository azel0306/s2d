"""
Visualize the time taken per trial.

Produces:
  [0] Bar chart: duration per trial (sorted by trial number)
  [1] Histogram: distribution of durations
  [2] Duration vs. final val loss (scatter)

Usage:
    python plot_trial_times.py --run-dir trial_losses/20261110_102715
    python plot_trial_times.py --run-dir trial_losses/20261124_194338 --save image/1000runs_times.png --no-show
"""

import argparse
import os
import glob
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_trial_summary(run_dir):
    """One row per trial: trial_number, value, duration_s, params."""
    files = sorted(glob.glob(os.path.join(run_dir, "trial_*.csv")))
    if not files:
        raise FileNotFoundError(f"No trial_*.csv in {run_dir!r}")

    rows = []
    for f in files:
        df = pd.read_csv(f, nrows=1)          # metadata is repeated per epoch
        params = ast.literal_eval(df["params"].iloc[0])
        rows.append({
            "trial_number": int(df["trial_number"].iloc[0]),
            "value":        float(df["value"].iloc[0]),
            "duration_s":   float(df["duration_s"].iloc[0]),
            **params,
        })
    return pd.DataFrame(rows).sort_values("trial_number").reset_index(drop=True)


def plot_times(summary, save_path=None, show=True):
    n = len(summary)
    total_s = summary["duration_s"].sum()
    mean_s  = summary["duration_s"].mean()

    print(f"\nDuration stats across {n} trials:")
    print(summary["duration_s"].describe().to_string())
    print(f"\nTotal trial time : {total_s:.2f} s  ({total_s/60:.2f} min)")
    print(f"Mean per trial   : {mean_s:.2f} s")

    best = summary.loc[summary["value"].idxmin()]
    print(f"Best trial       : {int(best['trial_number'])} "
          f"(val={best['value']:.6f}, {best['duration_s']:.2f} s)")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # [0] Bar chart: duration per trial
    ax = axes[0]
    bars = ax.bar(summary["trial_number"], summary["duration_s"],
                  color="tab:blue", edgecolor="k", linewidth=0.4, alpha=0.8)
    # Highlight best trial
    best_idx = summary["trial_number"].tolist().index(best["trial_number"])
    bars[best_idx].set_color("red")
    ax.axhline(mean_s, color="gray", ls="--", lw=1.2,
               label=f"Mean = {mean_s:.1f}s")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Duration (s)")
    ax.set_title(f"Time per trial (red = best, total = {total_s/60:.1f} min)")
    ax.legend()
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # [1] Histogram of durations
    ax = axes[1]
    ax.hist(summary["duration_s"], bins=min(20, max(5, n)),
            color="tab:orange", edgecolor="k", linewidth=0.5, alpha=0.8)
    ax.axvline(mean_s, color="gray", ls="--", lw=1.2,
               label=f"Mean = {mean_s:.1f}s")
    ax.axvline(best["duration_s"], color="red", ls="--", lw=1.5,
               label=f"Best trial = {best['duration_s']:.1f}s")
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Number of trials")
    ax.set_title("Distribution of durations")
    ax.legend()
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # [2] Duration vs. val loss
    ax = axes[2]
    ax.scatter(summary["duration_s"], summary["value"],
               s=50, alpha=0.75, edgecolor="k", linewidth=0.4,
               color="tab:green")
    ax.scatter(best["duration_s"], best["value"],
               s=120, color="red", zorder=5, marker="*",
               label=f"Best (trial {int(best['trial_number'])})")
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Final val loss")
    ax.set_title("Duration vs. val loss")
    ax.legend()
    ax.grid(True, ls=":", alpha=0.5)

    fig.suptitle(f"Trial timing across {n} trials", fontsize=13)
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

    plot_times(summary,
               save_path=args.save,
               show=not args.no_show)


if __name__ == "__main__":
    main()