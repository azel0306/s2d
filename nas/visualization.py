"""
Visualize train/val loss across all Optuna trials in a run.

Usage:
    python plot_trial_losses.py --run-dir trial_losses/20261110_102715
    python plot_trial_losses.py --run-dir trial_losses/20261110_102715 --band std
    python plot_trial_losses.py --run-dir trial_losses/20261110_102715 --save out.png
"""

import argparse
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_all_trials(run_dir):
    """Load every trial_XXXX.csv in run_dir into one long DataFrame."""
    pattern = os.path.join(run_dir, "trial_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No trial_*.csv found in {run_dir!r}")

    frames = []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
        print(f"  loaded {os.path.basename(f)}: {len(df)} epochs")
    return pd.concat(frames, ignore_index=True)


def aggregate(df, value_col, band):
    """Group by epoch -> mean and (min,max) or (mean±std)."""
    g = df.groupby("epoch")[value_col]
    mean = g.mean()
    if band == "minmax":
        lo, hi = g.min(), g.max()
    elif band == "std":
        std = g.std().fillna(0)
        lo, hi = mean - std, mean + std
    else:
        raise ValueError(f"Unknown band type: {band}")
    return mean, lo, hi


def plot_losses(df, band="minmax", save_path=None, show=True):
    # How many unique trials contributed?
    n_trials = df["trial_number"].nunique()
    print(f"\nAggregating {n_trials} trials, band={band}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for ax, col, color, label in [
        (axes[0], "train_loss", "tab:blue",  "Train loss"),
        (axes[1], "val_loss",   "tab:orange", "Test loss"),
    ]:
        mean, lo, hi = aggregate(df, col, band)
        epochs = mean.index

        ax.plot(epochs, mean, color=color, lw=1.5, label=f"{label} (mean)")
        ax.fill_between(epochs, lo, hi, color=color, alpha=0.25,
                        label=f"{label} ({band})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE loss")
        ax.set_title(f"{label} across {n_trials} trials")
        # ax.set_yscale("log")          # loss spans orders of magnitude
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend(loc="best")

    fig.suptitle(f"Loss curves — {n_trials} trials ({band} band)", fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure -> {save_path}")

    if show:
        plt.show()

    return fig


def main():
    p = argparse.ArgumentParser(description="Plot train/test loss with error band")
    p.add_argument("--run-dir", required=True,
                   help="Directory containing trial_XXXX.csv files "
                        "(e.g. trial_losses/20261110_095417)")
    p.add_argument("--band", choices=["minmax", "std"], default="minmax",
                   help="Error band type: min–max envelope or mean±std")
    p.add_argument("--save", default=None,
                   help="Optional path to save the figure (e.g. loss_band.png)")
    p.add_argument("--no-show", action="store_true",
                   help="Don't open an interactive window (useful on headless)")
    args = p.parse_args()

    print(f"Loading trials from {args.run_dir!r}")
    df = load_all_trials(args.run_dir)

    # Sanity check: trials may have different epoch counts if some were
    # stopped early. groupby handles this — shorter trials just contribute
    # to fewer epochs.
    counts = df.groupby("trial_number")["epoch"].max() + 1
    if counts.nunique() > 1:
        print(f"\n⚠ Trials have different epoch counts: "
              f"min={counts.min()}, max={counts.max()}")

    plot_losses(
        df,
        band=args.band,
        save_path=args.save,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()