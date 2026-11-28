"""
Visualize the best-performing trial's loss curves.

Layout:
  [0] Best trial — train loss
  [1] Best trial — val loss vs. all-trial mean
  [2] Zoom-in on late epochs (linear y by default)

Usage:
    python plot_best_model.py --run-dir trial_losses/20261110_102715
    python plot_best_model.py --run-dir trial_losses/20261110_102715 --scale linear
    python plot_best_model.py --run-dir trial_losses/20261110_102715 --scale log --zoom-scale linear
"""

import argparse
import os
import glob
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_all_trials(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "trial_*.csv")))
    if not files:
        raise FileNotFoundError(f"No trial_*.csv in {run_dir!r}")

    frames, summaries = [], []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
        first = df.iloc[0]
        params = ast.literal_eval(first["params"])
        summaries.append({
            "trial_number": int(first["trial_number"]),
            "value":        float(first["value"]),
            "duration_s":   float(first["duration_s"]),
            **params,
        })

    all_df = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(summaries).sort_values("trial_number").reset_index(drop=True)
    return all_df, summary


def apply_scale(ax, scale):
    """Set y-axis scale with sensible autoscaling for linear."""
    if scale == "log":
        ys = [line.get_ydata() for line in ax.get_lines()
              if len(line.get_ydata()) > 0]
        ymin = min(y.min() for y in ys) if ys else 1.0
        if ymin <= 0:
            print(f"⚠ {ax.get_title()}: non-positive values; falling back to linear.")
            ax.set_yscale("linear")
            ax.margins(y=0.05)
        else:
            ax.set_yscale("log")
    else:
        ax.set_yscale("linear")
        ax.margins(y=0.05)          # <-- KEY: don't anchor at 0


def plot_best(all_df, summary, zoom_start=None,
              scale="log", zoom_scale="linear",
              save_path=None, show=True):
    best = summary.loc[summary["value"].idxmin()]
    best_num = int(best["trial_number"])
    best_df = all_df[all_df["trial_number"] == best_num].sort_values("epoch")

    print(f"\nBest trial: {best_num}")
    print(f"  final val loss : {best['value']:.6f}")
    print(f"  duration       : {best['duration_s']:.2f} s")
    print(f"  params         : "
          f"{ {k: v for k, v in best.items() if k not in ('trial_number', 'value', 'duration_s')} }")

    mean_val = all_df.groupby("epoch")["val_loss"].mean()
    min_val  = all_df.groupby("epoch")["val_loss"].min()

    best_epoch = int(best_df.loc[best_df["val_loss"].idxmin(), "epoch"])
    best_val   = float(best_df["val_loss"].min())

    max_epoch = int(all_df["epoch"].max())
    if zoom_start is None:
        zoom_start = int(0.8 * max_epoch)
    zoom_start = max(0, min(zoom_start, max_epoch - 1))
    print(f"  scale          : main={scale}, zoom={zoom_scale}")
    print(f"  zoom window    : epochs {zoom_start} → {max_epoch}")

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # [0] Best trial train loss
    ax = axes[0]
    ax.plot(best_df["epoch"], best_df["train_loss"],
            color="tab:blue", lw=1.5, label=f"Trial {best_num} train")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
    ax.set_title(f"Best trial (depth={best['depth']}) — train")
    apply_scale(ax, scale)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()

    # [1] Best trial val vs. all-trial mean
    ax = axes[1]
    ax.plot(best_df["epoch"], best_df["val_loss"],
            color="tab:orange", lw=1.8, label=f"Trial {best_num} val")
    ax.plot(mean_val.index, mean_val.values,
            color="gray", lw=1.2, ls="--", alpha=0.8,
            label="Mean val (all trials)")
    ax.plot(min_val.index, min_val.values,
            color="green", lw=1.0, ls=":", alpha=0.8,
            label="Min val (best at each epoch)")
    ax.scatter(best_df["epoch"].iloc[-1], best["value"],
               color="red", zorder=5, s=60,
               label=f"Final = {best['value']:.4f}")
    ax.scatter(best_epoch, best_val,
               color="purple", zorder=5, s=60,
               label=f"Min = {best_val:.4f} @ ep {best_epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
    ax.set_title(f"Best trial — val vs. all-trial mean ({scale})")
    apply_scale(ax, scale)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()

    # [2] Zoom-in on late epochs
    ax = axes[2]
    mask = best_df["epoch"] >= zoom_start
    ax.plot(best_df.loc[mask, "epoch"], best_df.loc[mask, "val_loss"],
            color="tab:orange", lw=1.8, label=f"Trial {best_num} val")
    # ax.plot(mean_val.index[mean_val.index >= zoom_start],
    #         mean_val.values[mean_val.index >= zoom_start],
    #         color="gray", lw=1.5, ls="--", label="Mean val (all trials)")
    ax.plot(min_val.index[min_val.index >= zoom_start],
            min_val.values[min_val.index >= zoom_start],
            color="green", lw=1.2, ls=":", label="Min val (best at each epoch)")
    ax.scatter(best_epoch, best_val, color="purple", zorder=5, s=60,
               label=f"Trial {best_num} min = {best_val:.4f} @ ep {best_epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel(f"MSE loss ({zoom_scale})")
    ax.set_title(f"Zoom-in: epochs {zoom_start}–{max_epoch} ({zoom_scale})")
    apply_scale(ax, zoom_scale)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend()

    # Zoom panel: fit y-limits to the visible window only
    mask = best_df["epoch"] >= zoom_start
    y_vals = np.concatenate([
        best_df.loc[mask, "val_loss"].values,
        # mean_val[mean_val.index >= zoom_start].values,
        min_val[min_val.index >= zoom_start].values,
    ])
    y_lo, y_hi = np.nanmin(y_vals), np.nanmax(y_vals)
    pad = 0.05 * (y_hi - y_lo if y_hi > y_lo else abs(y_hi) * 0.01 or 1e-6)
    ax.set_ylim(y_lo - pad, y_hi + pad)

    fig.suptitle(f"Best-performing model: trial {best_num}", fontsize=13)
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
    p.add_argument("--zoom-start", type=int, default=None,
                   help="First epoch of the zoom window (default: last 20%%)")
    p.add_argument("--scale", choices=["log", "linear"], default="log",
                   help="Y-axis scale for the main (non-zoom) panels (default: log)")
    p.add_argument("--zoom-scale", choices=["log", "linear"], default="linear",
                   help="Y-axis scale for the zoom panel (default: linear)")
    p.add_argument("--save", default=None)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()

    print(f"Loading trials from {args.run_dir!r}")
    all_df, summary = load_all_trials(args.run_dir)
    print(f"Loaded {len(summary)} trials")

    plot_best(all_df, summary,
              zoom_start=args.zoom_start,
              scale=args.scale,
              zoom_scale=args.zoom_scale,
              save_path=args.save,
              show=not args.no_show)


if __name__ == "__main__":
    main()