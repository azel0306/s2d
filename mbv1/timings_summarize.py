#!/usr/bin/env python3
"""
Summarize per-step timing CSVs produced by the `timed` helper in timing_lib.sh.

Reads files matching:
    <timing_dir>/L<layers>_seed<seed>_train.csv
    <timing_dir>/L<layers>_seed<seed>_rd<N>.csv

Each file has header: timestamp,label,duration_sec,status

Writes:
    <timing_dir>/summary_per_seed.csv
    <timing_dir>/summary_per_layers.csv
    <timing_dir>/summary_grand_total.csv
    <timing_dir>/summary_per_step.csv      (optional extra: time per step label)

Usage:
    python3 summarize_timings.py [TIMING_DIR]

If TIMING_DIR is omitted, uses ./timing. If ./timing contains multiple
run_* subdirectories, pass the specific one, or use --all-runs to
recursively scan for CSVs under every run_* subdir.
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd

FILE_RE = re.compile(r"^L(\d+)_seed(\d+)_(train|rd(\d+))\.csv$")


def discover_files(timing_dir: str, all_runs: bool) -> list[str]:
    if all_runs:
        pattern = os.path.join(timing_dir, "**", "L*_seed*_*.csv")
        files = glob.glob(pattern, recursive=True)
    else:
        pattern = os.path.join(timing_dir, "L*_seed*_*.csv")
        files = glob.glob(pattern)
    # Filter out summary_*.csv and anything that doesn't match the strict pattern
    return [f for f in files if FILE_RE.match(os.path.basename(f))]


def load_all(files: list[str]) -> pd.DataFrame:
    rows = []
    for f in files:
        name = os.path.basename(f)
        m = FILE_RE.match(name)
        if not m:
            continue
        df = pd.read_csv(f)
        if df.empty:
            continue
        df["layers"] = int(m.group(1))
        df["seed"]   = int(m.group(2))
        df["step"]   = m.group(3)
        df["source_file"] = name
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def write_summaries(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # --- per (layers, seed) ---
    per_seed = (
        df.groupby(["layers", "seed"], as_index=False)["duration_sec"]
          .agg(total_sec="sum", n_rows="count")
    )
    per_seed["total_hours"] = (per_seed["total_sec"] / 3600).round(3)
    per_seed.to_csv(os.path.join(out_dir, "summary_per_seed.csv"), index=False)

    # --- per layer count ---
    per_layers = (
        df.groupby("layers", as_index=False)["duration_sec"]
          .agg(total_sec="sum", n_rows="count")
    )
    per_layers["total_hours"] = (per_layers["total_sec"] / 3600).round(3)
    per_layers.to_csv(os.path.join(out_dir, "summary_per_layers.csv"), index=False)

    # --- per step label (average and total time per label) ---
    per_step = (
        df.groupby(["layers", "label"], as_index=False)["duration_sec"]
          .agg(total_sec="sum", n_calls="count", mean_sec="mean",
               min_sec="min", max_sec="max")
    )
    per_step["mean_sec"] = per_step["mean_sec"].round(3)
    per_step.to_csv(os.path.join(out_dir, "summary_per_step.csv"), index=False)

    # --- grand total ---
    grand = pd.DataFrame([{
        "total_sec":   float(df["duration_sec"].sum()),
        "total_hours": round(df["duration_sec"].sum() / 3600, 3),
        "n_files":     df["source_file"].nunique(),
        "n_rows":      len(df),
    }])
    grand.to_csv(os.path.join(out_dir, "summary_grand_total.csv"), index=False)

    # --- report ---
    print(f"Files processed: {df['source_file'].nunique()}")
    print(f"Rows processed:  {len(df)}")
    print(f"Grand total:     {grand.iloc[0]['total_sec']:.0f}s "
          f"({grand.iloc[0]['total_hours']:.2f}h)")
    print()
    print(f"Wrote {os.path.join(out_dir, 'summary_per_seed.csv')}     ({len(per_seed)} rows)")
    print(f"Wrote {os.path.join(out_dir, 'summary_per_layers.csv')}  ({len(per_layers)} rows)")
    print(f"Wrote {os.path.join(out_dir, 'summary_per_step.csv')}    ({len(per_step)} rows)")
    print(f"Wrote {os.path.join(out_dir, 'summary_grand_total.csv')} (1 row)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timing_dir", nargs="?", default="timing",
                    help="Directory containing L*_seed*_*.csv files (default: timing)")
    ap.add_argument("--all-runs", action="store_true",
                    help="Recursively scan all run_* subdirectories under timing_dir")
    ap.add_argument("--out-dir", default=None,
                    help="Where to write summary CSVs (default: same as timing_dir)")
    args = ap.parse_args()

    if not os.path.isdir(args.timing_dir):
        print(f"ERROR: not a directory: {args.timing_dir}", file=sys.stderr)
        return 1

    files = discover_files(args.timing_dir, args.all_runs)
    if not files:
        print(f"ERROR: no L*_seed*_*.csv files found in {args.timing_dir} "
              f"({'recursively' if args.all_runs else 'top-level only'})",
              file=sys.stderr)
        return 1

    df = load_all(files)
    if df.empty:
        print("ERROR: all matching CSVs were empty", file=sys.stderr)
        return 1

    out_dir = args.out_dir or args.timing_dir
    write_summaries(df, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())