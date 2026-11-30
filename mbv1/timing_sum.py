#!/usr/bin/env python3
import glob, re, sys
import pandas as pd

rows = []
for f in glob.glob("timing/L*_seed*_*.csv"):
    name = f.split("/")[-1].removesuffix(".csv")
    m = re.match(r"L(\d+)_seed(\d+)_(train|rd(\d+))", name)
    layers = int(m.group(1))
    seed   = int(m.group(2))
    step   = m.group(3)   # "train" or "rd<N>"

    df = pd.read_csv(f)
    df["layers"] = layers
    df["seed"]   = seed
    df["step"]   = step
    rows.append(df)

all_t = pd.concat(rows, ignore_index=True)

# ---- Total per (layers, seed) ----
per_seed = (all_t.groupby(["layers", "seed"])["duration_sec"]
                 .sum()
                 .reset_index()
                 .rename(columns={"duration_sec": "total_sec"}))
per_seed["total_hours"] = (per_seed["total_sec"] / 3600).round(2)
print("=== Per (layers, seed) ===")
print(per_seed.to_string(index=False))

# ---- Per layer count ----
per_layers = (all_t.groupby("layers")["duration_sec"]
                   .sum()
                   .reset_index()
                   .rename(columns={"duration_sec": "total_sec"}))
per_layers["total_hours"] = (per_layers["total_sec"] / 3600).round(2)
print("\n=== Per layer count ===")
print(per_layers.to_string(index=False))

# ---- Grand total ----
grand = all_t["duration_sec"].sum()
print(f"\n=== Grand total: {grand:.0f}s ({grand/3600:.2f}h) ===")

# ---- Save summary CSVs ----
per_seed.to_csv("timing/summary_per_seed.csv", index=False)
per_layers.to_csv("timing/summary_per_layers.csv", index=False)
print("\nSaved: timing/summary_per_seed.csv, timing/summary_per_layers.csv")