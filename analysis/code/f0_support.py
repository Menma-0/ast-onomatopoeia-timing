"""Measure support for univariate slopes on log-frequency, before covariates.

Each eligible type gets total weight 1 as in the baseline within-between model.
Its contribution to the pooled within-type predictor sum of squares equals
the variance with denominator n, after log-frequency centering within type.
This is a design diagnostic, not a coefficient, p value or influence function.
Run: python f0_support.py --input f0.csv --out out
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    df = pd.read_csv(args.input)
    df["source_type"] = df.sound_id.str.rsplit("/", n=1).str[0]
    tables = []
    for rule in ["eligible", "strict"]:
        x = df.loc[df[rule] == 1].copy()
        x["note"] = 12 * np.log2(x.f0_hz)
        g = x.groupby("source_type")
        s = g.f0_hz.agg(["size", "min", "median", "max"])
        s = s.loc[s["size"] >= 2].copy()
        s["range_semitones"] = 12 * np.log2(s["max"]/s["min"])
        s["variance_semitones"] = g.note.var(ddof=0)
        s["within_ss_share"] = s.variance_semitones / s.variance_semitones.sum()
        s.insert(0, "screen", rule)
        tables.append(s.sort_values("within_ss_share", ascending=False))
        print(rule, int(s["size"].sum()), "recordings,", len(s), "types")
        print("Highest 3 shares combined", tables[-1].within_ss_share[:3].sum())
        print("Whistle share", s.loc[s.index.str.contains("whistle"), "within_ss_share"].sum())
        print("Types spanning >=1 semitone", (s.range_semitones >= 1).sum())
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).reset_index().to_csv(args.out/"f0_support.csv",index=False)


if __name__=="__main__":
    main()
