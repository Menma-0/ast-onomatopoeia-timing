"""Compare duration slopes with and without terminal level using the same recordings.
Input is the local intermediate produced by code/extract.py.
Usage: python terminal_adjustment.py base.csv output.csv
Each contrast and each model difference uses a paired source-type sandwich.
The marginal and adjusted slopes answer different questions. Coefficient changes
are descriptive and do not establish causality or choose a preferred model.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def fit(s, y, adjusted):
    g = s.groupby("source_type")
    cols = ["log2duration"] + (["terminal_30"] if adjusted else [])
    m = g[cols].transform("mean")
    x = np.column_stack([np.ones(len(s)), s[cols] - m, m - m.mean()])
    n, k = x.shape
    wt = 1 / g.sound_id.transform("size").to_numpy()
    beta = np.linalg.lstsq(
        x * np.sqrt(wt[:, None]), 100 * s[y].to_numpy() * np.sqrt(wt), rcond=None
    )[0]
    score = (
        pd.DataFrame(x * ((s[y].to_numpy() * 100 - x @ beta) * wt)[:, None])
        .groupby(s.source_type)
        .sum()
        .to_numpy()
    )
    G = len(score)
    e = np.eye(k)
    w = e[1]
    b = e[1 + len(cols)]
    c = np.array([w, b, w - b])
    # Each row contains one type’s CR1-corrected contributions to W, B and D.
    influence = (
        score
        @ np.linalg.inv(x.T @ (wt[:, None] * x))
        @ c.T
        * np.sqrt(G / (G - 1) * (n - 1) / (n - k))
    )
    return c @ beta, influence


def main(f, out):
    d = pd.read_csv(f)
    assert len(d) == 4352
    d["log2duration"] = np.log2(d.duration_30)

    rows = []
    for name, sub in [("single_onset", d[d["onsets_0.20"] == 1]), ("all", d)]:
        s = sub[sub.groupby("source_type").sound_id.transform("size") >= 2].reset_index(drop=True)
        for y in ["sokuon", "long"]:
            raw, ua = fit(s, y, False)
            adj, ub = fit(s, y, True)
            # Subtract paired contributions before computing the interval for the change.
            for method, est, scores in [
                ("duration_only", raw, ua),
                ("with_terminal", adj, ub),
                ("adjusted_minus_unadjusted", adj - raw, ub - ua),
            ]:
                row = {
                    "sample": name,
                    "outcome": y,
                    "model": method,
                    "n": len(s),
                    "G": len(scores),
                }
                half = np.sqrt((scores**2).sum(axis=0)) * t.ppf(0.975, len(scores) - 1)
                for key, b, h in zip(("W", "B", "D"), est, half):
                    row.update({key: b, key + "_lo": b - h, key + "_hi": b + h})
                rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
