"""Sensitivity of within-minus-between duration slopes, in pp per doubling.
Input: the per-recording and per-listener tables made by extract.py.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "base"))
from extend_analysis import design, fit


def estimate(data, responses, item, condition, threshold=30, adjust=True, onset=0.20, wide=False):
    outcome = "sokuon" if item == "H1" else "long"
    predictors = [f"log_duration_{threshold}"]
    if item == "H1" and adjust:
        predictors.append(f"terminal_{threshold}")
    subset = data if item == "H1" else data.loc[data[f"onsets_{onset:.2f}"].eq(1)]
    if wide:
        span = subset.groupby("source_type")["log_duration_30"].transform(lambda v: v.max()-v.min())
        subset = subset.loc[span >= np.log(2)-1e-12]
    work, x, w, sw, sb = design(subset, predictors, [outcome])
    types = work.source_type.to_numpy()
    ng = work.source_type.nunique()
    b, cov = fit(x, work[outcome].to_numpy(), w, types)
    if responses is not None:
        rows = work.reset_index()[["sound_id","index"]].merge(
            responses, on="sound_id", validate="one_to_many")
        idx = rows["index"].to_numpy()
        assert len(np.unique(idx)) == len(work)
        assert rows.worker_id.nunique() >= ng
        weight = w[idx] / rows.groupby("sound_id")["index"].transform("size").to_numpy()
        b2, cov = fit(x[idx], rows[outcome].to_numpy(), weight, types[idx], rows.worker_id)
        np.testing.assert_allclose(b, b2, atol=1e-10)
    v = np.zeros((2, len(b)))
    v[0,1] = 100*np.log(2)/sw[0]
    v[1,1+len(predictors)] = 100*np.log(2)/sb[0]
    within, between = v @ b
    diff = v[0]-v[1]
    estimate = diff @ b
    se = np.sqrt(diff @ cov @ diff)
    margin = t.ppf(.975, ng-1) * se
    # Partial out the within-type terminal level before measuring information on log duration.
    residual = x[:,1].copy()
    if len(predictors) > 1:
        residual -= x[:,2] * np.dot(w*x[:,2],residual)/np.dot(w*x[:,2], x[:,2])
    ss = pd.Series(w*residual**2).groupby(work.source_type).sum().sort_values(ascending=False)
    return dict(top_source=ss.index[0], top_share=100*ss.iloc[0]/ss.sum(),
                top5_share=100*ss.iloc[:5].sum()/ss.sum(), item=item, condition=condition, recordings=len(work), types=ng,
                within=within, between=between, contrast=estimate, se=se,
                lo=estimate-margin, hi=estimate+margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    d = pd.read_csv(args.cache / "base.csv")
    r = pd.read_csv(args.cache / "workers.csv")
    assert len(d) == 4352 and d.sound_id.is_unique
    assert not r.duplicated(["sound_id", "worker_id"]).any()
    checks = []
    for name in ["H1", "H4"]:
        checks.append(estimate(d, None, name, "main"))
        checks.append(estimate(d, r, name, "two_way"))
        for db in [25,35]:
            checks.append(estimate(d, None, name, f"minus_{db}dB", threshold=db))
        checks.append(estimate(d, None, name, "span", wide=True))
    checks.append(estimate(d, None, "H1", "without_terminal", adjust=False))
    for delta in [0.15,0.25]:
        checks.append(estimate(d, None, "H4", f"onset_{delta:.2f}", onset=delta))
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(checks).to_csv(args.out / "contrast_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
