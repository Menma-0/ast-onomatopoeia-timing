"""Explore absolute-duration curvature using type-balanced, clustered WLS.
Only aggregate contrasts are written. Provide the local features file as input.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm


def basis(x, model, knots):
    """Linear, quadratic, or restricted cubic spline with two nonlinear terms."""
    if model == "linear":
        return x[:, None]
    if "quadratic" in model:
        return np.column_stack((x, x**2))
    a, b = knots[-2:]
    def pos(z):
        return np.maximum(z, 0)**3
    terms = [pos(x-k) - pos(x-a)*(b-k)/(b-a) + pos(x-b)*(a-k)/(b-a)
             for k in knots[:-2]]
    return np.column_stack([x, *terms])


def analyze(frame, h):
    if h == "H4":
        frame = frame.loc[frame["onsets_0.20"].eq(1)]
    frame = frame.loc[frame.groupby("source_type").sound_id.transform("size") >= 2]
    labels, groups = pd.factorize(frame.source_type)
    n, g = len(frame), len(groups)
    if (n, g) != {"H1": (4352, 102), "H4": (2191, 78)}[h]:
        raise ValueError(f"Unexpected sample for {h}")
    weights = 1.0 / np.bincount(labels)[labels]
    x = np.log2(frame.duration_30.to_numpy())
    np.testing.assert_allclose(x*np.log(2), frame.log_duration_30)
    y = 100 * frame["sokuon" if h == "H1" else "long"].to_numpy()
    group_x = pd.Series(x).groupby(labels)
    xmin, xmax, means = group_x.min(), group_x.max(), group_x.mean()
    order = np.argsort(x)
    knots = np.interp([.05, .35, .65, .95],
                      np.cumsum(weights[order])/g, x[order])

    def decompose(values):
        m = pd.DataFrame(values).groupby(labels).transform("mean").to_numpy()
        return values - m, m

    for model in ("linear", "common_quadratic", "common_spline", "separate_spline"):
        z = basis(x, model, knots)
        width = z.shape[1] if model == "separate_spline" else 1
        columns = [np.ones(n), *decompose(z[:, :width]), z[:, width:]]
        if h == "H1":
            columns.extend(decompose(frame[["terminal_30"]].to_numpy()))
        design = np.column_stack(columns)
        fit = sm.WLS(y, design, weights=weights).fit(
            cov_type="cluster", cov_kwds={"groups": labels, "use_correction": True})
        if fit.model.rank != design.shape[1]:
            raise ValueError("Singular design")
        for start in (-3, -2, -1):
            end = start + 1
            delta = np.diff(basis(np.array([start, end], dtype=float), model, knots),
                            axis=0)[0]
            w, b = np.zeros((2, design.shape[1]))
            w[1:1+width] = b[1+width:1+2*width] = delta[:width]
            common = slice(1+2*width, 1+width+len(delta))
            w[common] = b[common] = delta[width:]
            row = dict(hypothesis=h, model=model, n=n, types=g,
                       start_s=2.**start, end_s=2.**end,
                       types_span=int(((xmin <= start) & (xmax >= end)).sum()),
                       type_means_in_interval=int(means.between(start, end).sum()))
            for name, contrast in (("W", w), ("B", b), ("W_minus_B", w-b)):
                est = contrast @ fit.params
                se = np.sqrt(contrast @ fit.cov_params() @ contrast)
                half = t.ppf(.975, g-1)*se
                row.update({name: est, name+"_lo": est-half, name+"_hi": est+half})
            if model == "linear":
                ref = {"H1": (9.565397784, 5.623405975, 13.507389593),
                       "H4": (-7.717864093, -13.075364887, -2.360363298)}[h]
                np.testing.assert_allclose([est, est-half, est+half], ref, atol=1e-7)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.features)
    if not data.sound_id.is_unique:
        raise ValueError("Expected one observation per recording")
    results = pd.DataFrame([row for h in ("H1", "H4") for row in analyze(data, h)])
    path = args.out / "alt_curve.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    results.to_csv(path, index=False, float_format="%.8g")
