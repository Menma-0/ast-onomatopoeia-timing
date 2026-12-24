"""Post hoc checks of coverage, grouping, weighting and terminal-level contrasts."""
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster

from duration_check import eligible
from vowel_check import VOWELS, fit as fit_vowels


def family(source_type):
    """Collapse numbered variants within a category, including bell(s)."""
    return re.sub(r"\d+$", "", source_type).replace("c1/bells", "c1/bell")


def regroup(frame):
    # Keep the original eligible recordings fixed; recompute means and weights.
    return frame.assign(source_type=frame.source_type.map(family))


def contrast(frame, item, condition):
    """Slopes for a doubling of active duration, or for 1 dB in H2."""
    g = frame.source_type
    n_groups = g.nunique()
    sizes = frame.groupby("source_type").sound_id.transform("size")
    if sizes.min() < 2:
        raise ValueError("Every cluster must have at least two observations")
    weights = np.ones(len(frame)) if condition == "equal_recording" else 1 / sizes

    def split(x):
        means = x.groupby(g).mean()
        return x - g.map(means), g.map(means) - means.mean()

    duration = np.log2(frame.duration_30)
    W, B = split(frame.terminal_30 if item == "H2" else duration)
    X = pd.DataFrame(dict(intercept=1., W=W, B=B))
    if item != "H4":
        X["adjust_W"], X["adjust_B"] = split(duration if item == "H2" else frame.terminal_30)
    y = 100 * (frame["long"] if item == "H4" else frame.sokuon)
    model = sm.WLS(y, X, weights=weights).fit()
    if model.model.rank != X.shape[1]:
        raise ValueError(f"Rank-deficient model: {item}, {condition}")
    cov = cov_cluster(model, g, use_correction=True)[1:3, 1:3]
    slopes = model.params.to_numpy()[1:3]
    result = dict(item=item, condition=condition,
                  unit="pp_per_dB" if item == "H2" else "pp_per_doubling",
                  n=len(frame), groups=n_groups)
    critical = t.ppf(.975, n_groups - 1)
    for name, v in zip(("W", "B", "D"), np.array([[1, 0], [0, 1], [1, -1]])):
        estimate = v @ slopes
        half_width = critical * np.sqrt(v @ cov @ v)
        result.update({name: estimate, name + "_lo": estimate - half_width,
                       name + "_hi": estimate + half_width})
    return result


def selection(data, coverage, pooled):
    """Preserve original type membership for selection and weighting checks."""
    results = []
    for item in ("H1", "H4"):
        original = eligible(data if item == "H1" else data[data["onsets_0.20"] == 1])
        for condition, subset in (
            ("primary", original),
            ("same_rows_by_family", regroup(original)),
            ("equal_recording", original),
        ):
            results.append(contrast(subset, item, condition))

        for condition, use in (
            ("at_most_half_unmatched", 2 * coverage.unavailable <= coverage.eligible),
            ("all_retained", coverage.included == coverage.eligible),
            ("some_unmatched", coverage.unavailable > 0),
        ):
            types = coverage.loc[use, "source_type"]
            results.append(contrast(original[original.source_type.isin(types)], item, condition))

        # Add shared sets first, then check type sizes again. A previously
        # singleton type could pass the two-observation criterion after pooling.
        cols = ["source_type", "sound_id", "sokuon", "long", "terminal_30", "duration_30"]
        a = data if item == "H1" else data[data["onsets_0.20"] == 1]
        b = pooled if item == "H1" else pooled[pooled.single_onset]
        combined = eligible(pd.concat([a[cols], b[cols]], ignore_index=True))
        results.append(contrast(combined, item, "primary_plus_shared_sets"))

    results.append(contrast(eligible(data), "H2", "primary"))
    return pd.DataFrame(results).sort_values(["item", "condition"]).reset_index(drop=True)


def vowel_models(data):
    peak = eligible(data[data.reliable_peak].dropna(subset=["log_peak", *VOWELS]))
    np.testing.assert_allclose(peak[VOWELS].sum(axis=1), 1.)
    tables = {}
    for label, sample in (("type", peak), ("family", regroup(peak))):
        g = sample.groupby("source_type")
        x = (sample.log_peak - g.log_peak.transform("mean")) / np.log(2.)
        products = sample[VOWELS].sub(g[VOWELS].transform("mean")).mul(x, axis=0)
        products["xx"] = x ** 2
        by_group = products.groupby(sample.source_type).mean()
        by_group["n"] = g.size()
        tables[label] = fit_vowels(by_group)
    return pd.concat(tables, names=["grouping", "vowel"]).reset_index()


def main(cache, base, results):
    data = pd.read_csv(cache / "base.csv")
    coverage = pd.read_csv(base / "sample_coverage.csv")
    pooled = pd.read_csv(cache / "pooled.csv")
    pooled["duration_30"] = np.exp(pooled.log_duration_30)
    shared = json.loads((base / "shared_sets.json").read_text(encoding="utf-8"))
    if (len(data) != 4352 or len(pooled) != shared["coverage"]["sets_with_waveforms"]
            or not pd.concat([data.sound_id, pooled.sound_id]).is_unique):
        raise ValueError("Unexpected sample membership")
    slopes = selection(data, coverage, pooled)
    for item, ref in shared["primary_plus_shared"].items():
        row = slopes[(slopes.item == item) & (slopes.condition == "primary_plus_shared_sets")].iloc[0]
        np.testing.assert_allclose([row.n, row.groups, row.W],
                                   [ref["observations"], ref["source_types"], ref["estimate_pp"]])
    slopes.to_csv(results / "selection_contrasts.csv", index=False)
    vowel_models(data).to_csv(results / "vowel_regrouped.csv", index=False)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
