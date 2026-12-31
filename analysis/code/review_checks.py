"""Tables S23 and S24. Called by frame_sensitivity.py with its unrounded data."""

import json
from collections import Counter

import numpy as np
from scipy.stats import t

from terminal_adjustment import fit

ZERO = 1e-10  # Absolute slope in proportions per doubling.
SIGNS = ("negative", "positive", "zero")


def intervals(beta, scores):
    """Pointwise type-clustered intervals in percentage points per doubling."""
    half = t.ppf(0.975, len(scores) - 1) * np.linalg.norm(scores, axis=0)
    out = {}
    for name, b, h in zip("WBD", beta, half):
        out.update({name: b, name + "_lo": b - h, name + "_hi": b + h})
    return out


def compare_frames(primary, short, item, frame_table):
    # fit() sums by sorted source type. Use the very same rows in both fits.
    if not primary[["sound_id", "source_type"]].equals(short[["sound_id", "source_type"]]):
        raise ValueError("Different recordings or source types at the two frame settings")
    outcome = "sokuon" if item == "H1" else "long"
    result = {"recordings": len(primary), "types": primary.source_type.nunique()}
    models = []
    for width, sample in [(2048, primary), (256, short)]:
        beta, scores = fit(sample, outcome, adjusted=item == "H1")
        models.append((beta, scores))
        stats = intervals(beta, scores)
        row = frame_table.loc[width, item]
        # Table S20 uses a separate implementation of the model and CR1 covariance.
        np.testing.assert_allclose([row.n, row.G], [len(sample), len(scores)], rtol=0, atol=0)
        np.testing.assert_allclose(row[list(stats)], list(stats.values()), rtol=1e-6, atol=1e-8)
        result[f"{width}_{width // 4}"] = stats
    (b0, u0), (b1, u1) = models
    # Pair corrected type contributions before computing standard errors.
    result["change_256_64_minus_2048_512"] = intervals(b1 - b0, u1 - u0)
    return result


def shortest_intervals(primary, short):
    duration = primary.duration_30
    at_minimum = duration == duration.min()
    same_recordings = short.loc[at_minimum, "duration_30"]
    means = np.exp(np.log(duration).groupby(primary.source_type).mean())
    return {
        "recordings": len(primary),
        "minimum_2048_512_ms": 1000 * duration.min(),
        "at_minimum_2048_512": int(at_minimum.sum()),
        "same_recordings_256_64_min_ms": 1000 * same_recordings.min(),
        "same_recordings_256_64_max_ms": 1000 * same_recordings.max(),
        "minimum_type_geometric_mean_2048_512_ms": 1000 * means.min(),
        "common_range_lower_2048_512_ms": 1000 * max(duration.min(), means.min()),
    }


def sizes(lengths):
    return {"types": len(lengths), "recordings": sum(lengths)}


def sign_counts(fits):
    counts = Counter(sign for n, sign, df in fits)
    return {**sizes([n for n, sign, df in fits]), **{s: counts[s] for s in SIGNS}}


def type_signs(sample, outcome, adjusted):
    """Fit a separate intercept and slopes in each type, including full-rank saturated fits."""
    varying, constant, deficient = [], [], []
    deficient_ranks = Counter()
    fitted = []
    constant_rate = 0
    signs = {}
    predictors = ["log2duration", "terminal_30"] if adjusted else ["log2duration"]
    for name, group in sample.groupby("source_type"):
        n = len(group)
        if group.duration_30.nunique() == 1:
            constant.append(n)
            continue
        varying.append(n)
        X = np.column_stack([np.ones(n), group[predictors].to_numpy()])
        y = group[outcome].to_numpy()
        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        if rank < X.shape[1]:
            deficient.append(n)
            deficient_ranks[int(rank)] += 1
            continue
        sign = "zero" if abs(beta[1]) <= ZERO else ("positive" if beta[1] > 0 else "negative")
        constant_rate += int(sign == "zero" and np.ptp(y) <= 1e-12)
        signs[name] = sign
        fitted.append((n, sign, n - rank))
    return {
        "sample": sizes(varying + constant),
        "duration_constant": sizes(constant),
        "duration_varies": sizes(varying),
        "design_columns": 1 + len(predictors),
        "rank_deficient_among_varying": sizes(deficient),
        "deficient_types_by_rank": dict(sorted(deficient_ranks.items())),
        "identified": sign_counts(fitted),
        "constant_rate_among_zero_slopes": constant_rate,
        "zero_residual_df": sign_counts([f for f in fitted if f[2] == 0]),
        "positive_residual_df": sign_counts([f for f in fitted if f[2] > 0]),
    }, signs


def adjustment_changes(raw, adjusted):
    common = raw.keys() & adjusted.keys()
    counts = Counter((raw[g], adjusted[g]) for g in common)
    return {
        "types": len(common),
        "opposite_signs": counts["negative", "positive"] + counts["positive", "negative"],
        **{f"{a}_to_{b}": counts[a, b] for a in SIGNS for b in SIGNS},
    }


def write_checks(data, measurements, frame_table, path):
    # Keep the onset classification fixed. Apply the two-recording minimum
    # after the onset restriction, before either frame fit or any sign count.
    s23, s24 = {}, {"zero_tolerance_proportion_per_doubling": ZERO, "before_two_recordings": {}}
    frame_table = frame_table.set_index(["window", "item"])
    for item, subset in [("H1", data), ("H4", data[data["onsets_0.20"] == 1])]:
        groups = subset.groupby("source_type")
        s24["before_two_recordings"][item] = {"types": groups.ngroups, "recordings": len(subset)}
        keep = subset.index[groups.sound_id.transform("size") >= 2]
        frames = []
        for width in (2048, 256):
            sample = data.loc[keep].reset_index(drop=True)
            sample[["duration_30", "terminal_30"]] = np.asarray(measurements[width])[keep]
            sample["log2duration"] = np.log2(sample.duration_30)
            frames.append(sample)
        primary, short = frames
        s23[item] = compare_frames(primary, short, item, frame_table)
        if item == "H1":
            s23["shortest"] = shortest_intervals(primary, short)
            s24["H1_adjusted"], adjusted = type_signs(primary, "sokuon", True)
            s24["H1_unadjusted"], raw = type_signs(primary, "sokuon", False)
            s24["H1_unadjusted_to_adjusted"] = adjustment_changes(raw, adjusted)
        else:
            s24["H4_unadjusted"], _ = type_signs(primary, "long", False)
    report = json.dumps({"S23": s23, "S24": s24}, indent=2, allow_nan=False)
    path.write_text(report + "\n", encoding="utf-8")
