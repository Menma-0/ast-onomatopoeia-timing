"""Equal-total-type-weight duration, terminal-level and spectral sensitivity analyses."""
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t

from signs import cr1, duration_test, holm


def interval(estimate, variance, groups):
    se = np.sqrt(variance)
    half = t.ppf(.975, groups - 1) * se
    return dict(estimate=estimate, low=estimate - half, high=estimate + half,
                p=2 * t.sf(abs(estimate) / se, groups - 1))


def contrasts(beta, cov):
    for label, direction in zip(("W", "B", "D"), np.array([[1, 0], [0, 1], [1, -1]])):
        yield label, direction @ beta, direction @ cov @ direction


def duration_summary(beta, scores, n, k):
    groups = len(scores)
    cov = (scores.T @ scores) * cr1(n, k, groups)
    return {name: interval(est, var, groups) for name, est, var in contrasts(beta, cov)}


def fractional(X, y, w, group, indices):
    """Average the derivatives at observed covariates, then apply the delta method."""
    n, k = X.shape
    groups = int(group.max()) + 1
    model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()
    if not model.converged:
        raise ValueError("Fractional logit did not converge")
    p = model.fittedvalues
    derivative = p * (1 - p)
    inv = np.linalg.inv(X.T @ ((w * derivative)[:, None] * X))
    scores = np.zeros((groups, k))
    np.add.at(scores, group, X * (w * (y - p))[:, None])
    cov = inv @ scores.T @ scores @ inv * cr1(n, k, groups)
    scale = np.average(derivative, weights=w)
    dscale = np.average((derivative * (1 - 2 * p))[:, None] * X, weights=w, axis=0)
    slopes = model.params[indices]
    gradient = 100 * (scale * np.eye(k)[indices] + slopes[:, None] * dscale)
    ame = 100 * scale * slopes
    return {name: interval(est, var, groups)
            for name, est, var in contrasts(ame, gradient @ cov @ gradient.T)}


def type_slopes(z, outcome, predictors):
    slopes = []
    grouped = z.groupby("source_type")
    for _, block in grouped:
        if len(block) < 10:
            continue
        x = block[predictors] - block[predictors].mean()
        if np.linalg.matrix_rank(x) < len(predictors):
            continue
        y = block[outcome] - block[outcome].mean()
        slopes.append(np.linalg.lstsq(x, y, rcond=None)[0][0])
    bounds = grouped.duration.agg(["min", "max"])
    spans = {str(2.**j): int(((bounds["min"] <= j) & (bounds["max"] >= j + 1)).sum())
             for j in (-3, -2, -1)}
    return dict(types_n10_full_rank=len(slopes), positive=int(np.sum(np.array(slopes) > 0)),
                negative=int(np.sum(np.array(slopes) < 0)), median_pp=100 * np.median(slopes),
                types_spanning_doubling_from_seconds=spans)


def terminal_summary(z, outcome, primary, wild):
    """Fit the nested models on identical rows. Stack their type influence values."""
    n = len(z)
    codes, types = pd.factorize(z.source_type)
    groups = len(types)
    w = 1 / np.bincount(codes)[codes]
    y = z[outcome].to_numpy()
    report = dict(recordings=n, types=groups)
    fits = []
    for adjusted, key in enumerate(("unadjusted", "adjusted")):
        predictors = ["duration", "terminal"][:1 + adjusted]
        means = z.groupby("source_type")[predictors].transform("mean")
        X = np.column_stack([np.ones(n), z[predictors] - means, means])
        k = X.shape[1]
        inv = np.linalg.inv(X.T @ (w[:, None] * X))
        beta = inv @ (X.T @ (w * y * 100))
        pred = X @ beta
        indices = [1, 1 + len(predictors)]
        scores = np.zeros((groups, 2))
        np.add.at(scores, codes, (X @ inv[:, indices]) * (w * (100 * y - pred))[:, None])
        fits.append((beta[indices], scores))
        report[key] = duration_summary(*fits[-1], n, k)
        if adjusted:
            report["terminal"] = {}
            for label, i in zip(("W", "B"), indices):
                d = X[:, i] - np.average(X[:, i], weights=w)
                level = X[:, i + 1] - np.average(X[:, i + 1], weights=w)
                cross = np.dot(d * w, level)
                ss = np.dot(d * w, d)
                report["terminal"][label] = dict(
                    correlation=cross / np.sqrt(ss * np.dot(level * w, level)),
                    slope_pp_per_db=beta[i + 1], db_per_doubling=cross / ss)
        if not primary:
            continue
        if adjusted or outcome == "H4":
            name = "H4_adjusted" if outcome == "H4" and adjusted else outcome
            L = np.zeros(k)
            L[indices] = [1, -1]
            wild[name] = duration_test(X, w, y * 100, codes, L)
        if adjusted == (outcome == "H1"):
            report["fractional_logit"] = fractional(X, y, w, codes, indices)
            report["type_slopes"] = type_slopes(z, outcome, predictors)
            report["linear_predictions"] = dict(
                coefficients_pp=beta.tolist(), below_zero=int(np.sum(pred < 0)),
                above_100=int(np.sum(pred > 100)), negative_fraction=np.mean(pred < 0),
                negative_fraction_weighted=np.average(pred < 0, weights=w),
                min_pp=pred.min(), max_pp=pred.max())
            family = [re.sub(r"\d+$", "", s).replace("c1/bells", "c1/bell") for s in types]
            pooled = pd.DataFrame(scores).groupby(family).sum().to_numpy()
            report["family_clustered_D"] = dict(
                families=len(pooled), **duration_summary(beta[indices], pooled, n, k)["D"])
    # Stacking retains cross-model covariance. Both blocks use the larger model's k.
    b0, s0 = fits[0]
    b1, s1 = fits[1]
    report["adjusted_minus_unadjusted_common_k5"] = duration_summary(b1 - b0, s1 - s0, n, 5)
    return report


def frequency_summary(z, planned):
    """Refit H3 with the two low-frequency power cutoffs in turn."""
    group = z.groupby("source_type")
    groups = group.ngroups
    w = 1 / group.duration.transform("size").to_numpy()
    result = dict(recordings=len(z), types=groups)
    for cutoff in ("low500", "low1000"):
        means = group[cutoff].transform("mean")
        X = np.column_stack([np.ones(len(z)), z[cutoff] - means, means])
        fit = sm.WLS(z.H3.to_numpy(), X, weights=w).fit(
            cov_type="cluster", cov_kwds=dict(groups=pd.factorize(z.source_type)[0], use_correction=True))
        sw = np.sqrt(np.average(X[:, 1]**2, weights=w))
        sb = group[cutoff].mean().std()
        within = interval(fit.params[1] * 100 * sw, (fit.bse[1] * 100 * sw)**2, groups)
        raw = [within["p"] if h == "H3" else planned[h]["within"]["p"] for h in planned]
        within["p_holm5"] = holm(raw)[list(planned).index("H3")]
        result[cutoff] = dict(within_sd=sw, W_pp_per_sd=within,
                              between_sd=sb, B_pp_per_sd=fit.params[2] * 100 * sb)
    np.testing.assert_allclose(result["low500"]["W_pp_per_sd"]["estimate"],
                               100 * planned["H3"]["within"]["estimate"], rtol=1e-8)
    return result


def models(data, reference):
    planned = {h["hypothesis"]: h for h in reference["planned"]}
    counts = pd.crosstab(data.source_type, np.minimum(2, data.onsets))
    duration, wild = {}, {}
    for sample, subset in (("all", data), ("one", data[data.onsets == 1])):
        z = subset[subset.groupby("source_type").duration.transform("size") >= 2]
        for outcome in ("H1", "H4"):
            primary = (outcome == "H1") == (sample == "all")
            report = terminal_summary(z, outcome, primary, wild)
            duration[outcome + "_" + sample] = report
            if primary:
                expected = next(c for c in reference["fractional"] if c["hypothesis"] == outcome)
                ref = [expected[k] for k in ("average_partial_effect", "ci95_low", "ci95_high")]
                vals = [report["fractional_logit"]["W"][k] for k in ("estimate", "low", "high")]
                np.testing.assert_allclose(vals, 100 * np.log(2) * np.array(ref)
                                           / planned[outcome]["within_sd"], rtol=1e-7)
    pair = ("H1", "H4")
    for outcome, adjusted in zip(pair, holm([wild[h]["p_wild"] for h in pair])):
        wild[outcome]["p_wild_holm2"] = adjusted
    return dict(duration=duration, duration_wild=wild, H3=frequency_summary(data, planned),
                zero_onsets=int((data.onsets == 0).sum()),
                types_with_two_each_single_and_multiple=int(((counts[1] >= 2) & (counts[2] >= 2)).sum()))
