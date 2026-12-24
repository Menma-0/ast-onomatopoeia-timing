"""Reproduce duration slopes, Table S3 and the unadjusted H1 fit.

Contrasts use the within and between coefficients from a single joint model.
No observations or sound identifiers are written to the output file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from extend_analysis import design, fit

HERE = Path(__file__).resolve().parent


def summarize(data, outcome, predictors):
    sample, x, w, sw, sb = design(data, predictors, [outcome])
    g = sample.source_type.nunique()
    beta, cov = fit(x, sample[outcome].to_numpy(), w, sample.source_type.to_numpy())
    # Predictor zero is log duration in all three models. The intercept
    # precedes all within deviations and then all between components.
    v = np.zeros((2, len(beta)))
    v[0, 1] = 100 * np.log(2) / sw[0]
    v[1, 1 + len(predictors)] = 100 * np.log(2) / sb[0]
    coef = v @ beta
    vcov = v @ cov @ v.T

    def interval(direction):
        a = np.array(direction)
        estimate = float(a @ coef)
        se = float(np.sqrt(a @ vcov @ a))
        half = t.ppf(.975, g - 1) * se
        return dict(estimate=estimate, low=estimate-half, high=estimate+half, se=se)

    return dict(outcome=outcome, predictors=predictors, n_sounds=len(sample),
                n_source_types=g, within=interval([1, 0]), between=interval([0, 1]),
                covariance=vcov[0, 1], within_minus_between=interval([1, -1]),
                absolute_ratio=abs(coef[0]/coef[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--results", type=Path, default=HERE / "submission_results.json")
    args = p.parse_args()
    d = pd.read_csv(args.features)
    reference = {r["hypothesis"]: r for r in json.loads(args.results.read_text())["planned"]}
    if len(d) != 4352 or not d.sound_id.is_unique:
        raise ValueError("Expected 4,352 distinct primary recordings")
    h1 = summarize(d, "sokuon", ["log_duration_30", "terminal_30"])
    h4 = summarize(d[d["onsets_0.20"].eq(1)], "long", ["log_duration_30"])
    for key, result in [("H1", h1), ("H4", h4)]:
        ref = reference[key]
        for field in ("n_sounds", "n_source_types"):
            if ref[field] != result[field]:
                raise ValueError(f"{key} sample differs from reference")
        for part in ("within", "between"):
            for k in ("estimate", "low", "high", "se"):
                expected = 100 * np.log(2) * ref[part][k] / ref[part+"_sd"]
                np.testing.assert_allclose(result[part][k], expected, rtol=1e-8)
        contrast = result["within_minus_between"]
        contrast["two_sided_p_unadjusted"] = 2*t.sf(
            abs(contrast["estimate"]/contrast["se"]), result["n_source_types"] - 1)
    contrasts = [model["within_minus_between"] for model in (h1, h4)]
    adjusted = multipletests([c["two_sided_p_unadjusted"] for c in contrasts], method="holm")[1]
    for contrast, p_value in zip(contrasts, adjusted):
        contrast["two_sided_p_holm2"] = float(p_value)
    summary = dict(units="Percentage points per doubling of active duration",
                   interval="Pointwise 95% CI with type-clustered CR1 covariance and t(G-1)",
                   H1=h1, H4=h4,
                   H1_without_terminal_level=summarize(d, "sokuon", ["log_duration_30"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "duration_contrasts.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
