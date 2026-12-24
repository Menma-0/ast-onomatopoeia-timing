"""Null-imposed Rademacher tests with one shared sign per source type."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import f, t
from statsmodels.stats.multitest import multipletests

DRAWS, SEED = 2_000_000, 527
VOWELS = list("aiueo")


def holm(p):
    return multipletests(p, method="holm")[1]


def signs(groups, batch=4096):
    rng = np.random.default_rng(SEED)
    for start in range(0, DRAWS, batch):
        size = min(batch, DRAWS - start)
        yield 2. * rng.integers(0, 2, size=(size, groups)) - 1.


def cr1(n, k, groups):
    return groups / (groups - 1) * (n - 1) / (n - k)


def duration_test(X, w, y, group, contrast):
    """Test W=B. Sign the restricted residuals and reestimate CR1 in each draw."""
    n, k = X.shape
    groups = group.max() + 1
    factor = cr1(n, k, groups)
    gram = X.T @ (w[:, None] * X)
    inverse = np.linalg.inv(gram)
    beta = inverse @ (X.T @ (w * y))
    diff = contrast @ beta
    c = inverse @ contrast
    score = np.bincount(group, weights=w * (X @ c) * (y - X @ beta))
    observed = abs(diff) / np.sqrt(score @ score * factor)
    null = beta - c * diff / (contrast @ c)
    np.testing.assert_allclose(contrast @ null, 0, atol=1e-9)
    residual = y - X @ null

    # A signed fit adds delta to the restricted fit. The type contributions
    # to its sandwich are sign * s0 - B @ delta, evaluated in batches.
    A, B = np.zeros((2, groups, k))
    np.add.at(A, group, X * (residual * w)[:, None])
    np.add.at(B, group, X * (w * (X @ c))[:, None])
    s0 = A @ c
    H = B.T @ B
    exceed = 0
    for j, S in enumerate(signs(groups)):
        delta = (S @ A) @ inverse
        cross = S @ (B * s0[:, None])
        var = (s0 @ s0 - 2 * (cross * delta).sum(1) + (delta * (delta @ H)).sum(1)) * factor
        if j == 0:
            for i in range(10):
                ys = X @ null + residual * S[i, group]
                bs = np.linalg.solve(gram, X.T @ (w * ys))
                sc = np.bincount(group, weights=w * (X @ c) * (ys - X @ bs))
                np.testing.assert_allclose([bs @ contrast, factor * sc @ sc],
                                           [delta[i] @ contrast, var[i]], atol=1e-8)
        if not np.all(var > 0):
            raise ValueError("Invalid bootstrap variance")
        exceed += int(np.sum(abs(delta @ contrast) / np.sqrt(var) >= observed))
    return dict(D_pp=diff, abs_t=observed, p_cr1=2 * t.sf(observed, groups - 1),
                draws=DRAWS, exceedances=exceed, p_wild=(1 + exceed) / (1 + DRAWS))


def joint(beta, cov):
    """Four nonredundant coordinates for each five-part composition."""
    b = beta[:, :4, None]
    return (b.swapaxes(1, 2) @ np.linalg.solve(cov[:, :4, :4], b)).ravel() / 4


def within_test(h, q, n):
    """h is the share of within SS. q is each type's contribution to the slope."""
    groups = len(h)
    factor = cr1(n, 3, groups)

    def statistics(b, cov):
        t2 = b**2 / np.diagonal(cov, axis1=1, axis2=2)
        return np.column_stack([joint(b, cov), t2])

    beta = q.sum(axis=0)
    resid = q - h[:, None] * beta
    obs = statistics(beta[None, :], (factor * resid.T @ resid)[None, :, :])[0]
    exact = groups <= 9
    reps = 2**groups if exact else DRAWS
    samples = [np.array(list(product((-1., 1.), repeat=groups)))] if exact else signs(groups)
    count = np.zeros(6, dtype=int)
    qhq = np.column_stack([q, h[:, None] * q])
    qq, hh = q.T @ q, h @ h
    for i, S in enumerate(samples):
        # W is centered separately in each type, so signing null residuals
        # multiplies the within cross-products q by the same type signs.
        if exact:
            z = S[:, :, None] * q
            b = z.sum(axis=1)
            r = z - h[:, None] * b[:, None, :]
            cov = factor * (r.swapaxes(1, 2) @ r)
        else:
            b, a = np.split(S @ qhq, 2, axis=1)
            ba = b[:, :, None] * a[:, None, :]
            cov = factor * (qq - ba - ba.swapaxes(1, 2) + hh * b[:, :, None] * b[:, None, :])
            if i == 0:
                z = S[:12, :, None] * q
                r = z - h[:, None] * z.sum(axis=1)[:, None, :]
                np.testing.assert_allclose(cov[:12], factor * (r.swapaxes(1, 2) @ r), atol=1e-12)
        count += (statistics(b, cov) >= obs - 1e-10 * np.maximum(1., obs)).sum(axis=0)
    p = count / reps if exact else (1 + count) / (1 + reps)
    p_cr1 = 2 * t.sf(np.sqrt(obs[1:]), groups - 1)
    per_vowel = {
        vowel: dict(pp_per_octave=b, p_cr1=raw, p_cr1_holm5=adjusted,
                    exceedances=int(hits), p_wild=pv, p_wild_holm5=pa)
        for vowel, b, raw, adjusted, hits, pv, pa in
        zip(VOWELS, beta, p_cr1, holm(p_cr1), count[1:], p[1:], holm(p[1:]))
    }
    result = dict(recordings=n, types=groups, top3_share_ss=np.sort(h)[-3:].sum(),
                  F=obs[0], p_cr1=f.sf(obs[0], 4, groups - 1), enumerated=exact,
                  draws=reps, exceedances=int(count[0]), p_wild=p[0], vowels=per_vowel)
    if not exact:
        result["mc_se"] = np.sqrt(p[0] * (1 - p[0]) / reps)
    return result


def between_test(grouped, predictor, n):
    """The B scores reduce to an equal-weight regression on type means.

    Signing under B=0 retains the intercept and centered W term. The latter
    has mean zero in each type. Refit both intercept and B for every draw.
    """
    means = grouped[[predictor, *VOWELS[:4]]].mean()
    groups = len(means)
    x = (means[predictor] - means[predictor].mean()).to_numpy()
    y = means[VOWELS[:4]].to_numpy() * 100
    y -= y.mean(axis=0)
    scale = x / (x @ x)
    factor = cr1(n, 3, groups)

    def statistic(S):
        beta = S @ (scale[:, None] * y)
        e = S[:, :, None] * y - (S @ y)[:, None, :] / groups - beta[:, None, :] * x[:, None]
        scores = e * scale[:, None]
        return joint(beta, factor * (scores.swapaxes(1, 2) @ scores))

    obs = statistic(np.ones((1, groups)))[0]
    count = sum(int(np.sum(statistic(S) >= obs - 1e-10)) for S in signs(groups, 2048))
    p = (1 + count) / (1 + DRAWS)
    return dict(recordings=n, types=groups, F=obs, p_cr1=f.sf(obs, 4, groups - 1),
                enumerated=False, draws=DRAWS, exceedances=count, p_wild=p)


def vowel_tests(results, data=None):
    """With data, reconstruct W from recordings and compute the six-test family.

    Public type aggregates also suffice for W tests alone. Use their row order
    in either mode so each random sign always maps to the same type.
    """
    sources = pd.read_csv(results / "vowel_sources.csv")
    joint_ref = pd.read_csv(results / "vowel_joint.csv").query("clusters == 'type'")
    output, family = {}, []
    for model in ("period_strict", "period_n10", "peak", "period", "centroid"):
        ref = sources[sources.model == model].set_index("source_type")
        h = ref.share_ss.to_numpy()
        q = h[:, None] * ref[VOWELS].fillna(0).to_numpy()
        n = int(ref.n.sum())
        np.testing.assert_allclose(h.sum(), 1.)
        if data is not None:
            predictor = model.split("_")[0]
            z = data.dropna(subset=[predictor, *VOWELS])
            if model == "period_strict":
                z = z[z.strict == 1]
            minimum = 10 if model == "period_n10" else 2
            z = z[z.groupby("source_type").duration.transform("size") >= minimum]
            grouped = z.groupby("source_type")
            np.testing.assert_array_equal(grouped.size().sort_index(), ref.n.sort_index())
            dx = z[predictor] - grouped[predictor].transform("mean")
            dy = z[VOWELS] - grouped[VOWELS].transform("mean")
            ss = (dx**2).groupby(z.source_type).mean().loc[ref.index]
            xy = dy.mul(dx, axis=0).groupby(z.source_type).mean().loc[ref.index]
            observed_h, observed_q = ss.to_numpy() / ss.sum(), 100 * xy.to_numpy() / ss.sum()
            np.testing.assert_allclose(observed_h, h, atol=1e-12)
            np.testing.assert_allclose(observed_q, q, atol=1e-10)
            h, q = observed_h, observed_q

        tests = {"W": within_test(h, q, n)}
        if data is not None and model in ("peak", "period", "centroid"):
            tests["B"] = between_test(grouped, predictor, n)
            family.extend(tests.values())
        for side, result in tests.items():
            scope = "within" if side == "W" else "between"
            row = joint_ref[(joint_ref.model == model) & (joint_ref.scope == scope)].iloc[0]
            np.testing.assert_allclose(result["F"], row.F, rtol=1e-8)
        output[model] = tests
        print("Checked vowel tests for", model, flush=True)
    if family:
        for key in ("p_cr1", "p_wild"):
            for test, adjusted in zip(family, holm([test[key] for test in family])):
                test[key + "_holm6"] = adjusted
    return output
