"""Check response order and confidence within each set of three entries.
Usage: python response_sensitivity.py BASE_DIR LOCAL_CACHE GENERATED_RESULTS
The cache holds base.csv and the jp/ and en/ folders from annotations.py.
Each consecutive triple has one worker ID and three successive answer numbers.
The first slot indicates position in the file. Preference order is unknown.
In the maximum-confidence analysis average ties within a triple.
Keep each worker equally weighted per sound, including those who supplied six entries.
Recalculate W/B/D and pointwise type-clustered CR1 t intervals independently.
"""

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests


def read(cache, lang, sound_id):
    with (cache / lang / (sound_id + ".ono")).open(encoding="utf-8-sig", newline="") as f:
        return [tuple(c.strip() for c in a) for a in csv.reader(f) if len(a) == 4]


def read_responses(analysis, cache, d):
    sys.path.insert(0, str(analysis))
    from reanalyze_timing import response_features

    triples = collections.Counter()
    demo = {}
    info = []
    order = []
    counts = []
    for i, sid in enumerate(d.sound_id):
        jp = read(cache, "jp", sid)
        en = {k: (w, seq.split()) for w, k, seq, _ in read(cache, "en", sid)}
        assert len(jp) % 3 == 0
        for j in range(0, len(jp), 3):
            tri = jp[j : j + 3]
            assert len({a[0] for a in tri}) == 1
            assert [int(a[1].split("_")[-1]) % 3 for a in tri] == [1, 2, 0]
            triples[len({a[2] for a in tri})] += 1
            m = max(int(a[3]) for a in tri)
            counts.append(sum(int(a[3]) == m for a in tri))
            for k, (w, key, word, conf) in enumerate(tri, 1):
                assert w == en[key][0]
                phones = en[key][1]
                end, long = response_features(word, phones)[:2]
                vowel = next(
                    (p.removesuffix(":") for p in phones if p.removesuffix(":") in set("aiueo")),
                    None,
                )
                info.append(
                    (
                        i,
                        w,
                        j // 3,
                        k,
                        int(conf),
                        m == int(conf),
                        end,
                        long,
                        float(vowel == "o") if vowel else np.nan,
                    )
                )
        if sid in ("c3/whistle3/034", "c3/whistle3/092"):
            word, ct = collections.Counter(a[2] for a in jp).most_common(1)[0]
            demo[sid] = {
                "modal": word,
                "entries": ct,
                "denominator": len(jp),
                "distinct_workers_including_modal": len({a[0] for a in jp if a[2] == word}),
                "workers": len({a[0] for a in jp}),
                "first_slot_modal_count": sum(a[2] == word for a in jp[::3]),
            }
        for slot in (0, 1, 2, 3):
            a = jp[slot - 1 :: 3] if slot else jp
            fr = collections.Counter(q[2] for q in a)
            order.append((slot, len(fr), max(fr.values()) / len(a)))
    a = pd.DataFrame(
        info,
        columns=["i", "worker", "triplet", "slot", "confidence", "top", "sokuon", "long", "o"],
    )
    assert len(a) == 79845
    q = pd.DataFrame(order, columns=["slot", "nforms", "modal_fraction"]).groupby("slot").median()
    meta = {
        "distinct_spellings_per_triple": dict(triples),
        "top_confidence_tie_count": dict(collections.Counter(counts)),
        "mean_confidence": a.groupby("slot").confidence.mean().to_dict(),
        "median_by_slot_0_all": q.to_dict("index"),
        "whistles": demo,
    }
    return a, meta


def fit(x, y, X):
    s = x.dropna(subset=[y] + X).copy()
    s = s[s.groupby("source_type").sound_id.transform("size") >= 2].reset_index(drop=True)
    g = s.groupby("source_type")
    wt = 1 / g.sound_id.transform("size").values
    means = g[X].transform("mean")
    des = np.column_stack([np.ones(len(s)), s[X] - means, means])
    yv = s[y].values * 100
    bread = np.linalg.inv(des.T @ (des * wt[:, None]))
    coef = bread @ (des.T @ (wt * yv))
    scores = (
        pd.DataFrame(des * (wt * (yv - des @ coef))[:, None]).groupby(s.source_type).sum().values
    )
    N, K = des.shape
    G = len(scores)
    v = bread @ scores.T @ scores @ bread * (G / (G - 1)) * ((N - 1) / (N - K))
    res = {"n": N, "G": G}
    e = np.eye(K)
    for name, r in [("W", e[1]), ("B", e[1 + len(X)]), ("D", e[1] - e[1 + len(X)])]:
        b = r @ coef
        half = np.sqrt(r @ v @ r) * t.ppf(0.975, G - 1)
        res.update({name: b, name + "_lo": b - half, name + "_hi": b + half})
    return res


def models(z):
    for name, sub, y, cols in [
        ("H1", z, "sokuon", ["duration", "terminal_30"]),
        ("H4", z[z["onsets_0.20"] == 1], "long", ["duration"]),
        ("peak_o", z[z.reliable_peak], "o", ["peak"]),
    ]:
        yield name, fit(sub, y, cols)


def main(analysis, cache, out):
    out.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(cache / "base.csv").sort_values("sound_id").reset_index(drop=True)
    ids = json.loads((analysis / "primary_sound_ids.json").read_text())[
        "reconstructed_primary_ids"
    ]
    assert len(d) == 4352 and sorted(ids) == list(d.sound_id)
    a, meta = read_responses(analysis, cache, d)
    (out / "response_diagnostics.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    d["duration"] = np.log2(d.duration_30)
    d["peak"] = d.log_peak / np.log(2)
    codes = ["sokuon", "long", "o"]
    slots = {}
    rows = []
    for label, s in [
        ("all", a),
        ("first_slot", a[a.slot == 1]),
        ("second_slot", a[a.slot == 2]),
        ("third_slot", a[a.slot == 3]),
        ("max_confidence", a[a.top]),
    ]:
        z = d.copy()
        # Average tied entries within a triple, triples within a listener, then listeners.
        ag = (
            s.groupby(["i", "worker", "triplet"])[codes]
            .mean()
            .groupby(level=[0, 1])
            .mean()
            .groupby(level=0)
            .mean()
        )
        if label == "all":
            np.testing.assert_allclose(ag[["sokuon", "long"]], z[["sokuon", "long"]], atol=1e-10)
        slots[label] = ag.copy()
        z[codes] = ag
        for name, res in models(z):
            if label == "all":
                if name == "peak_o":
                    ref = (
                        pd.read_csv(out / "vowel_slopes.csv")
                        .query(
                            "model=='peak' and clusters=='type' and scope=='within' and vowel=='o'"
                        )
                        .iloc[0]
                    )
                    np.testing.assert_allclose(
                        [res["W"], res["W_lo"], res["W_hi"]],
                        [ref.pp_oct, ref.lo, ref.hi],
                        atol=1e-7,
                    )
                else:
                    rr = (
                        pd.read_csv(out / "duration_check.csv")
                        .query("sample=='full' and fit=='linear' and item==@name")
                        .iloc[0]
                    )
                    for k in ["W", "B", "D", "D_lo", "D_hi"]:
                        np.testing.assert_allclose(res[k], rr[k], atol=1e-7)
            rows.append(dict(condition=label, comparison=name, **res))
    r = pd.DataFrame(rows)
    r.to_csv(out / "response_sensitivity.csv", index=False)
    print(r.round(3).to_string(index=False))

    # Compare differences of response rates in the same recording. Holm over
    # the three pairs of slots and the three outcomes, for the nine W tests.

    rows = []
    for a1, a2 in [
        ("first_slot", "second_slot"),
        ("first_slot", "third_slot"),
        ("second_slot", "third_slot"),
    ]:
        z = d.copy()
        z[codes] = slots[a1] - slots[a2]
        for name, res in models(z):
            df = res["G"] - 1
            se = (res["W_hi"] - res["W"]) / t.ppf(0.975, df)
            rows.append(
                dict(
                    slot_delta=a1 + "-" + a2,
                    comparison=name,
                    **res,
                    p_W=2 * t.sf(abs(res["W"] / se), df),
                )
            )
    r = pd.DataFrame(rows)
    r["holm9_W"] = multipletests(r.p_W, method="holm")[1]
    r.to_csv(out / "paired_slot_differences.csv", index=False)
    print(
        r[["slot_delta", "comparison", "W", "W_lo", "W_hi", "p_W", "holm9_W"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
