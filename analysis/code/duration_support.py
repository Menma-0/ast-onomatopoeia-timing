"""Check duration variation and active intervals that reach recording boundaries.
python duration_support.py base.csv WAV_ROOT OUTPUT.csv
Base table is the local code/extract.py intermediate. Only counts and model summaries are written.
"""

import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import t


def estimate(df, h1):
    # Reapply the two-recording criterion after each restriction.
    s = (
        df[df.groupby("source_type").sound_id.transform("size") >= 2]
        .copy()
        .reset_index(drop=True)
    )
    s["x"] = np.log2(s.duration_30)
    g = s.groupby("source_type")
    weight = 1 / g.sound_id.transform("size").to_numpy()
    n0 = g.x.nunique() == 1
    outcome = "sokuon" if h1 else "long"
    cols = ["x", "terminal_30"] if h1 else ["x"]
    X = np.column_stack(
        [np.ones(len(s)), s[cols] - g[cols].transform("mean"), g[cols].transform("mean")]
    )
    n, k = X.shape
    y = s[outcome].to_numpy() * 100
    bread = np.linalg.inv((X.T * weight) @ X)
    coef = bread @ ((X.T * weight) @ y)
    sc = (
        pd.DataFrame(X * ((y - X @ coef) * weight)[:, None])
        .groupby(s.source_type)
        .sum()
        .to_numpy()
    )
    G = len(sc)
    v = bread @ sc.T @ sc @ bread * (n - 1) / (n - k) * G / (G - 1)
    r = {
        "recordings": n,
        "groups": G,
        "no_range": n0.sum(),
        "n_fixed": g.size()[n0].sum(),
        "start": s.start.sum(),
        "end": s.end.sum(),
        "both": (s.start & s.end).sum(),
        "either": (s.start | s.end).sum(),
    }
    if not h1:
        # For lengthening, count the signs of within-type covariances.
        xy = (
            ((s.x - g.x.transform("mean")) * (s[outcome] - g[outcome].transform("mean")))
            .groupby(s.source_type)
            .sum()[~n0]
        )
        r.update(pos=(xy > 1e-10).sum(), neg=(xy < -1e-10).sum(), zero=(xy.abs() <= 1e-10).sum())
    a = np.eye(k)[1]
    b = np.eye(k)[1 + len(cols)]
    for key, vec in [("W", a), ("B", b), ("D", a - b)]:
        est = coef @ vec
        half = t.ppf(0.975, G - 1) * np.sqrt(vec @ v @ vec)
        r.update({key: est, key + "_lo": est - half, key + "_hi": est + half})
    return r


def main(f, root, out):
    d = pd.read_csv(f)
    assert len(d) == 4352
    left = []
    right = []
    for x in d.itertuples():
        y, sr = sf.read(root / (x.sound_id + ".wav"), dtype="float32", always_2d=True)
        y = y.mean(axis=1, dtype=np.float64)
        v, ix = librosa.effects.trim(y, top_db=30, frame_length=2048, hop_length=512)
        assert sr == 48000 and abs(x.duration_30 - len(v) / sr) < 1e-8
        left.append(ix[0] == 0)
        right.append(ix[1] == len(y))
    d["start"], d["end"] = left, right

    rows = []
    for lab, data in [("H1", d), ("H4", d[d["onsets_0.20"] == 1])]:
        fixed = data.groupby("source_type").duration_30.transform("nunique") == 1
        for condition, s in [
            ("main", data),
            ("varying_duration_types", data[~fixed]),
            ("end_inside", data[~data.end]),
            ("both_inside", data[~data.start & ~data.end]),
        ]:
            rows.append(dict(item=lab, condition=condition, **estimate(s, lab == "H1")))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
