"""Compare 2048/512, 1024/256, 512/128 and 256/64 trimming. Threshold remains -30 dB.
Inputs: base.csv, waveform root, summary.csv and optionally review_checks.json.
Hold the onset sample fixed.
W and B are percentage points per duration doubling, or per dB for terminal level.
Confidence intervals are pointwise type-clustered CR1.
"""

import math
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import t


def rms(y):
    return np.sqrt(np.mean(y * y) + 1e-12) + 1e-12


def estimate(s, cols, y):
    s = s[s.groupby("source_type").sound_id.transform("size") >= 2].reset_index(drop=True)
    g = s.groupby("source_type")
    w = 1 / g.sound_id.transform("size").to_numpy()
    m = g[cols].transform("mean")
    x = np.column_stack([np.ones(len(s)), s[cols] - m, m - m.mean()])
    n, k = x.shape
    bread = np.linalg.inv((x.T * w) @ x)
    a = s[y].to_numpy() * 100
    beta = bread @ ((x.T * w) @ a)
    score = pd.DataFrame((x.T * (w * (a - x @ beta))).T).groupby(s.source_type).sum().to_numpy()
    G = len(score)
    V = bread @ score.T @ score @ bread * G / (G - 1) * (n - 1) / (n - k)
    aa = np.eye(k)[1]
    bb = np.eye(k)[1 + len(cols)]
    res = {"n": n, "G": G}
    for key, vec in [("W", aa), ("B", bb), ("D", aa - bb)]:
        b = beta @ vec
        half = np.sqrt(vec @ V @ vec) * t.ppf(0.975, G - 1)
        res.update({key: b, key + "_lo": b - half, key + "_hi": b + half})
    return res


def main(f, root, output, review=None):
    d = pd.read_csv(f)
    assert len(d) == 4352
    L = [2048, 1024, 512, 256]
    r = {n: [] for n in L}

    for i in d.itertuples():
        y, sr = sf.read(root / (i.sound_id + ".wav"), dtype="float32", always_2d=True)
        y = y.mean(1, dtype=np.float64)
        assert sr == 48000
        for length in L:
            v, _ = librosa.effects.trim(y, top_db=30, frame_length=length, hop_length=length // 4)
            last = v[-math.ceil(0.20 * len(v)) :]
            r[length].append([len(v) / sr, 20 * np.log10(rms(last) / rms(v))])

    rows = []
    for length in L:
        z = d.copy()
        z[["dur", "term"]] = r[length]
        # Check the default frame settings against the primary measurements.
        if length == 2048:
            np.testing.assert_allclose(z.dur, z.duration_30)
            np.testing.assert_allclose(z.term, z.terminal_30, atol=1e-6)
        z["x"] = np.log2(z.dur)
        for code, s, out, cols in [
            ("H1", z, "sokuon", ["x", "term"]),
            ("H1_raw", z, "sokuon", ["x"]),
            ("H2_per_dB", z, "sokuon", ["term", "x"]),
            ("H4", z[z["onsets_0.20"] == 1], "long", ["x"]),
            ("H4_adjusted", z[z["onsets_0.20"] == 1], "long", ["x", "term"]),
        ]:
            rows.append(dict(window=length, hop=length // 4, item=code, **estimate(s, cols, out)))
    res = pd.DataFrame(rows)
    print(res.round(3).to_string(index=False))
    res.to_csv(output, index=False)
    if review is not None:
        from review_checks import write_checks

        write_checks(d, r, res, review)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
