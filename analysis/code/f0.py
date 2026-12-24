"""Exploratory periodicity screening for the fixed AST primary recordings.

The NSDF (McLeod and Wyvill, ICMC 2005) is used to construct a candidate
frequency from waveform repetition. Frame and recording screens are study-
specific heuristics. This is neither a listening test nor validated ground
truth for the fundamental frequency of nonharmonic environmental sounds.

CLI:
python f0.py --features timing_sound_features.csv --wav-root /path/to/wav --out out
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import irfft, rfft, next_fast_len


FS = 48000
N, H = 3072, 768                  # 64 ms, 16 ms
MAX_LAG = FS // 50                # include candidates outside the target range
FFT_SIZE = next_fast_len(N + MAX_LAG + 2)
F_MIN, F_MAX = 80., 4000.
LEVEL_DB = -20.
MIN_PERIOD_MATCH = .92            # proportion of largest NSDF peak
RIVAL_TOLERANCE = .08             # distance to an integer in periods
RULES = {
    "eligible": dict(clarity=.65, gap=.05, min_frames=3, share=.50, stable=.75),
    "strict": dict(clarity=.80, gap=.10, min_frames=4, share=.70, stable=.90),
}


def active_slice(y):
    """Centered RMS trim, with a strictly greater-than threshold."""
    z = np.pad(y, 1024)
    powers = np.lib.stride_tricks.sliding_window_view(z, 2048)[::512]
    rms = np.sqrt(np.mean(powers**2, axis=1))
    level = np.maximum(rms, 1e-5) / max(rms.max(), 1e-5)
    good = np.flatnonzero(20*np.log10(level) > -30)
    return y[good[0]*512:(good[-1]+1)*512]


def candidates(frames):
    """NSDF(t) = 2 sum(x[k] x[k+t]) / sum(x[k]^2 + x[k+t]^2).

    Find local maxima, refine by a parabola, choose the shortest lag
    reaching 92% of best peak. Integer repetitions of the chosen lag do
    not count as rivals. A strong nonmatching peak can veto a frame.
    """
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    lag = np.arange(MAX_LAG+2)
    scale = power[:, N-lag] + power[:, -1:] - power[:, lag]
    corr = irfft(np.abs(rfft(frames, n=FFT_SIZE))**2, n=FFT_SIZE)[:, :MAX_LAG+2]
    score = 2*corr / np.maximum(scale, 1e-20)
    peak = ((score[:, 1:-1] > score[:, :-2]) & (score[:, 1:-1] >= score[:, 2:])
            & (score[:, 1:-1] > 0))
    ri, t = np.nonzero(peak)
    t += 1
    left, mid, right = score[ri, t-1], score[ri, t], score[ri, t+1]
    offset = .5 * (left-right)/(left-2*mid+right)
    heights = np.minimum(1., mid - (left-right)*offset/4.)
    positions = t+offset
    split = np.cumsum(np.bincount(ri, minlength=len(frames)))
    result = np.zeros((len(frames), 3))
    for j, (lo, hi) in enumerate(zip(np.r_[0, split[:-1]], split)):
        if hi == lo:
            continue
        v, periods = heights[lo:hi], positions[lo:hi]
        i = np.argmax(v >= MIN_PERIOD_MATCH*v.max())
        ratio = periods/periods[i]
        rival = (np.abs(ratio-np.maximum(1, np.rint(ratio))) > RIVAL_TOLERANCE)
        result[j] = FS/periods[i], v[i], v[i]-np.max(v[rival], initial=0.)
    return result


def recording(y):
    """Median frequency over passing frames, plus support and stability."""
    frames = (np.lib.stride_tricks.sliding_window_view(y, N)[::H]
              if len(y) >= N else np.empty((0,N)))
    level = np.mean(frames**2, axis=1)
    keep = (level > 0) & (level >= level.max(initial=0.) * 10**(LEVEL_DB/10))
    n = int(keep.sum())
    f, clarity, gap = candidates(frames[keep]).T if n else (np.array([]),)*3
    out = {"frames":len(frames), "audible_frames":n}
    for label,c in RULES.items():
        ok = ((f>=F_MIN) & (f<=F_MAX) & (clarity>=c["clarity"]) & (gap>=c["gap"]))
        count = int(ok.sum())
        share = count / n if n else 0.
        center = float(np.median(f[ok])) if count else np.nan
        stable = float(np.mean(np.abs(12*np.log2(f[ok]/center))<=1.)) if count else 0.
        passed = (count >= c["min_frames"] and share >= c["share"] and
                  stable >= c["stable"])
        if label=="eligible":
            out["f0_hz"] = center if passed else np.nan
        else:
            # A stricter subset of recordings, with the original estimator
            # held fixed. The independently rescreened median is retained too.
            passed = bool(passed and out["eligible"] and
                         abs(12*np.log2(center/out["f0_hz"])) <= 1.)
            out["strict_hz"] = center if passed else np.nan
        out[label] = int(passed)
        out[label+"_frames"] = count
        out[label+"_fraction"] = share
        out[label+"_stable"] = stable
    return out


def coverage(d, label):
    x = d.loc[d[label].eq(1)]
    counts = x.groupby("source_type").size()
    useful = counts[counts>=2]
    return {"screen_passed":len(x), "types_with_passed":len(counts),
            "sample_after_min_2":int(useful.sum()), "types_after_min_2":len(useful),
            "hz_quantiles_0_25_50_75_100":x.f0_hz.quantile([0,.25,.5,.75,1]).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--wav-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    d = pd.read_csv(args.features, usecols=["sound_id","source_type","duration_30"])
    if len(d)!=4352 or not d.sound_id.is_unique:
        raise ValueError("Expected 4,352 distinct primary recordings")
    rows = []
    for r in d.itertuples():
        data, fs = sf.read(args.wav_root/(r.sound_id+".wav"))
        if fs != FS or data.ndim != 1:
            raise ValueError("Expected mono 48 kHz data")
        active = active_slice(data)
        if len(active) != round(r.duration_30*FS):
            raise ValueError("Duration mismatch: "+r.sound_id)
        rows.append(recording(active))
    d = pd.concat([d, pd.DataFrame(rows)], axis=1)
    args.out.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["source_type","duration_30"]).to_csv(args.out/"f0.csv",index=False)
    by_type = d.groupby("source_type").agg(n=("sound_id","size"),
                    eligible=("eligible","sum"), strict=("strict","sum"))
    by_type.to_csv(args.out/"f0_by_type.csv")
    s = {"n_primary":len(d), "duration_checks":len(d),
         "method":"Median repetition frequency; a candidate F0 only. Both screens use f0_hz.",
         "periodicity":"Normalized square difference function adapted from McLeod & Wyvill (ICMC 2005)",
         "sampling_hz":FS, "frame_samples":N, "hop_samples":H,
         "active_interval":"30 dB RMS trimming; use full frames only",
         "frame_level_relative_to_max_db":LEVEL_DB,
         "frame_peak_pick":"Shortest positive local peak at least 92% of maximum, quadratic interpolation. Max lag 960.",
         "competitor":"Reject if clarity gap to a rival peak is too small. A rival lies more than 0.08 periods away from any positive integer multiple.",
         "hz_range":[F_MIN,F_MAX], "rules":RULES, "stability":"Fraction within one semitone of the candidate median. Strict must also pass eligible and both medians must be within one semitone.",
         "insufficient_audible_frames":int(d.audible_frames.lt(3).sum()),
         "results":{k:coverage(d,k) for k in RULES}}
    (args.out/"f0_summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    print(json.dumps(s["results"],indent=2))


if __name__=="__main__":
    main()
