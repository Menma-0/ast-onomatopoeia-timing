"""Post hoc H2 sensitivity analysis using the terminal envelope slope.

The signed rate is positive for declining levels. The regression uses all
centers in the final fifth, including those below the trimming threshold.
Overlapping windows may extend beyond the final fifth or the active interval.
This smoothed trend does not directly measure perceived abruptness.
Refit the terminal-level model separately on the very same recordings,
recomputing type means, weights and both standard deviations in that subset.
"""
import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

FS, FRAME, HOP = 48000, 2048, 512
MIN_CENTERS = 3  # A two-point line would have no residual degrees of freedom.


def measure(path, duration):
    """Rebuild the primary active interval and fit a line through frame levels."""
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, FS):
            raise ValueError(f"Expected 48 kHz mono 16-bit PCM in {path.name}")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    signal = pcm.astype(float) / 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(signal, FRAME // 2), FRAME
    )[::HOP]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-5) / max(rms.max(), 1e-5))
    over = np.flatnonzero(db > -30)
    start = over[0] * HOP
    end = min((over[-1] + 1) * HOP, len(signal))
    if end - start != round(duration * FS):
        raise ValueError(f"Active duration differs from primary analysis for {path}")
    tail_start = end - math.ceil(0.2 * (end - start))
    centers = np.arange(db.size) * HOP
    keep = (centers >= tail_start) & (centers < end)
    if keep.sum() < MIN_CENTERS:
        return np.nan
    times = centers[keep] / FS
    dt = times - times.mean()
    levels = db[keep]
    return -float(dt @ (levels - levels.mean()) / (dt @ dt))


def estimate(sample, predictor):
    """Use the H2 weights and within/between decomposition on eligible cases."""
    predictors = ["log_duration_30", predictor]
    groups = sample.groupby("source_type")
    weights = 1.0 / groups["sound_id"].transform("size").to_numpy()
    means = groups[predictors].mean()
    centered = groups[predictors].transform("mean").to_numpy()
    within = sample[predictors].to_numpy() - centered
    between = centered - means.mean().to_numpy()
    within_sd = np.sqrt(np.average(within ** 2, axis=0, weights=weights))
    between_sd = means.std(ddof=1).to_numpy()
    x = np.column_stack((np.ones(len(sample)), within / within_sd, between / between_sd))
    fit = sm.WLS(100 * sample.sokuon.to_numpy(), x, weights=weights).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups.ngroup().to_numpy(), "use_correction": True,
                  "df_correction": True},
        use_t=True,
    )
    if fit.df_resid_inference != len(means) - 1:
        raise ValueError("Expected source-type degrees of freedom")

    def report(index, sd):
        beta = fit.params[index]
        low, high = fit.conf_int(alpha=.05)[index]

        def scale(factor):
            return {"estimate": beta * factor, "low": low * factor, "high": high * factor}

        if predictor == "terminal_30":
            return {"sd_db": sd, "pp_per_sd": scale(1), "pp_per_db": scale(1 / sd)}
        return {"sd_db_per_s": sd, "pp_per_sd": scale(1), "pp_per_100_db_per_s": scale(100 / sd)}

    return {"within": report(2, within_sd[1]), "between": report(4, between_sd[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=Path(__file__).with_name("primary_sound_ids.json"))
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    primary = json.loads(args.audit.read_text(encoding="utf-8"))["reconstructed_primary_ids"]
    data = pd.read_csv(args.features)
    if len(data) != 4352 or data.sound_id.duplicated().any() or set(data.sound_id) != set(primary):
        raise ValueError("Expected the fixed primary sample of 4,352 recordings")
    if any(row.source_type != row.sound_id.rsplit("/", 1)[0] for row in data.itertuples()):
        raise ValueError("Source types must match the recording identifiers")
    np.testing.assert_allclose(np.log(data.duration_30), data.log_duration_30, atol=1e-12)
    if not data.sokuon.between(0, 1).all():
        raise ValueError("Expected sokuon proportions in [0, 1]")
    if not np.isfinite(data.terminal_30).all():
        raise ValueError("Missing terminal level in the primary sample")
    data["decay"] = [measure(args.wav_root / (row.sound_id + ".wav"), row.duration_30)
                     for row in data.itertuples()]
    eligible = data.dropna(subset=["decay"])
    sample = eligible[eligible.groupby("source_type").sound_id.transform("size") >= 2]
    results = {
        "measure": "Negative dB/s slope of RMS levels at frame centers in the final fifth",
        "adjustment": "Within- and between-type log active duration, 30 dB threshold",
        "interval": "Pointwise 95% CI, CR1 by source type, t with G-1 df",
        "outcome": "Word-final sokuon rate, percentage points",
        "primary_sounds": len(data),
        "primary_types": data.source_type.nunique(),
        "excluded_fewer_than_three_centers": len(data) - len(eligible),
        "excluded_singleton_sounds": len(eligible) - len(sample),
        "n_sounds": len(sample),
        "n_source_types": sample.source_type.nunique(),
        **estimate(sample, "decay"),
        "matched_terminal_level": {
            "measure": "Terminal RMS level relative to the active interval in dB",
            **estimate(sample, "terminal_30"),
        },
    }
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "terminal_decay.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
