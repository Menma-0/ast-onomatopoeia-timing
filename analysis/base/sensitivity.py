"""Audit rating-based coverage and reproduce post hoc H1 and H4 sensitivity checks.

Use the published inventory to define coverage even if more waveforms are
available locally. No waveform outside this inventory enters any model.
Supply the primary timing table, katakana and rating files, primary waveforms
for timing spot checks, and waveforms and phoneme annotations for the two
matched recordings excluded from the primary sample.
"""
import argparse
import csv
import json
import math
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def source(sid):
    return sid.rsplit("/", 1)[0]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.reader(stream) if row]


def audit(jp, inventory, primary):
    groups, listeners, counts = defaultdict(list), {}, {}
    hidden, no_acc = set(), set()
    for file in sorted(jp.rglob("*.ono")):
        sid = file.relative_to(jp).with_suffix("").as_posix()
        if file.name == ".ono":
            hidden.add(sid)
        # The five files named just ".ono" pair with ".acc" in the same folder.
        ratings = file.with_name(file.name.removesuffix(".ono") + ".acc")
        responses = rows(file)
        ids = {r[1] for r in responses}
        if not responses or len(ids) != len(responses) or sid in counts:
            raise ValueError(f"Empty or duplicate annotation data for {sid}")
        groups[tuple((r[0], r[2]) for r in responses)].append(sid)
        listeners[sid] = {r[0] for r in responses}
        scores = defaultdict(list)
        if ratings.is_file():
            for rid, _, _, score in rows(ratings):
                if rid not in ids:
                    raise ValueError(f"Unknown response ID in ratings for {sid}")
                scores[rid].append(int(score))
        else:
            no_acc.add(sid)
        # Both thresholds apply to the same response. Avoid rounding the mean.
        passed = sum(int(conf) >= 4 and bool(scores[rid])
                     and sum(scores[rid]) >= 4 * len(scores[rid])
                     for _, rid, _, conf in responses)
        counts[sid] = (passed, len(responses))

    unique = {group[0] for group in groups.values() if len(group) == 1}
    qualified = {sid for sid, (passed, _) in counts.items() if passed}
    matched, unmatched = unique & inventory, unique - inventory
    if (len(counts), len(groups), len(unique), len(hidden)) != (9716, 6020, 5328, 5):
        raise ValueError("Check the annotation revision and include all hidden .ono files")
    if hidden & unique or (qualified ^ inventory) != hidden:
        raise ValueError("Check the rating files, including the five hidden .acc files")
    if (len(matched), len(unmatched), len(no_acc), len(no_acc & unmatched)) != (4354, 974, 19, 19):
        raise ValueError("The inventory or rating file coverage differs from the study release")
    if not primary <= matched or matched - primary != {"b1/particl1/087", "c4/phone3/042"}:
        raise ValueError("The primary IDs differ from the fixed study sample")

    def persons(sounds):
        return set().union(*(listeners[sid] for sid in sounds))

    kept, missing = persons(primary), persons(unmatched)
    details = {
        "annotation_files": len(counts),
        "distinct_response_sets": len(groups),
        "inventory_waveforms": len(inventory),
        "extension_only_files_in_shared_sets": len(hidden),
        "unique_response_sets": len(unique),
        "rating_rule": "At least one response with confidence >= 4 and mean acceptance >= 4.",
        "candidate_counts": {
            "qualifying_matched": len(matched & qualified),
            "qualifying_unmatched": len(unmatched & qualified),
            "no_qualifying_response_matched": len(matched - qualified),
            "no_qualifying_response_unmatched": len(unmatched - qualified),
        },
        "unmatched_with_rating_file": len(unmatched - no_acc),
        "unmatched_without_rating_file": len(unmatched & no_acc),
        "matched_outside_primary": len(matched - primary),
        "primary_recordings": len(primary),
        "primary_responses": sum(counts[sid][1] for sid in primary),
        "qualifying_primary_responses": sum(counts[sid][0] for sid in primary),
        "primary_listeners": len(kept),
        "unmatched_listeners": len(missing),
        "shared_listeners": len(kept & missing),
        "shared_types": len(set(map(source, primary)) & set(map(source, unmatched))),
    }
    return details, unique, unmatched, matched - primary


def duration_and_level(path):
    """Reconstruct the 30-dB active segment from centered RMS frames."""
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 48000):
            raise ValueError(f"Expected 48 kHz, mono, 16-bit PCM audio for {path.name}")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    signal = samples.astype(float) / 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 1024), 2048)[::512]
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    indices = np.flatnonzero(20 * np.log10(np.maximum(levels, 1e-5)
                                         / max(levels.max(), 1e-5)) > -30)
    active = signal[indices[0] * 512:(indices[-1] + 1) * 512]
    tail = active[-math.ceil(0.2 * len(active)):]

    def rms(x):
        return np.sqrt(np.mean(x ** 2) + 1e-12) + 1e-12

    return np.log(len(active) / 48000), 20 * np.log10(rms(tail) / rms(active))


def restore_h1(sid, args):
    jp_rows = rows(args.jp_root / (sid + ".ono"))
    en_rows = rows(args.en_root / (sid + ".ono"))
    if Counter((r[0], r[1]) for r in jp_rows) != Counter(
            (r[0], r[1]) for r in en_rows):
        raise ValueError(f"Inconsistent response identifiers for {sid}")
    by_listener = defaultdict(list)
    for listener, _, phones, _ in en_rows:
        tokens = phones.split()
        last = tokens[-1].removesuffix(":") if tokens else ""
        by_listener[listener].append(last in {"Q", "q", "ッ"})
    rate = np.mean([np.mean(values) for values in by_listener.values()])
    duration, level = duration_and_level(args.wav_root / (sid + ".wav"))
    return dict(sound_id=sid, source_type=source(sid), sokuon=rate,
                log_duration_30=duration, terminal_30=level)


def fit(frame, hypothesis):
    """Fit the contextual model in log units with source-type clustered CR1 errors."""
    h1 = hypothesis == "H1"
    subset = frame if h1 else frame[frame["onsets_0.20"] == 1]
    valid = subset.groupby("source_type").sound_id.transform("size") >= 2
    subset = subset.loc[valid]
    groups = subset.groupby("source_type")
    predictors = ["log_duration_30", "terminal_30"] if h1 else ["log_duration_30"]
    means = groups[predictors].transform("mean")
    x = np.column_stack((np.ones(len(subset)), subset[predictors] - means, means))
    y = subset["sokuon" if h1 else "long"].to_numpy() * 100
    w = 1 / groups.sound_id.transform("size").to_numpy()
    n, p = x.shape
    bread = np.linalg.inv(x.T @ (x * w[:, None]))
    beta = bread @ (x.T @ (w * y))
    scores = x * (w * (y - x @ beta))[:, None]
    sums = pd.DataFrame(scores).groupby(subset.source_type.to_numpy()).sum().to_numpy()
    g = len(sums)
    covariance = bread @ (sums.T @ sums) @ bread * (g / (g - 1) * (n - 1) / (n - p))
    half = t.ppf(.975, g - 1) * np.sqrt(covariance[1, 1])
    scale = np.log(2)
    return dict(hypothesis=hypothesis, n_sounds=n, n_source_types=g,
                estimate_pp=beta[1] * scale, ci95_low_pp=(beta[1] - half) * scale,
                ci95_high_pp=(beta[1] + half) * scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("jp-root", "en-root", "wav-root", "features", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    primary = set(json.loads((HERE / "primary_sound_ids.json").read_text(
        encoding="utf-8"))["reconstructed_primary_ids"])
    inventory = set((HERE / "waveform_ids.txt").read_text(encoding="utf-8").splitlines())
    data = pd.read_csv(args.features, usecols=["sound_id", "source_type", "log_duration_30",
                                             "terminal_30", "onsets_0.20", "sokuon", "long"])
    if (not data.sound_id.is_unique or set(data.sound_id) != primary
            or not (data.sound_id.map(source) == data.source_type).all()
            or not np.isfinite(data.drop(columns=["sound_id", "source_type"])).all().all()):
        raise ValueError("Check the primary timing table and its source-type labels")
    details, unique, unmatched, extra = audit(args.jp_root, inventory, primary)
    candidates, missing, used = [Counter(map(source, ids)) for ids in (unique, unmatched, primary)]
    subsets = {
        "primary": set(candidates),
        "at_most_half_unmatched": {s for s, n in candidates.items() if 2 * missing[s] <= n},
        "all_candidates_retained": {s for s, n in candidates.items() if used[s] == n},
        "types_with_unmatched_recordings": set(missing),
    }
    results = []
    for name, types in subsets.items():
        frame = data[data.source_type.isin(types)]
        for h in ("H1", "H4"):
            results.append(dict(sample=name, **fit(frame, h)))

    # Cross-check the independent PCM implementation against the primary table.
    checks = data.sort_values("sound_id").iloc[::41]
    for row in checks.itertuples():
        np.testing.assert_allclose(duration_and_level(args.wav_root / (row.sound_id + ".wav")),
                                   [row.log_duration_30, row.terminal_30], rtol=0, atol=1e-7)
    details["primary_timing_spot_checks"] = len(checks)
    restored = pd.DataFrame([restore_h1(sid, args) for sid in sorted(extra)])
    full = pd.concat([data, restored], ignore_index=True)
    results.append(dict(sample="all_matched_recordings", **fit(full, "H1")))
    output = {
        "scope": "Primary estimates and post hoc sensitivity analyses of overlapping samples.",
        "unit": "Within-type change in percentage points per doubling of active duration.",
        "interval": "Pointwise 95% t interval with clustering by source type.",
        "selection": details,
        "models": results,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    text = json.dumps(output, indent=2, allow_nan=False, default=float)
    (args.out / "sensitivity.json").write_text(text + "\n", encoding="utf-8")
    pd.DataFrame(results).to_csv(args.out / "sensitivity.csv", index=False, float_format="%.6f")
    print(text)


if __name__ == "__main__":
    main()
