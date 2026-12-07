"""Recompute the October 21–22 timing models and their sensitivity analyses."""

import argparse
import csv
import json
import math
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import statsmodels
import statsmodels.api as sm


VOWELS = set("aiueo")
TRIMS = (25, 30, 35)
DELTAS = (0.15, 0.20, 0.25)
EPS = 1e-12


def annotation_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) == 4:
                yield [cell.strip() for cell in row]


def response_features(surface, phonemes):
    last = phonemes[-1].removesuffix(":") if phonemes else ""
    sokuon = int(last in {"Q", "q", "ッ"})
    long = int(
        "ー" in surface or "ｰ" in surface or "H" in phonemes
        or any(p.endswith(":") for p in phonemes)
        or any(a == b and a in VOWELS for a, b in zip(phonemes, phonemes[1:]))
    )
    vowel_long = int(any(f"{vowel}:" in phonemes for vowel in VOWELS))
    short_tokens = VOWELS | {"N", "Q", "q", "ン", "ッ", "H", ":"}
    long_tokens = {f"{p}:" for p in VOWELS | {"N", "Q", "q"}}
    mora = sum(int(p in short_tokens) + 2 * int(p in long_tokens) for p in phonemes)
    return np.array([sokuon, long, vowel_long, mora], dtype=float)


def build_labels(ids, jp_root, en_root):
    data = []
    total_tokens = 0
    total_workers = set()
    for sound_id in ids:
        relative = Path(sound_id + ".ono")
        phoneme_map = {answer: seq for _, answer, seq, _ in annotation_rows(en_root / relative)}
        workers = {}
        for worker, answer, surface, _ in annotation_rows(jp_root / relative):
            features = response_features(surface, phoneme_map[answer].split())
            workers.setdefault(worker, []).append(features)
            total_tokens += 1
        total_workers.update(workers)
        sound = np.mean([np.mean(responses, axis=0) for responses in workers.values()], axis=0)
        data.append((sound_id, sound_id.rsplit("/", 1)[0], len(workers), *sound))
    return pd.DataFrame(
        data, columns=["sound_id", "source_type", "n_workers", "sokuon", "long", "vowel_long", "mora"]
    ), total_tokens, len(total_workers)


def measure_sound(item):
    sound_id, path = item
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 48_000:
        raise ValueError(f"{sound_id}: expected 48 kHz, got {rate}")
    waveform = waveform.mean(axis=1, dtype=np.float64)
    result = {"sound_id": sound_id}
    for threshold in TRIMS:
        trimmed, bounds = librosa.effects.trim(
            waveform, top_db=threshold, frame_length=2048, hop_length=512
        )
        # Use the saved analysis's cut segment and terminal-window definition.
        active = waveform[bounds[0]:bounds[1]]
        duration = len(trimmed) / rate
        tail = active[-math.ceil(0.20 * len(active)):]
        rms = math.sqrt(float(np.mean(active**2)) + EPS)
        tail_rms = math.sqrt(float(np.mean(tail**2)) + EPS)
        result[f"duration_{threshold}"] = duration
        result[f"log_duration_{threshold}"] = math.log(duration)
        result[f"terminal_{threshold}"] = 20 * math.log10((tail_rms + EPS) / (rms + EPS))
    hop = int(round(0.005 * rate))
    envelope = librosa.onset.onset_strength(y=waveform, sr=rate, hop_length=hop)
    for delta in DELTAS:
        frames = librosa.onset.onset_detect(
            onset_envelope=envelope, sr=rate, hop_length=hop, backtrack=True,
            pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=delta, wait=3, units="frames",
        )
        samples = librosa.frames_to_samples(frames, hop_length=hop)
        result[f"onsets_{delta:.2f}"] = len(np.unique(samples[(samples >= 0) & (samples < len(waveform))]))
    return result


def fit_model(data, outcome, predictors, *, robust=True):
    by_type = data.groupby("source_type", sort=False)
    work = by_type.filter(lambda group: len(group) >= 2).copy()
    by_type = work.groupby("source_type", sort=False)
    weights = 1.0 / by_type["sound_id"].transform("size")
    columns = [np.ones(len(work))]
    names = ["intercept"]
    scales = {}
    for predictor in predictors:
        type_means = by_type[predictor].mean()
        group_mean = by_type[predictor].transform("mean")
        deviations = work[predictor] - group_mean
        within_sd = math.sqrt(np.average(deviations**2, weights=weights))
        between_sd = type_means.std(ddof=1)
        columns.extend([deviations / within_sd, (group_mean - type_means.mean()) / between_sd])
        for component, scale in (("within", within_sd), ("between", between_sd)):
            name = f"{component}:{predictor}"
            names.append(name)
            scales[name] = scale
    design = pd.DataFrame(np.column_stack(columns), columns=names, index=work.index)
    model = sm.WLS(work[outcome], design, weights=weights).fit()
    if robust:
        model = model.get_robustcov_results(
            cov_type="cluster", groups=work["source_type"].to_numpy(), use_correction=True, use_t=True
        )
    intervals = np.asarray(model.conf_int())
    result = {}
    for j, name in enumerate(names[1:], start=1):
        beta, low, high = float(model.params.iloc[j] if not robust else model.params[j]), *intervals[j]
        result[name] = {
            "estimate": beta, "low": float(low), "high": float(high), "scale": scales[name],
            "n_sounds": len(work), "n_types": int(by_type.ngroups),
        }
    return result


def timing_fit(data, threshold, delta, *, strict=False, robust=True):
    duration = f"log_duration_{threshold}"
    terminal = f"terminal_{threshold}"
    onset_column = f"onsets_{delta:.2f}"
    first = fit_model(data, "sokuon", [duration, terminal], robust=robust)
    second = fit_model(
        data[data[onset_column] == 1], "vowel_long" if strict else "long", [duration], robust=robust
    )
    return {"H1": first[f"within:{duration}"], "H2": first[f"within:{terminal}"],
            "H4": second[f"within:{duration}"]}


def as_doubling(fit):
    return {key: fit[key] * 100 * math.log(2) / fit["scale"]
            for key in ("estimate", "low", "high")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--wav-root", type=Path, required=True)
    parser.add_argument("--jp-root", type=Path, required=True)
    parser.add_argument("--en-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(json.loads(args.audit.read_text())["reconstructed_primary_ids"])
    labels, tokens, participants = build_labels(ids, args.jp_root, args.en_root)
    print(f"{len(labels)} sounds, {tokens} responses, {participants} workers", flush=True)

    items = [(sound_id, args.wav_root / (sound_id + ".wav")) for sound_id in ids]
    with ProcessPoolExecutor(
        max_workers=args.processes, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        wave_rows = []
        for i, row in enumerate(executor.map(measure_sound, items, chunksize=24), start=1):
            wave_rows.append(row)
            if i % 750 == 0:
                print(f"Measured {i}/{len(items)} waveforms", flush=True)
    data = labels.merge(pd.DataFrame(wave_rows), on="sound_id", validate="one_to_one")
    data["log1p_onsets"] = np.log1p(data["onsets_0.20"])
    data.to_csv(args.out / "timing_sound_features.csv", index=False)

    cases = (
        ("baseline", 30, 0.20, False),
        ("trim_25dB", 25, 0.20, False),
        ("trim_35dB", 35, 0.20, False),
        ("onset_delta_0.15", 30, 0.15, False),
        ("onset_delta_0.25", 30, 0.25, False),
        ("vowel_extension_only", 30, 0.20, True),
    )
    results = [{"scenario": name, "threshold": trim, "delta": delta, "vowel_only": strict,
               "models": timing_fit(data, trim, delta, strict=strict)}
               for name, trim, delta, strict in cases]
    baseline = results[0]["models"]
    mora = fit_model(data, "mora", ["log1p_onsets"])["within:log1p_onsets"]
    leave_one_out = []
    for hypothesis, subset, outcome, predictors in (
        ("H1", data, "sokuon", ["log_duration_30", "terminal_30"]),
        ("H4", data[data["onsets_0.20"] == 1], "long", ["log_duration_30"]),
    ):
        subset = subset.groupby("source_type").filter(lambda group: len(group) >= 2)
        for source_type, group in subset.groupby("source_type"):
            fit = fit_model(subset[subset["source_type"] != source_type], outcome, predictors, robust=False)
            value = as_doubling(fit["within:log_duration_30"])["estimate"]
            leave_one_out.append((hypothesis, source_type, len(group), value,
                                  value - as_doubling(baseline[hypothesis])["estimate"]))
    pd.DataFrame(
        leave_one_out, columns=["hypothesis", "omitted_source", "omitted_sounds", "pp_per_doubling", "change_pp"]
    ).to_csv(args.out / "leave_one_type_out.csv", index=False)
    summary = {
        "environment": {"python": platform.python_version(), "librosa": librosa.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "statsmodels": statsmodels.__version__, "soundfile": sf.__version__},
        "response_tokens": tokens, "workers": participants, "scenarios": results,
        "H5_recomputed": mora,
    }
    (args.out / "timing_reanalysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
