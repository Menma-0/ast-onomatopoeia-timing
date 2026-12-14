"""Fit H1–H5 separately for the 974 recordings outside the study inventory.

Use the original katakana and phoneme annotations and the corresponding licensed
48 kHz mono PCM WAVs. All 974 files must be present before any model is fit.
The recordings are disjoint from the primary sample, but listeners and source
types overlap. The analysis is an additional within-corpus check.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from verify_selection import annotations, describe, distinct

HERE = Path(__file__).resolve().parent


def additional_ids(jp_root):
    eligible, _, counts = annotations(jp_root)
    historical = distinct((HERE / "waveform_ids.txt").read_text(
        encoding="utf-8").splitlines(), "waveform_ids.txt")
    primary = distinct(json.loads((HERE / "primary_sound_ids.json").read_text(
        encoding="utf-8"))["reconstructed_primary_ids"], "primary_sound_ids.json")
    if (counts["n_files"] != 9716 or counts["n_response_sets"] != 6020
            or len(eligible) != 5328 or len(historical) != 8542 or len(primary) != 4352
            or not primary <= eligible & historical
            or (eligible & historical) - primary != {"b1/particl1/087", "c4/phone3/042"}):
        raise ValueError("The annotation set or inventory differs from the reference selection.")
    # The two exclusions for missing spectral records have waveforms in the inventory and are ineligible.
    targets = eligible - historical
    if describe(targets) != {"n_sounds": 974, "n_source_types": 72} or targets & primary:
        raise ValueError("Unexpected sample size, source types, or overlap with the primary IDs.")
    return sorted(targets)


def measure(item):
    from reanalyze_timing import measure_sound
    from extend_analysis import spectrum
    row = measure_sound(item)
    row["low_ratio"] = spectrum(item)[1]
    return row


def analyze(ids, items, args):
    import numpy as np
    import pandas as pd
    import soundfile as sf
    from extend_analysis import planned_fits, response_data

    for sid, path in items:
        meta = sf.info(path)
        if (meta.samplerate != 48000 or meta.channels != 1 or meta.subtype != "PCM_16"
                or meta.frames < 1 or meta.format not in {"WAV", "WAVEX"}):
            raise ValueError(f"Expected a nonempty 48 kHz, mono, 16-bit PCM WAV for {sid}")
    sounds, listeners, counts = response_data(ids, args.jp_root, args.en_root)
    if set(sounds.sound_id) != set(ids) or any(counts[sid][0] == 0 for sid in ids):
        raise ValueError("Every additional recording must have matching annotated responses.")
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        measures = pd.DataFrame(pool.map(measure, items, chunksize=12))
    data = sounds.merge(measures, on="sound_id", validate="one_to_one")
    data["log1p_onsets"] = np.log1p(data["onsets_0.20"])
    columns = ["log_duration_30", "terminal_30", "low_ratio", "log1p_onsets",
               "sokuon", "long", "voicing", "mora"]
    if len(data) != len(ids) or not np.isfinite(data[columns].to_numpy()).all():
        raise ValueError("Incomplete additional sample or nonfinite measures. No models were fit.")
    # The shared fitting routine re-estimates type means, scales, and weights
    # in each eligible subset. It excludes types with fewer than two sounds
    # and applies separate Holm corrections for source-only and two-way tests.
    rows, _ = planned_fits(data, listeners)
    return {"sample": "Additional recordings outside the inventory waveform inventory",
            "scope": "Recordings are disjoint. Listeners and source types overlap.",
            "before_model_specific_filters": describe(ids),
            "n_listeners": int(listeners.worker_id.nunique()),
            "n_responses": sum(counts[sid][0] for sid in ids),
            "planned": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("jp-root", "en-root", "wav-root"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Separate output directory")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    ids = additional_ids(args.jp_root)
    items = [(sid, args.wav_root / (sid + ".wav")) for sid in ids]
    missing = sum(not path.is_file() for _, path in items)
    if missing:
        print(f"Missing {missing} of {len(ids)} additional WAV files. "
              "The complete sample is required. No models were fit and no results were written.",
              file=sys.stderr)
        return 2
    result = analyze(ids, items, args)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "additional_sample_results.json"
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote aggregate estimates to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
