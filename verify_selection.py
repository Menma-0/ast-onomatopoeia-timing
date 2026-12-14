"""Verify sample selection from the original katakana files and timing output.

Run after reanalyze_timing.py. Only the Python standard library is needed.
Identifiers and aggregate counts are written to sample_flow.json.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def source(sound_id):
    return sound_id.rsplit("/", 1)[0]


def describe(ids):
    return {"n_sounds": len(ids), "n_source_types": len({source(i) for i in ids})}


def distinct(values, name):
    ids = set(values)
    if len(ids) != len(values):
        raise ValueError(f"Repeated sound identifier in {name}")
    return ids


def annotations(root):
    groups, diversity, extension_only = defaultdict(list), {}, set()
    # pathlib's rglob includes hidden files whose entire name is ".ono".
    for file in sorted(root.rglob("*.ono")):
        relative = file.relative_to(root)
        sid = relative.with_suffix("").as_posix()
        if file.name == ".ono":
            extension_only.add(sid)
        if sid in diversity:
            raise ValueError(f"Duplicate annotation key for {relative}")
        with file.open(encoding="utf-8-sig", newline="") as stream:
            pairs = tuple((r[0], r[2]) for r in csv.reader(stream) if len(r) >= 3)
        if not pairs:
            raise ValueError(f"Empty response set in {relative}")
        groups[pairs].append(sid)
        forms = Counter(word.strip() for _, word in pairs)
        diversity[sid] = (len(forms), max(forms.values()) / len(pairs), len(pairs))
    singletons = {items[0] for items in groups.values() if len(items) == 1}
    shared = [items for items in groups.values() if len(items) > 1]
    if len(extension_only) != 5 or extension_only & singletons:
        raise ValueError("Expected five extension-only .ono files, all in shared sets")
    all_types = {source(i) for i in diversity}
    info = dict(n_files=len(diversity), n_source_types=len(all_types),
                n_response_sets=len(groups), n_shared_sets=len(shared),
                n_files_in_shared_sets=sum(map(len, shared)),
                n_extension_only_files=len(extension_only),
                n_extension_only_in_shared_sets=len(extension_only - singletons),
                source_types_without_singletons=sorted(all_types - {source(i) for i in singletons}))
    return singletons, diversity, info


def duration_summary(ids, samples):
    by_type = defaultdict(list)
    for sid in ids:
        by_type[source(sid)].append(samples[sid])
    if any(len(values) < 2 for values in by_type.values()):
        raise ValueError("Each type must contain at least two eligible sounds")
    ratios = [max(v) - 2 * min(v) for v in by_type.values()]
    return dict(**describe(ids), types_spanning_doubling=sum(d >= 0 for d in ratios),
                types_exactly_doubling=sum(d == 0 for d in ratios))


def timing_features(file, retained):
    samples, single_onsets = {}, set()
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sid = row["sound_id"]
            if sid in samples or row["source_type"] != source(sid):
                raise ValueError(f"Repeated identifier or incorrect source type for {sid}")
            length = float(row["duration_30"]) * 48000
            if length <= 0 or not math.isclose(length, round(length), abs_tol=1e-7, rel_tol=0):
                raise ValueError(f"Invalid active duration for {sid}")
            samples[sid] = round(length)
            if float(row["onsets_0.20"]) == 1:
                single_onsets.add(sid)
    if set(samples) != retained:
        raise ValueError("Timing feature IDs differ from the fixed primary sample")
    counts = Counter(map(source, single_onsets))
    h4 = {sid for sid in single_onsets if counts[source(sid)] >= 2}
    return {"H1": duration_summary(retained, samples),
            "single_onset_before_type_filter": describe(single_onsets),
            "H4": duration_summary(h4, samples)}


def verify(jp_root, features):
    primary = json.loads((HERE / "primary_sound_ids.json").read_text(encoding="utf-8"))
    retained = distinct(primary["reconstructed_primary_ids"], "primary_sound_ids.json")
    wavs = distinct((HERE / "waveform_ids.txt").read_text(encoding="utf-8").splitlines(),
                    "waveform_ids.txt")
    eligible, diversity, info = annotations(jp_root)
    present = eligible & wavs
    if not retained <= present:
        raise ValueError("Primary IDs must have a unique response set and a inventory waveform")
    if present - retained != {"b1/particl1/087", "c4/phone3/042"}:
        raise ValueError("The excluded IDs differ from the study selection")
    return {
        "annotations": info,
        "unique_response_sets": describe(eligible),
        "n_inventory_waveforms": len(wavs),
        "missing_waveforms": describe(eligible - wavs),
        "available_unique": describe(present),
        "excluded_spectral_record_ids": sorted(present - retained),
        "retained": describe(retained),
        "diversity": {
            "n_responses": sum(diversity[sid][2] for sid in retained),
            "median_distinct_forms_per_sound": median(diversity[sid][0] for sid in retained),
            "median_most_frequent_form_share": median(diversity[sid][1] for sid in retained),
        },
        **timing_features(features, retained),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jp-root", type=Path, required=True,
                        help="Katakana nospeech/drysrc directory, including hidden .ono files")
    parser.add_argument("--features", type=Path, required=True, help="timing_sound_features.csv")
    parser.add_argument("--out", type=Path, required=True, help="Output directory or JSON filename")
    args = parser.parse_args()
    check = verify(args.jp_root, args.features)
    out = args.out if args.out.suffix == ".json" else args.out / "sample_flow.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(check, indent=2, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
