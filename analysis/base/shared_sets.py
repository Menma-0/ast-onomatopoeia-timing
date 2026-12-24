"""Add one observation per shared response set to the primary timing sample.

Run alongside reanalyze_timing.py and sensitivity.py with the study inventories.
The optional cache contains one aggregate per response set for local reuse.
"""
import argparse
import json
import math
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from reanalyze_timing import as_doubling, build_labels, fit_model, measure_sound
from sensitivity import rows, source

HERE = Path(__file__).resolve().parent


def shared_groups(jp_root, inventory, primary):
    # Group before matching waveforms. This includes the five files named ".ono".
    groups, seen, hidden = defaultdict(list), set(), set()
    for file in sorted(jp_root.rglob("*.ono")):
        sid = file.relative_to(jp_root).with_suffix("").as_posix()
        answers = rows(file)
        if sid in seen or not answers or any(len(r) != 4 for r in answers):
            raise ValueError(f"Duplicate ID or invalid responses for {sid}")
        seen.add(sid)
        if file.name == ".ono":
            hidden.add(sid)
        groups[tuple((r[0], r[2]) for r in answers)].append(sid)

    shared = [v for v in groups.values() if len(v) > 1]
    unique = {v[0] for v in groups.values() if len(v) == 1}
    if (len(seen), len(shared), sum(map(len, shared)), len(hidden)) != (9716, 692, 4388, 5):
        raise ValueError("Check the annotation release, including hidden .ono files")
    if (not inventory <= seen or not primary <= (unique & inventory)
            or (unique & inventory) - primary != {"b1/particl1/087", "c4/phone3/042"}):
        raise ValueError("Primary or inventory membership differs from the study")
    if any(len(set(map(source, group))) != 1 for group in shared):
        raise ValueError("A shared response set spans multiple source types")

    matched = [[s for s in group if s in inventory] for group in shared]
    partial = [v for v, m in zip(shared, matched) if 0 < len(m) < len(v)]
    if {s for v in partial for s in v if s not in inventory} != hidden:
        raise ValueError("Unexpected partial-set coverage")
    retained = [m for m in matched if m]
    flow = dict(shared_files=sum(map(len, shared)), shared_sets=len(shared),
                matched_files=sum(map(len, retained)), sets_with_waveforms=len(retained),
                complete_sets=len(retained) - len(partial), partial_sets=len(partial),
                sets_without_waveforms=len(shared) - len(retained))
    return retained, flow


def response_signature(sid, jp_root, en_root):
    jp = rows(jp_root / (sid + ".ono"))
    en = rows(en_root / (sid + ".ono"))
    if any(len(r) != 4 or not all(c.strip() for c in r) for r in jp + en):
        raise ValueError(f"Incomplete response for {sid}")
    phones = {rid: (worker, tuple(seq.split())) for worker, rid, seq, _ in en}
    if (len(phones) != len(en) or len({r[1] for r in jp}) != len(jp)
            or {(r[0], r[1]) for r in jp} != {(r[0], r[1]) for r in en}):
        raise ValueError(f"Inconsistent response IDs for {sid}")
    return tuple((worker, word, phones[rid][1]) for worker, rid, word, _ in jp)


def pool(groups, args):
    # Each representative supplies a response only after verifying equivalence.
    for group in groups:
        if len({response_signature(s, args.jp_root, args.en_root) for s in group}) != 1:
            raise ValueError("Inconsistent listener, spelling or phoneme data in shared set")
    labels, _, _ = build_labels([g[0] for g in groups], args.jp_root, args.en_root)
    items = [(sid, args.wav_root / (sid + ".wav")) for g in groups for sid in g]
    with ProcessPoolExecutor(max_workers=args.processes,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        features = {r["sound_id"]: r for r in executor.map(measure_sound, items, chunksize=12)}
    if len(features) != len(items):
        raise ValueError("Repeated waveform ID")
    pooled = []
    for group in groups:
        members = [features[s] for s in group]
        pooled.append(dict(
            sound_id=group[0],
            log_duration_30=math.log(mean(m["duration_30"] for m in members)),
            terminal_30=mean(m["terminal_30"] for m in members),
            single_onset=all(m["onsets_0.20"] == 1 for m in members),
            n_waveforms=len(members), shared=True,
        ))
    return labels.merge(pd.DataFrame(pooled), on="sound_id", validate="one_to_one")


def estimate(frame, hypothesis):
    h1 = hypothesis == "H1"
    subset = frame if h1 else frame.loc[frame.single_onset]
    work = subset.loc[subset.groupby("source_type").sound_id.transform("size") >= 2]
    predictors = ["log_duration_30", "terminal_30"] if h1 else ["log_duration_30"]
    fit = fit_model(work, "sokuon" if h1 else "long", predictors)["within:log_duration_30"]
    effect = as_doubling(fit)
    return dict(
        before_type_filter=dict(observations=len(subset), shared_sets=int(subset.shared.sum()),
                                source_types=int(subset.source_type.nunique())),
        observations=len(work), shared_sets=int(work.shared.sum()),
        unique_recordings=int((~work.shared).sum()), waveforms=int(work.n_waveforms.sum()),
        source_types=fit["n_types"], estimate_pp=effect["estimate"],
        ci95_low_pp=effect["low"], ci95_high_pp=effect["high"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("jp-root", "en-root", "wav-root", "features", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--cache", type=Path, help="Temporary directory for pooled sets")
    args = parser.parse_args()
    primary = json.loads((HERE / "primary_sound_ids.json").read_text(encoding="utf-8"))
    ids = primary["reconstructed_primary_ids"]
    wavs = (HERE / "waveform_ids.txt").read_text(encoding="utf-8").splitlines()
    if len(ids) != len(set(ids)) or len(wavs) != len(set(wavs)) or len(wavs) != 8542:
        raise ValueError("Check study ID lists")
    groups, flow = shared_groups(args.jp_root, set(wavs), set(ids))
    base = pd.read_csv(args.features, usecols=["sound_id", "source_type", "n_workers",
                                             "log_duration_30", "terminal_30", "onsets_0.20",
                                             "sokuon", "long"])
    if (set(base.sound_id) != set(ids) or not base.sound_id.is_unique
            or not np.isfinite(base["onsets_0.20"]).all()):
        raise ValueError("Check primary timing table")
    base["single_onset"] = base["onsets_0.20"] == 1
    base["shared"], base["n_waveforms"] = False, 1
    combined = pd.concat([base, pool(groups, args)], ignore_index=True)
    if (not combined.sound_id.is_unique or len(combined) != len(base) + len(groups)
            or not (combined.sound_id.map(source) == combined.source_type).all()
            or not np.isfinite(combined[["log_duration_30", "terminal_30"]]).all().all()
            or not (combined.n_workers > 0).all()
            or not all(combined[c].between(0, 1).all() for c in ("sokuon", "long"))):
        raise ValueError("Invalid observations, rates or acoustic predictors")
    if args.cache is not None:
        # Only one row per matched set is needed for the further slope contrasts.
        cols = ["source_type", "sound_id", "sokuon", "long", "terminal_30",
                "single_onset", "log_duration_30"]
        combined.loc[combined.shared, cols].to_csv(args.cache / "pooled.csv", index=False)
    output = dict(
        units="Within-type percentage points per doubling of active duration",
        interval="95% CI with CR1 standard errors clustered by source type and t(G-1)",
        pooling="One row per set, log of mean duration (s), mean terminal level (dB). "
                "H4 requires one detected onset in every matched waveform.",
        coverage=flow,
        primary={h: estimate(base, h) for h in ("H1", "H4")},
        primary_plus_shared={h: estimate(combined, h) for h in ("H1", "H4")},
    )
    out = args.out if args.out.suffix == ".json" else args.out / "shared_sets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(output, indent=2, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
