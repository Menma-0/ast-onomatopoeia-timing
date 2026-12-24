"""Reconstruct recording summaries in memory from the primary waveforms and pinned ZIP."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
import math
import zipfile

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

import f0
from extend_analysis import response_data, spectrum
from reanalyze_timing import annotation_rows


def audio(item):
    sid, path = item
    samples, sr = sf.read(path)
    if sr != f0.FS or samples.ndim != 1 or sf.info(path).subtype != "PCM_16":
        raise ValueError("Expected mono 48 kHz, 16-bit PCM WAV input")
    active = f0.active_slice(samples)
    periodic = f0.recording(active)

    def rms(y):
        return np.sqrt(np.mean(y**2) + 1e-12) + 1e-12

    terminal = 20 * np.log10(rms(active[-math.ceil(len(active) * .20):]) / rms(active))
    frames = librosa.onset.onset_detect(
        y=samples, sr=sr, hop_length=240, backtrack=True,
        pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=.20, wait=3,
    )
    onsets = np.unique(frames[frames * 240 < len(samples)]).size
    _, low, centroid, peak, reliable = spectrum(item)
    power = np.abs(librosa.stft(active, n_fft=2048, hop_length=256))**2
    freq = np.fft.rfftfreq(2048, 1 / sr)
    return dict(sound_id=sid, duration=np.log2(len(active) / sr), terminal=terminal,
                onsets=onsets, low500=low, low1000=power[freq < 1000].sum() / power.sum(),
                centroid=centroid / np.log10(2), peak=peak / np.log(2) if reliable else np.nan,
                period=np.log2(periodic["f0_hz"]), strict=periodic["strict"])


def ratings(archive, jp, primary, inventory):
    """Compare the two mean-acceptance rules on every singleton response set."""
    groups = defaultdict(list)
    for path in archive.namelist():
        if path.startswith(jp.at) and path.endswith(".ono"):
            sid = path[len(jp.at):-4]
            key = tuple((w, word) for w, _, word, _ in annotation_rows(jp / (sid + ".ono")))
            groups[key].append(sid)
    if sum(map(len, groups.values())) != 9716:
        raise ValueError("Unexpected Japanese annotation inventory")
    summary = defaultdict(Counter)
    for ids in groups.values():
        if len(ids) != 1:
            continue
        sid, = ids
        category = "primary" if sid in primary else "excluded" if sid in inventory else "unavailable"
        tally = summary[category]
        tally["recordings"] += 1
        answers = {i: (w, word, int(conf))
                   for w, i, word, conf in annotation_rows(jp / (sid + ".ono"))}
        votes = defaultdict(lambda: defaultdict(list))
        acc = jp / (sid + ".acc")
        if acc.exists():
            for i, word, rater, value in annotation_rows(acc):
                author, original, conf = answers[i]
                if author == rater or word != original or conf < 4 or not 1 <= int(value) <= 5:
                    raise ValueError("Unexpected acceptance row")
                votes[i][rater].append(int(value))
        rows_eligible = raters_eligible = 0
        for by_rater in votes.values():
            lists = by_rater.values()
            by_row = sum(map(sum, lists)) >= 4 * sum(map(len, lists))
            # Preserve the exact threshold even with repeated, unequal denominators.
            by_id = sum(Fraction(sum(v), len(v)) for v in lists) >= 4 * len(lists)
            tally["rated_responses"] += 1
            tally["repeated_rater"] += int(any(len(v) > 1 for v in lists))
            tally["changed_responses"] += int(by_row != by_id)
            rows_eligible += by_row
            raters_eligible += by_id
        if bool(rows_eligible) != (sid in inventory):
            raise ValueError("All-row acceptance rule disagrees with inventory")
        tally["eligible_responses_by_row"] += rows_eligible
        tally["eligible_responses_by_rater"] += raters_eligible
        tally["lost_recordings"] += int(rows_eligible > 0 and raters_eligible == 0)
        tally["gained_recordings"] += int(rows_eligible == 0 and raters_eligible > 0)
    return dict(summary)


def reconstruct(base, archive, wav_root):
    keys = sorted(json.loads((base / "primary_sound_ids.json").read_text())["reconstructed_primary_ids"])
    inventory = set((base / "waveform_ids.txt").read_text().splitlines())
    if len(keys) != 4352 or len(set(keys)) != len(keys) or not set(keys) <= inventory:
        raise ValueError("Check the primary recording list")
    items = [(key, wav_root / (key + ".wav")) for key in keys]
    if not all(path.is_file() for _, path in items):
        raise FileNotFoundError("Check the waveform root and primary recording inventory")
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = pool.map(audio, items, chunksize=16)
        with zipfile.ZipFile(archive) as z:
            root = zipfile.Path(z, "RWCPSSD_Onomatopoeia-f5b652bec9d9efda02df883800b8621b8e9c08a4/")
            jp, en = (root / ("RWCP_SSD_Onomatopoeia_" + lang) / "nospeech" / "drysrc"
                      for lang in ("jp", "en"))
            if not jp.is_dir() or not en.is_dir():
                raise ValueError("Expected the pinned GitHub annotation ZIP")
            counts = ratings(z, jp, set(keys), inventory)
            labels, _, _ = response_data(keys, jp, en)
        print("Acceptance and response summaries ready.", flush=True)
        features = pd.DataFrame(list(rows))
    data = features.merge(labels, on="sound_id", validate="one_to_one")
    if len(data) != len(keys):
        raise ValueError("Unmatched primary recordings")
    return data.rename(columns={"sokuon": "H1", "long": "H4", "voicing": "H3"}), counts
