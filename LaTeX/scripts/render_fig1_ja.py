"""Plot the illustrative whistles and the H1 and H4 within-type associations.

Run with the primary timing_sound_features.csv and the same corpus roots
used by reanalyze_timing.py. Only an aggregate figure is written.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np
import pandas as pd
from scipy.io import wavfile

from figure_style import setup_japanese

BLACK = "#1c1d1f"
ORANGE = "#d56416"
BLUE = "#0082b7"
GRID = "#d2d2d2"
EXAMPLES = [("c3/whistle3/034", "o", BLACK), ("c3/whistle3/092", "s", ORANGE)]
WIDTH, HEIGHT = 468, 170  # points, about 165 by 60 mm at native size
FRAME, HOP = 2048, 512


def responses(root, sid):
    with (root / (sid + ".ono")).open(encoding="utf-8-sig", newline="") as src:
        rows = [tuple(c.strip() for c in row) for row in csv.reader(src) if len(row) == 4]
    if sorted(Counter(row[0] for row in rows).values()) != [3] * 7:
        raise ValueError(f"{sid}: expected seven listeners and three responses each")
    return {(worker, token): word for worker, token, word, score in rows}


def top_words(args, sid):
    jp, en = (responses(root, sid) for root in (args.jp_root, args.en_root))
    if jp.keys() != en.keys() or len(jp) != 21:
        raise ValueError(f"{sid}: mismatched annotation files")
    ranks = Counter(jp.values()).most_common()
    if ranks[1][1] <= ranks[2][1]:
        raise ValueError(f"{sid}: rank 2 is tied with rank 3")
    for word, count in ranks[:2]:
        codes = {en[k].replace(" ", "") for k, value in jp.items() if value == word}
        if len(codes) != 1:
            raise ValueError(f"{sid}: ambiguous phoneme code")
        yield word, codes.pop(), count


def japanese_font(path):
    """Return a font with all required katakana, or fall back to phoneme labels."""
    names = ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP",
             "Yu Gothic", "YuGothic", "IPAexGothic", "IPAGothic", "Meiryo")
    for name in ([None] if path else names):
        try:
            candidate = path or font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        font = font_manager.get_font(str(candidate))
        if all(font.get_char_index(ord(ch)) for ch in "ピッビーフィ"):
            return font_manager.FontProperties(fname=str(candidate))
    if path:
        raise ValueError("The supplied font lacks required katakana")
    print("No Japanese font found. Only the corpus phoneme codes will be displayed.")
    return None


def envelope(path, expected):
    sr, raw = wavfile.read(path)
    if sr != 48000 or raw.dtype != np.int16 or raw.ndim != 1:
        raise ValueError(f"Expected mono signed 16-bit PCM at 48 kHz in {path}")
    x = raw.astype(np.float64) / 32768
    # Frame centres and zero padding match librosa.effects.trim in the timing analysis.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, FRAME // 2), FRAME)[::HOP]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-5) / max(rms.max(), 1e-5))
    idx = np.flatnonzero(db > -30)
    start, stop = idx[0] * HOP, min(len(x), (idx[-1] + 1) * HOP)
    if not np.isclose((stop - start) / sr, expected):
        raise ValueError(f"Trimmed duration differs from timing_sound_features.csv for {path}")
    return np.arange(len(db)) * HOP / sr, db, start / sr, stop / sr


def axis(fig, x, y, width, height):
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(BLACK)
    ax.spines["bottom"].set_linewidth(.85)
    ax.tick_params(labelsize=7.2, length=2.6, pad=2.4, colors=BLACK)
    ax.tick_params(axis="y", length=0)
    ax.grid(which="major", lw=.43, color=GRID)
    ax.set_axisbelow(True)
    return ax


def label(fig, x, y, s, **kwargs):
    return fig.text(x / WIDTH, y / HEIGHT, s, color=BLACK, **kwargs)


def draw_word(fig, x, baseline, jpfont, answer):
    word, roman, count = answer
    if jpfont:
        # Outline the four short Japanese labels so the PDF is portable across readers.
        path = TextPath((0, 0), word, prop=jpfont, size=7.5)
        transform = Affine2D().translate(x, baseline).scale(1/WIDTH, 1/HEIGHT) + fig.transFigure
        fig.add_artist(PathPatch(path, transform=transform, color=BLACK, lw=0))
        x += 7.5 * len(word) + 1.5
    label(fig, x, baseline, f"{roman} ({count})", fontsize=7.2)


def plot_examples(fig, args, data, en):
    jpfont = japanese_font(args.jp_font)
    for idx, (sid, marker, color) in enumerate(EXAMPLES):
        bottom = 91 if idx == 0 else 27
        row = data.loc[sid]
        if row["onsets_0.20"] != 1 or row.n_workers != 7:
            raise ValueError(f"{sid}: unexpected onset or listener count")
        ts, db, start, stop = envelope(args.wav_root / (sid + ".wav"), row.duration_30)
        ax = axis(fig, 28, bottom, 137, 43)
        ax.axvspan(start, stop, color=color, alpha=.10, lw=0)
        ax.axhline(-30, color="#656565", lw=.7, ls=(0, (3, 2)))
        ax.plot(ts, db, color=color, lw=1.12)
        ax.set(xlim=(0, 1.2), ylim=(-72, 4), yticks=[-60, -30, 0], xticks=[0, .4, .8, 1.2])
        if idx == 0:
            ax.tick_params(axis="x", labelbottom=False, length=0)
        else:
            ax.set_xlabel("Time (s)" if en else "時間 (s)", labelpad=2.7)
        ax.plot(.024, 1.173, marker, color=color, markersize=5.8, transform=ax.transAxes, clip_on=False)
        baseline = bottom + 48
        label(fig, 37, baseline, f"{row.duration_30*1000:.0f} ms", fontsize=7.3, weight="bold")
        for x, word in zip((74, 119), top_words(args, sid)):
            draw_word(fig, x, baseline, jpfont, word)
    label(fig, 5.8, 80, "Relative RMS level (dB)" if en else "相対RMSレベル (dB)", rotation=90, ha="center", va="center", fontsize=8)


def plot_scatter(fig, data, column, left, en):
    subset = data if column == "sokuon" else data[data["onsets_0.20"] == 1]
    sizes = subset.groupby("source_type")["source_type"].transform("size")
    subset = subset[sizes >= 2].copy()
    groups = subset.groupby("source_type")
    x = (subset.log_duration_30 - groups.log_duration_30.transform("mean")) / np.log(2)
    y = 100 * (subset[column] - groups[column].transform("mean"))
    # The within-type columns are orthogonal to the intercept and type-level terms.
    # For H1 the displayed slope holds terminal level at the corresponding type mean.
    predictors = [x]
    if column == "sokuon":
        predictors.append(subset.terminal_30 - groups.terminal_30.transform("mean"))
    scale = 1 / np.sqrt(groups[column].transform("size").to_numpy())
    design = np.column_stack(predictors)
    slope = np.linalg.lstsq(design * scale[:, None], y * scale, rcond=None)[0][0]
    print(f"{column}: {len(subset)} sounds, {groups.ngroups} types, {slope:.6f} points/doubling")
    ax = axis(fig, left, 27, 122, 107)
    ax.set(xlim=(-2.1, 2.75), ylim=(-84, 84), xticks=[-2, -1, 0, 1, 2], yticks=[-80,-40,0,40,80])
    ax.axvline(0, lw=.65, color="#7b7b7b", zorder=1)
    ax.axhline(0, lw=.65, color="#7b7b7b", zorder=1)
    if x.min() <= -2.1 or x.max() >= 2.75 or y.abs().max() >= 84:
        raise ValueError("A point falls outside the publication axes. Check the input and limits.")
    ax.scatter(x, y, s=3.8, lw=0, color=BLUE, alpha=.32, zorder=2)
    line_x = np.array([x.min(), x.max()])
    ax.plot(line_x, slope * line_x, color=BLACK, lw=1.35, zorder=3,
            path_effects=[patheffects.withStroke(linewidth=2.35, foreground="white")])
    for sid, mark, color in EXAMPLES:
        ax.plot(x[sid], y[sid], marker=mark, color=color, mec="white", mew=.78, ms=6.8, zorder=4)
    if en:
        sub = "All onset counts" if column == "sokuon" else "One onset"
        text = f"{sub} ({len(subset):,} sounds)"
    else:
        sub = "オンセット数を問わず" if column == "sokuon" else "オンセット1個"
        text = f"{sub}（{len(subset):,}音）"
    label(fig, left + 61, 140, text, ha="center", fontsize=7.3)
    if column != "sokuon":
        ax.tick_params(axis="y", labelleft=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "wav-root", "jp-root", "en-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--jp-font", type=Path, help="Optional path to a Japanese font")
    parser.add_argument("--out", type=Path, required=True, help="Figure directory")
    args = parser.parse_args()
    data = pd.read_csv(args.features, index_col="sound_id")
    if not data.index.is_unique:
        raise ValueError("Expected one row per sound")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                                "text.color": BLACK, "axes.labelcolor": BLACK, "font.size": 8})
    # Render English first so its Latin labels keep the original font metrics.
    for en, out in [(True, args.out/"en"), (False, args.out)]:
        if not en:
            setup_japanese()
        render(args, data, out, en)


def render(args, data, out, en):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    plot_examples(fig, args, data, en)
    plot_scatter(fig, data, "sokuon", 206, en)
    plot_scatter(fig, data, "long", 338, en)
    headings = (["(a) Two whistle recordings", "(b) Word-final sokuon", "(c) Lengthening expression"]
                if en else ["(a) 笛の音の録音例", "(b) 語末促音", "(c) 長音表現"])
    for x, name in zip([97.5, 267, 399], headings):
        label(fig, x, 159, name, weight="bold", fontsize=8.25, ha="center")
    ytext = "Rate difference (percentage points)" if en else "使用率の差（ポイント）"
    xtext = ("log₂(active duration / source-type geometric mean)" if en else
             "log₂（活動区間長 / 音源種内の幾何平均）")
    label(fig, 179, 81, ytext, fontsize=7.3, rotation=90, va="center", ha="center")
    label(fig, 333, 5.2, xtext, fontsize=8.0, ha="center")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/"fig1.pdf", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
