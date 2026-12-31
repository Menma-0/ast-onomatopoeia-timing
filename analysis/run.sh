#!/bin/bash
# PYTHON=/path/to/python bash run.sh /path/to/annotations.zip /path/to/drysrc /path/to/fresh-output
set -euo pipefail
if [ "$#" -ne 3 ]; then echo 'Usage: bash run.sh ANNOTATIONS_ZIP WAV_ROOT NEW_OUTPUT_DIR' >&2; exit 2; fi
A=$(cd "$(dirname "$0")" && pwd)
C="$A/code"
E="$A/base"
PY="${PYTHON:-python3}"
ZIP=$1
WAV=$2
OUT=$3
if [ ! -f "$ZIP" ] || [ ! -d "$WAV" ]; then echo 'Check annotation archive and waveform paths.' >&2; exit 2; fi
if [ -e "$OUT" ]; then echo 'Specify a new output directory.' >&2; exit 2; fi
B="$OUT/base"
R="$OUT/results"
mkdir -p "$B" "$R"
TMP=$(mktemp -d)
trap 'rm -rf -- "$TMP"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" "$C/annotations.py" "$ZIP" "$TMP"
speech=(--jp-root "$TMP/jp" --en-root "$TMP/en")
"$PY" "$E/reanalyze_timing.py" --audit "$E/primary_sound_ids.json" --wav-root "$WAV" "${speech[@]}" --out "$TMP/timing" --processes 4
FT="$TMP/timing/timing_sound_features.csv"
cp "$TMP/timing/timing_reanalysis.json" "$B/reference_results.json"
sound=(--features "$FT" --wav-root "$WAV")
"$PY" "$E/extend_analysis.py" "${sound[@]}" "${speech[@]}" --inventory "$E/waveform_ids.txt" --out "$B" --processes 4
"$PY" "$E/verify_selection.py" --jp-root "$TMP/jp" --features "$FT" --out "$B/sample_flow.json"
"$PY" "$E/sensitivity.py" "${sound[@]}" "${speech[@]}" --out "$B"
"$PY" "$E/duration_contrasts.py" --features "$FT" --results "$B/submission_results.json" --out "$B"
"$PY" "$E/terminal_decay.py" "${sound[@]}" --out "$B"
"$PY" "$E/shared_sets.py" "${sound[@]}" "${speech[@]}" --out "$B" --processes 4 --cache "$TMP"
"$PY" "$C/extract.py" --analysis "$E" "${sound[@]}" "${speech[@]}" --cache "$TMP"
"$PY" "$C/contrast_sensitivity.py" --cache "$TMP" --out "$R"
"$PY" "$C/f0.py" "${sound[@]}" --out "$TMP/f0"
"$PY" "$C/f0_support.py" --input "$TMP/f0/f0.csv" --out "$R"
cp "$TMP/f0/f0_summary.json" "$TMP/f0/f0_by_type.csv" "$R/"
"$PY" "$C/vowels.py" --analysis "$E" --cache "$TMP" --out "$R"
"$PY" "$C/locality.py" "${sound[@]}" "${speech[@]}" --out "$R"
"$PY" "$C/events.py" "${sound[@]}" "${speech[@]}" --out "$R"
"$PY" "$C/alignment.py" "${sound[@]}" --annotations "$ZIP" --out "$R"
"$PY" "$C/ratings.py" "$TMP/jp" "$E" "$R"
"$PY" "$C/reextract.py" "$A" "$WAV" "$TMP/jp" "$TMP/en" "$TMP/raw4354.csv"
"$PY" "$C/duration_check.py" "$A" "$TMP/base.csv" "$TMP/raw4354.csv" "$R"
"$PY" "$C/alt_curve.py" --features "$TMP/base.csv" --out "$R"
"$PY" "$C/vowel_check.py" "$TMP/base.csv" --out "$R/vowel_check.csv"
"$PY" "$C/influence_r6.py" "$TMP" "$TMP/en" "$R"
"$PY" "$C/pairs_check.py" "$TMP" "$TMP/en" "$R"
"$PY" "$C/selection_contrasts.py" "$TMP" "$B" "$R"
"$PY" "$C/terminal_adjustment.py" "$TMP/base.csv" "$R/terminal_adjustment.csv"
"$PY" "$C/response_sensitivity.py" "$E" "$TMP" "$R"
"$PY" "$C/duration_support.py" "$TMP/base.csv" "$WAV" "$R/duration_support.csv"
"$PY" "$C/frame_sensitivity.py" "$TMP/base.csv" "$WAV" "$R/frame_sensitivity.csv" "$R/review_checks.json"
"$PY" "$C/check.py" "$OUT"
if [ "${PLOTS:-0}" = 1 ]; then
    S="$A/../LaTeX/scripts"
    P="$OUT/figures"
    mkdir -p "$P"
    "$PY" "$S/render_fig1_ja.py" "${sound[@]}" "${speech[@]}" --out "$P"
    "$PY" "$S/render_estimates_ja.py" --timing "$TMP/timing" --results "$B/submission_results.json" --out "$P"
    "$PY" "$S/new_figures.py" --results "$R" --wav-root "$WAV" --out "$P"
fi
