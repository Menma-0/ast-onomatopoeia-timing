# Timing analysis of environmental sounds and Japanese onomatopoeia

This code reproduces the waveform and response aggregation and source-type
regressions for effective duration, terminal level, onset count, final sokuon,
long expression, and mora count. It includes the 4,352 sound identifiers used
in the main sample, measurement sensitivity analyses, and leave-one-source-type-out
estimates. The frequency analyses, earlier model-family sensitivity analyses,
and complete manuscript figures are described in the manuscript separately.

## Obtain the inputs

- Obtain **RWCP 実環境音声・音響データベース (RWCP-SSD)** through the
  [NII Informatics Research Data Repository](https://www.nii.ac.jp/dsc/idr/speech/submit/RWCP-SSD.html).
  Use the dry-source WAV files at 48 kHz. Each input pathname is the WAV root
  followed by the sound identifier in `primary_sound_ids.json` and `.wav`.
- Obtain the katakana and phoneme annotations from
  [RWCP-SSD-Onomatopoeia](https://github.com/KeisukeImoto/RWCPSSD_Onomatopoeia)
  at commit `f5b652bec9d9efda02df883800b8621b8e9c08a4`.
  Use the `nospeech/drysrc` directories in `RWCP_SSD_Onomatopoeia_jp` and
  `RWCP_SSD_Onomatopoeia_en` as the annotation roots.
- Cite Okamoto et al., “RWCP-SSD-Onomatopoeia: Onomatopoeic word dataset
  for environmental sound synthesis,” Proceedings of DCASE Workshop, pp. 125–129,
  2020, when using the annotations.

## Reproduce the timing results

Use Python 3.14.5 and install the dependencies in a virtual environment.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reanalyze_timing.py \
  --audit primary_sound_ids.json \
  --wav-root /path/to/wav/drysrc \
  --jp-root /path/to/katakana/drysrc \
  --en-root /path/to/phoneme/drysrc \
  --out results \
  --processes 4
```

Compare `results/timing_reanalysis.json` with `reference_results.json`.
The baseline estimates include 4,352 sounds and 102 source types. The
long-expression model with one detected onset includes 2,191 sounds and
78 source types. The program also writes sound-level timing features and
leave-one-source-type-out estimates locally.
