# Acoustic correlates of Japanese onomatopoeia

This repository contains the analysis supplement for *Within-source-type acoustic correlates of Japanese onomatopoeic descriptions of environmental sounds*. It documents the waveform inventory, sample coverage, spectral reanalysis, and additional regression checks.

[Supplementary Tables S1 and S2 (PDF)](AST_Supplement.pdf) report the rating audit and the sensitivity of the duration estimates to waveform coverage. See the [aggregate results](sensitivity.json), the [estimates and intervals](sensitivity.csv), and the [analysis script](sensitivity.py). The source for the typeset tables is [AST_Supplement.tex](AST_Supplement.tex).

## Inputs

1. Obtain the [RWCP Sound Scene Database in Real Acoustical Environments (RWCP-SSD)](https://doi.org/10.32130/src.RWCP-SSD) from the [NII application page](https://www.nii.ac.jp/dsc/idr/speech/submit/RWCP-SSD.html). Select the 48 kHz, 16-bit signed little-endian monaural dry-source recordings. Convert the headerless RAW files to PCM WAV as described below.
2. Obtain the [RWCP-SSD-Onomatopoeia annotations](https://github.com/KeisukeImoto/RWCPSSD_Onomatopoeia/tree/f5b652bec9d9efda02df883800b8621b8e9c08a4) at the linked revision. Set the katakana and phoneme roots to the respective `nospeech/drysrc` directories.
3. The included `primary_sound_ids.json` identifies the 4,352 primary recordings. The file `waveform_ids.txt` lists the 8,542 available waveforms, fixing the coverage comparison even if your copy of the corpus includes more sounds. Include the Japanese `.ono` and `.acc` files and the English phoneme files, including hidden files.

### Prepare the waveforms

Use the sample rates in the corpus documentation to identify the files stored at 48 kHz. The command below wraps their existing samples in a WAV container, preserving the sample rate, amplitude, and sample count. For the sound identifier `a1/cherry1/001`, substitute the actual path to its 48 kHz RAW file, including the extension supplied in the distribution.

```sh
mkdir -p wav/drysrc/a1/cherry1
sox -t raw -r 48000 -e signed-integer -b 16 -c 1 -L \
  /path/to/48k/raw/a1/cherry1/001.raw \
  -t wav -e signed-integer -b 16 wav/drysrc/a1/cherry1/001.wav
```

Repeat for the identifiers in `primary_sound_ids.json`, keeping the relative paths. For Table S2, also prepare `b1/particl1/087.wav` and `c4/phone3/042.wav` in the same tree. The primary analyses and all results in Tables S1 and S2 can be reproduced with these 4,354 waveforms and the public annotations. Pass `wav/drysrc` as `--wav-root` in the commands below. Existing 48 kHz monaural PCM WAV files with this layout can be used directly.

## Reproduce

The analyses were rerun with Python 3.14.5 and the package versions in `requirements.txt`. Run the commands from this directory. Supply the three local input directories and keep `archived_h3.json` beside `extend_analysis.py`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python reanalyze_timing.py \
  --audit primary_sound_ids.json \
  --wav-root /path/to/wav/drysrc \
  --jp-root /path/to/katakana/drysrc \
  --en-root /path/to/phonemes/drysrc \
  --out timing \
  --processes 4

python extend_analysis.py \
  --features timing/timing_sound_features.csv \
  --inventory waveform_ids.txt \
  --wav-root /path/to/wav/drysrc \
  --jp-root /path/to/katakana/drysrc \
  --en-root /path/to/phonemes/drysrc \
  --out extended \
  --processes 4
```

Run the selection checks to reproduce Table 1 and the summaries of response diversity.

```sh
python verify_selection.py --jp-root /path/to/katakana/drysrc --features timing/timing_sound_features.csv --out extended
```

Reproduce Supplementary Tables S1 and S2 using the primary timing table. The coverage audit joins the katakana and acceptance files by response identifier within each recording. The script checks the duration and terminal level of 107 primary recordings, starting with the first identifier and taking a step of 41 in sorted order, then extracts both measures and the sokuon rate for the two matched recordings outside the primary sample.

```sh
python sensitivity.py \
  --jp-root /path/to/katakana/drysrc \
  --en-root /path/to/phonemes/drysrc \
  --wav-root /path/to/wav/drysrc \
  --features timing/timing_sound_features.csv \
  --out extended
```

Compare `extended/sensitivity.json` and `extended/sensitivity.csv` with the distributed results. The JSON includes the selection counts and unrounded coefficients. The CSV reports the estimates and pointwise 95% intervals to six decimal places. To typeset the supplied tables locally, compile `AST_Supplement.tex` with XeLaTeX or Tectonic.

## Check the outputs

The first script creates a local table of sound-level features, `timing/timing_reanalysis.json`, and a leave-one-type-out table. Compare the numerical results with `reference_results.json` in this directory. Small floating-point differences are possible across systems.

The second script writes `extended/submission_results.json` and `extended/sample_coverage.csv`. Compare them with the aggregate files in this directory. The distributed files contain sound identifiers, model estimates, and source-type summaries. The waveforms and individual annotations are available from their respective providers.

### Selection and coverage

Okamoto et al. (DCASE 2020, Sect. 2.3) report 9,722 recordings in 6,024 acoustic classes. The public release contains 9,716 katakana files for 105 types. The reason for the six-file difference is undocumented. We formed 6,020 sets by matching ordered listener identifiers and written responses. Each of 692 shared sets was assigned to multiple recordings. These files do not distinguish the recording played to the listeners, so all 4,388 members were excluded. This includes the five files named only `.ono`. The types `b5/cap1`, `c4/clock2`, and `c4/phone2` contained only shared sets.

Among the 5,328 recordings with unique response sets, the 4,354 with available waveforms were exactly the recordings with at least one description meeting both rating thresholds (Table S1). On a scale from 1 to 5, self-reported confidence was at least 4 and the mean acceptance rating given by other listeners for the same description was at least 4. We computed the mean over all available ratings for each response without rounding. Of the 974 unmatched recordings, 955 had an acceptance file but no qualifying response and 19 lacked an acceptance file. These 19 recordings are a separate group in Table S1.

Two matched recordings (`b1/particl1/087` and `c4/phone3/042`) lacked spectral records in the table that defined the primary sample. Their waveforms are available. We recomputed the waveform features for the fixed primary sample of 4,352 recordings. We included all 79,845 responses to these recordings, of which 13,083 met both rating thresholds. All responses contributed to the listener means, regardless of their ratings. Of the 2,196 recordings with a single detected onset, five had no other eligible recording of their type. This left 2,191 recordings in 78 types for H4. Compare `extended/sample_flow.json` against the included `sample_flow.json`.

The 974 recordings have annotations from 553 listeners. All 553 also contributed to the retained sample, and all 72 source types in the missing group occur in both groups. Only the annotation-based coverage comparison is possible for the missing recordings in this inventory. The `coverage` block averages the retained-minus-missing differences in feature-use rates across those 72 types with equal type weights. Blank cells in the CSV indicate that a comparison is unavailable for that type.

### Post hoc coverage checks (Table S2)

The denominator for each type is the number of candidate recordings with unique response sets. Rows 2–4 use only recordings in the primary sample. For each H1 and H4 fit we recompute the type means and weights after the model-specific restrictions. H1 adjusts for terminal level and H4 retains recordings with one detected onset. Both require at least two eligible recordings per type. The estimates are percentage-point differences per doubling of active duration within a type. The intervals use finite-sample-corrected standard errors clustered by source type and a t distribution with one fewer degree of freedom than the number of types.

| Sample in the results files | Recordings used |
|---|---|
| `primary` | Primary estimates for comparison. |
| `at_most_half_unmatched` | Exclude the six types in which more than half of the candidates lacked a waveform match. |
| `all_candidates_retained` | Use types for which every candidate entered the primary sample. |
| `types_with_unmatched_recordings` | Use retained recordings from types with at least one unmatched candidate. |
| `all_matched_recordings` | Add the two matched exclusions to the H1 model only. |

These subsets overlap. The two subsets defined by complete retention and the presence of unmatched recordings together omit one type, `c4/phone3`, because its four candidates had waveforms and three entered the primary sample. The post hoc checks examine the sensitivity of the estimates to sample composition. The 974 unmatched recordings contribute only annotations, so their duration slopes remain unknown.

### Regression results

- `planned` contains the five within-type comparisons. The corpus had been explored before these five comparisons were defined for the reanalysis. H1–H4 were motivated by the literature in Table 2 and H5 by exploration of this corpus. The Holm adjustments apply to these five comparisons within each clustering scheme. The `within` and `between` slopes are per standard deviation of their respective predictors. H1–H4 use proportions, which become percentage points after multiplication by 100. H5 uses morae. The `doubling` and `doubling_pp` estimates are already in percentage points.
- `two_way` contains the same slopes estimated on listener–sound means. Each sound's weight is divided equally among its listeners. The covariance adds the source-type and listener contributions and subtracts their intersection, applying the finite-sample correction separately to each term. The reference degrees of freedom are the smaller cluster count minus one. `holm_p` and `two_way_holm_p` give separate Holm adjustments across the five two-sided tests under each covariance estimator. Intervals are pointwise 95% intervals.
- `types_spanning_doubling` counts source types in which the longest active segment was at least twice as long as the shortest. Integer sample counts at 48 kHz retain exact twofold ratios. The counts are 71 of 102 types for H1 and 43 of 78 for H4, including two exact ties in each model.
- `within_partial_r2` is the fractional reduction in the weighted residual sum of squares for the within-type-centered outcome after adding within-type log duration. The H1 model retains within-type terminal level in both fits. For H4 the reduced prediction for the centered outcome is zero.
- For the equal-recording-weight check in Sect. 4.4, multiply `planned[].equal_sound_estimate` by `100 * log(2) / within_sd` using the natural logarithm and the corresponding H1 or H4 predictor SD. This gives −6.84 and +12.41 percentage points per doubling, respectively. Figure 2 displays the trimming and fractional logit checks.
- `duration_checks` uses all 4,352 recordings. It reports H1 after additional adjustment for log(1 + onset count), the duration–lengthening slope across all onset counts, and that slope after adjustment for log(1 + onset count). Each model includes both components of each predictor. These sensitivity checks have unadjusted two-sided p values and fall outside the five-test family.
- `vowel_same_sample` reports exploratory centroid and dominant-peak models on the same 3,036 recordings in 92 types.

### H3 sensitivity to coding and spectral extraction

The restricted rule counted initial `g`, `z`, `d`, `b`, `j`, `dz`, and `dʒ`. The full rule also counts the palatalized initials `gy`, `by`, `dy`, and `zy`, changing 820 of 79,845 response indicators. The primary extraction uses the 30 dB active segment. The script fits both coding rules to these measurements. For each sensitivity analysis it replaces only the H3 p value and applies Holm's method again to the five tests.

| Spectral extraction | Initial coding | Within-type estimate in percentage points per SD [95% CI] | Holm p |
|---|---|---|---|
| Loudness-normalized spectra | Restricted | +1.29 [0.16, 2.42] | 0.0514 |
| 30 dB active segment | Restricted | +1.39 [0.25, 2.53] | 0.0342 |
| 30 dB active segment | Full | +1.33 [0.24, 2.42] | 0.0344 |

The first row uses the archived coefficient and cluster-robust standard error in `archived_h3.json` from the October 2026 analysis. The archived summary cannot identify which processing differences account for the change in the adjusted p value because the recording-level spectral table was unavailable. The script recalculates the interval, two-sided t test, and Holm adjustment from those saved estimates. The last two rows use refits from the waveforms and annotations. The first two rows are in `voicing_checks` and the third is the H3 entry in `planned`.

### Figures

Use the local feature table and leave-one-type-out results from the preceding commands. A Japanese font such as Noto Sans CJK JP enables the katakana labels. Pass `--jp-font /path/to/font` to select a specific file. Without a Japanese font the corpus phoneme codes are still shown.

```sh
python render_fig1.py --features timing/timing_sound_features.csv --wav-root /path/to/wav/drysrc --jp-root /path/to/katakana/drysrc --en-root /path/to/phonemes/drysrc --out figures/fig1.pdf
python render_estimates.py --timing timing --results extended/submission_results.json --out figures
```

Figure 1 shows two whistles selected to illustrate contrasting active durations. Each scatterplot uses its own set of eligible recordings, type means, and listener-averaged rates. The H1 line holds terminal level at the type mean. Figure 2 expresses trim sensitivity and fractional logit estimates per baseline within-type SD specific to each outcome. Figure 3 shows the omission estimates. Figure 4 uses pointwise and Bonferroni simultaneous intervals, with orange squares identifying H1 and H4.

### Scope of the analysis

The 974 unmatched waveforms were unavailable. We used their annotations for the coverage comparison. The optional `check_additional_sample.py` utility is separate from the reproduction workflow above and contributes no estimates to the paper or supplement.

### Attribution

Cite Y. Okamoto, K. Imoto, S. Takamichi, R. Yamanishi, T. Fukumori and Y. Yamashita, “RWCP-SSD-Onomatopoeia: Onomatopoeic word dataset for environmental sound synthesis,” Proc. DCASE Workshop, pp. 125–129 (2020). Obtain the licensed waveforms and annotations from the providers above. Keep the generated recording-level files local.
