# Sound duration and Japanese onomatopoeia within and across source types

## Reproduction guide for R9

The English and Japanese manuscripts use the same estimates. The main comparisons concern how rates of word-final sokuon (H1) and lengthening (H4) vary with active sound duration within and between source types.

The package includes two fixed lists of recording identifiers, 37 aggregate files for [run.sh](run.sh) and one [separate set of diagnostic results](results/additional/diagnostics.json). The reference tables suffice to inspect the estimates and redraw Figs. 2, 3 and S5. Recomputing the analyses and rendering every figure requires the two corpus inputs below.

## Set up the environment

Run the commands from this `analysis/` directory in Bash. We tested the complete workflow with Python 3.14.5 and the packages pinned in [base/requirements.txt](base/requirements.txt).

```bash
python3 -m venv "$HOME/.venvs/ast-r9"
source "$HOME/.venvs/ast-r9/bin/activate"
python -m pip install -r base/requirements.txt
```

For figures, keep the [plotting scripts](../LaTeX/scripts/README.md) in `../LaTeX/scripts/` relative to this directory. Install a Japanese font that Matplotlib can find, such as Noto Sans CJK JP or Hiragino Sans. Both language versions use kana in the examples.

To draw only Figs. 2, 3 and S5 from the reference tables, run

```bash
python ../LaTeX/scripts/new_figures.py --results results --estimates-only --out "$HOME/ast-r9-plots"
```

## Prepare the corpus inputs

1. Download the [fixed RWCP-SSD-Onomatopoeia ZIP](https://github.com/KeisukeImoto/RWCPSSD_Onomatopoeia/archive/f5b652bec9d9efda02df883800b8621b8e9c08a4.zip) (Okamoto et al., *Proc. DCASE Workshop*, pp. 125–129, 2020). Keep the archive zipped. The scripts use the written responses, phoneme codes, ratings and automatic alignments from this revision. The archive directory name must contain the commit identifier.
2. Obtain the [RWCP Sound Scene Database in Real Acoustical Environments](https://doi.org/10.32130/src.RWCP-SSD) under the provider's terms. Supply all 8,542 recordings listed in [base/waveform_ids.txt](base/waveform_ids.txt) as 48 kHz mono, 16-bit PCM WAV files. Append `.wav` to each identifier beneath the waveform root, for example `drysrc/a1/cherry1/001.wav`. Preserve the original sample values and lengths.

The repository excludes waveforms, annotation files and listener-level tables. Keep both inputs and regenerated outputs in local storage outside the repository. The full run temporarily extracts annotations and creates recording- and listener-level tables. The shell script removes its temporary directory on exit. The regenerated `results/alignment.json` retains one example with automatic segment boundaries for Fig. S1.

## Recompute and check the results

Replace the input paths below with the paths on your machine. The output directory must **not exist** when the run starts. Choose a new path for each run. Set `PLOTS=0` to skip drawing figures.

```bash
ZIP="/path/to/annotations.zip"
WAV="/path/to/drysrc"
OUT="$HOME/ast-r9-recalculated"
PLOTS=1 PYTHON=python bash run.sh "$ZIP" "$WAV" "$OUT"
```

[run.sh](run.sh) regenerates the files under `$OUT/base/` and `$OUT/results/`. It then runs [code/check.py](code/check.py) against the 9 reference files in `base/` and 28 in `results/`. A successful check prints `37 tables checked.` The floating-point tolerances are 1e−6 relative and 1e−8 absolute. The comparison excludes environment metadata and the Fig. S1 example, which is omitted from the distributed JSON. With `PLOTS=1`, the scripts then save three main and five supplementary PDF figures per language in `$OUT/figures/` (Japanese) and `$OUT/figures/en/` (English). The numerical check does not compare PDF files.

To repeat the numerical check without rerunning the analyses, use

```bash
python code/check.py "$OUT"
```

### Independent checks for the supplement

Use a second new output directory for the [independent calculations](code/additional/README.md). These cover the logit models, sign-flip tests, alternative frequency bands and the acceptance-rating check on pp. S11, S12 and S14. This command compares its own output with [results/additional/diagnostics.json](results/additional/diagnostics.json) separately from the 37-file comparison.

```bash
EXTRA="$HOME/ast-r9-additional"
python code/additional/run.py "$ZIP" "$WAV" "$EXTRA"
```

The five within-type vowel models can also be checked from the distributed aggregates alone. This mode tests only the within-type results and omits the six-test correction that also needs the between-type results.

```bash
python code/additional/run.py --within-only
```

## Recording selection

The 9,716 annotation files include 5,328 recordings with unique response sets. Of these, 4,354 appeared in the waveform inventory. These same 4,354 recordings had at least one response with both confidence and mean acceptance of 4 or higher. For this comparison, [ratings.py](code/ratings.py) averages all acceptance rows for each response, including repeated ratings by the same person. The separate diagnostic on p. S12 averages within rater first and gives each rater equal weight. Both calculations keep the inventory fixed. The separate comparison with identifiers from model training reported in the paper used local training records outside this package.

[base/primary_sound_ids.json](base/primary_sound_ids.json) fixes the primary sample of 4,352 recordings in 102 source types. All 79,845 responses to these recordings enter the analysis regardless of rating. The sensitivity analysis in Table S2 restores the two additional matched recordings. The 974 recordings absent from the waveform inventory contribute only to annotation-based checks of selection and response rates. All acoustic analyses use the original waveform inventory.

The remaining 4,188 waveforms in the inventory belong to 645 shared response sets. For Tables S5 and S14, `base/shared_sets.py` averages the available waveforms' durations in seconds before taking logs and averages terminal levels in dB. Each set contributes one observation before the type-size restriction. H4 requires one detected onset in every available waveform of a set. The script saves these pooled values in temporary storage for `code/selection_contrasts.py`.

## Find the reported estimates

The table lists the reference files. The corresponding regenerated files have the same paths under `$OUT`, except for `results/additional/diagnostics.json`, which is written to `$EXTRA/diagnostics.json`. W denotes the within-group slope, B the between-group slope and D their difference, W − B. Contrasts use the unrounded slopes and their covariance. Subtracting the rounded numbers in a printed table may change the last digit.

| Manuscript or supplement | Files |
| --- | --- |
| Recording flow, waveform coverage and ratings, Tables 1, S1 and S2 | `base/sample_flow.json`, `base/sample_coverage.csv`, `base/sensitivity.csv`, `base/sensitivity.json`, `results/selection.json` |
| Counts of responses per listener–recording pair and eligible pairs for the peak analysis | `results/response_counts.json`, `results/peak_denominators.json` |
| Models for H1–H5, Table S13 and Figs. S2–S4 | `base/reference_results.json`, `base/submission_results.json` |
| Duration contrasts, terminal level, decay rate and pooled response sets, Tables S3–S5 | `base/duration_contrasts.json`, `base/terminal_decay.json`, `base/shared_sets.json`, `results/selection_contrasts.csv` |
| First-vowel proportions, Table S6 and Fig. 3 | `results/vowel_joint.csv`, `results/vowel_slopes.csv`, `results/vowel_check.csv`, `results/vowel_leave_one_out.csv` |
| Spectral measurements by source type and influence checks | `results/vowel_sources.csv`, `results/vowel_influence.csv` |
| Candidate fundamental frequency and periodicity screening | `results/f0_summary.json`, `results/f0_by_type.csv`, `results/f0_support.csv` |
| Temporal position and two-onset analyses, Tables S7 and S8, and alignment checks for Fig. S1 | `results/locality.json`, `results/events.json`, `results/alignment.json` |
| Duration thresholds, weighting, clustering and group omissions, Table S9 and p. S7 | `results/contrast_sensitivity.csv`, `results/duration_deletions.csv` |
| Duration ratios, range restrictions and curvature, Tables S10–S12, Figs. 2 and S5 | `results/duration_check.csv`, `results/alt_curve.csv` |
| Sample selection, equal recording weights and grouping by family, Tables S14 and S15 | `results/selection_contrasts.csv`, `results/duration_check.csv`, `results/vowel_regrouped.csv` |
| Terminal-level adjustment on identical recordings, Table S16 | `results/terminal_adjustment.csv` |
| Response order and confidence, Tables S18 and S19 and the Fig. 1 examples | `results/response_sensitivity.csv`, `results/response_diagnostics.json`, `results/paired_slot_differences.csv` |
| Frame settings and active intervals at recording boundaries, Tables S20 and S21 | `results/frame_sensitivity.csv`, `results/duration_support.csv` |
| Independent checks on pp. S11, S12 and S14, including Tables S17 and S22 | `results/additional/diagnostics.json` |
| Paired changes across frame settings and signs of separate type slopes, Tables S23 and S24 | [`results/review_checks.json`](results/review_checks.json), `results/frame_sensitivity.csv` |

### Duration and terminal level

- In Table S3, `within_minus_between` in `base/duration_contrasts.json` gives the two-sided unadjusted and Holm-adjusted p values for H1 and H4. We adjusted these two exploratory contrasts separately from the five within-type tests for H1–H5.
- For Table S9, `code/contrast_sensitivity.py` fits 13 combinations of outcome and analysis condition. The columns `top_share` and `top5_share` measure the percentage of weighted within-type variation in the duration predictor contributed by the largest contributor and the five largest contributors. `code/influence_r6.py` also refits the duration contrasts after omitting one type or family at a time. The 291 intervals in `duration_deletions.csv` are pointwise.
- `code/reextract.py` remeasures all 4,354 matched recordings with unique response sets. In `results/duration_check.csv`, select `sample=restore` and `fit=linear` for that check in Tables S2 and S14. The extra two recordings both have multiple onsets, so H4 is unchanged.
- For Tables S10–S12, `code/duration_check.py` and `code/alt_curve.py` compare linear and curved relationships. In `duration_check.csv`, `H1_raw` omits adjustment for terminal level. The samples `full`, `span`, `overlap`, `middle90` and `middle80` denote the primary sample, types spanning at least a doubling, the common range, and the overlap of the central 90% and 80% ranges. The ratio is 100 × W/B, with Fieller bounds where finite.
- For Tables S4 and S14, [code/selection_contrasts.py](code/selection_contrasts.py) produces 15 rows in `results/selection_contrasts.csv`. H2 reports W, B and D on a common scale of **percentage points per dB** of terminal level, adjusting for duration. The seven rows each for H1 and H4 use **percentage points per doubling** of active duration. H1 adjusts for terminal level. H4 uses recordings with one detected onset.

| `condition` | Interpretation in `selection_contrasts.csv` |
| --- | --- |
| `primary` | Original type definitions and equal total weight per type |
| `at_most_half_unmatched` | At most half of the unique-response candidates in a type lack waveforms |
| `all_retained` | Every candidate in the type entered the primary sample |
| `some_unmatched` | At least one candidate in the type lacks a waveform |
| `primary_plus_shared_sets` | Add one observation per eligible shared set before applying the type-size criterion |
| `equal_recording` | Give every recording equal weight |
| `same_rows_by_family` | Keep the original eligible recordings and recompute means, deviations and weights by family |

The coverage conditions overlap. For instance, `c4/phone3` has four matched recordings, three in the primary sample. It belongs to neither `all_retained` nor `some_unmatched`. For family grouping, the code removes trailing digits within each category and merges `c1/bells` with `c1/bell`. Tables S14 and S15 use pointwise 95% intervals based on CR1 standard errors clustered by group and a t distribution with G − 1 degrees of freedom for G groups.

### Supplementary checks of duration and response coding

The following supplementary checks use the same 4,352 recordings as their starting point. In the primary H4 model, 2,191 single-onset recordings from 78 source types remain after applying the minimum of two recordings per type. Each type receives equal total weight. Pointwise 95% intervals use CR1 standard errors clustered by type and a t distribution with G − 1 degrees of freedom. H1 and H4 slopes are in percentage points per doubling of duration.

- **Table S16.** [terminal_adjustment.py](code/terminal_adjustment.py) fits each outcome with and without both components of terminal level on identical recordings. The samples are `all` and `single_onset`. The row `adjusted_minus_unadjusted` uses the difference of the two models’ corrected contributions from each type to retain the covariance between estimates.
- **Tables S18 and S19.** [response_sensitivity.py](code/response_sensitivity.py) reads the three response positions in file order. No preference ranking is assumed. In `max_confidence`, ties share the weight of one triple. The script averages triples within listener and recording, then listeners within recording. The `peak_o` estimates use identifiable first vowels and express percentage points per doubling of peak frequency. Each paired contrast uses the difference in rates for the same recording, earlier position minus later position. The column `holm9_W` adjusts the nine within-type tests across three position pairs and three outcomes. In `response_diagnostics.json`, position 0 pools all three entries. The `whistles` field gives aggregate counts for the two examples in Fig. 1.
- **Table S20.** [frame_sensitivity.py](code/frame_sensitivity.py) recomputes active duration and terminal level at a fixed −30 dB threshold. Window lengths are 2,048, 1,024, 512 and 256 samples and the hop is one quarter of the window. The onset counts from the original untrimmed waveforms stay fixed. `H2_per_dB` reports percentage points per dB of terminal level.
- **Table S21.** [duration_support.py](code/duration_support.py) checks the active interval against the recording edges. The row `end_inside` excludes intervals that reach the end of the recording. The row `both_inside` excludes intervals that reach either edge. The separate `varying_duration_types` analysis excludes types with constant duration. Every restriction is followed by the two-recording minimum per type. For H4, `pos`, `neg` and `zero` count the signs of the within-type covariances among types with varying duration.

### Frame changes and separate type slopes on p. S15

[frame_sensitivity.py](code/frame_sensitivity.py) passes the unrounded measurements for Table S20 to [review_checks.py](code/review_checks.py). The latter writes only aggregate results to [review_checks.json](results/review_checks.json).

- **Table S23.** For `S23.H1` and `S23.H4`, the fields `2048_512` and `256_64` identify the frame length and hop in samples. H1 uses the terminal level measured at each setting. H4 uses duration alone. The estimates at each setting are checked against Table S20. In `change_256_64_minus_2048_512`, the shorter setting comes first in the subtraction. As for Table S16, each standard error is the square root of the sum of squared differences between each type’s CR1 contributions. The suffixes `_lo` and `_hi` mark the pointwise 95% limits. There is no multiplicity adjustment.
- **Shortest intervals.** `S23.shortest` identifies the minimum duration among all 4,352 recordings at 2,048/512, counts ties and measures those same recordings at 256/64. The lower end of the H1 common range in Table S11 is the larger of the minimum recording duration and the smallest type geometric mean. The JSON gives these lengths in milliseconds.
- **Table S24.** `S24` gives the counts for `H1_adjusted`, `H1_unadjusted` and `H4_unadjusted` at 2,048/512. Each separate regression includes an intercept and log₂ duration. The adjusted regressions also fit a terminal-level coefficient separately for each type. `before_two_recordings` gives the starting counts for each sample. Among types with variation in duration, `rank_deficient_among_varying` counts exclusions due to collinearity or insufficient recordings. The keys in `deficient_types_by_rank` give the observed design ranks. The first panel, `identified`, includes all full-rank fits. The second, `positive_residual_df`, requires more recordings than independent columns. A slope with absolute value at most 1e−10 in proportions per doubling counts as zero. The field `constant_rate_among_zero_slopes` counts how many of these types had a constant response rate. For the present data it equals the number of zero slopes.
- **Changes in sign.** `S24.H1_unadjusted_to_adjusted` compares only types with both fits. The field `opposite_signs` sums changes from negative to positive and from positive to negative. These are descriptive counts. The pooled model has a common within-type slope and, for H1, a common within-type adjustment for terminal level.

### First vowels and temporal position

- In `results/response_counts.json`, each bin gives the number of responses per listener–recording pair followed by the number of pairs. `submitted` counts all responses and `identifiable` counts those with an identifiable first vowel.
- In Table S6, `scope` distinguishes `within`, `between` and `within_minus_between`. The `clusters` column distinguishes source-type clustering (`type`) from two-way clustering by source type and listener (`type_listener`). For individual vowels, `pp_oct` gives the percentage-point difference per doubling of frequency. The bounds `lo` and `hi` form a pointwise 95% interval. `code/vowel_check.py` refits the models for three samples and after each of 92 single-type omissions.
- For Table S15, `code/selection_contrasts.py` holds the 3,036 recordings with a prominent spectral peak fixed. In `results/vowel_regrouped.csv`, `grouping=type` uses 92 source types and `grouping=family` uses 52 families. The column `holm5` adjusts across the five vowels separately for each grouping.
- For Table S7, the three comparisons of the first and second halves use `p` in `results/locality.json`. The two-onset comparison uses `model.wild.p_joint` in `results/events.json`. The field `p_bonferroni_across_four` adjusts across these four exploratory tests. Use the value under `model.wild` for the two-onset comparison. For Table S8, `model.wild.p_vowels_unadjusted` and `model.wild.p_vowels_bonferroni` give the individual vowel tests and `model.per_octave_pp` gives the estimates and intervals.
