# Sound duration and Japanese onomatopoeia within and across source types

This repository accompanies the study by Yuta Tsuji, Yuta Yamauchi, Naoto Wakatsuki and Keiichi Zempo.

- [Supplementary material (PDF)](AST_Supplement.pdf) contains Tables S1–S24 and Figs. S1–S5. The [LaTeX source](AST_Supplement.tex) uses the five [figure PDFs](figures/). Compile with XeLaTeX or Tectonic from this directory.
- The [reproduction guide](analysis/README.md) covers data access, the analysis environment, the [run script](analysis/run.sh), and the mapping from tables to the [base estimates](analysis/base/) and [additional estimates](analysis/results/).
- The [figure guide](LaTeX/scripts/README.md) explains how to redraw the figures. Figs. 2, 3 and S5 can be drawn from aggregate results alone.

## Reading the duration estimates

We compared recordings of the same source type and the means of different types. W and B denote the two slopes, and D is W minus B. For duration, the units are percentage points per doubling. H1 concerns word-final sokuon at a given terminal level. H4 concerns lengthening expressions in recordings with one detected onset. The slopes describe variation in response rates across recordings. An experimental test would be needed to establish the effect of editing one recording.

Within types, a doubling of duration corresponded to 6.45 percentage points less word-final sokuon at a given terminal level. In the single-onset subset the sokuon contrast D was +2.82 points (95% CI −0.87 to 6.51) without adjustment and +7.89 (2.90 to 12.88) with adjustment.

For lengthening, the within-type slope was +10.35 points per doubling of duration without adjustment for terminal level and +10.87 with adjustment. The between-type slope changed from +18.07 to +11.67. The resulting slope difference changed from −7.72 (95% CI −13.08 to −2.36) to −0.81 (−9.23 to 7.62). The difference also depended on the range of durations compared. The secondary analysis relates the first vowel to spectral peak frequency.

At all four frame and hop settings, the within-type slope was negative for sokuon and positive for lengthening. Changing from 2,048/512 to 256/64 samples reduced the within-type lengthening slope by 3.72 points (95% CI for the change −5.92 to −1.53). At the primary setting, 61 of 94 estimable type-specific sokuon slopes were negative after adjustment, and 52 of 74 lengthening slopes were positive without adjustment. These counts describe directions, with no tests of individual types.

Listeners were asked to supply three different descriptions per trial. For each recording we averaged the feature proportions of individual listeners. We used 79,845 responses to 4,352 recordings from 102 source types. The available waveforms covered recordings with at least one response meeting both rating criteria. The 974 unmatched recordings contributed to checks of selection using annotations. They supplied no waveform-based estimates or independent validation. We used all responses to the retained recordings, regardless of rating.

## Finding the sensitivity analyses

| Question | Tables | Files |
| --- | --- | --- |
| How were recordings selected? | S1–S2 | [Rating audit](analysis/base/sensitivity.json), [coverage](analysis/base/sensitivity.csv) |
| How do W and B compare? | S3–S5, S14 | [Duration comparisons](analysis/base/duration_contrasts.json), [selection, weighting, shared sets, families and terminal level per dB](analysis/results/selection_contrasts.csv) |
| How do spectral peaks relate to the first vowel? | S6, S15 | [Five-vowel slopes](analysis/results/vowel_slopes.csv), [same 3,036 recordings grouped by type and family](analysis/results/vowel_regrouped.csv) |
| Which temporal comparisons were explored? | S7–S8 | [Interval halves](analysis/results/locality.json), [two onsets](analysis/results/events.json), [alignment checks](analysis/results/alignment.json) |
| How sensitive are duration estimates to thresholds, weighting, range and curvature? | S9–S12 | [Sensitivity](analysis/results/contrast_sensitivity.csv), [type and family omissions](analysis/results/duration_deletions.csv), [duration models](analysis/results/duration_check.csv), [splines](analysis/results/alt_curve.csv) |
| How do detected onsets relate to mora count? | S13 | [Model estimates](analysis/base/submission_results.json) |
| What changes when terminal level is held constant? | S9, S16 | [Matched models and paired differences](analysis/results/terminal_adjustment.csv) |
| How do fractional logit and sign flips compare with linear estimates? | S17 | [Model diagnostics](analysis/results/additional/diagnostics.json) |
| Does the choice of entry matter? | S18–S19 | [Response sets](analysis/results/response_diagnostics.json), [slot and confidence estimates](analysis/results/response_sensitivity.csv), [paired slot contrasts](analysis/results/paired_slot_differences.csv) |
| How sensitive are temporal measures to the frame settings or file boundaries? | S20–S21 | [Frame settings](analysis/results/frame_sensitivity.csv), [endpoints and support](analysis/results/duration_support.csv) |
| How sensitive is inference for frequency and vowels to clustering? | S22 | [Sign-flip tests and additional checks](analysis/code/additional/README.md), [results](analysis/results/additional/diagnostics.json) |
| How much do the slopes change with frame length and hop? | S23 | [Paired differences and shortest intervals](analysis/results/review_checks.json), [code](analysis/code/review_checks.py) |
| How often does the direction agree across types? | S24 | [Type-specific signs](analysis/results/review_checks.json), [code](analysis/code/review_checks.py) |

The additional checks use the same data. The [main run](analysis/README.md) checks 37 aggregate files. The [separate diagnostic workflow](analysis/code/additional/README.md) checks the remaining JSON file, including the rating, logit, sign-flip and energy-band analyses.

## Access and scope

Obtain the [RWCP sound recordings](https://doi.org/10.32130/src.RWCP-SSD) from the provider and the [annotations at the specified revision](https://github.com/KeisukeImoto/RWCPSSD_Onomatopoeia/tree/f5b652bec9d9efda02df883800b8621b8e9c08a4) from the original authors. The repository distributes code, recording identifiers, aggregate outputs and supplementary material. Keep waveforms, individual annotations and locally regenerated data outside this repository.

The [previous version](https://github.com/Menma-0/ast-onomatopoeia-timing/tree/55a8cff0d73ff7cd6f92481bbf981df8c7bfec2e) preserves the analyses and supplement through Table S22.

The optional script in `analysis/base/check_additional_sample.py` requires all 974 missing waveforms. It was not run and is outside the reproduction workflow.
