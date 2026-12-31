# Additional checks for the supplement

These post hoc checks cover the duration contrasts and fractional logit models on p. S11, acceptance ratings on p. S12, and the sign-flip tests and frequency cutoffs on p. S14. [The aggregate results](../../results/additional/diagnostics.json) include counts, estimates, confidence limits and test statistics.

## Run with aggregate tables alone

Use the Python environment in the [analysis guide](../../README.md). Run the commands from `analysis/`.

```bash
python code/additional/run.py --within-only
```

This command checks all five within-type vowel analyses, including both small candidate-F0 samples. It uses [vowel_sources.csv](../../results/vowel_sources.csv) and [vowel_joint.csv](../../results/vowel_joint.csv), prints the joint sign-flip p values and creates no result file. The between-type analyses and the six-test adjustment require the full run.

## Recalculate from the corpus

Use the same annotation archive and waveform root as [run.sh](../../run.sh). This command runs separately and needs a fresh output directory.

```bash
ZIP="/path/to/annotations.zip"
WAV="/path/to/drysrc"
EXTRA="$HOME/ast-r9-additional"
python code/additional/run.py "$ZIP" "$WAV" "$EXTRA"
```

[inputs.py](inputs.py) reads the pinned ZIP directly and measures only the 4,352 primary recordings. It uses the response coding, spectral measurements and periodicity screen from the main analysis. The 974 unmatched candidates contribute only to annotation checks. Recording and listener data stay in memory.

The script writes `$EXTRA/diagnostics.json` and checks every field against the distributed JSON with [check.py](../check.py). Counts must match exactly. Floating-point tolerances are 1e−6 relative and 1e−8 absolute. A successful run prints `All additional diagnostics verified.`

## Locate the estimates

[models.py](models.py) gives each type equal total weight. W is the within-type slope, B the between-type slope and D their difference W − B. Pointwise 95% intervals use CR1 and a t reference with G − 1 degrees of freedom for G clusters.

| JSON field | Interpretation |
| --- | --- |
| `duration.H1_all` and `duration.H4_one` | The primary specifications use `adjusted` for H1 and `unadjusted` for H4. Adjustment includes both components of terminal level. Duration slopes are percentage points per doubling. |
| `fractional_logit` in those two entries | Table S17 gives average partial derivatives at observed covariates. The delta method uses the full gradient of each weighted average, including D. |
| `type_slopes` and `linear_predictions` | Signs and median for full-rank regressions in types with at least ten recordings. The duration spans and linear prediction counts use the full analysis sample. |
| `duration_wild` | Two-sided bootstrap tests of D = 0. Holm adjustment covers the two primary specifications. The adjusted H4 test is separate. |
| `acceptance` | Among unique response sets, compare a mean over all rating rows with a mean over equally weighted rater means. A response needs confidence and acceptance of at least four. A recording needs at least one qualifying response. |
| `H3.low500` and `H3.low1000` | Power below 500 or 1,000 Hz as a share of total power. Each cutoff uses its own SD. For each five-test Holm adjustment, the other four p values come from [submission_results.json](../../base/submission_results.json). |
| `vowel_tests` | Table S22 gives joint W and B tests for `centroid`, `peak` and `period`. Holm adjustment covers six joint tests separately for each reference distribution. The `vowels` entries adjust five W tests within each measure. |

For the change after terminal-level adjustment, use [terminal_adjustment.csv](../../results/terminal_adjustment.csv) for the manuscript values. Its paired type contributions use each model’s own CR1 correction. The extra diagnostic `adjusted_minus_unadjusted_common_k5` uses the larger model’s five columns in both corrections. This changes the interval endpoints by less than 0.001 percentage points and leaves the estimates unchanged.

## Interpret the sign flips

[signs.py](signs.py) applies one sign per type to the restricted residuals. Each draw recomputes the CR1 statistic. Vowels share signs within a type. The joint Wald statistic uses four nonredundant coordinates of the five proportions. For W, centering within type lets us sign each type’s contribution to the slope directly. For B, the within-type regressor averages to zero, so we refit the intercept and slope on type means. Both use the recording-level finite-sample correction.

Each simulated test starts with NumPy seed 527 and uses 2,000,000 draws. The reported p value is (exceedances + 1) / (draws + 1). The strict candidate-F0 screen and the minimum of ten eligible recordings per type leave eight and nine types respectively. We enumerate all 256 and 512 sign patterns and use the uncorrected exceedance fraction. Enumeration removes Monte Carlo error. Concentration of variation in a few types still limits population inference.
