# Key numbers (final mode)

## Data
- Items: 210 (70 per linguist-agreement group); raters: 4
- premise_flag=True: 132; sensitivity subset: 194 items {0: 70, 1: 70, 2: 54}

## Human ratings
- Our raters: Krippendorff's alpha (ordinal; 4 raters, 210 premises, 1-5 scale) = 0.087, 95% CI [0.015, 0.157] (bootstrap over items, 10000 resamples)
- AmbiEnt linguists: Fleiss' kappa (1952 pairs with exactly 2 linguists; binary: gave more than one NLI label) = 0.082, 95% CI [0.036, 0.128]; raw agreement 61.1% [58.9, 63.2], chance agreement 57.6% (bootstrap over pairs, 10000 resamples)
- Mean rating by linguist-agreement group: unambiguous 1.775 [1.632, 1.929], mixed 1.907 [1.757, 2.071], ambiguous 2.057 [1.882, 2.246]
- Mean pairwise Spearman between raters: 0.21; mean rater-vs-rest Spearman: 0.29
- The two agreement statistics are only comparable, not equivalent: the linguists made a binary, pair-level judgment (premise + hypothesis) on all AmbiEnt pairs; our raters made a 1-5, premise-level judgment on our 210 items.
- Test-retest (10 repeats): mean Spearman 0.75, mean exact agreement 0.72
- Jonckheere-Terpstra trend: J* = 2.33, one-sided permutation p = 0.0103

## Floor effect (restricted range)
- Share of ratings = 1: 53% overall; per rater: R1 56%, R2 8%, R3 75%, R4 75%
- Items rated 1 by every rater: 6 of 210; by a majority: 90; mean rating <= 1.5: 98

## Ambiguity types
- Not analyzed (type labeling dropped for time; future work). The prediction that lexical ambiguity is easiest is untested.

## Baselines (out-of-fold Spearman, 95% CI)
- premise -> our ratings: rho = 0.29 [0.16, 0.41] (CV repeats 0.28 ± 0.01)
- premise -> linguist agreement: rho = 0.16 [0.03, 0.29] (CV repeats 0.16 ± 0.02)
- premise+hyp -> linguist agreement: rho = 0.17 [0.04, 0.30] (CV repeats 0.17 ± 0.02)

## LLM scores vs. targets (Spearman [95% CI]; Δ vs premise baseline; Holm p)

| model | method | condition | target | rho | tau-b | Δ vs baseline | Holm p |
|---|---|---|---|---|---|---|---|
| Opus 5.5 | rating | premise | our ratings | 0.35 [0.21, 0.47] | 0.30 | +0.06 | 1.000 |
| Opus 5.5 | rating | premise | linguist agreement | 0.12 [-0.01, 0.24] | 0.11 | -0.05 | 1.000 |
| Opus 5.5 | rating | paired | our ratings | 0.22 [0.08, 0.35] | 0.17 | -0.07 | 1.000 |
| Opus 5.5 | rating | paired | linguist agreement | 0.39 [0.27, 0.51] | 0.34 | +0.23 | 0.131 |
| Opus 5.5 | entropy | premise | our ratings | 0.36 [0.24, 0.46] | 0.30 | +0.06 | 1.000 |
| Opus 5.5 | entropy | premise | linguist agreement | 0.05 [-0.10, 0.19] | 0.05 | -0.11 | 1.000 |
| Opus 5.5 | entropy | paired | our ratings | 0.03 [-0.11, 0.17] | 0.03 | -0.26 | 1.000 |
| Opus 5.5 | entropy | paired | linguist agreement | 0.28 [0.15, 0.42] | 0.24 | +0.12 | 1.000 |
| Sonnet 5.5 | rating | premise | our ratings | 0.28 [0.15, 0.40] | 0.22 | -0.01 | 1.000 |
| Sonnet 5.5 | rating | premise | linguist agreement | 0.15 [0.02, 0.28] | 0.13 | -0.01 | 1.000 |
| Sonnet 5.5 | rating | paired | our ratings | 0.23 [0.10, 0.36] | 0.18 | -0.06 | 1.000 |
| Sonnet 5.5 | rating | paired | linguist agreement | 0.27 [0.14, 0.40] | 0.23 | +0.11 | 1.000 |
| Sonnet 5.5 | entropy | premise | our ratings | 0.20 [0.07, 0.33] | 0.15 | -0.09 | 1.000 |
| Sonnet 5.5 | entropy | premise | linguist agreement | 0.11 [-0.03, 0.24] | 0.09 | -0.05 | 1.000 |
| Sonnet 5.5 | entropy | paired | our ratings | 0.05 [-0.08, 0.18] | 0.04 | -0.24 | 1.000 |
| Sonnet 5.5 | entropy | paired | linguist agreement | 0.16 [0.02, 0.29] | 0.13 | -0.00 | 1.000 |
| Gemini | rating | premise | our ratings | 0.36 [0.23, 0.48] | 0.29 | +0.07 | 1.000 |
| Gemini | rating | premise | linguist agreement | 0.18 [0.04, 0.31] | 0.16 | +0.02 | 1.000 |
| Gemini | rating | paired | our ratings | 0.24 [0.11, 0.37] | 0.19 | -0.05 | 1.000 |
| Gemini | rating | paired | linguist agreement | 0.32 [0.19, 0.44] | 0.26 | +0.15 | 0.924 |
| Gemini | entropy | premise | our ratings | 0.32 [0.19, 0.44] | 0.28 | +0.03 | 1.000 |
| Gemini | entropy | premise | linguist agreement | 0.18 [0.06, 0.29] | 0.17 | +0.02 | 1.000 |
| Gemini | entropy | paired | our ratings | 0.08 [-0.06, 0.22] | 0.06 | -0.21 | 1.000 |
| Gemini | entropy | paired | linguist agreement | 0.40 [0.27, 0.51] | 0.33 | +0.23 | 0.072 |

Beats the premise baseline after Holm: 0 of 24 comparisons.
Beats the premise+hypothesis baseline (linguist target, Holm over 12): 0 of 12.

## Human ceiling
- Average rater vs. rest: rho = 0.29 (4 raters)
- Best model score vs. the same leave-one-out means: Gemini rating/premise rho = 0.33 (115% of the human level)

## Robustness of the human target (premise-only; Δ vs a baseline refitted on each target; Holm as in the main family)
- z-scored mean: rho Opus 5.5 rating 0.34, Opus 5.5 entropy 0.33, Sonnet 5.5 rating 0.27, Sonnet 5.5 entropy 0.17, Gemini rating 0.35, Gemini entropy 0.32; beats baseline 0/6; conclusions changed vs. main: 0
- without R1: rho Opus 5.5 rating 0.26, Opus 5.5 entropy 0.28, Sonnet 5.5 rating 0.25, Sonnet 5.5 entropy 0.15, Gemini rating 0.33, Gemini entropy 0.28; beats baseline 0/6; conclusions changed vs. main: 1
- without R2: rho Opus 5.5 rating 0.39, Opus 5.5 entropy 0.39, Sonnet 5.5 rating 0.29, Sonnet 5.5 entropy 0.26, Gemini rating 0.35, Gemini entropy 0.32; beats baseline 0/6; conclusions changed vs. main: 1
- without R3: rho Opus 5.5 rating 0.33, Opus 5.5 entropy 0.33, Sonnet 5.5 rating 0.26, Sonnet 5.5 entropy 0.20, Gemini rating 0.34, Gemini entropy 0.28; beats baseline 0/6; conclusions changed vs. main: 1
- without R4: rho Opus 5.5 rating 0.30, Opus 5.5 entropy 0.27, Sonnet 5.5 rating 0.23, Sonnet 5.5 entropy 0.11, Gemini rating 0.31, Gemini entropy 0.32; beats baseline 0/6; conclusions changed vs. main: 0

## Human disagreement (per-item SD of the ratings) as a target
- Mean SD 0.97; SD = 0 for 4% of items; Spearman(SD, mean rating) = 0.71 [0.60, 0.80]; Spearman(SD, linguist agreement) = 0.03
- Opus 5.5 rating/premise: rho = 0.27 [0.13, 0.39]; partial (given mean) = 0.03 [-0.11, 0.16]
- Opus 5.5 rating/paired: rho = 0.06 [-0.08, 0.20]; partial (given mean) = -0.14 [-0.27, -0.01]
- Opus 5.5 entropy/premise: rho = 0.26 [0.14, 0.38]; partial (given mean) = 0.01 [-0.14, 0.15]
- Opus 5.5 entropy/paired: rho = -0.12 [-0.25, 0.02]; partial (given mean) = -0.20 [-0.33, -0.06]
- Sonnet 5.5 rating/premise: rho = 0.20 [0.06, 0.33]; partial (given mean) = 0.00 [-0.13, 0.13]
- Sonnet 5.5 rating/paired: rho = 0.12 [-0.02, 0.26]; partial (given mean) = -0.07 [-0.21, 0.08]
- Sonnet 5.5 entropy/premise: rho = 0.10 [-0.04, 0.23]; partial (given mean) = -0.06 [-0.20, 0.07]
- Sonnet 5.5 entropy/paired: rho = 0.02 [-0.11, 0.15]; partial (given mean) = -0.02 [-0.16, 0.11]
- Gemini rating/premise: rho = 0.23 [0.09, 0.36]; partial (given mean) = -0.04 [-0.19, 0.11]
- Gemini rating/paired: rho = 0.10 [-0.03, 0.23]; partial (given mean) = -0.11 [-0.25, 0.04]
- Gemini entropy/premise: rho = 0.24 [0.09, 0.37]; partial (given mean) = 0.02 [-0.14, 0.16]
- Gemini entropy/paired: rho = -0.05 [-0.18, 0.09]; partial (given mean) = -0.15 [-0.28, -0.02]

## Agreement among models vs. among human raters (mean pairwise Spearman [95% CI])
- human raters (single ratings): 0.21 [0.13, 0.29]
- models: premise rating, mean of 3 runs: 0.44 [0.35, 0.52]; Δ vs humans +0.23 [+0.10, +0.34]
- models: premise rating, run 1 only: 0.32 [0.20, 0.42]; Δ vs humans +0.11 [-0.03, +0.24]
- models: premise entropy: 0.29 [0.18, 0.39]; Δ vs humans +0.08 [-0.07, +0.22]

## Condition x target (positive = as predicted)
- Opus 5.5 rating: d_human = +0.13 [-0.05, +0.30], d_ling = +0.28 [+0.11, +0.44]
- Opus 5.5 entropy: d_human = +0.32 [+0.13, +0.51], d_ling = +0.24 [+0.02, +0.45]
- Sonnet 5.5 rating: d_human = +0.05 [-0.11, +0.21], d_ling = +0.12 [-0.05, +0.29]
- Sonnet 5.5 entropy: d_human = +0.15 [-0.02, +0.32], d_ling = +0.05 [-0.12, +0.22]
- Gemini rating: d_human = +0.12 [-0.04, +0.27], d_ling = +0.13 [-0.03, +0.31]
- Gemini entropy: d_human = +0.24 [+0.06, +0.42], d_ling = +0.22 [+0.05, +0.38]

## Rating vs. entropy
- Opus 5.5 premise: Spearman(rating, entropy) = 0.62
- Opus 5.5 paired: Spearman(rating, entropy) = 0.64
- Sonnet 5.5 premise: Spearman(rating, entropy) = 0.51
- Sonnet 5.5 paired: Spearman(rating, entropy) = 0.42
- Gemini premise: Spearman(rating, entropy) = 0.37
- Gemini paired: Spearman(rating, entropy) = 0.56

## Run-to-run agreement (3 rating runs)
- Gemini paired: mean pairwise Spearman 0.56, alpha 0.55
- Gemini premise: mean pairwise Spearman 0.48, alpha 0.44
- Opus 5.5 paired: mean pairwise Spearman 0.72, alpha 0.70
- Opus 5.5 premise: mean pairwise Spearman 0.63, alpha 0.62
- Sonnet 5.5 paired: mean pairwise Spearman 0.50, alpha 0.47
- Sonnet 5.5 premise: mean pairwise Spearman 0.55, alpha 0.52

## Sensitivity (premise-flagged items + group 0)
- Conclusions changed for 6 of 24 comparisons: Opus 5.5 rating/premise/linguist; Opus 5.5 rating/paired/linguist; Sonnet 5.5 rating/premise/linguist; Sonnet 5.5 entropy/premise/linguist; Sonnet 5.5 entropy/paired/linguist; Gemini entropy/paired/linguist

## Blindness exposure check (R1; see docs/blindness_exposure.md)
- Items whose premise R1 saw during development: 19; other items: 191. Timing from the rating tool: rated before exposure 12, uncertain 7
- R1 vs mean of other raters: exposed (n = 19) 0.72 [0.43, 0.88]; not exposed (n = 191) 0.30 [0.16, 0.43]. Other raters on the same subsets (range): exposed 0.35 to 0.72; not exposed 0.18 to 0.32
- R1 vs linguist agreement: exposed (n = 19) -0.13 [-0.59, 0.37]; not exposed (n = 191) 0.20 [0.06, 0.33]. Other raters on the same subsets (range): exposed -0.08 to 0.35; not exposed 0.03 to 0.16

## Pasting record
- Model names: Gemini: 4 Hydrogen; Opus 5.5: Opus 5.5; Sonnet 5.5: Sonnet 5.5
- Dates: 2026-12-09 to 2026-12-09; 72 prompts

## Notes
- no type labels (item_types.csv): by-type results, types in the error analysis and the AmbiEnt-category comparison are skipped
