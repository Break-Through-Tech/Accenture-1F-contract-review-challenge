# Contract ranking validation

Issue [#24](https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge/issues/24)
asks a question the classifier metrics cannot answer: **does the risk layer put
the right contracts at the top of a reviewer's queue?** Per-category F1 and AUPR
say how well clauses are detected. They say nothing about whether a contract
with four detected Medium clauses deserves to outrank one with a single High
clause, because that depends on the scoring rules, not on the classifier.

This report measures ranking agreement against the only reference the repo has,
quantifies how much of the measured agreement is noise, and states plainly what
the exercise does and does not establish.

## What a trusted reference would be

A reference that could settle the question has three properties:

1. **Independent of the thing under test.** Produced without seeing the model's
   scores, buckets, or clause register, and without applying the scoring rules
   in [`risk/risk_rules.json`](../risk/risk_rules.json).
2. **Expressed in the units the product ships.** A priority order over whole
   contracts, plus a triage bucket, plus the decisive evidence — not clause
   presence labels.
3. **Grounded in the consequence of being wrong.** A reviewer who can say *this
   contract outranks that one, and here is what we would have missed*.

Only a subject-matter expert ranking contracts by hand has all three. The
procedure for obtaining one is set out in
[`readiness.md`](readiness.md#advisor-ranking-validation-24); it has not been
run yet.

## The reference we have, and why it is circular

The reference used here is **CUAD annotations pushed through the same scoring
rules** — `risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv`, written by
`score_contracts.py --source gold`. Each annotated clause is treated as detected
with confidence 1.0, and the identical rubric, level weights, missing-protection
rules, combination rules, severity floor, and percentile cutoffs are applied.

It fails property 1 and property 2 of the list above:

- **It shares the scoring layer with the thing under test.** A hypothetical
  perfect classifier would reproduce the reference exactly and score 1.0 on every
  metric below, no matter how badly the weights, the severity floor, or the
  cutoffs were chosen. Agreement with this reference therefore measures **how far
  classifier error propagates into the ranking**, not whether the ranking is
  right.
- **It inherits CUAD's annotation decisions wholesale.** Where an annotation is
  missing or over-broad, the reference is wrong in exactly the direction that
  makes the model look wrong.
- **The cutoffs are not independent of it.** Medium and High start at the 50th
  and 80th percentiles of the 408 training contracts' *gold* scores, so both the
  reference and the model under test are bucketed against gold-derived
  boundaries.

Read every number below as *agreement with a clause-presence reference under a
fixed, unvalidated scoring layer*. That is a useful regression signal and a
necessary precondition. It is not evidence of triage quality.

## Both models against the reference

Two frozen runs are scored under the current rules on the same 102 test
contracts: `sqrt_weighted_run1` and `sqrt_weighted`. 95% intervals are
percentile bootstrap over contracts (B = 2000, seed 42).

| Metric | `sqrt_weighted_run1` | 95% CI | `sqrt_weighted` | 95% CI |
| --- | ---: | :---: | ---: | :---: |
| Spearman | 0.875 | 0.805 – 0.920 | 0.881 | 0.818 – 0.923 |
| Kendall tau-b | 0.720 | 0.645 – 0.784 | 0.728 | 0.655 – 0.792 |
| Bucket agreement | 0.735 | 0.647 – 0.814 | 0.745 | 0.657 – 0.824 |
| Cohen's kappa | 0.584 | 0.451 – 0.702 | 0.598 | 0.460 – 0.720 |
| Quadratic-weighted kappa | 0.735 | 0.617 – 0.828 | 0.765 | 0.665 – 0.843 |
| Precision Low | 0.673 | 0.540 – 0.793 | 0.706 | 0.574 – 0.830 |
| Recall Low | 0.974 | 0.912 – 1.000 | 0.947 | 0.861 – 1.000 |
| Precision Medium | 0.833 | 0.682 – 0.962 | 0.794 | 0.647 – 0.929 |
| Recall Medium | 0.543 | 0.396 – 0.682 | 0.587 | 0.442 – 0.722 |
| Precision High | 0.765 | 0.542 – 0.944 | 0.765 | 0.538 – 0.952 |
| Recall High | 0.722 | 0.500 – 0.923 | 0.722 | 0.500 – 0.923 |

Source: `results/ranking_validation/run1_vs_gold/ranking_validation.csv` and
`results/ranking_validation/sqrt_weighted_vs_gold/ranking_validation.csv`.

The intervals are wide because 102 contracts is a small set. Bucket agreement
has a span of roughly 17 percentage points, and Recall High a span of 42
percentage points off 18 gold-High contracts. Any comparison smaller than those
spans is not resolvable here.

The `run1` Spearman of 0.875 and bucket agreement of 0.735 reproduce the
`default` / `vs_reference` row of
`results/ranking_validation/weighting_comparison.csv` exactly, which is the
intended cross-check: the two scripts arrive at the same reference and the same
cutoffs by different paths.

## Triage queue: top-k overlap

Bucket agreement counts all 102 contracts equally, but a reviewer works down a
queue. Top-k overlap is the fraction of the reference's k highest-scoring
contracts that the model also places in its top k.

| k | `sqrt_weighted_run1` | 95% CI | `sqrt_weighted` | 95% CI |
| --- | ---: | :---: | ---: | :---: |
| 5 | 0.800 | 0.000 – 1.000 | 0.800 | 0.250 – 1.000 |
| 10 | 0.700 | 0.500 – 1.000 | 0.600 | 0.429 – 1.000 |
| 20 | 0.750 | 0.545 – 0.900 | 0.750 | 0.600 – 0.909 |

The k = 5 interval reaching 0.000 is not a modelling result. A bootstrap
resample can draw a set of contracts in which none of the original top 5
survives, and with a denominator of 5 the metric collapses. Top-20 is the only
column here with a usably narrow interval, and it is the one to quote.

## Buckets: the confusion matrix and the Medium under-call

Rows are the gold reference, columns are the model
(`results/ranking_validation/*/bucket_confusion.csv`).

**`sqrt_weighted_run1`** — 75 of 102 agree, 27 disagree

| gold ↓ / model → | Low | Medium | High |
| --- | ---: | ---: | ---: |
| **Low** (38) | 37 | 1 | 0 |
| **Medium** (46) | 17 | 25 | 4 |
| **High** (18) | 1 | 4 | 13 |

**`sqrt_weighted`** — 76 of 102 agree, 26 disagree

| gold ↓ / model → | Low | Medium | High |
| --- | ---: | ---: | ---: |
| **Low** (38) | 36 | 2 | 0 |
| **Medium** (46) | 15 | 27 | 4 |
| **High** (18) | 0 | 5 | 13 |

**One failure mode dominates.** Gold-Medium contracts scored Low account for 17
of `run1`'s 27 disagreements (63%) and 15 of `sqrt_weighted`'s 26 (58%). That is
37% and 33% of all gold-Medium contracts dropped a bucket. Recall Medium is
0.543 and 0.587; the reverse error, Low called Medium, happens once and twice.
The model is **systematically conservative in the middle of the range**, and the
Low bucket absorbs the overflow: it holds 55 and 51 contracts against gold's 38,
which is what pulls Precision Low down to 0.673 and 0.706 while Recall Low sits
near 1.0.

The mechanism is the scoring arithmetic, not a detection threshold. A gold
Medium contract typically clears the 50th-percentile cutoff on an accumulation
of several Medium clauses at weight 1. Each missed Medium detection removes a
full point, and three or four misses are enough to cross back under the cutoff.
High-bucket contracts are carried by one or two High clauses at weight 3 plus the
severity floor, so they survive the same number of misses.

**The High bucket is the one with consequences, and it is intact at the top but
leaky at the boundary.** Both models place the *same* 13 of 18 gold-High
contracts in High. Of the remainder, four (`run1`) and five (`sqrt_weighted`) land
in Medium, where a reviewer still sees them. One contract escapes entirely under
`run1` —
`BerkshireHillsBancorpInc_20120809_10-Q_EX-10.16_7708169_EX-10.16_Endorsement Agreement`,
gold High, scored Low — and none does under `sqrt_weighted`. That single
contract is the entire difference in the `gold_high_flagged_low` column of the
two `model_vs_gold.csv` files, and on 18 gold-High cases it is one observation.

Precision High of 0.765 means 4 of 17 contracts the model promotes to High are
gold-Medium. Under this reference that is the cheaper error: it costs reviewer
time, not a missed risk.

## The noise floor: model against model

The metrics above are meaningless without knowing how much two *equally valid*
models disagree. `sqrt_weighted_run1` and `sqrt_weighted` are separate training
runs of the same architecture on the same data, scored under identical rules, so
the gap between them is run-to-run variance with no signal in it.

| Metric | run1 vs `sqrt_weighted` | 95% CI |
| --- | ---: | :---: |
| Spearman | 0.964 | 0.934 – 0.978 |
| Kendall tau-b | 0.850 | 0.803 – 0.888 |
| Bucket agreement | 0.922 | 0.863 – 0.971 |
| Cohen's kappa | 0.870 | 0.774 – 0.951 |
| Quadratic-weighted kappa | 0.930 | 0.870 – 0.973 |
| Top-20 overlap | 0.850 | 0.692 – 1.000 |

Source: `results/ranking_validation/run1_vs_sqrt_weighted/ranking_validation.csv`.

Two interchangeable models agree on 94 of 102 buckets (0.922) and reach Spearman
0.964 — and still disagree on 8 contracts and swap 3 of the top 20. This is the
**resolution limit of the exercise**. Agreement at or below this level cannot be
read as a property of a particular model.

It also bounds the gold comparison from above. Both models land near 0.88
Spearman and 0.74 bucket agreement against gold, far below the 0.96 / 0.92 they
reach against each other, so most of the gold gap is genuine classifier error
rather than run noise.

## Paired differences between the two models

Comparing two independent confidence intervals is the wrong test — they overlap
heavily because both include the same test-set sampling noise. A paired
bootstrap resamples contracts once and scores **both** comparisons on that same
draw, so the shared noise cancels and the interval covers the difference itself.
Difference is `sqrt_weighted` minus `sqrt_weighted_run1`.

| Metric | run1 | `sqrt_weighted` | Difference | 95% CI |
| --- | ---: | ---: | ---: | :---: |
| Spearman | 0.875 | 0.881 | +0.006 | −0.025 – +0.043 |
| Kendall tau-b | 0.720 | 0.728 | +0.007 | −0.036 – +0.054 |
| Bucket agreement | 0.735 | 0.745 | +0.010 | −0.039 – +0.059 |
| Cohen's kappa | 0.584 | 0.598 | +0.013 | −0.063 – +0.089 |
| Quadratic-weighted kappa | 0.735 | 0.765 | +0.030 | −0.026 – +0.099 |
| Top-10 overlap | 0.700 | 0.600 | −0.100 | −0.250 – +0.200 |
| Top-20 overlap | 0.750 | 0.750 | +0.000 | −0.100 – +0.167 |
| Recall Medium | 0.543 | 0.587 | +0.043 | −0.059 – +0.152 |
| Recall High | 0.722 | 0.722 | +0.000 | +0.000 – +0.000 |

Source: `results/ranking_validation/paired_model_difference.csv`.

**Every interval straddles zero.** On this test set the two runs are
indistinguishable on every ranking and bucket metric, in both directions.

Two readings to be careful with:

- The widest gap, quadratic-weighted kappa at +0.030, has the interval
  −0.026 – +0.099. It leans positive but does not exclude zero.
- Recall High shows a zero-width interval because both models place the
  identical 13 gold-High contracts in High. There is nothing for the resample to
  vary. A zero-width paired interval means *the two rankings make the same
  per-contract decisions*, not *the metric is precisely measured*.

This bears on how the calibration result is read.
[`risk_calibration.md`](risk_calibration.md) records the held-out test rank
correlation moving from 0.875 to 0.881 (+0.006) and bucket agreement from 72.5%
to 74.5%. That table's own limitations section notes the two columns come from
different training runs, so they differ in both the run and the scoring
settings. These results separate the two contributions: holding the run fixed at
`sqrt_weighted_run1` and changing only the scoring settings moves bucket
agreement from 0.725
(`results/end_to_end_run1/model_vs_gold.csv`, the pre-calibration baseline) to
0.735, with rank correlation 0.875 in both; holding the calibrated settings fixed
and changing the run moves 0.875 → 0.881 and 0.735 → 0.745. The run-change
component is the +0.006 above, whose paired interval is −0.025 – +0.043.
A difference of that size is within run-to-run noise on 102 contracts: the
comparison does not establish a difference in either direction, and does not
show the calibrated settings to be worse. Neither run should be preferred over
the other on these numbers alone.

## Weighting comparison: is the ranking an artifact of the weights?

Eight variants in [`risk/rules_variants/`](../risk/rules_variants) re-score the
*same* `sqrt_weighted_run1` detections under different weights. Clause detection
is loaded once and shared, so only the scoring layer changes. The reference is
gold under the **default** rules, which biases agreement toward the default by
construction — a variant that scores lower here has not been shown to be wrong.
This measures robustness, not correctness.

| Variant | Spearman vs gold | Bucket agr. (default cutoffs) | Bucket agr. (cutoffs re-derived) | Spearman vs default model | Buckets changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| default | 0.875 | 0.735 | 0.735 | 1.000 | 0 |
| Equal weights | 0.887 | 0.598 | 0.735 | 0.982 | 22 |
| High weight 2 | 0.884 | 0.706 | 0.745 | 0.995 | 11 |
| High weight 4 | 0.872 | 0.745 | 0.755 | 0.998 | 9 |
| Medium weight 0.5 | 0.845 | 0.637 | 0.755 | 0.982 | 18 |
| Medium weight 1.5 | 0.882 | 0.706 | 0.745 | 0.995 | 22 |
| No combination points | 0.878 | 0.735 | 0.745 | 0.996 | 6 |
| No missing-protection points | 0.867 | 0.706 | 0.725 | 0.987 | 7 |
| No severity floor | 0.875 | 0.696 | 0.696 | 1.000 | 4 |

Source: `results/ranking_validation/weighting_comparison.csv`.

**The ranking is robust to the weights.** Spearman against gold spans 0.845 to
0.887 across every variant, and all eight fall inside the default's 95% CI of
0.805 – 0.920. Against the default model ranking, Spearman never drops below
0.982. Dropping the severity floor leaves the score order completely untouched
(Spearman 1.000), since the floor only ever edits a bucket. No weighting choice
in this range reorders the queue materially, so the ordering is carried by which
clauses are detected, not by how they are weighted.

**The buckets are a different story, and the cutoffs are the reason.** Under the
fixed default cutoffs, Equal weights falls to 0.598 and Medium weight 0.5 to
0.637 — the only two variants outside the default's bucket-agreement CI of
0.647 – 0.814. Both scale every score down: Equal weights cuts High clauses from
weight 3 to 1, Medium weight 0.5 halves Medium clauses. Contracts then fall out
of bands whose absolute boundaries never moved, even though their order is almost
unchanged (Spearman 0.982 against the default model for both). Re-deriving the
Medium and High percentiles from the training contracts under each variant's own
weights removes the rescaling and both recover: 0.598 → 0.735 and 0.637 → 0.755.
Every variant then sits between 0.696 and 0.755, all comfortably inside the
default's CI.

**The practical rule: bucket cutoffs are not independent of the level weights.
Changing a weight without re-deriving the percentiles will shift the bucket
distribution even when the ranking is untouched.** The `no severity floor` row is
the one case the recut cannot repair (0.696 both ways), because that variant
changes a bucket rule rather than a score scale.

## What we can and cannot conclude

**Supported by these numbers:**

- Classifier error propagates into the ranking in a measurable, bounded way:
  Spearman around 0.88 and bucket agreement around 0.74 against a
  clause-presence reference under the current rules.
- The dominant bucket error is **gold-Medium under-called to Low** — 33% to 37%
  of gold-Medium contracts, and the majority of all disagreements.
- 13 of 18 gold-High contracts reach the High bucket under both runs, and all
  but one of the rest reach Medium, where a reviewer still sees them.
- The ranking is **robust to the level weights** across the range tested; the
  bucket distribution is not, and re-deriving the cutoffs restores it.
- `sqrt_weighted_run1` and `sqrt_weighted` are **not distinguishable** on any
  ranking or bucket metric on this test set.
- There is now a reproducible regression harness: a rules or model change that
  moves these numbers beyond the stated intervals is a real change.

**Not supported, and not addressed by any number here:**

- **Whether the ranking is good for triage.** The reference applies the same
  unvalidated scoring rules as the system under test, so a perfect classifier
  scores 1.0 by construction regardless of whether the weights are sensible.
  This is the central limitation and no additional bootstrap replicates can
  remove it.
- **Whether High / Medium / Low mean the right things**, or whether the 80th and
  50th percentiles land where a reviewer would put them. Nothing here tests a
  bucket boundary against an outside judgement.
- **Which weighting is correct.** The weighting comparison is biased toward the
  default by construction, and the near-identical Spearman across variants means
  this reference could not distinguish them even without the bias.
- **The cost of the Medium under-call.** 17 contracts dropped a bucket; whether
  any contained something a reviewer needed to act on is unknown.
- **Generalization.** One CUAD split, 102 contracts, 18 gold-High cases. The
  intervals describe sampling noise within this split only, not transfer to
  another contract population.
- **Whether CUAD annotations are themselves right.** Annotation error is
  indistinguishable from model error throughout.

## What the advisor's hand ranking would add

A hand ranking over 12–20 contracts, captured before any model output is shown,
breaks the circularity — it is produced without the scoring rules, so agreement
with it is evidence about the rules and not just about clause detection. The
protocol is in [`readiness.md`](readiness.md#advisor-ranking-validation-24).
Specifically it would let us:

1. **Test the scoring layer at all.** Spearman against a hand ranking measures
   the weights, the missing-protection rules, the combinations, and the severity
   floor. Nothing in this report does.
2. **Place the bucket boundaries.** Whether the 80th percentile is where a
   reviewer would draw "High" is answerable only against an outside judgement.
3. **Settle whether the Medium under-call matters.** For each of the 17
   contracts, is the advisor's priority Medium or Low? If the advisor also ranks
   them low, the largest error in this report is partly an artifact of the gold
   reference rather than a product problem.
4. **Attribute each disagreement.** Reviewing disagreements against the clause
   register separates detection failures from evidence failures, rubric gaps,
   and contract context the rubric cannot see — which decides whether a fix
   belongs in the classifier or the rules.
5. **Reveal signals the rubric omits.** Dollar amounts, which party bears the
   obligation, duration, and scope all require judgement the current score
   ignores. A hand ranking surfaces whether their absence changes the order.
6. **Break the weighting tie.** With an independent reference, the eight variants
   can be compared without the bias that makes the default win by construction.

Two cautions on the exercise itself. The deliberately sampled 12–20 contracts
are a review exercise, not a measurement: with that many contracts a bootstrap
interval on Spearman will be wider than the intervals in this report, so changes
it prompts need confirming on fresh examples. And a single advisor supplies one
opinion; without a second reader, advisor–model disagreement cannot be separated
from reviewer-to-reviewer variation.

## Reproducing every number

All numbers in this report come from CSVs under `results/ranking_validation/`
and from the two committed `model_vs_gold.csv` files. `risk/outputs/` is
gitignored, so the scoring step has to be rerun from a clean checkout before the
validation step.

**1. Score the reference and both models** (gold needs no trained model; the
model steps need the registered runs and their saved test predictions):

```sh
python run_pipeline.py score --run-name sqrt_weighted_run1 --source gold
python run_pipeline.py score --run-name sqrt_weighted_run1 --source model
python run_pipeline.py score --run-name sqrt_weighted      --source model
```

These write `contract_scores.csv`, `clause_register.csv`, `sensitivity.csv` and
`model_vs_gold.csv` into `risk/outputs/<run>/<source>/`. The
`rank_corr_with_gold` and `bucket_agreement` columns of
`risk/outputs/*/model/model_vs_gold.csv` are the 0.875 / 0.735 and 0.881 / 0.745
quoted above, rounded to three places by `score_contracts.py`.

**2. Both models against the reference** — the tables in *Both models against
the reference*, *Triage queue*, and the two confusion matrices:

```sh
python -m risk.validate_rankings \
    --model risk/outputs/sqrt_weighted_run1/model/contract_scores.csv \
    --reference risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv \
    --out-dir results/ranking_validation/run1_vs_gold

python -m risk.validate_rankings \
    --model risk/outputs/sqrt_weighted/model/contract_scores.csv \
    --reference risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv \
    --out-dir results/ranking_validation/sqrt_weighted_vs_gold
```

**3. The noise floor** — the *model against model* table:

```sh
python -m risk.validate_rankings \
    --model risk/outputs/sqrt_weighted_run1/model/contract_scores.csv \
    --reference risk/outputs/sqrt_weighted/model/contract_scores.csv \
    --out-dir results/ranking_validation/run1_vs_sqrt_weighted
```

**4. The paired differences** — the *paired differences* table:

```sh
python -m risk.validate_rankings \
    --model risk/outputs/sqrt_weighted_run1/model/contract_scores.csv \
    --paired-model risk/outputs/sqrt_weighted/model/contract_scores.csv \
    --reference risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv \
    --paired-out results/ranking_validation/paired_model_difference.csv
```

**5. The weighting comparison** — the variants table:

```sh
python -m risk.compare_weightings --run training/outputs/sqrt_weighted_run1
```

Writes `results/ranking_validation/weighting_comparison.csv`. The printed summary
is the variants table above, and the trailing "inside the default's 95% CI"
listing is the Equal weights / Medium weight 0.5 result. Add `--bootstrap 0` for
a fast run without intervals.

**6. The pre-calibration baseline** used in *paired differences* is the committed
`results/end_to_end_run1/model_vs_gold.csv` (0.875 / 0.725). It is a record of an
earlier run under the pre-calibration rules and is not regenerated by any command
here.

Every bootstrap in this report uses B = 2000 and seed 42, the defaults in
`risk/validate_rankings.py`, so reruns reproduce the intervals bit for bit.
Pass `--bootstrap`/`--seed` to change them. Provenance — input paths, contract
count, bootstrap settings, and seed — is repeated on every row of each output
CSV.

The unit tests for the metric definitions, the bootstrap, and the paired
bootstrap:

```sh
python -m pytest tests/test_validate_rankings.py tests/test_compare_weightings.py
```
