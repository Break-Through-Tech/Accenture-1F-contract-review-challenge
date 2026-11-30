# Contract Risk Scoring

Turns clause detections into a **clause register** and a **Low / Medium / High triage bucket** per contract. It's rule-based on purpose: every point of a contract's score comes from a named reason, so a reviewer can see why a contract ranks where it does.

## How a contract is scored

Category risk levels come from the rubric, [`evaluation/risk_categories.csv`](../evaluation/risk_categories.csv) (19 categories, High or Medium). All other weights live in [`risk_rules.json`](risk_rules.json), so they can be changed without touching code.

| # | Signal | Rule (defaults) |
|---|---|---|
| 1 | **Clauses present** | Each detected rubric clause adds *level weight × confidence*: High = 3, Medium = 1. Categories outside the rubric are listed in the register but add nothing. |
| 2 | **Most severe clause** | A High-risk clause detected with confidence ≥ 0.8 puts the contract in at least the Medium bucket. |
| 3 | **Missing protections** | No Cap On Liability: +2. Uncapped Liability with no Cap On Liability: another +2. |
| 4 | **Risky combinations** | +1 each, scaled by the lower confidence: Exclusivity + Minimum Commitment, Renewal Term + Notice Period To Terminate Renewal, Non-Compete + Exclusivity. |

**Buckets.** High starts at the 80th percentile and Medium at the 50th percentile of scores from the 408 training contracts, using CUAD annotations. These thresholds apply to new contracts and the severity floor can raise the assigned bucket.

**Evidence rules (model source only).** The clause error analysis in [`RESULTS.md`](../training/results/distilroberta_baseline/RESULTS.md) motivated category-specific evidence checks for Change Of Control, Termination For Convenience, Notice Period To Terminate Renewal, Post-Termination Services, and Uncapped Liability. A rule searches every chunk in the contract, not just the classifier's highest-scoring chunk. A match retains the model confidence and records the matching chunk; an unmatched model detection keeps 25% of its confidence for those rules and 10% for Change Of Control. Change Of Control additionally has a fixed backstop score contribution based on confidence 0.6, but only when the same chunk contains both a control/acquisition signal and a contractual consequence.

Each clause-register row records `source`, `rule_reason`, and `evidence`, so a reviewer can see whether the model was supported, downweighted, or backstopped. These are conservative model-side evidence checks, not legal determinations. They do not alter CUAD annotation/gold scoring, category tiers, weights, severity floor, bucket cutoffs, missing-protection rules, or combinations. Anti-Assignment remains unchanged; its contract-level F1 is 0.939 and sampled apparent errors include genuine restrictions and possible annotation gaps.

## Run

```bash
# CUAD annotations as input: a perfect-classifier ceiling, needs no trained model
python risk/score_contracts.py --source gold

# Model predictions (after train_distilroberta.py and evaluate.py)
python run_pipeline.py score --run-name sqrt_weighted_run1
```

Batch model scoring uses test predictions and contract thresholds from the
registered run, plus `training/data/test_chunks.csv` for evidence text.
Outputs go to `risk/outputs/sqrt_weighted_run1/model/`.

| File | Contents |
|---|---|
| `contract_scores.csv` | Rank, bucket, score, High/Medium clause counts and every reason with its points |
| `clause_register.csv` | One row per detection with model and scoring confidence, risk level, points, score and rule reasons, source location, evidence status, and model/rule provenance |
| `sensitivity.csv` | How many contracts change bucket, and rank correlation with the default, when cutoffs move ±5 points or level weights change |
| `model_vs_gold.csv` | (model) Rank correlation and bucket agreement with the gold ranking under the same rules |
| `evidence_rules_check.csv` | (model) Contract-level precision/recall of the Change Of Control evidence backstop against annotations |

## Results and interpretation

The clause register and single-contract JSON use the same evidence fields.
`Grounded` means the evidence is an exact slice of the source and matches
the existing evidence rule within one sentence or is a verified CUAD
annotation. `Needs Manual Review` leaves the quote and its offsets blank.
When the candidate chunk can be verified, its offsets remain available for
inspection. See the [evidence report](../evaluation/clause_evidence.md) for
the offset convention and example outputs.

The [calibration report](../evaluation/risk_calibration.md) contains the current
test results and committed baseline comparison. The CUAD-derived reference
applies the same scoring rules to annotated clause presence. Independent
advisor review is needed to assess practical triage quality.

- Confidence values are model outputs or rule-assigned scoring inputs. They
  should be read alongside the evidence and rule source.
- Missing-protection points reflect a missing detection. A missed liability
  cap can add points even when the contract contains one.
- The rubric scores clause presence and selected combinations. The affected
  party, dollar amounts, duration, and scope still require reviewer judgment.
- The severity floor raises the bucket when a High-risk detection reaches
  its confidence threshold. The contract reasons and floor flag explain how
  the resulting bucket was assigned.

### Ranking validation

The [ranking validation report](../evaluation/ranking_validation.md) measures how
well the contract ranking and the triage buckets agree with that CUAD-derived
reference, with 95% bootstrap intervals (B = 2000, seed 42) over the 102 test
contracts. Headline numbers for the two frozen runs:

| Metric | `sqrt_weighted_run1` | `sqrt_weighted` | Two models against each other |
| --- | ---: | ---: | ---: |
| Spearman | 0.875 (0.805 – 0.920) | 0.881 (0.818 – 0.923) | 0.964 (0.934 – 0.978) |
| Bucket agreement | 0.735 (0.647 – 0.814) | 0.745 (0.657 – 0.824) | 0.922 (0.863 – 0.971) |
| Top-20 overlap | 0.750 (0.545 – 0.900) | 0.750 (0.600 – 0.909) | 0.850 (0.692 – 1.000) |
| Gold High also High | 13/18 | 13/18 | — |
| Gold High scored Low | 1 | 0 | — |

The last column is two separate training runs of the same architecture compared
to each other under identical rules, so it is the **noise floor**: agreement at
or below that level is not a property of a particular model. A paired bootstrap
of the two runs against the reference puts every metric difference inside an
interval that covers zero, including the +0.006 Spearman and +1.0 percentage
point bucket-agreement gaps — differences of that size are within run-to-run
noise on 102 contracts, in either direction. The 0.875 to 0.881 rank-correlation
change recorded in the [calibration report](../evaluation/risk_calibration.md)
is the same size and falls in the same range.

Two further findings bear on how the rules are changed:

- **The ranking is robust to the level weights.** Across eight variants in
  [`rules_variants/`](rules_variants), Spearman against the reference stays
  between 0.845 and 0.887, all inside the default's interval.
- **Bucket cutoffs are not independent of the weights.** Variants that rescale
  every score, such as equal weights, lose bucket agreement against the fixed
  default cutoffs (0.735 to 0.598) and recover it once the Medium and High
  percentiles are re-derived under the variant's own weights (back to 0.735).
  Re-derive the cutoffs whenever a level weight changes.

The reference shares the scoring layer with the system under test, so these
numbers measure how far clause-detection error propagates into the ranking, not
whether the ranking is right for triage. The report sets out what the exercise
can and cannot establish, and what an advisor's hand ranking would add.
