# Change Of Control audit

Issue [#25](https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge/issues/25)
asked for targeted improvements to weak clause categories, with Change Of
Control first. The [five-epoch run](epoch5_model_comparison.md) raised its
classifier F1 from 0.368 to 0.541, but with the evidence backstop applied its
test precision fell from 48.9% to 35.3%. This audit traces where those
detections come from and tests one targeted refinement: removing the keyword
backstop.

**Outcome: no rule change.** The backstop is essential for the frozen
three-epoch advisor run and nearly redundant for the five-epoch run, where
removing it changes no contract's bucket. The evidence-rule settings are
model-dependent and should be recalibrated if the five-epoch run replaces the
advisor run.

## Setup

- Runs: `sqrt_weighted` (three epochs, the frozen advisor run) and
  `jasmin_epoch5` (five epochs, the recommended classifier).
- The `jasmin_epoch5` inference bundle ships without saved predictions.
  `training/predict_checkpoint.py` regenerated them from its checkpoint on the
  same split. `evaluate.py` on the regenerated predictions reproduced all 82
  bundled thresholds and the published test results exactly (macro F1 0.654
  overall and 0.737 on the risk categories, macro AUPR 0.743 and 0.825).
- Scoring used the committed `risk/risk_rules.json` (backstop confidence 0.6,
  missing-evidence multiplier 0.1), contract-level tuned thresholds, and bucket
  cutoffs from training gold scores. Truth is CUAD annotation presence.
- The candidate was judged on the 40 validation contracts and checked once on
  the 102 test contracts, with the adoption bar from
  [readiness.md](readiness.md#change-of-control-25): preserve recall and add
  no High-to-Low changes.

## Where detections come from

Each contract's Change Of Control entry has one source. "Annotated" counts
contracts where CUAD marks the clause.

**Test (26 annotated contracts)**

| Source | Five-epoch: annotated | Five-epoch: not annotated | Three-epoch: annotated | Three-epoch: not annotated |
| --- | ---: | ---: | ---: | ---: |
| Model, evidence rule matched | 19 | 16 | 4 | 5 |
| Model, evidence missing (downweighted) | 4 | 20 | 3 | 0 |
| Keyword backstop | 1 | 8 | 16 | 19 |
| Not detected | 2 | — | 3 | — |
| **Precision / recall** | **0.353 / 0.923** | | **0.489 / 0.885** | |

**Validation (10 annotated contracts)**

| Source | Five-epoch: annotated | Five-epoch: not annotated | Three-epoch: annotated | Three-epoch: not annotated |
| --- | ---: | ---: | ---: | ---: |
| Model, evidence rule matched | 8 | 3 | 3 | 0 |
| Model, evidence missing (downweighted) | 1 | 9 | 1 | 0 |
| Keyword backstop | 0 | 3 | 5 | 6 |
| Not detected | 1 | — | 1 | — |

## Findings

1. **The two models depend on the backstop in opposite ways.** The three-epoch
   model rarely clears its Change Of Control threshold, and the backstop supplies
   16 of its 23 correct test detections. The five-epoch model detects most
   clauses itself; the backstop adds 1 correct and 8 incorrect test detections,
   and none correct on validation.
2. **Most of the five-epoch precision drop is downweighted detections.** Twenty
   of its 44 incorrect test detections are model detections without matching
   evidence. The multiplier scales them to 10% of model confidence, so each
   adds at most 0.3 points. The precision metric counts them as detections,
   but they rarely affect a contract's score.
3. **The backstop pattern accepts ordinary acquisition wording.** All three
   validation backstop errors with the five-epoch model are acquisitions that
   do not change control of a party. Examples are a party's freedom to
   "acquire or market competitive products", a supplier that "may acquire
   various undertakings", and a merger affiliate letter.
4. **Matched errors repeat the known assignment-clause confusion.** Matched
   validation errors include assignment clauses that allow transfer without
   consent "in connection with the merger or acquisition of such party". One
   requires consent when the acquirer is a competitor, which arguably is a
   change-of-control restriction. These are candidates for advisor review as
   possible annotation gaps rather than rule targets.

## Review of matched false positives

Each of the five-epoch run's 19 evidence-matched detections without a CUAD
annotation (3 validation, 16 test) was read against the matching contract text.
[Review table](../results/change_of_control_audit/false_positive_review.csv)

| Pattern | Count | Example | Assessment |
| --- | ---: | --- | --- |
| Assignment clause with a merger exception | 7 | "may assign … without consent … in connection with a merger or sale of all or substantially all of the stock or assets" | Error: permits the transaction rather than restricting it. Includes the three most confident errors (0.87–0.90). |
| "Acquire" in an unrelated sense | 9 | "deemed to have acquired any rights", "acquiring such shares … for investment", disclosure to "any prospective acquirer" | Error: the evidence pattern accepts any acquisition wording. |
| Definition only | 1 | Defines "Change of control" without using it elsewhere in the available text | Error, with low confidence. |
| Possible annotation gap | 2 | Consent required when the acquirer is a direct competitor; "in connection with any Change of Control [***]" | Fits CUAD's category definition or is redacted. Review with the advisor. |

Seventeen of the 19 are genuine errors from two sources: the model treats
permission to assign on a merger as a change-of-control restriction, and the
evidence pattern's acquisition alternatives match unrelated wording. A
tightened pattern that requires the control event to concern a party, and that
excludes consent-free assignment exceptions, is the natural next candidate. It
would change the frozen advisor configuration, so it is left as a
recommendation.

## Candidate: remove the keyword backstop

| Run | Split | Change Of Control precision | Recall | Rank correlation | Bucket agreement | Buckets changed | Reference High scored Low |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five-epoch | Validation | 0.375 → 0.429 | 0.900 → 0.900 | 0.882 → 0.905 | 72.5% → 72.5% | 0 | 0 → 0 |
| Five-epoch | Test | 0.353 → 0.390 | 0.923 → 0.885 | 0.919 → 0.914 | 77.5% → 77.5% | 0 | 0 → 0 |
| Three-epoch | Validation | 0.600 → 1.000 | 0.900 → 0.400 | 0.920 → 0.909 | 65.0% → 60.0% | 2 | 0 → 0 |
| Three-epoch | Test | 0.489 → 0.583 | 0.885 → 0.269 | 0.881 → 0.877 | 74.5% → 71.6% | 5 | 0 → 0 |

For the five-epoch run, validation favored removal, but on test it dropped one
annotated contract, so it fails the recall bar. It changed no bucket on either
split. For the three-epoch run, removal cut recall by more than half and moved
two validation and five test contracts. **Keep the committed rules.**

## Recommendations

- Keep `risk_rules.json` unchanged for the frozen advisor run.
- If the five-epoch run becomes the demo model, rerun the Change Of Control
  calibration on its validation predictions before reusing the backstop
  settings. `risk/calibrate_risk.py` currently reads the `sqrt_weighted`
  thresholds file.
- Report Change Of Control precision both with and without downweighted
  detections. Counting them alone makes the five-epoch run look worse than its
  scores are.
- Review the two possible annotation gaps with the advisor, then test a tightened
  evidence pattern against the assignment-exception and unrelated-acquisition
  errors above, with the same recall and bucket checks.
- New encoders stay deferred, per [readiness.md](readiness.md). The audit
  points to rule calibration and annotation questions, not model capacity, as
  the remaining Change Of Control issues.

## Reproduce

Needs `training/outputs/jasmin_epoch5/` from the team's inference bundle and the
`sqrt_weighted` run with its thresholds.

```sh
python training/predict_checkpoint.py --run training/outputs/jasmin_epoch5
python training/evaluate.py --runs training/outputs/jasmin_epoch5 --out /tmp/eval-epoch5
python -m risk.audit_change_of_control \
  --run training/outputs/sqrt_weighted training/outputs/jasmin_epoch5 \
  --out results/change_of_control_audit
```

The audit takes about 10 minutes per run, mostly evidence-pattern matching.
Outputs are in [`results/change_of_control_audit/`](../results/change_of_control_audit/).
