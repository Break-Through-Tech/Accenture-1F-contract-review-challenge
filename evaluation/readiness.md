# November readiness and December handoff

## Advisor ranking validation ([#24](https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge/issues/24))

1. Agree on the reviewing party and what action each priority bucket implies.
   Freeze the model run, rubric, and rules for the exercise.
2. Start with 12–20 reviewable contracts. Include clear cases across buckets,
   near-boundary cases, and examples where a consequential clause may have
   been missed. Record how cases were chosen and which excerpts were shown.
3. Before showing model outputs, capture the advisor's rank or tied priority,
   bucket, decisive evidence, and rationale. Afterward, review disagreements
   together using the clause register. Mark whether the disagreement came
   from detection, evidence, the rubric, or contract context.
4. Report Spearman correlation, bucket agreement, and the confusion matrix.
   Read every advisor-High case scored Low and record the consequence of
   missing it. Treat the deliberately sampled set as a review exercise.
   Use fresh examples to confirm changes prompted by it.

For the coach walkthrough, show a clear High, a boundary case, and a
disagreement. Trace a detection from chunk evidence and threshold through
points, any missing-protection or combination points, and the severity floor.

## Change Of Control ([#25](https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge/issues/25))

The [five-epoch experiment](epoch5_model_comparison.md) raised contract
macro F1 from 0.596 to 0.654 overall and from 0.694 to 0.737 on the 19 risk
categories. Change Of Control classifier F1 rose from 0.368 to 0.541.
After applying the existing evidence backstop on the test set, Change Of
Control recall rose from 88.5% to 92.3% while precision fell from 48.9% to
35.3%.

The [Change Of Control audit](change_of_control_audit.md) traced those
detections and tested removing the keyword backstop. Most excess five-epoch
detections are downweighted model detections that barely affect scores.
Removing the backstop changed no five-epoch bucket but lost one annotated test
contract. For the three-epoch run, it cut recall from 88.5% to 26.9%. The
committed rules stay unchanged. Recalibrate the backstop if the five-epoch run
replaces the advisor run.

### December checkpoint threshold check

A focused check on the saved 40-contract validation split held the existing
evidence pattern fixed. For each contract, take the maximum Change Of Control
chunk probability and flag the category if it reaches the candidate threshold
or any chunk matches the rule. Compare to CUAD presence on the 10 positives.

| Detection setting | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current 0.65 plus evidence | 9 | 6 | 1 | 0.600 | 0.900 |
| 0.50 plus evidence | 9 | 14 | 1 | 0.391 | 0.900 |
| 0.75 plus evidence | 8 | 6 | 2 | 0.571 | 0.800 |
| Evidence alone | 8 | 6 | 2 | 0.571 | 0.800 |

Keep 0.65 and the [calibrated scoring settings](risk_calibration.md). Each
alternative worsened precision or recall. The next useful audit is to review
the current false positives and missed positive with the advisor and assess
whether one evidence-pattern change addresses a recurring failure. A future
candidate should preserve recall and avoid additional High-to-Low changes
before adoption. This check used validation only and evaluated detection
membership. A change would also need a contract-bucket check.

## Evidence coverage

The [grounding report](clause_evidence.md) verified 79 exact quotes across
1,662 December-model detections (4.8%). The other 1,583 rows require manual
review. Prioritize Anti-Assignment, which had 0.972 test F1 in the five-epoch
comparison and currently has no automatic grounding rule. On development
examples, measure the share of detections with an exact quote and the share
of quoted passages that a human agrees support the label. Start with
localization only so the existing scores remain comparable.

## December readiness ([#26](https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge/issues/26))

- [x] Record the checkpoint recommendation and comparison. Use `jasmin_epoch5`
  as the recommended classifier and keep `sqrt_weighted_run1` frozen for the
  advisor exercise and December demo.
- [x] Refresh the README with model selection, F1 and AUPR, the risk
  reference, and a worked example showing grounded and manual-review rows.
- [x] Record current evidence coverage and the priority for expanding it.
- [ ] Publish the team-approved Drive location and access contact for the
  inference archive
  `Accenture-1F_DistilRoBERTa_CUAD_jasmin_epoch5_best-epoch-5.zip`.
  Keep saved predictions available separately for batch reproduction.
- [ ] Have a teammate follow the registered-run instructions from a clean checkout.
  Partial check (Dec 1, Naeem, macOS arm64, Python 3.12): a fresh clone
  installed `requirements.txt`, ran `risk/score_contracts.py --source gold`,
  and passed the full test suite (116 tests, 67 subtests). Checkpoint
  registration and `infer` remain unverified until the model bundle is shared.
- [ ] Include a ranked contract queue and an evidence-backed clause register
  from the same checkpoint used for advisor validation. Label any five-epoch
  exports separately.
- [ ] Include per-category precision, recall, F1, and AP alongside baseline results,
  with model-run and split provenance.
- [ ] Report advisor rankings, serious disagreements, and boundary sensitivity.
- [ ] Time a small paired review exercise with and without the register. Use
  comparable cases and alternate which workflow goes first. Report the sample
  size, time difference, and whether either workflow missed a high-priority issue.
- [ ] Finalize limitations in the delivery report, including manual-review
  coverage, the Change Of Control tradeoff, and generalization beyond CUAD.

Defer new encoders and automated financial scoring unless the advisor review
identifies a specific failure that either would address.
