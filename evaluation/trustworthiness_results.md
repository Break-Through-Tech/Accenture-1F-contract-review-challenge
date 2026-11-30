# Five-epoch trustworthiness audit

The follow-up compares [verified quote spans against expert annotations](final_evidence.md)
and reports [paired checkpoint confidence intervals](bootstrap_results.md).

This audit uses the saved `jasmin_epoch5` predictions and thresholds. The 40
validation contracts were used for the calibration experiment. The 102
official test contracts were used for reporting. The classifier, thresholds,
risk rules, and contract scores stayed fixed.

## Key findings

- Grounding coverage rose from **5.6% to 12.6%** overall and from **11.4% to 26.0%** across the risk categories.
- Spearman rank correlation was **0.919** and bucket agreement was **77.5%** against the CUAD-derived reference.
- The top 20% of the review queue captured **88.9%** of reference-High contracts.
- Temperature scaling was tested on validation data and **not adopted**. Six risk categories still have zero grounded quotes.

> CUAD-derived risk buckets are a proxy reference, not independent legal ground truth.

## Evidence coverage

| Detection scope | Before | After |
| --- | ---: | ---: |
| All 1,495 detections | 83 (5.6%) | **189 (12.6%)** |
| 727 detections in the 19 risk categories | 83 (11.4%) | **189 (26.0%)** |

Grounding now checks other eligible chunks when the initial chunk fails to
yield a verified sentence. Nine risk categories also have localization-only
cues for explicit clause language. These cues run after detection and never
affect scoring. The new quotes are exact source slices at verified offsets.
The largest gains by count were Anti-Assignment (**+24**, 0% → 33.3%),
Post-Termination Services (**+15**, 36.5% → 65.4%), Insurance (**+13**,
0% → 40.6%), License Grant (**+12**, 0% → 24.5%), and Non-Transferable
License (**+11**, 0% → 25.6%).

Six risk categories still have **0%** coverage: Audit Rights (41 detections),
Exclusivity (35), Revenue / Profit Sharing (33), Minimum Commitment (30),
IP Ownership Assignment (19), and Warranty Duration (13). Non-Compete
(1/56) and Cap On Liability (1/40) are next lowest. The remaining 1,306
rows stay **Needs Manual Review**. Exact source matching proves that the
text exists at the stated location. It does not establish that a quote
captures every qualification or that a reviewer would agree with the label.
[Coverage by category](../results/jasmin_epoch5_trustworthiness/evidence_coverage.csv)

## Confidence calibration

These are macro averages over the 19 risk categories. Brier score is mean
squared probability error. ECE weights the absolute observed-versus-predicted
gap by the count in each of 10 equal-width bins. The inputs are raw
maximum-over-chunk probabilities and existing CUAD-derived contract labels.

| Split and method | Brier ↓ | ECE ↓ | Macro AP ↑ | Tuned macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Validation, raw | 0.1459 | 0.2030 | 0.8310 | 0.8024 |
| Validation, five-fold out-of-fold temperature scaling | 0.1454 | 0.2040 | 0.8304 | 0.8012 |
| Test, raw | 0.1326 | 0.1760 | 0.8252 | 0.7367 |

Temperature scaling was tested by minimizing log loss on four folds of the
validation contracts and applying it to the fifth. The small Brier gain
came with worse ECE and slightly lower AP and F1 at the existing thresholds.
We kept the original probabilities in the pipeline. Test probabilities were reported
raw. The existing F1 thresholds were originally chosen on validation, so
the validation F1 comparison is diagnostic.

The largest test ECEs were Notice Period To Terminate Renewal (0.343),
Renewal Term (0.298), and Termination For Convenience (0.294). For example,
the model's mean probability for renewal notice was 0.500 and CUAD
prevalence was 0.157. Calibration here concerns clause presence and does
not measure whether a contract merits a legal risk judgment.
[Per-category calibration](../results/jasmin_epoch5_trustworthiness/calibration_by_category.csv)

![Reliability plot pooled across the 19 risk categories](../results/jasmin_epoch5_trustworthiness/reliability.png)

The plot pools contract–category pairs. The ECE table averages the
per-category errors equally.

## Risk ranking and reviewer effort

Against the **CUAD-derived** reference, Spearman correlation is **0.919**
and bucket agreement is **77.5%** (79/102). The model buckets **15/18**
Gold-High contracts as High (**83.3% recall**). The other three are Medium.

| CUAD-derived bucket ↓ / model bucket → | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Low | 35 | 3 | 0 |
| Medium | 13 | 29 | 4 |
| High | 0 | 3 | 15 |

| Queue slice | Contracts reviewed | Gold-High captured |
| --- | ---: | ---: |
| Top 10% | 11 | 10/18 (55.6%) |
| Top 20% | 21 | 16/18 (88.9%) |
| Top 30% | 31 | 17/18 (94.4%) |
| First point at or above 80% capture | **19** | **15/18 (83.3%)** |

Top-percent cutoffs round up and follow the existing score queue. Gold
scores and buckets apply the existing rules to CUAD clause annotations
with cutoffs from training contracts. **19 of 102** is a measured queue
position against that reference. It is a proxy for review effort, since
the audit did not measure review time, legal risk, or agreement with
independent human reviewers.

## Reproduce

Run from the repository root using the saved `jasmin_epoch5` predictions,
thresholds, and prepared CUAD chunks. No retraining is required.

```bash
MPLBACKEND=Agg python -m evaluation.trustworthiness \
  --run training/outputs/jasmin_epoch5 \
  --thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --out risk/outputs/jasmin_epoch5/trustworthiness
```

Use a new output directory on subsequent runs. The audit writes the full
evidence register, ranked contracts, and supporting CSV and JSON files
alongside the plot.
