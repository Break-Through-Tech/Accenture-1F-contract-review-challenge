# Final model card

**Recommended classifier:** `jasmin_epoch5`, a multi-label DistilRoBERTa
model initialized from `distilroberta-base` and trained for five epochs with
seed 42. The epoch-5 checkpoint in `best_model/` achieved the highest
chunk-level validation macro F1 at 0.50 (0.4763).
[Five-epoch experiment](epoch5_model_comparison.md)

## Data and operating point

- CUAD supplied 368 fit contracts, 40 validation contracts, and 102
  official test contracts. The train/validation split was by contract.
- Paragraph-aware chunking used the DistilRoBERTa tokenizer, 480 tokens per
  chunk, 64 tokens of overlap, and a 512-token model input limit. Contract
  probabilities are the maximum over chunks.
- Training used masked binary cross-entropy. Per-category positive weights
  were the square root of the ratio of unmasked negative to positive fit
  chunks, clipped to [1, 30]. Partial-only overlaps were masked in the loss.
- Contract thresholds maximized validation F1 on a 0.05–0.95 grid in
  steps of 0.05. Categories with fewer than five validation positives
  used 0.50. All thresholds were carried into final validation as saved.
- The classifier covers 41 CUAD categories. Forty have test positives,
  including all 19 categories used by the risk rubric.
  [Class-imbalance analysis](class_imbalance.md)

## Held-out results

| Scope | Macro F1 | Macro AUPR |
| --- | ---: | ---: |
| All 40 evaluable categories | 0.654 | 0.743 |
| 19 risk categories | 0.737 | 0.825 |

AUPR is macro Average Precision from raw contract probabilities.
The rubric-based triage queue achieved **Spearman 0.919** and **77.5%
bucket agreement** against the CUAD-derived reference. It placed 15 of
18 reference-High contracts in High and captured 16 of 18 in the top 21
queue positions. [Bootstrap confidence intervals](bootstrap_results.md)

Against the three-epoch checkpoint, paired testing estimated gains of
0.058 in overall macro F1 and 0.043 across the 19 risk categories. The
paired interval for the risk-category AUPR gain includes zero.

Document Name and Parties led overall F1 (0.995 each). Anti-Assignment
led risk-category F1 (0.972), and Insurance led risk-category AP (0.998).
Source Code Escrow had F1 0 and AP 0.111 with one test positive.
Liquidated Damages had the weakest risk F1 (0.444) and recall (0.286).
Change Of Control had the lowest risk AP (0.521).
[Per-category results](../results/jasmin_epoch5_final/imbalance/per_category.csv)

Raw test risk-category probabilities had macro Brier score 0.1326 and
macro ECE 0.1760. Validation-only temperature scaling slightly improved
Brier score and worsened ECE, so the pipeline kept the raw probabilities.
[Trustworthiness audit](trustworthiness_results.md)

The final grounding pass verified **195 of 1,495 detections (13.0%)**
overall and **195 of 727 risk detections (26.8%)**. Rows without a verified
supporting quote are marked **Needs Manual Review**. Minimum Commitment
and Warranty Duration still have zero verified quotes.
Of the 195 offset-verified quotes, 106 overlap a CUAD expert annotation
for the same clause category. [Evidence coverage and span agreement](final_evidence.md)

## Intended use and limitations

Use this model to prioritize contracts and direct human reviewers to
possible clauses. It is a contract triage aid and does not provide legal
advice. Review the source and relevant qualifications before acting on
a clause or risk bucket. The risk reference applies the team's rubric to
CUAD annotations, and independent advisor validation is pending.

Results cover one seed and one test split. Several rare categories have
very few positives, making per-category estimates unstable. Coverage
measures exact source localization among detections. CUAD span agreement
measures overlap with annotated clauses, and advisor review of quote
sufficiency for triage remains pending. The model
was evaluated on CUAD and may perform differently on new contract
types, formats, and drafting styles.
[Readiness checklist](readiness.md)
