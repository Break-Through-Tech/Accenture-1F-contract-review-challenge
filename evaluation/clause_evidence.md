# Auditable clause evidence

The batch clause register and single-contract JSON include the category and
risk level, raw maximum chunk probability (`model_confidence`), scoring
confidence (`confidence`), score and rule reasons, `model_id`, and a SHA-256
version of the risk rules file. Rule backstops and downweighting can make the
scoring confidence differ from the model probability. CUAD annotation rows
have no model identifier or probability.

A model quote is **Grounded** when a passage within the selected evidence
chunk matches the existing rule and is verified against the source. Rule
matches are heuristic evidence for reviewer inspection. If no such passage
can be verified, the row says **Needs Manual Review** and has no quote or
quote offsets. A verified candidate chunk still provides a location for the
reviewer. The evidence status is independent of risk points and bucketing.

Offsets are zero-based Unicode character indices with an exclusive end.
For batch CUAD output, apply them to the original `context` at
`evidence_paragraph_index` within the contract. For single-file inference,
apply them to the original UTF-8 decoded text, including its line endings.

## Example outputs

| Example | Status and source | Score explanation |
| --- | --- | --- |
| Termination For Convenience, test fixture | **Grounded.** Exact quote: `Either party may terminate\r\nthis agreement at any time.` (line ending shown escaped). | The termination rule matched. Medium weight × 0.80 scoring confidence gives 0.80 points. |
| Change Of Control, Freeze Tag | **Grounded.** Source characters 9871–11018 in paragraph 0 of the CUAD contract. The full quote includes “is subject to a change of control (whether by merger, stock transfer or otherwise), except in the case of an initial public offering.” | The control-event backstop matched. Raw model probability was 0.602; the backstop uses 0.60 for scoring. High weight × 0.60 gives 1.80 points. |
| Anti-Assignment, Freeze Tag | **Needs Manual Review.** No quote published. The verified candidate chunk is at characters 11602–14186 of paragraph 0. | The model detected the category at 0.928 confidence. Medium weight × 0.928 gives 0.928 points. |

The Freeze Tag examples use `sqrt_weighted_run1`. The contract still scores
10.913 points and remains in the Medium queue.

Across the registered run's 102 test contracts, 79 detection rows had exact
grounded quotes and 1,583 required manual review. The classifier provides
chunk-level probabilities, and only categories with an existing evidence rule
can receive an automatically grounded model quote.
