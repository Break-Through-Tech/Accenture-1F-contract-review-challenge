# Five-epoch evidence coverage

The comparison uses the same 102 CUAD test contracts and 1,495 detections
as the published [trustworthiness audit](trustworthiness_results.md).
The baseline is the audit's 189 grounded detections after its earlier
localization pass.

| Scope | Before | After | Additional quotes |
| --- | ---: | ---: | ---: |
| All 1,495 detections | 189 (12.6%) | 195 (13.0%) | 6 |
| 727 detections in the 19 risk categories | 189 (26.0%) | 195 (26.8%) | 6 |

Four categories moved above zero coverage. Exclusivity gained three
quotes (3/35), Audit Rights gained one (1/41), Revenue / Profit Sharing
gained one (1/33), and IP Ownership Assignment gained one (1/19).
Minimum Commitment (0/30) and Warranty Duration (0/13) still have zero
verified quotes. Non-Compete and Cap On Liability each retain one quote.
Across all categories, 1,300 detection rows remain **Needs Manual Review**.
[Per-category coverage CSV](../results/jasmin_epoch5_final/evidence_coverage.csv)

The added cues look for explicit clause language in a complete sentence
within an existing eligible chunk. They run after detection and use only
chunks at or above the saved threshold for that category. Whitespace is
normalized for cue matching. The published quote and offsets are taken
directly from the original paragraph. If a cue or an offset check fails,
the additional pass leaves the existing grounding status in place.
An exact quote establishes where the words appear. Reviewers still need
to judge the category, legal meaning, and any qualifications elsewhere.

## Agreement with expert-annotated spans

All **195/195** quotes passed the exact source-offset check. **106/195
(54.4%)** overlapped an expert annotation for the same contract and
category. **72/195 (36.9%)** had identical span boundaries. Of the 89 quotes
with no overlap, 51 had no same-category annotation in that contract and
38 were disjoint from the same-category annotations. Annotation coverage
and boundary choices can differ from what a reviewer would accept, so a
zero-overlap quote still needs human judgment.

| Quote group | Same-category CUAD annotation | Any overlap | Exact span | Mean character IoU | Mean span F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior grounded quotes | 138/189 | 100/189 | 67/189 | 0.701 | 0.708 |
| Six new quotes | 6/6 | 6/6 | 5/6 | 0.996 | 0.998 |
| All final grounded quotes | 144/195 | 106/195 | 72/195 | 0.713 | 0.721 |

The mean scores include disjoint quotes and are conditional on the contract
having a same-category annotation. For each quote, the comparison selects
the expert span with the highest character intersection-over-union
(IoU) in the original paragraph coordinates. The audit checks the
reference offsets against the source text as well. Span F1 is the harmonic
mean of the fraction of quote characters covered and the fraction of
reference characters recovered. For example, Post-Termination Services
had four overlapping quotes out of 34 offset-verified quotes. All six
new quotes overlapped the annotations, a small sample.
[Per-category annotation overlap CSV](../results/jasmin_epoch5_final/evidence_quality.csv)

The final verification replayed the original search expressions in
parallel. Its coverage CSV and full register matched the prior in-memory
results byte for byte. Saved prediction, threshold, and risk-rule
checksums matched before and after verification.

## Reproduce

The audit compares all detection and scoring fields before and after,
including scores, reasons, bucket assignments, and cutoffs. It also
checks that every grounded quote is an exact source slice and that prior
grounded rows are retained. The predictions, thresholds, and risk-rule file
are read from the saved inputs. The reproduction command writes a coverage
CSV and a full evidence register to a fresh directory.

```bash
python -m evaluation.evidence_validation \
  --run training/outputs/jasmin_epoch5 \
  --thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --out /tmp/jasmin_epoch5_final_evidence
python -m evaluation.evidence_quality \
  --register /tmp/jasmin_epoch5_final_evidence/evidence_register.csv \
  --out /tmp/jasmin_epoch5_evidence_quality.csv
```
