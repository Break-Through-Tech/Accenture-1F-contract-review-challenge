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

The audit compares all detection and scoring fields before and after,
including scores, reasons, bucket assignments, and cutoffs. It also
checks that every grounded quote is an exact source slice and that prior
grounded rows are retained. The reproduction command writes a coverage
CSV and a full evidence register to a fresh directory.

```bash
python -m evaluation.evidence_validation \
  --run training/outputs/jasmin_epoch5 \
  --thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --out /tmp/jasmin_epoch5_final_evidence
```
