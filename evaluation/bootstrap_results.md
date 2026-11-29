# Five-epoch bootstrap intervals

The 102 held-out CUAD contracts were sampled with replacement 1,000 times
using NumPy seed 42. Each draw reused the same contract indices for every
clause category and for the paired model and CUAD-derived risk scores and
buckets. Thresholds, weights, scores, and buckets were fixed. Intervals are
the 2.5th and 97.5th percentiles of the resulting metrics.

| Metric | Estimate | 95% interval |
| --- | ---: | ---: |
| Macro F1, all 40 evaluable categories | 0.654 | 0.615–0.694 |
| Macro F1, 19 risk categories | 0.737 | 0.695–0.768 |
| Macro AUPR, all 40 evaluable categories | 0.743 | 0.717–0.800 |
| Macro AUPR, 19 risk categories | 0.825 | 0.793–0.863 |
| Spearman risk-ranking correlation | 0.919 | 0.872–0.950 |
| Risk bucket agreement | 77.5% | 69.6%–85.3% |

AUPR uses Average Precision on max-over-chunk probabilities. Following the
existing evaluator, each draw excludes classes with zero sampled positives
from both macro metrics. The resulting scope can vary by draw, especially
for rare categories. Price Restrictions has zero positives in the original
test set. Spearman uses average ranks for ties. All 1,000 draws yielded all
six metrics. These intervals describe test-contract sampling uncertainty
conditional on the saved model and CUAD-derived reference.

[Full precision CSV](../results/jasmin_epoch5_final/bootstrap.csv)

## Paired three-epoch versus five-epoch comparison

Both checkpoints were evaluated on the same 102 test contracts. Each of
1,000 seed-42 draws used the same resampled contract indices for both models.
Both models used their own saved validation thresholds for F1 and raw
probabilities for AUPR. Categories with zero positives in a draw were
excluded from both sides. Differences are five epochs minus three epochs.

| Metric | Three epochs | Five epochs | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Macro F1, all 40 evaluable categories | 0.596 | 0.654 | +0.0578 | +0.0286 to +0.0827 |
| Macro F1, 19 risk categories | 0.694 | 0.737 | +0.0428 | +0.0183 to +0.0701 |
| Macro AUPR, all 40 evaluable categories | 0.664 | 0.743 | +0.0788 | +0.0410 to +0.1027 |
| Macro AUPR, 19 risk categories | 0.800 | 0.825 | +0.0252 | −0.0005 to +0.0472 |

The gains in macro F1 and overall AUPR were positive across their central
95% bootstrap intervals. The risk-category AUPR interval includes zero.
These intervals reflect variation across contracts for this pair of saved
checkpoints and one test split. [Full precision paired CSV](../results/jasmin_epoch5_final/paired_bootstrap.csv)

## Reproduce

From the repository root, supply the saved predictions, tuned thresholds, and
ranked contracts CSV from the [trustworthiness audit](trustworthiness_results.md).
Choose a fresh output file.

```bash
python -m evaluation.bootstrap \
  --run training/outputs/jasmin_epoch5 \
  --thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --ranked-contracts risk/outputs/jasmin_epoch5/trustworthiness/ranked_contracts.csv \
  --out /tmp/jasmin_epoch5_bootstrap.csv
```

For the paired comparison, use the registered December three-epoch bundle
and the saved five-epoch evaluation bundle.

```bash
python -m evaluation.paired_bootstrap \
  --baseline-run training/outputs/sqrt_weighted \
  --baseline-thresholds training/outputs/sqrt_weighted/thresholds_sqrt_weighted.csv \
  --candidate-run training/outputs/jasmin_epoch5 \
  --candidate-thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --out /tmp/jasmin_epoch5_paired_bootstrap.csv
```
