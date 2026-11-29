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
