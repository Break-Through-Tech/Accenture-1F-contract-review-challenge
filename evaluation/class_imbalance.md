# Five-epoch class imbalance

The saved split contains 368 training, 40 validation, and 102 test contracts.
The CSV reports positive contract counts in each split. A contract counts as
positive when any of its chunks contains or overlaps a labeled clause.
The training chunk imbalance ratio uses unmasked negatives divided by
unmasked positives. This is the ratio used by the trainer, which took its
square root and clipped the result to [1, 30]. The CSV also gives the
negative-to-positive ratio across training contracts for comparison.

- **Rarest overall.** Source Code Escrow had 10 training positives, two
  validation positives, and one test positive. Its recall and F1 were zero
  and AP was 0.111. Price Restrictions had 14 training positives and no test
  positives, so test recall, F1, and AP are undefined. The 13-support
  Unlimited/All-You-Can-Eat-License reached F1 0.667, illustrating how much
  outcomes vary at low support.
- **Weak on both metrics.** Third Party Beneficiary had F1 0.182, AP 0.277,
  and recall 0.167. Most Favored Nation had F1 0.182 and AP 0.362 with zero
  validation positives. These warrant more labeled examples and error review.
  Weak ranking can also reflect ambiguity or model limitations.
- **Rarest among the 19 risk categories.** Liquidated Damages had 42
  training positives, five validation positives, and 14 test positives.
  It had the lowest risk-category recall (0.286) and F1 (0.444) despite
  AP of 0.736. Its fixed 0.80 threshold detected four of 14 positives with
  no false positives. Warranty Duration was next rarest with 56 training
  positives, F1 0.696, and AP 0.801.
- **Ranking and operating-point gaps.** Non-Compete reached AP 0.896 and
  recall 1.000, with F1 0.582 and precision 0.411 at its fixed threshold.
  Liquidated Damages and Non-Compete show opposite precision–recall
  tradeoffs. These are threshold-sensitivity diagnostics for future
  validation on fresh data.
- **Lowest risk-category AP.** Change Of Control had AP 0.521 and F1 0.541.
  Termination For Convenience had AP 0.637 and F1 0.529. These are
  classifier-only metrics. The separate risk pipeline applies existing
  evidence rules when scoring, so its detections can differ.

[Per-category CSV](../results/jasmin_epoch5_final/imbalance/per_category.csv)

![Training support versus held-out F1](../results/jasmin_epoch5_final/imbalance/support_vs_f1.png)

![Training support versus held-out average precision](../results/jasmin_epoch5_final/imbalance/support_vs_ap.png)

From the repository root, use the saved validation and test predictions
and the prepared training tensors. The analysis recovers the training
partition by removing the exact validation rows recorded in the saved
predictions. Thresholds are read from the existing CSV.

```bash
python -m evaluation.class_imbalance \
  --run training/outputs/jasmin_epoch5 \
  --thresholds training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --out /tmp/jasmin_epoch5_imbalance
```
