# Average precision on the registered December model

Evaluated `sqrt_weighted_run1` from the saved predictions in
`training/outputs/sqrt_weighted/` on the official CUAD test split
(102 contracts, 2,906 chunks).

Average precision (AP, reported here as AUPR) measures how well the model
ranks positive examples ahead of negative ones. It sums precision weighted
by increases in recall across score cutoffs. For CUAD's imbalanced labels,
a model can classify many negatives correctly while ranking rare positives
poorly. AP focuses on positive retrieval, while F1 summarizes precision
and recall at the chosen classification threshold.

## Test results

| Evaluation level | Overall macro AUPR (40 categories) | Risk-rubric macro AUPR (19) | TF-IDF benchmark category macro AUPR (7) |
| --- | ---: | ---: | ---: |
| Chunk | 0.471 | 0.564 | 0.647 |
| Contract | 0.664 | 0.800 | 0.805 |

Each category gets equal weight in the macro average. Chunk AP ignores
masked labels. Contract AP uses the same maximum chunk probability and
full-or-partial overlap labels as contract F1. Price Restrictions has no
test positives, so its AP is blank and it is excluded from macro AUPR at
both levels. The seven-category column reports DistilRoBERTa AP on the
TF-IDF benchmark categories. The existing TF-IDF results provide F1 only.

## Category findings

- **Strongest contract AP.** Parties and Document Name scored 1.000 and
  appeared in every test contract, so those scores cannot show separation
  from negatives. Governing Law (0.998) and Anti-Assignment (0.993) were
  strongest among categories with both positive and negative contracts.
- **Weakest contract AP.** Source Code Escrow (0.029), Most Favored Nation
  (0.067), and Third Party Beneficiary (0.113) had just 1, 3, and 6 positive
  contracts respectively. Change Of Control had the lowest AP among the
  19 risk categories (0.437 across 26 positives).
- **How AP and F1 differ.** Change Of Control is weak on both measures
  (0.437 AP and 0.368 tuned F1). Warranty Duration ranks positives well
  (0.852 AP across 10 positives), while its tuned F1 is 0.600. That gap
  shows information about the ranking that a single cutoff's F1 misses.
  The held-out scores were used for reporting.

Run `python training/evaluate.py --runs training/outputs/sqrt_weighted` to
regenerate the results. `per_category_ap_sqrt_weighted.csv` and
`aupr_summary.csv` are written alongside the existing evaluation outputs.
