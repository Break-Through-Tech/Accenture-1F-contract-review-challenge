# Five-epoch DistilRoBERTa comparison

The five-epoch checkpoint improved held-out clause detection and agreement
with the CUAD-derived triage reference. Use the separately registered
`jasmin_epoch5` run to review the candidate. The December advisor exercise
continues on the existing `sqrt_weighted_run1` checkpoint and rules.

## Method

Compared the December bundle in `training/outputs/sqrt_weighted/` with a
five-epoch run trained from `distilroberta-base` at commit `0244ea9`. Both use
the same training code, CUAD split, chunking, seed 42, and square-root positive
weights. The longer training budget also extends the trainer's linear
learning-rate schedule. The candidate ran on Apple MPS with PyTorch 2.15.0 and
Transformers 5.22.1. Its best epoch was selected by chunk-level validation
macro F1. Each run's category thresholds came from its validation predictions.
The saved validation and test predictions have identical contract titles,
chunk indices, categories, labels, and masks across the two runs.

## Results

| Metric | December checkpoint | Five-epoch candidate |
| --- | ---: | ---: |
| Best chunk-level validation macro F1 at 0.50 | 0.4143 | **0.4763** |
| Test contract-level macro F1, all 40 evaluable categories | 0.596 | **0.654** |
| Test contract-level macro F1, 19 risk categories | 0.694 | **0.737** |
| Test contract-level macro AUPR, all 40 evaluable categories | 0.664 | **0.743** |
| Test contract-level macro AUPR, 19 risk categories | 0.800 | **0.825** |
| Test contract-level macro AUPR, 7 TF-IDF benchmark categories | 0.805 | **0.815** |
| Test contract-level macro recall, 19 risk categories | 0.794 | **0.840** |
| Test contract-level micro F1 | 0.752 | **0.805** |
| Test risk rank correlation against CUAD-derived scores | 0.881 | **0.919** |
| Test risk bucket agreement against CUAD-derived buckets | 74.5% | **77.5%** |
| CUAD-derived High contracts scored High | 13/18 | **15/18** |
| CUAD-derived High contracts scored Low | 0 | 0 |

Test metrics cover 102 contracts. F1 and recall use each run's tuned
thresholds. AUPR uses raw probabilities. Overall contract macro AUPR rose
by 0.079, and chunk macro AUPR rose from 0.471 to 0.554.
Risk scoring uses the same rubric, evidence rules, and bucket cutoffs for
both runs. The baseline numbers in this table are from the registered December
bundle, which is a separate training run from the
[original end-to-end benchmark](../results/end_to_end_run1/RESULTS.md).

Change Of Control classifier F1 rose from 0.368 to 0.541. With the shared
evidence backstop applied, recall rose from 0.885 to 0.923 and precision
fell from 0.489 to 0.353. Liquidated Damages recall fell from 0.500 to 0.286
(14 positives), and Termination For Convenience F1 fell from 0.545 to 0.529.
These results cover one seed and one test split. The risk reference is derived
from CUAD annotations and does not incorporate independent advisor judgments.

## Reproduce locally

With the generated training data and December checkpoint bundle available,
use separate training, evaluation, and scoring outputs:

```bash
python training/train_distilroberta.py --epochs 5 --seed 42 --pos-weight-mode sqrt \
  --out training/outputs/jasmin_epoch5
python training/evaluate.py --runs training/outputs/sqrt_weighted training/outputs/jasmin_epoch5 \
  --out training/outputs/jasmin_epoch5/comparison
python run_pipeline.py register --run-name jasmin_epoch5 \
  --best-model-dir training/outputs/jasmin_epoch5/best_model \
  --thresholds-csv training/outputs/jasmin_epoch5/comparison/thresholds_jasmin_epoch5.csv \
  --predictions-test training/outputs/jasmin_epoch5/predictions_test.npz
python run_pipeline.py score --run-name jasmin_epoch5
```

The evaluator writes the F1 and AUPR summaries and per-category CSVs under the candidate's
`comparison/` directory. Batch scoring writes the candidate queue and register
under `risk/outputs/jasmin_epoch5/model/`.
