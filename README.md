# AI-Assisted Contract Review & Risk Triage

An NLP pipeline that detects contractual clauses, prioritizes contracts for human review, and shows the evidence and rules behind each score. Developed with **Accenture** through Break Through Tech AI Studio, Fall 2026.

## Team Members

| Name | GitHub | Contribution |
| --- | --- | --- |
| Barry | [@barryz-cmu](https://github.com/barryz-cmu) | CUAD cleaning and imbalance analysis, tokenizer-aware chunking, and DistilRoBERTa training and evaluation |
| Jasmin Chan | [@tsunderii](https://github.com/tsunderii) | CUAD exploration, risk rubric, clause error analysis, evidence rules, calibration, and handoff documentation |
| Naeem | [@naeemexe](https://github.com/naeemexe) | TF-IDF baseline, initial risk-tier rules, DistilRoBERTa fine-tuning pipeline, and Colab notebooks |
| Saahi Venkatraghavan | [@s444hi](https://github.com/s444hi) | End-to-end pipeline, model registration, single-contract inference, run results, and pipeline tests |
| Tobias Lin | [@TobiasLin6](https://github.com/TobiasLin6) | CUAD JSON-to-DataFrame conversion and the rule-based scorer, ranked queue, and clause register |

## Project Highlights

| Macro F1 (7 benchmark categories) | Review priority rank correlation | Clause categories |
| --- | --- | --- |
| **0.769** (TF-IDF baseline **0.592**) | **0.919** against CUAD-derived priorities | **41** |

[Overview](#overview) · [Quickstart](#quickstart) · [Methodology](#methodology) · [Results](#results)

## Overview

The pipeline helps legal and procurement teams decide which contracts to review first and where to look for relevant terms.

- **Clause detection.** A multi-label DistilRoBERTa classifier identifies 41 CUAD categories.
- **Risk triage.** The scoring layer weights detections across 19 rubric categories and accounts for selected clause combinations and undetected protections. It assigns Low, Medium, or High review priority.
- **Review evidence.** The clause register shows itemized points, verified source quotes when available, and candidate text locations for manual review.

[Challenge brief](Challenge-Project-Overview.md) · [Risk rubric](evaluation/risk_rubric.md)

```mermaid
flowchart LR
    A["Plain-text contract"] --> B["Overlapping chunks"]
    B --> C["Clause detection"]
    C --> D["Evidence checks"]
    D --> E["Rule-based scoring"]
    E --> F["Ranked review queue"]
    E --> G["Clause register"]
```

## Quickstart

### Installation

```bash
git clone https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge.git
cd Accenture-1F-contract-review-challenge
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Open the local dashboard

```bash
python -m dashboard.server
```

Open [the dashboard](http://127.0.0.1:8765) and choose **Add contracts**. Select one or more searchable PDF, DOCX, or UTF-8 TXT files, or paste contract text. **My contracts** ranks successful uploads by review priority, then score. Reports stay in the current tab and clear when you close or reload it.

Open a report and start with **Review first** for the largest score contributors and findings that need verification. Select a detected clause to inspect its source text. PDF evidence includes page numbers when the passage can be located. Download the clause register as CSV to keep a copy.

**CUAD samples** shows 102 contracts ranked from dataset annotations and works without a checkpoint. Register a checkpoint using the instructions below to score your own documents or use **Run Freeze Tag demo**. Image-only scans need OCR before upload.

The dashboard uses `sqrt_weighted_run1` by default. To select a different registered checkpoint, pass `--run-name jasmin_epoch5`.

### Run the risk scorer

This scores the included CUAD annotations and requires no trained checkpoint.
It writes `contract_scores.csv` and `clause_register.csv` to `risk/outputs/gold/`.

```bash
python risk/score_contracts.py --source gold
```

A teammate verified installation, annotation-based scoring, and the test suite from a fresh clone on macOS arm64 with Python 3.12. The checkpoint registration and inference steps are still pending for that clean-checkout exercise. [Reproduction status](evaluation/readiness.md#december-readiness-26)

### Run model inference

Register the frozen advisor checkpoint before scoring a plain-text contract.

<details>
<summary>Register the frozen advisor checkpoint</summary>

Request the `sqrt_weighted` bundle from the project team. Extract it into `training/outputs/sqrt_weighted/`. Its `RUN_INFO.md` identifies training commit `47083b5` and the bundle includes the checkpoint, tuned thresholds, and saved predictions. The handoff used Python 3.14.7 on macOS arm64.

From the repo root, verify the bundle, generate the labels and CUAD chunks, and register the run.

```bash
(cd training/outputs/sqrt_weighted && shasum -a 256 -c SHA256SUMS)
python run_pipeline.py prepare
python run_pipeline.py register --run-name sqrt_weighted_run1 \
  --best-model-dir training/outputs/sqrt_weighted/best_model \
  --thresholds-csv training/outputs/sqrt_weighted/thresholds_sqrt_weighted.csv \
  --predictions-test training/outputs/sqrt_weighted/predictions_test.npz
```

</details>

```bash
python run_pipeline.py infer --run-name sqrt_weighted_run1 --contract path/to/contract.txt
```

Single-contract inference prints a clause-by-clause report. Add `--out-json path/to/result.json` to save the full result.

Run `python run_pipeline.py score --run-name sqrt_weighted_run1` to score saved CUAD test predictions. Batch scoring writes `contract_scores.csv` and `clause_register.csv` to `risk/outputs/sqrt_weighted_run1/model/`. [Risk output guide](risk/README.md#run)

<details>
<summary>Use the five-epoch classifier or train from scratch</summary>

For the recommended classifier, request `Accenture-1F_DistilRoBERTa_CUAD_jasmin_epoch5_best-epoch-5.zip`. Extract it to `training/outputs/jasmin_epoch5/`, verify `SHA256SUMS` there, and follow `RUN_INFO.md` to prepare matching labels and register the checkpoint. For batch scoring and AUPR reproduction, use the saved predictions or regenerate them from the checkpoint after preparing the matching CUAD data.

```bash
python training/predict_checkpoint.py --run training/outputs/jasmin_epoch5
```

[Five-epoch reproduction instructions](evaluation/epoch5_model_comparison.md) · [Prediction regeneration check](evaluation/change_of_control_audit.md#setup)

To train from scratch, run `python run_pipeline.py all`. The default configuration trains for three epochs and runs `prepare`, `train`, `evaluate`, and `score` in order. Run the stages individually to work through them one at a time. The pipeline records artifacts in `runs/<run_name>/manifest.json`. [Training and Colab guide](training/README.md) · [Pipeline configuration](pipeline.yaml)

</details>

### Example Output

The frozen advisor run gave the CUAD Freeze Tag sponsorship agreement **Medium review priority**. Its score of **10.913 points** falls between the Medium cutoff of 10 and the High cutoff of 16.

| Clause | Evidence | Contribution |
| --- | --- | --- |
| Change Of Control | **Grounded.** The verified source passage at `[9871, 11018)` includes “is subject to a change of control (whether by merger, stock transfer or otherwise), except in the case of an initial public offering.” | **+1.80** from 0.60 scoring confidence × High weight 3 |
| Anti-Assignment | **Needs Manual Review.** The verified candidate chunk is at `[11602, 14186)`. | **+0.928** from the model detection |
| Liability cap | **Requires verification.** Check the contract for a cap the pipeline may have missed. | **+2.00** for an undetected protection |

Other detections also contribute to the total. [Evidence report and offset convention](evaluation/clause_evidence.md)

<details>
<summary>Run the Freeze Tag sample after registering the advisor bundle</summary>

```bash
(
set -e
sample_contract=$(mktemp /tmp/freeze-tag.XXXXXX)
trap 'rm -f "$sample_contract"' EXIT
python - <<'PYTHON' > "$sample_contract"
import json
from pathlib import Path

contracts = json.loads(Path("data/cuad/test.json").read_text(encoding="utf-8"))["data"]
sample = next(
    contract for contract in contracts if contract["title"].startswith("FreezeTagInc_20180411")
)
print(sample["paragraphs"][0]["context"], end="")
PYTHON
python run_pipeline.py infer --run-name sqrt_weighted_run1 --contract "$sample_contract"
)
```

</details>

## Methodology

### Dataset and Data Exploration

The [Contract Understanding Atticus Dataset (CUAD)](data/cuad/README.md) contains **510 commercial contracts**, **41 expert-annotated categories**, and **13,823 annotated spans**. The official split contains 408 training contracts and 102 test contracts. The five-epoch run used 368 of the training contracts for fitting and 40 for validation. Each contract stays within one split.

Document Name and Parties appear in nearly every training contract, while Source Code Escrow appears in about 3%. This imbalance motivated positive-class weighting and per-category evaluation. [EDA notebook](notebooks/CUAD_EDA.ipynb) · [EDA summary](Week%202/WEEK2_SUMMARY.md)

![Bar chart showing CUAD training prevalence from nearly 100% for Document Name and Parties to about 3% for Source Code Escrow](Week%202/results/class_imbalance_train.png)

*Positive rate by clause category across the 408 official training contracts.*

### Model Architecture

| Component | Approach |
| --- | --- |
| Baseline | TF-IDF unigrams and bigrams with balanced logistic regression across seven benchmark categories. [Baseline notebook](notebooks/naeem_tfidf_baseline_risk_rules.ipynb) |
| Chunking | Paragraph-aware chunks of up to 480 tokens with 64-token overlap. Fully contained spans are positive examples. Partial-only overlaps are masked during training. **98.6%** of train spans and **99.2%** of test spans fit inside a single chunk. [Chunking analysis](Week%203/CHUNKER_TOKEN_COUNT_FIX.md) |
| Classifier | Fine-tuned DistilRoBERTa with masked binary cross-entropy and positive-class weights based on the square root of each category’s negative-to-positive ratio, capped at 30. [Model card](evaluation/final_model.md) |
| Contract predictions | Take the maximum probability across chunks for each category and apply category-specific thresholds selected on validation data. [Evaluation code](training/evaluate.py) |

## Results

### Clause Classification

The comparison uses the 102 held-out CUAD contracts. **`jasmin_epoch5`** is the recommended classifier. The December advisor demo uses the frozen three-epoch checkpoint **`sqrt_weighted_run1`**.

| Model | Macro F1 (7 benchmark) | Macro F1 (19 risk) | Macro F1 (all 40) | Macro AUPR (19 risk) | Macro AUPR (all 40) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF baseline | 0.592 | — | — | — | — |
| Three-epoch DistilRoBERTa (advisor run) | 0.706 | 0.694 | 0.596 | 0.800 | 0.664 |
| **Five-epoch DistilRoBERTa** | **0.769** | **0.737** | **0.654** | **0.825** | **0.743** |

F1 uses contract-level detections at validation-tuned thresholds for the transformer models. AUPR is macro average precision from raw contract probabilities. Forty of the 41 categories have test positives. [Checkpoint comparison](evaluation/epoch5_model_comparison.md) · [Bootstrap intervals](evaluation/bootstrap_results.md)

On the same test contracts, the five-epoch classifier improved macro F1 by **0.058** overall (paired 95% bootstrap interval **0.029–0.083**). The interval for the change in risk-category AUPR includes zero. [Paired checkpoint comparison](evaluation/bootstrap_results.md#paired-three-epoch-versus-five-epoch-comparison)

![Scatter plot of five-epoch test F1 by positive training contract count, with rubric categories highlighted in orange](results/jasmin_epoch5_final/imbalance/support_vs_f1.png)

*Performance among rare categories varies. Source Code Escrow had one test positive and an F1 of 0. Liquidated Damages had the weakest F1 among the 19 risk categories at 0.444. [Per-category analysis](evaluation/class_imbalance.md)*

### Risk Triage

| Run | Spearman rank correlation | Priority bucket agreement | Reference High scored Low |
| --- | ---: | ---: | ---: |
| [Three-epoch advisor run](evaluation/risk_calibration.md) | 0.881 | 74.5% | 0 |
| [Five-epoch run](evaluation/epoch5_model_comparison.md) | 0.919 | 77.5% | 0 |

The reference and the model outputs use the same scoring rules. The reference starts from CUAD annotations, so agreement measures how clause-detection errors affect the queue under those rules. Independent advisor validation is pending. The three-epoch advisor run surfaced **15 of the reference’s top 20 contracts** and assigned Low priority to **15 of 46** reference-Medium contracts. [Ranking validation](evaluation/ranking_validation.md) · [Example queue from the original pipeline run](results/end_to_end_run1/contract_scores.csv) · [Probability calibration and queue audit](evaluation/trustworthiness_results.md)

### Evidence Verification

The five-epoch pipeline verified exact source quotes for **195 of 1,495 detections (13.0%)** and **195 of 727 risk-category detections (26.8%)**. Of the 195 quotes, **106 (54.4%)** overlap a CUAD expert annotation for the same category. The advisor run verified **79 of 1,662 detections (4.8%)**. Detections without a verified quote are marked **Needs Manual Review**. [Five-epoch evidence report](evaluation/final_evidence.md) · [Advisor evidence report](evaluation/clause_evidence.md)

In the held-out Change Of Control audit, removing the keyword backstop lowered recall from **88.5% to 26.9%** for the advisor run. It also missed one additional annotated contract for the five-epoch run, with zero priority bucket changes. [Change Of Control audit](evaluation/change_of_control_audit.md)

## Limitations

- **Risk validation.** The rubric assigns review priorities from clause detections. Reviewers still need to consider the affected party, exceptions, and business context.
- **Evidence coverage.** Many detections require manual verification. Anti-Assignment still relies on reviewers to inspect the candidate text for a supporting quote.
- **Rare clauses and generalization.** Several categories have few examples. The five-epoch results cover one seed and one test split, and performance may vary on new contract types and drafting styles.
- **Intended use.** A missed clause can affect the review score, as the liability cap example illustrates. Use the queue to prioritize human review and verify findings against the contract.

[Readiness checklist](evaluation/readiness.md) · [Model card](evaluation/final_model.md#intended-use-and-limitations)

## Repository Structure

| Path | Contents |
| --- | --- |
| [`run_pipeline.py`](run_pipeline.py) and [`pipeline.yaml`](pipeline.yaml) | Pipeline commands and run configuration |
| [`data/cuad/`](data/cuad/) and [`notebooks/`](notebooks/) | CUAD data, exploration, baseline, and Colab experiments |
| [`training/`](training/) | Dataset preparation, training, and threshold tuning |
| [`inference/`](inference/) and [`risk/`](risk/) | Single-contract inference and batch review scoring |
| [`evaluation/`](evaluation/) and [`results/`](results/) | Rubric, model card, evaluation reports, and saved outputs |

Run the test suite with `python -m unittest discover -s tests`.

## Acknowledgements

Thanks to Accenture challenge advisor **Athina Gerodias** for providing the challenge brief and evaluation goals, AI Studio coach **Parth Dali** for maintaining the challenge overview and adding the CUAD data, and **Hari Raghavan** for setting up the repository and fellow onboarding materials.
