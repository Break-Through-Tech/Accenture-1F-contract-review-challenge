# AI-Assisted Contract Review & Risk Triage

Ranks text contracts for human review and shows which clauses, evidence,
and scoring rules contributed to each priority. Built for the Break Through
Tech AI Studio Fall 2026 challenge with Accenture.

[Try the demo](#try-it) · [Set up the pipeline](#setup) · [See results](#results) · [Meet the team](#team-members)

## Try it

In the calibrated run, the CUAD Freeze Tag sponsorship agreement scored
**10.913 points → Medium review priority**.

The agreement says “either Party may terminate this Agreement” and lists
when a party “is subject to a change of control” among the triggers.
The model score for Change Of Control fell below the 0.65 detection threshold.
The matching evidence rule supplied confidence 0.60, worth **+1.80 points**
at the High category weight of 3. The total includes **+2.00 points** because
the pipeline detected no liability cap. It cleared the Medium cutoff of 10
and fell below the High cutoff of 16. No severity floor was triggered.

To run the demo, [register the calibrated model bundle](#reproduce-the-calibrated-run-with-the-existing-bundle).

<details>
<summary>Extract and score the Freeze Tag sample</summary>

```bash
(
set -e
sample_contract=$(mktemp /tmp/freeze-tag.XXXXXX)
trap 'rm -f "$sample_contract"' EXIT
python - <<'PY' > "$sample_contract"
import json
from pathlib import Path

contracts = json.loads(Path("data/cuad/test.json").read_text(encoding="utf-8"))["data"]
sample = next(contract for contract in contracts if contract["title"].startswith("FreezeTagInc_20180411"))
print(sample["paragraphs"][0]["context"], end="")
PY
python run_pipeline.py infer --run-name sqrt_weighted_run1 --contract "$sample_contract"
)
```

</details>

For batch outputs, see the [contract queue from the original pipeline run](results/end_to_end_run1/contract_scores.csv),
the [calibrated run results](evaluation/risk_calibration.md), and the
[clause register output guide](risk/README.md#run).

## Setup

Clone the repository and install the pipeline dependencies:

```bash
git clone https://github.com/Break-Through-Tech/Accenture-1F-contract-review-challenge.git
cd Accenture-1F-contract-review-challenge
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Reproduce the calibrated run with the existing bundle

The local handoff checks used Python 3.14.7 on macOS arm64 with
torch 2.15.0, transformers 5.22.1,
NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, and PyYAML 6.0.3.

Request the `sqrt_weighted` model bundle from the project team and extract it
under `training/outputs/` so that `training/outputs/sqrt_weighted/` contains
`RUN_INFO.md`, `SHA256SUMS`, `best_model/`, the tuned thresholds CSV, and the
saved prediction files. `RUN_INFO.md` identifies the checkpoint trained at
commit `47083b5`. Verify the files from the repository root:

```bash
(cd training/outputs/sqrt_weighted && shasum -a 256 -c SHA256SUMS)
```

On a fresh checkout, `prepare` generates the labels used by inference and
the CUAD test chunks used by batch scoring. If you already have matching
generated files, start with `register`.

```bash
python run_pipeline.py prepare
python run_pipeline.py register --run-name sqrt_weighted_run1 \
  --best-model-dir training/outputs/sqrt_weighted/best_model \
  --thresholds-csv training/outputs/sqrt_weighted/thresholds_sqrt_weighted.csv \
  --predictions-test training/outputs/sqrt_weighted/predictions_test.npz
```

### Score contracts

| Goal | Command |
|---|---|
| Score a plain-text contract | `python run_pipeline.py infer --run-name sqrt_weighted_run1 --contract path/to/raw_contract.txt` |
| Score the saved CUAD test predictions | `python run_pipeline.py score --run-name sqrt_weighted_run1` |
| Score CUAD annotations directly | `python risk/score_contracts.py --source gold` |
| Run the test suite | `python -m unittest discover -s tests` |

Single-contract inference prints a clause-by-clause report. Add
`--out-json path/to/result.json` to write the full result to a file.
Batch scoring writes `contract_scores.csv` and `clause_register.csv` under
`risk/outputs/sqrt_weighted_run1/model/`.
Keep model weights, archives, generated chunks, and local manifests outside
Git. See the [risk outputs guide](risk/README.md) for the CSV fields.

### Run the Full Pipeline

To train a checkpoint from scratch, run the configured pipeline.

```bash
python run_pipeline.py prepare    # chunk + tokenize
python run_pipeline.py train      # fine-tune DistilRoBERTa
python run_pipeline.py evaluate   # tune thresholds
python run_pipeline.py score      # risk-score contracts
python run_pipeline.py all        # run all four in order
```

The pipeline records artifacts in `runs/<run_name>/manifest.json`.
Use `--dry-run` to preview a command or `all --force` to rerun every stage.
See [training instructions](training/README.md) for Colab and individual scripts,
and [pipeline.yaml](pipeline.yaml) for the run configuration.

## Results

The [original DistilRoBERTa training run](training/results/distilroberta_baseline/RESULTS.md)
and [end-to-end pipeline run 1](results/end_to_end_run1/RESULTS.md) both report
contract-level clause detection on the 102 official CUAD test contracts
using three epochs, square-root class weights, and tuned thresholds.

| Category scope | Original run macro F1 | End-to-end run 1 macro F1 |
|---|---:|---:|
| 7 TF-IDF baseline categories (TF-IDF macro F1 0.592) | 0.706 | 0.713 |
| 19 risk-rubric categories | 0.694 | 0.702 |
| All 40 evaluable categories | 0.596 | 0.601 |

Change Of Control remains a weak category for the classifier. Separately,
the [calibrated risk-scoring run](evaluation/risk_calibration.md) achieved
**0.881 rank correlation** and **74.5% bucket agreement** against scores
derived from CUAD clause annotations on the same 102 test contracts.
Independent advisor rankings are tracked in the
[readiness checklist](evaluation/readiness.md).

---

## Current status

The pipeline supports training, batch scoring, and single-contract inference.
The [December readiness checklist](evaluation/readiness.md) tracks independent
advisor ranking validation, the targeted Change Of Control check, and final
handoff outputs.

---

## Limitations

- CUAD contains clause annotations but does not contain validated Low / Medium / High risk labels.
- Category prevalence is highly imbalanced.
- Some categories have very few positive examples.
- Risk depends heavily on contractual context and party perspective.
- Category-level risk assignments should not automatically determine the final risk of an individual clause.
- The system is designed for triage and prioritization, not autonomous legal decision-making.
- Human review remains necessary for consequential legal or business decisions.

## Project Overview

This project was developed as part of the **Break Through Tech AI Studio Fall 2026** program in collaboration with **Accenture**.

The goal is to build an AI-assisted contract review pipeline that helps legal and procurement teams identify important contract clauses and prioritize contracts for further review.

Using the **Contract Understanding Atticus Dataset (CUAD)**, the project combines:

- exploratory data analysis and class imbalance analysis
- contract chunking and preprocessing
- multi-label clause classification
- TF-IDF and transformer-based modeling
- explainable rule-based risk scoring

The intended workflow is:

```text
CUAD Contracts
      ↓
EDA & Preprocessing
      ↓
Paragraph-Aware Chunking
      ↓
Multi-Label Clause Classification
TF-IDF Baseline → DistilRoBERTa
      ↓
Per-Category Precision / Recall / F1
      ↓
Clause-Level Risk Assessment
      ↓
Contract-Level Risk Triage
```

The system is intended to support human reviewers by helping surface potentially important clauses. It is not intended to replace legal review or provide legal conclusions.

---

## Dataset

We use the **CUAD dataset**, which contains:

- **510 commercial contracts**
- **41 expert-annotated contract clause categories**
- **13,823 annotated answer spans**

The project preserves CUAD's official contract-level train/test split:

- **408 training contracts**
- **102 test contracts**

Splitting at the contract level prevents chunks from the same contract from appearing in both training and testing.

Contract text is available directly in the JSON files through the `context` field, so raw PDFs do not need to be parsed.

### Data Files

Key data files are located under:

```text
data/cuad/
```

The modeling pipeline currently uses the official CUAD training and test JSON files.

---

## Category Scope

The project currently uses different category scopes for different stages of the pipeline.

### Risk Analysis Scope

The risk framework currently contains **19 selected CUAD categories** covering major contract-risk areas such as:

- liability
- assignment and control
- termination
- intellectual property
- licensing
- competition restrictions
- commercial obligations
- compliance

These categories are assigned preliminary **Low / Medium / High** risk levels in:

```text
evaluation/risk_rubric.md
```

### Baseline Comparison Scope

The initial TF-IDF baseline evaluates the following **7 categories**:

- Anti-Assignment
- Change Of Control
- Insurance
- Renewal Term
- Notice Period To Terminate Renewal
- Audit Rights
- Termination For Convenience

These categories serve as a consistent benchmark for comparing classical and transformer-based models.

### Transformer Modeling Scope

The DistilRoBERTa pipeline can include additional CUAD categories when they have sufficient positive training support.

The current dataset preparation script includes categories with at least **10 fully-contained positive training chunks**.

For an apples-to-apples comparison, transformer performance is also reported separately on the same 7 TF-IDF baseline categories.

### Scope Decision

- The classifier **detects all 41 CUAD categories**.
- The **risk score uses the 19 rubric categories** in `evaluation/risk_categories.csv`.
- The identification categories (Document Name, Parties, Agreement/Effective/Expiration Date, Governing Law) feed the clause register as **contract metadata**.
- The remaining categories are reported but carry **no risk weight** until the advisor assigns them a level.

---

## Exploratory Data Analysis

Exploratory analysis focused on understanding:

- class imbalance across CUAD categories
- positive vs. negative prevalence
- train/test category support
- contract and annotation length
- category overlap
- formatting and cleaning issues
- chunking requirements

The EDA confirmed substantial imbalance across categories.

Some categories appear in most contracts, while others appear in only a small number. Because of this imbalance, overall accuracy is not treated as the primary evaluation metric.

Instead, the project emphasizes:

- Precision
- Recall
- F1-score
- Per-category support

The EDA notebook is located at:

```text
notebooks/CUAD_EDA.ipynb
```

---

## Preprocessing & Chunking

Contracts can be much longer than the maximum sequence length supported by transformer models, so they must be divided into smaller sections.

The project uses a **paragraph-aware chunking strategy** based on:

- **480 tokens per chunk**
- **64-token overlap**
- the `distilroberta-base` tokenizer

The overlap helps preserve clauses that occur near chunk boundaries.

With DistilRoBERTa, **98.6% of annotated train spans and 99.2% of test spans** fit entirely inside a single chunk. An earlier version of the chunker miscounted tokens under RoBERTa's tokenizer and silently dropped about 1% of contract text (coverage about 95–96%). See [`Week 3/CHUNKER_TOKEN_COUNT_FIX.md`](Week%203/CHUNKER_TOKEN_COUNT_FIX.md). `prepare_dataset.py` now fails if any contract text is left out of the chunks, and reports coverage in `chunking_summary.csv`.

### Chunk Labeling

Each chunk-category pair is labeled using the CUAD answer spans:

- **Fully contained annotation → positive**
- **Partial-only overlap → masked**
- **No overlap → negative**

Partial-overlap cases are ignored during training rather than incorrectly being treated as negatives.

Dataset preparation is implemented in:

```text
training/prepare_dataset.py
```

Generated outputs include:

```text
train_chunks.csv
test_chunks.csv
train_tokenized.pt
test_tokenized.pt
labels.json
dataset_summary.csv
chunking_summary.csv
```

Generated data is excluded from Git tracking and can be regenerated from the scripts.

---

## TF-IDF Baseline

The initial machine-learning baseline uses:

- **TF-IDF features**
- unigram + bigram features
- **Logistic Regression**
- balanced class weighting
- CUAD's official train/test split

The baseline provides a simple reference point before using a transformer model.

### Baseline Results

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| Anti-Assignment | 0.807 | 0.931 | 0.865 |
| Audit Rights | 0.638 | 0.789 | 0.706 |
| Insurance | 0.583 | 0.656 | 0.618 |
| Termination For Convenience | 0.514 | 0.655 | 0.576 |
| Change Of Control | 0.517 | 0.577 | 0.545 |
| Notice Period To Terminate Renewal | 0.412 | 0.438 | 0.424 |
| Renewal Term | 0.393 | 0.423 | 0.407 |

The strongest baseline performance is on **Anti-Assignment**, while the renewal-related categories perform substantially worse.

One likely limitation is that whole-contract TF-IDF treats a long contract as a single bag of words, which can dilute short but important clauses.

The baseline notebook is located at:

```text
notebooks/naeem_tfidf_baseline_risk_rules.ipynb
```

---

## Transformer Model

The next modeling stage uses **DistilRoBERTa** for multi-label clause classification.

The training pipeline includes:

- `distilroberta-base`
- one output probability per clause category
- sigmoid multi-label classification
- masked binary cross-entropy loss
- contract-level train/validation splitting
- chunk-level and contract-level evaluation
- optional positive-class weighting

### Data Splits

The official CUAD train/test split is preserved.

Within the 408 official training contracts, approximately **10% of contracts are held out for validation**.

Validation is performed at the contract level so chunks from the same contract cannot appear in both the training and validation sets.

The official 102-contract test set remains separate for final evaluation.

Training code is located at:

```text
training/train_distilroberta.py
```

A Google Colab runner is available at:

```text
notebooks/naeem_distilroberta_finetune_colab.ipynb
```

---

## Class Imbalance Handling

CUAD contains significant imbalance both:

- **between categories**, where some labels have hundreds more positive examples than others
- **within categories**, where negative examples can significantly outnumber positives

The transformer training pipeline supports positive-class weighting using the ratio of negative to positive examples for each category.

Adopted approach (see [`training/results/distilroberta_baseline/RESULTS.md`](training/results/distilroberta_baseline/RESULTS.md)):

- **Positive-class weighting of √(neg/pos), capped at 30** (`--pos-weight-mode sqrt`). Without weighting, rare categories collapse to "never present"; raw neg/pos weights (~600) are too extreme.
- **Per-category thresholds tuned on validation**, separately for chunk and contract level (`training/evaluate.py`).
- **Checkpoint selection by validation macro F1**, so frequent, easy categories don't dominate.

---

## Risk Assessment Framework

The classification model identifies **what type of clause is present**.

A separate risk layer is responsible for estimating **how concerning that clause may be**.

The project currently uses three preliminary risk levels:

| Risk Level | Meaning |
|---|---|
| **Low** | Mostly routine or limited-consequence obligations |
| **Medium** | Meaningful restrictions or obligations whose impact depends on context |
| **High** | Potentially significant financial, legal, ownership, or strategic consequences |

The current framework includes **19 selected CUAD categories** with an initial risk assignment and justification.

Examples include:

- **Uncapped Liability → High**
- **Change Of Control → High**
- **IP Ownership Assignment → High**
- **Anti-Assignment → Medium**
- **License Grant → Medium**

The full rubric is available at:

```text
evaluation/risk_rubric.md
```

Structured category labels are available at:

```text
evaluation/risk_categories.csv
```

These labels are preliminary category-level assumptions, not ground-truth CUAD risk labels.

Actual clause-level risk may vary based on:

- financial exposure
- scope
- duration
- affected parties
- exceptions
- ownership consequences
- termination consequences
- business restrictions

---

## Repository Structure

```text
.
├── data/
│   └── cuad/
│
├── Week 3/
│   ├── tokenizer_chunking_experiment.py
│   ├── TOKENIZER_CHUNKING_NEXT_STEP.md
│   ├── CHUNKER_TOKEN_COUNT_FIX.md
│   └── ...
│
├── evaluation/
│   ├── risk_categories.csv
│   └── risk_rubric.md
│
├── notebooks/
│   ├── CUAD_EDA.ipynb
│   ├── JSONtoDF.ipynb
│   ├── naeem_tfidf_baseline_risk_rules.ipynb
│   └── naeem_distilroberta_finetune_colab.ipynb
│
├── training/
│   ├── prepare_dataset.py
│   ├── train_distilroberta.py
│   ├── requirements.txt
│   └── README.md
│
├── risk/
│   ├── score_contracts.py
│   ├── risk_rules.json
│   └── README.md
│
├── inference/
│   └── infer_contract.py
│
├── Challenge-Project-Overview.md
└── README.md
```

---

## Evaluation Strategy

Clause classification is evaluated primarily using:

- per-category Precision
- per-category Recall
- per-category F1
- micro F1
- macro F1

Both **chunk-level** and **contract-level** performance are considered.

Contract-level transformer scores are generated by aggregating predictions across a contract's chunks.

Advisor validation of the current risk-scoring layer will use:

- ranking agreement
- bucket agreement
- sensitivity analysis around Low / Medium / High boundaries

---

## Team Members

| Name | GitHub Handle | Main Contribution |
|---|---|---|
| Barry | [@barryz-cmu](https://github.com/barryz-cmu) | CUAD cleaning and imbalance analysis, tokenizer-aware chunking, and DistilRoBERTa training and evaluation. |
| Jasmin Chan | [@tsunderii](https://github.com/tsunderii) | CUAD exploration, risk rubric, clause error analysis, evidence rules, calibration, and handoff documentation. |
| Naeem | [@naeemexe](https://github.com/naeemexe) | TF-IDF baseline, initial risk-tier rules, DistilRoBERTa fine-tuning pipeline, and Colab notebooks. |
| Saahi Venkatraghavan | [@s444hi](https://github.com/s444hi) | End-to-end pipeline and run results, model registration, single-contract inference, and pipeline tests. |
| Tobias Lin | [@TobiasLin6](https://github.com/TobiasLin6) | CUAD JSON-to-DataFrame conversion and the rule-based contract scorer, ranked queue, and clause register. |

### Challenge Advisor

- Athina Gerodias (Accenture) provided the challenge brief and evaluation goals.

### AI Studio Coach

- Parth Dali maintained the challenge overview and added the CUAD data files.

Hari Raghavan set up the initial repository and fellow onboarding materials.
