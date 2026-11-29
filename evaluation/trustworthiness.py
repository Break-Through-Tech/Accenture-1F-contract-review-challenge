"""Audit a saved run without changing its predictions or the scoring config.

Run from the repository root with `python -m evaluation.trustworthiness`.
"""

import argparse
import json
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import KFold

from risk.score_contracts import BUCKETS, assign_buckets, load_gold, load_model, norm, run, score_all
from training.evaluate import contract_level, load


def reliability_bins(labels, probabilities, n_bins=10):
    """Equal-width bins, with probability 1 included in the final bin."""
    labels, probabilities = np.asarray(labels).ravel(), np.asarray(probabilities).ravel()
    indices = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    rows = []
    for index in range(n_bins):
        selected = indices == index
        if selected.any():
            rows.append((index, int(selected.sum()), probabilities[selected].mean(), labels[selected].mean()))
    return pd.DataFrame(rows, columns=["bin", "count", "mean_probability", "positive_fraction"])


def calibration_metrics(labels, probabilities):
    bins = reliability_bins(labels, probabilities)
    return {
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece": float(np.average(abs(bins.mean_probability - bins.positive_fraction), weights=bins["count"])),
    }


def calibration_table(labels, probabilities, categories, thresholds):
    rows = []
    for index, category in enumerate(categories):
        y, p = labels[:, index], probabilities[:, index]
        rows.append({
            "category": category, "positives": int(y.sum()), "examples": len(y),
            "prevalence": y.mean(), "mean_probability": p.mean(),
            **calibration_metrics(y, p),
            "ap": average_precision_score(y, p) if y.any() else np.nan,
            "f1": f1_score(y, p >= thresholds[index], zero_division=0) if y.any() else np.nan,
        })
    return pd.DataFrame(rows)


def validation_temperature(labels, probabilities):
    """Fit one temperature per fold using only the other validation contracts."""
    logits = logit(np.clip(probabilities, 1e-7, 1 - 1e-7))
    calibrated = np.empty_like(probabilities)
    temperatures = []
    for fit, held in KFold(n_splits=5, shuffle=True, random_state=42).split(logits):
        def loss(log_temperature):
            scaled = logits[fit] / np.exp(log_temperature)
            return (np.logaddexp(0, scaled) - labels[fit] * scaled).mean()

        optimum = minimize_scalar(loss, method="bounded", bounds=(-3, 3))
        if not optimum.success:
            raise RuntimeError(f"Temperature fit failed: {optimum.message}")
        temperature = float(np.exp(optimum.x))
        calibrated[held] = expit(logits[held] / temperature)
        temperatures.append(temperature)
    return calibrated, temperatures


def risk_ranking(model, gold):
    """Use the score queue's sort order and average ranks for Spearman ties."""
    ordered = model.sort_values("score", ascending=False).set_index("contract_title")
    gold = gold.set_index("contract_title").reindex(ordered.index)
    if gold["risk_bucket"].isna().any():
        raise ValueError("Missing CUAD-derived risk reference for one or more contracts")
    ordered = ordered.join(gold[["score", "risk_bucket"]].add_prefix("gold_"))
    ordered.insert(0, "rank", np.arange(1, len(ordered) + 1))
    high = ordered.gold_risk_bucket.eq("High")
    total = int(high.sum())
    captured = high.cumsum()
    confusion = pd.crosstab(ordered.gold_risk_bucket, ordered.risk_bucket).reindex(
        index=BUCKETS, columns=BUCKETS, fill_value=0,
    )
    top = []
    for fraction in (0.1, 0.2, 0.3):
        count = ceil(len(ordered) * fraction)
        hits = int(captured.iloc[count - 1])
        top.append({"fraction": fraction, "reviewed": count, "gold_high_found": hits,
                    "gold_high_capture": hits / total if total else None})
    return ordered, confusion, {
        "contracts": len(ordered),
        "spearman": float(ordered.score.rank().corr(ordered.gold_score.rank())),
        "bucket_agreement": float(ordered.risk_bucket.eq(ordered.gold_risk_bucket).mean()),
        "gold_high_total": total,
        "gold_high_predicted_high": int(confusion.loc["High", "High"]),
        "gold_high_recall": int(confusion.loc["High", "High"]) / total if total else None,
        "contracts_to_capture_80_percent": int(np.flatnonzero(captured >= ceil(total * 0.8))[0] + 1)
        if total else None,
        "top_capture": top,
    }


def coverage_table(register, risk_categories, categories=()):
    counts = register.groupby("category").agg(
        detections=("category", "size"), grounded_before=("grounded_before", "sum"),
        grounded_after=("grounded_after", "sum"),
    )
    counts = counts.reindex(counts.index.union(risk_categories).union(categories), fill_value=0)
    counts["risk_category"] = counts.index.isin(risk_categories)
    totals = pd.DataFrame([
        counts[["detections", "grounded_before", "grounded_after"]].sum(),
        counts.loc[counts.risk_category, ["detections", "grounded_before", "grounded_after"]].sum(),
    ], index=["All detections", "19 risk categories"])
    result = pd.concat([totals, counts])
    for stage in ("before", "after"):
        result[f"coverage_{stage}"] = result[f"grounded_{stage}"] / result.detections
    return result.rename_axis("category")


def save_reliability_plot(out, bins):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for split, rows in bins.groupby("split", sort=False):
        ax.plot(rows.mean_probability, rows.positive_fraction, "o-", label=split)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
           ylabel="Observed positive fraction", title="Contract reliability — 19 risk categories")
    ax.legend()
    fig.savefig(out / "reliability.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rubric = pd.read_csv("evaluation/risk_categories.csv")
    levels = {norm(category): (level, category) for category, level in zip(rubric.category, rubric.initial_risk)}
    rule_bytes = Path("risk/risk_rules.json").read_bytes()
    rules = json.loads(rule_bytes)
    cuts_table = pd.read_csv(args.thresholds).query('level == "contract"').set_index("category")["threshold"]

    tables, bins = [], []
    temperatures = []
    for split in ("val", "test"):
        data = load(args.run, split)
        names = [str(category) for category in data["categories"]]
        cols = [index for index, name in enumerate(names) if norm(name) in levels]
        names = [names[index] for index in cols]
        if {norm(name) for name in names} != set(levels):
            raise ValueError("Saved predictions do not include every risk category")
        probs, labels, _ = contract_level(data["probs"][:, cols], data["labels"][:, cols],
                                         data["masks"][:, cols], list(data["contract_title"]))
        thresholds = cuts_table.loc[names].to_numpy()
        tables.append(calibration_table(labels, probs, names, thresholds).assign(split=split, variant="raw"))
        bins.append(reliability_bins(labels, probs).assign(split=f"{split} raw"))
        if split == "val":
            calibrated, temperatures = validation_temperature(labels, probs)
            tables.append(calibration_table(labels, calibrated, names, thresholds)
                          .assign(split=split, variant="temperature (out-of-fold)"))
            bins.append(reliability_bins(labels, calibrated).assign(split="val temperature (out-of-fold)"))

    calibration = pd.concat(tables, ignore_index=True)
    calibration.to_csv(args.out / "calibration_by_category.csv", index=False)
    calibration.groupby(["split", "variant"], sort=False)[["brier", "ece", "ap", "f1"]].mean().to_csv(
        args.out / "calibration_summary.csv",
    )
    reliability = pd.concat(bins, ignore_index=True)
    reliability.to_csv(args.out / "reliability_bins.csv", index=False)
    save_reliability_plot(args.out, reliability)
    (args.out / "validation_temperatures.json").write_text(json.dumps(temperatures, indent=2) + "\n")

    source_texts, before = {}, {}
    test_gold = load_gold("data/cuad/test.json", source_texts)
    train_gold = load_gold("data/cuad/train_separate_questions.json")
    model = load_model(args.run, args.thresholds, Path("training/data/test_chunks.csv"), "tuned",
                       rules["evidence_rules"], source_texts=source_texts, baseline_grounding=before,
                       additional_localization=False)
    scored, register, cutoffs = run(model, train_gold, levels, rules)
    register["grounded_before"] = [
        before[title, norm(category)] for title, category in zip(register.contract_title, register.category)
    ]
    register["grounded_after"] = register.evidence_status.eq("Grounded")
    for column in ("evidence_paragraph_index", "evidence_start_char", "evidence_end_char",
                   "candidate_start_char", "candidate_end_char"):
        register[column] = register[column].astype("Int64")
    register["model_id"] = args.run.name
    register["risk_rule_version"] = "sha256:" + sha256(rule_bytes).hexdigest()
    register.to_csv(args.out / "evidence_register.csv", index=False)
    coverage_table(register, rubric.category).to_csv(args.out / "evidence_coverage.csv")
    gold, _ = score_all(test_gold, levels, rules)
    gold["risk_bucket"] = assign_buckets(gold, cutoffs, rules)
    ordered, confusion, ranking = risk_ranking(scored, gold)
    ordered.to_csv(args.out / "ranked_contracts.csv")
    confusion.to_csv(args.out / "risk_confusion_matrix.csv")
    (args.out / "risk_ranking.json").write_text(json.dumps(ranking, indent=2) + "\n")


if __name__ == "__main__":
    main()
