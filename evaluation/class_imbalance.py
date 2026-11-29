"""Analyze positive support and held-out performance for a saved classifier."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.bootstrap import contract_predictions
from training.evaluate import average_precision_by_category, contract_level, load, metrics, norm


def training_support(data_dir, run, categories):
    """Recover fit rows by removing the validation rows recorded by the trainer."""
    data = torch.load(data_dir / "train_tokenized.pt", map_location="cpu", weights_only=True)
    names = pd.read_json(data_dir / "labels.json", typ="series").to_numpy()
    validation = load(run, "val")
    indices = validation["chunk_index"]
    titles = np.asarray(data["contract_title"])
    labels = data["labels"].numpy()
    masks = data["label_mask"].numpy()
    if (not np.array_equal(names, categories)
            or not np.array_equal(validation["categories"], categories)
            or not np.array_equal(titles[indices], validation["contract_title"])
            or not np.array_equal(labels[indices], validation["labels"])
            or not np.array_equal(masks[indices], validation["masks"])
            or not np.array_equal(np.flatnonzero(np.isin(titles, titles[indices])), np.sort(indices))):
        raise ValueError("Prepared training rows do not align with saved validation predictions")

    fit = ~np.isin(titles, titles[indices])
    labels, masks = labels[fit], masks[fit]
    _, contract_labels, _ = contract_level(labels, labels, masks, titles[fit])
    # Replay the trainer's weighting calculation on fit chunks only.
    positive = (labels * masks).sum(axis=0)
    negative = ((1 - labels) * masks).sum(axis=0)
    weights = np.clip(np.sqrt(negative / positive.clip(min=1)), 1, 30)
    return pd.DataFrame({
        "train_contracts": len(contract_labels),
        "train_positives": contract_labels.sum(axis=0).astype(int),
        "train_positive_chunks": positive.astype(int),
        "train_negative_chunks": negative.astype(int),
        "train_chunk_neg_pos_ratio": negative / positive,
        "training_positive_weight": weights,
    }, index=pd.Index(categories, name="category"))


def plot(table, metric, label, out):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for risk, scope in ((False, "Other category"), (True, "Risk category")):
        rows = table[table.risk_category == risk].dropna(subset=[metric])
        ax.scatter(rows.train_positives, rows[metric], label=scope, alpha=0.8)
    ax.set(xscale="log", xlabel="Positive training contracts (log scale)", ylabel=label,
           ylim=(-0.04, 1.04))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("training/data"))
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    _, categories, probabilities, labels = contract_predictions(args.run, "test")
    _, val_categories, _, val_labels = contract_predictions(args.run, "val")
    if not np.array_equal(categories, val_categories):
        raise ValueError("Saved splits have different category orders")
    table = training_support(args.data, args.run, categories)
    table["validation_positives"] = val_labels.sum(axis=0)
    table["test_positives"] = labels.sum(axis=0)
    table["train_contract_neg_pos_ratio"] = (
        (table.train_contracts - table.train_positives) / table.train_positives
    )
    risk = set(pd.read_csv("evaluation/risk_categories.csv").category.map(norm))
    table["risk_category"] = table.index.map(norm).isin(risk)
    thresholds = pd.read_csv(args.thresholds).query('level == "contract"').set_index("category")
    table["threshold"] = thresholds.loc[categories, "threshold"]
    mask = np.ones_like(labels)
    table = table.join(metrics(probabilities, labels, mask, categories, table.threshold.to_numpy())
                       .set_index("category")[["precision", "recall", "f1"]])
    table = table.join(average_precision_by_category(probabilities, labels, mask, categories)
                       .set_index("category")[["average_precision"]])
    table.loc[table.test_positives == 0, ["recall", "f1"]] = np.nan
    args.out.mkdir(parents=True)
    table.sort_values(["train_positives", "category"]).to_csv(
        args.out / "per_category.csv", float_format="%.6f",
    )
    plot(table, "f1", "Test contract F1", args.out / "support_vs_f1.png")
    plot(table, "average_precision", "Test contract Average Precision", args.out / "support_vs_ap.png")


if __name__ == "__main__":
    main()
