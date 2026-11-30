"""Bootstrap held-out clause detection and risk metrics from saved outputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from training.evaluate import contract_level, load, norm


def contract_predictions(run, split):
    data = load(run, split)
    titles = pd.Index(np.unique(data["contract_title"]), name="contract_title")
    probabilities, labels, _ = contract_level(
        data["probs"], data["labels"], data["masks"], data["contract_title"],
    )
    return titles, data["categories"], probabilities, labels.astype(bool)


def clause_metrics(probabilities, labels, detected, risk):
    positives = labels.sum(axis=0)
    f1 = np.divide(
        2 * (labels & detected).sum(axis=0), positives + detected.sum(axis=0),
        out=np.zeros(len(positives)), where=positives > 0,
    )
    ap = np.full(len(positives), np.nan)
    for column in np.flatnonzero(positives):
        ap[column] = average_precision_score(labels[:, column], probabilities[:, column])
    evaluable = positives > 0
    return {
        f"{metric}_{scope}": values[columns].mean() if columns.any() else np.nan
        for metric, values in (("macro_f1", f1), ("macro_aupr", ap))
        for scope, columns in (("all", evaluable), ("risk", risk & evaluable))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--ranked-contracts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    titles, names, probabilities, labels = contract_predictions(args.run, "test")
    thresholds = pd.read_csv(args.thresholds).query('level == "contract"').set_index("category")
    detected = probabilities >= thresholds.loc[names, "threshold"].to_numpy()
    risk_categories = set(pd.read_csv("evaluation/risk_categories.csv").category.map(norm))
    risk = np.array([norm(name) in risk_categories for name in names])
    if set(map(norm, names[risk])) != risk_categories:
        raise ValueError("Missing risk categories in saved predictions")

    ranked = pd.read_csv(args.ranked_contracts).set_index("contract_title")
    if not ranked.index.is_unique or set(titles) != set(ranked.index):
        raise ValueError("Saved risk scores and predictions cover different contracts")
    ranked = ranked.loc[titles]
    scores = ranked[["score", "gold_score"]].to_numpy()
    agreement = ranked.risk_bucket.eq(ranked.gold_risk_bucket).to_numpy()

    def measure(rows):
        paired = scores[rows]
        metrics = clause_metrics(probabilities[rows], labels[rows], detected[rows], risk)
        metrics["spearman"] = (
            spearmanr(paired[:, 0], paired[:, 1]).statistic
            if (np.ptp(paired, axis=0) > 0).all() else np.nan
        )
        metrics["bucket_agreement"] = agreement[rows].mean()
        return metrics

    point = pd.Series(measure(np.arange(len(titles))))
    rng = np.random.default_rng(args.seed)
    replicates = pd.DataFrame([
        measure(rng.integers(len(titles), size=len(titles))) for _ in range(args.samples)
    ])
    result = pd.DataFrame({
        "estimate": point,
        "lower_95": replicates.quantile(0.025),
        "upper_95": replicates.quantile(0.975),
        "valid_samples": replicates.count(),
        "samples": args.samples,
        "seed": args.seed,
    })
    with args.out.open("x") as output:
        result.to_csv(output, index_label="metric", float_format="%.8f")


if __name__ == "__main__":
    main()
