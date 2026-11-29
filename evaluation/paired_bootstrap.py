"""Compare two saved checkpoints using paired bootstrap draws of held-out contracts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.bootstrap import clause_metrics, contract_predictions
from training.evaluate import norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for model in ("baseline", "candidate"):
        parser.add_argument(f"--{model}-run", type=Path, required=True)
        parser.add_argument(f"--{model}-thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    def read_model(run, thresholds):
        titles, categories, probabilities, labels = contract_predictions(run, "test")
        table = pd.read_csv(thresholds).query('level == "contract"').set_index("category")
        detected = probabilities >= table.loc[categories, "threshold"].to_numpy()
        return titles, categories, labels, probabilities, detected

    titles, categories, labels, baseline, baseline_flags = read_model(
        args.baseline_run, args.baseline_thresholds,
    )
    cand_titles, cand_categories, cand_labels, candidate, candidate_flags = read_model(
        args.candidate_run, args.candidate_thresholds,
    )
    if not (titles.equals(cand_titles) and np.array_equal(categories, cand_categories)
            and np.array_equal(labels, cand_labels)):
        raise ValueError("Checkpoints must cover identical contracts, categories and reference labels")
    risk_categories = set(pd.read_csv("evaluation/risk_categories.csv").category.map(norm))
    risk = np.array([norm(name) in risk_categories for name in categories])
    if set(map(norm, categories[risk])) != risk_categories:
        raise ValueError("Missing risk categories in saved predictions")

    def measure(rows):
        observed = labels[rows]
        return (
            clause_metrics(baseline[rows], observed, baseline_flags[rows], risk),
            clause_metrics(candidate[rows], observed, candidate_flags[rows], risk),
        )

    baseline_point, candidate_point = map(pd.Series, measure(np.arange(len(titles))))
    rng = np.random.default_rng(args.seed)
    deltas = []
    for _ in range(args.samples):
        before, after = measure(rng.integers(len(titles), size=len(titles)))
        deltas.append({metric: after[metric] - before[metric] for metric in before})
    replicates = pd.DataFrame(deltas)
    result = pd.DataFrame({
        "three_epoch": baseline_point,
        "five_epoch": candidate_point,
        "difference": candidate_point - baseline_point,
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
