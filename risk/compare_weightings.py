#!/usr/bin/env python3
"""Score one set of contracts under alternate risk weightings and compare the rankings.

Step 3 of #24. Each variant in risk/rules_variants/ is a small JSON override
merged onto risk/risk_rules.json. Clause detection is loaded once and reused
for every variant, so only the scoring layer changes: the same detections, the
same confidences, different weights.

Two things are held fixed across variants:
  reference   gold scored from CUAD annotations under the DEFAULT rules
  cutoffs     the Medium and High percentiles of the 408 training contracts
              under the DEFAULT rules

WHAT THIS CANNOT TELL YOU. The reference is itself scored with the default
weights, so agreement with it is biased toward the default by construction:
the default weighting is guaranteed to look at least as good as any variant,
and a variant that scores worse here has not been shown to be wrong. This
comparison measures how ROBUST the ranking is to the weights, not WHICH
weights are correct. Only the advisor's hand ranking can answer that, and it
is not in this repo (see evaluation/readiness.md).

Reading the two kinds of metric:
  rank metrics (Spearman, Kendall tau-b) are invariant to any monotone
    rescaling of the scores, so they isolate genuine REORDERING.
  bucket metrics under the fixed cutoffs combine reordering with RESCALING:
    halving the High weight lowers every score, so contracts drop out of the
    High band even when the order is untouched. The comparison labelled
    `vs_reference_variant_cutoffs` recomputes the cutoffs under each variant,
    which removes the rescaling and leaves the reordering effect alone. Read
    the two together before concluding a variant "changes the buckets".

Writes weighting_comparison.csv to --out-dir: one row per variant, comparison
and metric.

Usage:
    python -m risk.compare_weightings --run training/outputs/sqrt_weighted_run1
    python -m risk.compare_weightings --run <dir> --bootstrap 0   # quick, no CIs
"""

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from risk.score_contracts import (
    cutoffs,
    load_gold,
    load_model,
    norm,
    run,
    score_all,
)
from risk.validate_rankings import DEFAULT_BOOTSTRAP, DEFAULT_SEED, all_metrics, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
VARIANT_DIR = REPO_ROOT / "risk/rules_variants"
DEFAULT_NAME = "default"
SCORE_COLUMNS = ["contract_title", "score", "risk_bucket"]


def deep_merge(base, override):
    """Recursively merge override onto a copy of base. Non-dict values replace."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_variants(paths, base_rules):
    """Read variant JSON files into [(name, about, rules)], default first."""
    variants = [(DEFAULT_NAME, "The committed risk_rules.json", base_rules)]
    for path in sorted(paths):
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        if "override" not in spec:
            raise ValueError(f"{path} has no 'override' key")
        name = spec.get("name") or Path(path).stem
        if name == DEFAULT_NAME:
            raise ValueError(f"{path} may not reuse the reserved name '{DEFAULT_NAME}'")
        variants.append((name, spec.get("_about", ""), deep_merge(base_rules, spec["override"])))
    names = [name for name, _, _ in variants]
    duplicated = {n for n in names if names.count(n) > 1}
    if duplicated:
        raise ValueError(f"Duplicate variant name(s): {', '.join(sorted(duplicated))}")
    return variants


def as_scores(df):
    """Reduce a scored frame to the contract_scores.csv columns validate_rankings wants."""
    return df[SCORE_COLUMNS].reset_index(drop=True)


def changed_buckets(confusion):
    """Contracts placed in different buckets by the two rankings being compared."""
    total = int(confusion.to_numpy().sum())
    matching = int(sum(confusion.loc[b, b] for b in confusion.index))
    return total - matching


def compare(contracts, train_gold, test_gold, levels, base_rules, variants,
            n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED):
    """Score `contracts` under every variant and compare each ranking three ways.

    Returns a long DataFrame with one row per (variant, comparison, metric).

    Comparisons:
      vs_reference                   against gold under the default rules, with
                                     the default cutoffs applied to the variant
      vs_default_model               against the default-rules model ranking
                                     (stability of the ranking to the weights)
      vs_reference_variant_cutoffs   as vs_reference but with cutoffs recomputed
                                     under the variant, which separates
                                     reordering from rescaling (no bootstrap)
    """
    train_default, _ = score_all(train_gold, levels, base_rules)
    default_cuts = cutoffs(train_default["score"], base_rules)

    reference_df, _, _ = run(test_gold, train_gold, levels, base_rules, cuts=default_cuts)
    reference = as_scores(reference_df)
    default_model_df, _, _ = run(contracts, train_gold, levels, base_rules, cuts=default_cuts)
    default_model = as_scores(default_model_df)

    rows = []

    def emit(variant, comparison, metrics_table, confusion, bootstrapped):
        for _, row in metrics_table.iterrows():
            rows.append({
                "variant": variant, "comparison": comparison, "metric": row["metric"],
                "value": row["value"],
                "ci_low": row["ci_low"] if bootstrapped else float("nan"),
                "ci_high": row["ci_high"] if bootstrapped else float("nan"),
                "bootstrap_samples": row["bootstrap_samples"] if bootstrapped else 0,
            })
        rows.append({
            "variant": variant, "comparison": comparison,
            "metric": "contracts_changing_bucket",
            "value": float(changed_buckets(confusion)),
            "ci_low": float("nan"), "ci_high": float("nan"), "bootstrap_samples": 0,
        })

    for name, _about, rules in variants:
        scored, _, _ = run(contracts, train_gold, levels, rules, cuts=default_cuts)
        scored = as_scores(scored)

        metrics, confusion, _ = validate(scored, reference, n_boot=n_boot, seed=seed)
        emit(name, "vs_reference", metrics, confusion, bootstrapped=bool(n_boot))

        stability, stability_confusion, _ = validate(
            scored, default_model, n_boot=n_boot, seed=seed)
        emit(name, "vs_default_model", stability, stability_confusion,
             bootstrapped=bool(n_boot))

        # Recompute the cutoffs under this variant to strip out the rescaling.
        train_variant, _ = score_all(train_gold, levels, rules)
        variant_cuts = cutoffs(train_variant["score"], rules)
        recut_df, _, _ = run(contracts, train_gold, levels, rules, cuts=variant_cuts)
        recut, recut_confusion, _ = validate(as_scores(recut_df), reference, n_boot=0)
        emit(name, "vs_reference_variant_cutoffs", recut, recut_confusion,
             bootstrapped=False)

    table = pd.DataFrame(rows)
    table["n_contracts"] = len(reference)
    table["n_bootstrap"] = n_boot
    table["seed"] = seed
    return table


def pivot_summary(table, metrics=("spearman", "kendall_tau_b", "bucket_agreement")):
    """One row per variant with the headline metrics for each comparison."""
    rows = []
    for variant in table["variant"].drop_duplicates():
        subset = table[table["variant"] == variant]
        row = {"variant": variant}
        for metric in metrics:
            against_reference = subset[(subset["comparison"] == "vs_reference")
                                       & (subset["metric"] == metric)]
            row[f"ref_{metric}"] = float(against_reference["value"].iloc[0])
        stability = subset[subset["comparison"] == "vs_default_model"]
        row["stab_spearman"] = float(
            stability[stability["metric"] == "spearman"]["value"].iloc[0])
        row["stab_bucket_agreement"] = float(
            stability[stability["metric"] == "bucket_agreement"]["value"].iloc[0])
        row["stab_changed_buckets"] = int(
            stability[stability["metric"] == "contracts_changing_bucket"]["value"].iloc[0])
        recut = subset[(subset["comparison"] == "vs_reference_variant_cutoffs")
                       & (subset["metric"] == "bucket_agreement")]
        row["ref_bucket_agreement_recut"] = float(recut["value"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def within_default_ci(table, variant, metric, comparison="vs_reference"):
    """True when the variant's metric falls inside the default's CI for that metric.

    Returns None when either value or the interval is unavailable.
    """
    def pick(name):
        hit = table[(table["variant"] == name) & (table["comparison"] == comparison)
                    & (table["metric"] == metric)]
        return hit.iloc[0] if len(hit) else None

    default_row, variant_row = pick(DEFAULT_NAME), pick(variant)
    if default_row is None or variant_row is None:
        return None
    if pd.isna(default_row["ci_low"]) or pd.isna(variant_row["value"]):
        return None
    return bool(default_row["ci_low"] <= variant_row["value"] <= default_row["ci_high"])


def main():
    parser = argparse.ArgumentParser(
        description="Compare contract risk rankings under alternate weighting schemes.")
    parser.add_argument("--run", required=True,
                        help="run directory from train_distilroberta.py")
    parser.add_argument("--predictions", help="explicit test predictions NPZ")
    parser.add_argument("--thresholds",
                        help="thresholds CSV (default training/outputs/evaluation/"
                             "thresholds_<run name>.csv)")
    parser.add_argument("--threshold-scheme", choices=["tuned", "0.5"], default="tuned")
    parser.add_argument("--chunks", default=str(REPO_ROOT / "training/data/test_chunks.csv"))
    parser.add_argument("--train", default=str(REPO_ROOT / "data/cuad/train_separate_questions.json"))
    parser.add_argument("--test", default=str(REPO_ROOT / "data/cuad/test.json"))
    parser.add_argument("--rubric", default=str(REPO_ROOT / "evaluation/risk_categories.csv"))
    parser.add_argument("--rules", default=str(REPO_ROOT / "risk/risk_rules.json"))
    parser.add_argument("--variants", nargs="*",
                        help=f"variant JSON files (default every *.json in {VARIANT_DIR})")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results/ranking_validation"),
                        help="folder to write weighting_comparison.csv into")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help=f"bootstrap resamples (default {DEFAULT_BOOTSTRAP}; 0 to skip)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    rubric = pd.read_csv(args.rubric)
    levels = {norm(c): (lvl, c) for c, lvl in zip(rubric["category"], rubric["initial_risk"])}
    base_rules = json.loads(Path(args.rules).read_text(encoding="utf-8"))
    paths = args.variants if args.variants is not None else sorted(VARIANT_DIR.glob("*.json"))
    variants = load_variants(paths, base_rules)

    name = Path(args.run).name
    thresholds = args.thresholds or (
        REPO_ROOT / f"training/outputs/evaluation/thresholds_{name}.csv")
    contracts = load_model(args.run, thresholds, args.chunks, args.threshold_scheme,
                           base_rules["evidence_rules"], predictions_path=args.predictions)
    train_gold = load_gold(args.train)
    test_gold = load_gold(args.test)

    print(f"Run: {args.run} | contracts: {len(contracts)} | variants: {len(variants)}")
    print("Detections are loaded once and shared, so only the scoring weights change.")
    print("The reference is gold under the DEFAULT rules, which biases agreement "
          "toward the default.\n")

    table = compare(contracts, train_gold, test_gold, levels, base_rules, variants,
                    n_boot=args.bootstrap, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "weighting_comparison.csv"
    table.to_csv(out, index=False)

    summary = pivot_summary(table)
    print("Against the fixed reference (ref_*) and the default model ranking (stab_*):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if args.bootstrap:
        print(f"\nInside the default's 95% CI (B={args.bootstrap}, seed {args.seed})?")
        others = [n for n, _, _ in variants if n != DEFAULT_NAME]
        for metric in ["spearman", "bucket_agreement"]:
            inside = [n for n in others if within_default_ci(table, n, metric)]
            outside = [n for n in others if within_default_ci(table, n, metric) is False]
            print(f"  {metric}: inside  -> {', '.join(inside) or 'none'}")
            print(f"  {metric}: OUTSIDE -> {', '.join(outside) or 'none'}")

    print(f"\nWrote {len(table)} rows to {out}")


if __name__ == "__main__":
    main()
