#!/usr/bin/env python3
"""Compare a contract risk ranking against a reference ranking.

Takes two `contract_scores.csv` files (the format written by
risk/score_contracts.py: contract_title, risk_bucket, score), joins them on
contract_title and reports how well they agree, with bootstrap confidence
intervals so a difference can be told apart from noise.

Metrics:
  rank agreement      Spearman and Kendall tau-b over the scores
  bucket agreement    raw agreement, Cohen's kappa, quadratic-weighted kappa
  triage queue        top-k overlap for k = 5, 10, 20
  per bucket          3x3 confusion matrix plus precision and recall

Confidence intervals resample contracts with replacement (B=2000, fixed seed)
and take percentiles of each metric. The interval covers sampling noise from
this set of contracts only; it says nothing about how well the reference
itself stands in for real reviewer judgement.

Spearman is Pearson correlation of average ranks, the same definition as
score_contracts.rank_corr, and Kendall tau-b is computed here directly, so
this module needs only numpy, pandas and scikit-learn (scipy is not a
dependency of this repo).

With --out-dir, writes three CSVs into that folder:
  ranking_validation.csv   the metric table, with the comparison's provenance
  bucket_confusion.csv     the 3x3 matrix, reference rows against model columns
  per_bucket_metrics.csv   counts, precision and recall for each bucket

With --paired-model, a second ranking is scored against the same reference and
every metric difference gets a paired-bootstrap interval. Both comparisons are
resampled on the same draw of contracts, which cancels the sampling noise they
share and is the only way to tell a real gap between two models apart from the
noise floor of the test set.

Usage:
    python -m risk.validate_rankings \
        --model risk/outputs/sqrt_weighted_run1/model/contract_scores.csv \
        --reference risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv \
        --out-dir results/ranking_validation/run1_vs_gold

    python -m risk.validate_rankings \
        --model risk/outputs/sqrt_weighted_run1/model/contract_scores.csv \
        --paired-model risk/outputs/sqrt_weighted/model/contract_scores.csv \
        --reference risk/outputs/sqrt_weighted_run1/gold/contract_scores.csv \
        --paired-out results/ranking_validation/paired_model_difference.csv
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BUCKETS = ["Low", "Medium", "High"]
TOP_K = (5, 10, 20)
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 42
REQUIRED_COLUMNS = ("contract_title", "score", "risk_bucket")


def load_scores(path):
    """Read a contract_scores.csv and keep the columns this module needs."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s): {', '.join(missing)}")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["contract_title"] = df["contract_title"].astype(str)
    df["score"] = df["score"].astype(float)
    df["risk_bucket"] = df["risk_bucket"].astype(str)
    duplicated = df["contract_title"].duplicated()
    if duplicated.any():
        raise ValueError(f"{path} repeats contract title(s): "
                         f"{', '.join(df.loc[duplicated, 'contract_title'].head(3))}")
    unknown = sorted(set(df["risk_bucket"]) - set(BUCKETS))
    if unknown:
        raise ValueError(f"{path} has unexpected risk_bucket value(s): {', '.join(unknown)}")
    return df


def join_rankings(model, reference):
    """Inner join on contract_title. Returns one row per shared contract.

    Columns: contract_title, score_model, bucket_model, score_reference,
    bucket_reference. Contracts in only one input are dropped; the caller can
    compare len() against the inputs to see how many.
    """
    left = model.rename(columns={"score": "score_model", "risk_bucket": "bucket_model"})
    right = reference.rename(
        columns={"score": "score_reference", "risk_bucket": "bucket_reference"})
    joined = left.merge(right, on="contract_title", how="inner")
    if joined.empty:
        raise ValueError("The model and reference files share no contract titles")
    return joined.sort_values("contract_title").reset_index(drop=True)


def spearman(a, b):
    """Pearson correlation of average ranks (same definition as score_contracts)."""
    a, b = pd.Series(np.asarray(a, dtype=float)), pd.Series(np.asarray(b, dtype=float))
    if len(a) < 2:
        return float("nan")
    ra, rb = a.rank(), b.rank()
    if ra.nunique() < 2 or rb.nunique() < 2:
        return float("nan")
    return float(ra.corr(rb))


def kendall_tau_b(a, b):
    """Kendall tau-b: (C - D) / sqrt((n0 - n1)(n0 - n2)), tie-corrected."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    if n < 2:
        return float("nan")
    rows, cols = np.triu_indices(n, k=1)
    sign_a = np.sign(a[rows] - a[cols])
    sign_b = np.sign(b[rows] - b[cols])
    concordant_minus_discordant = float(np.sum(sign_a * sign_b))
    n0 = n * (n - 1) / 2
    tied_a = float(np.sum(sign_a == 0))
    tied_b = float(np.sum(sign_b == 0))
    denominator = np.sqrt((n0 - tied_a) * (n0 - tied_b))
    if denominator == 0:
        return float("nan")
    return float(concordant_minus_discordant / denominator)


def bucket_agreement(reference_buckets, model_buckets):
    """Fraction of contracts placed in the same bucket by both rankings."""
    reference_buckets = np.asarray(reference_buckets)
    model_buckets = np.asarray(model_buckets)
    if len(reference_buckets) == 0:
        return float("nan")
    return float(np.mean(reference_buckets == model_buckets))


def kappa(reference_buckets, model_buckets, weights=None):
    """Cohen's kappa over the ordered buckets; weights='quadratic' for the ordinal form.

    Returns nan rather than raising when a resample leaves kappa undefined
    (for example when both sides place every contract in one bucket).
    """
    if len(reference_buckets) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            value = cohen_kappa_score(
                reference_buckets, model_buckets, labels=BUCKETS, weights=weights)
        except ValueError:
            return float("nan")
    return float(value)


def top_k_titles(joined, column, k):
    """The k highest-scoring contract titles, ties broken by title for determinism."""
    ordered = joined.sort_values([column, "contract_title"], ascending=[False, True])
    return set(ordered["contract_title"].head(k))


def top_k_overlap(joined, k):
    """Fraction of the reference top-k that also appears in the model top-k.

    Uses title sets, so a bootstrap resample that repeats a contract is still
    scored as a proper fraction of the distinct reference contracts.
    """
    if len(joined) < k:
        return float("nan")
    reference_top = top_k_titles(joined, "score_reference", k)
    model_top = top_k_titles(joined, "score_model", k)
    if not reference_top:
        return float("nan")
    return float(len(reference_top & model_top) / len(reference_top))


def confusion_matrix(joined):
    """3x3 counts with reference buckets as rows and model buckets as columns."""
    table = pd.crosstab(
        pd.Categorical(joined["bucket_reference"], categories=BUCKETS),
        pd.Categorical(joined["bucket_model"], categories=BUCKETS),
        dropna=False,
    )
    table = table.reindex(index=BUCKETS, columns=BUCKETS, fill_value=0)
    table.index.name = "reference"
    table.columns.name = "model"
    return table


def per_bucket_precision_recall(joined):
    """Per-bucket precision and recall, treating the reference as truth."""
    table = confusion_matrix(joined)
    rows = []
    for bucket in BUCKETS:
        correct = int(table.loc[bucket, bucket])
        predicted = int(table[bucket].sum())
        actual = int(table.loc[bucket].sum())
        rows.append({
            "bucket": bucket,
            "reference_count": actual,
            "model_count": predicted,
            "correct": correct,
            "precision": float(correct / predicted) if predicted else float("nan"),
            "recall": float(correct / actual) if actual else float("nan"),
        })
    return pd.DataFrame(rows)


def all_metrics(joined):
    """Every scalar metric for one (possibly resampled) joined frame."""
    metrics = {
        "spearman": spearman(joined["score_model"], joined["score_reference"]),
        "kendall_tau_b": kendall_tau_b(joined["score_model"], joined["score_reference"]),
        "bucket_agreement": bucket_agreement(
            joined["bucket_reference"], joined["bucket_model"]),
        "cohens_kappa": kappa(joined["bucket_reference"], joined["bucket_model"]),
        "quadratic_weighted_kappa": kappa(
            joined["bucket_reference"], joined["bucket_model"], weights="quadratic"),
    }
    for k in TOP_K:
        metrics[f"top{k}_overlap"] = top_k_overlap(joined, k)
    per_bucket = per_bucket_precision_recall(joined).set_index("bucket")
    for bucket in BUCKETS:
        metrics[f"precision_{bucket.lower()}"] = per_bucket.loc[bucket, "precision"]
        metrics[f"recall_{bucket.lower()}"] = per_bucket.loc[bucket, "recall"]
    return metrics


def bootstrap_cis(joined, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, alpha=0.05):
    """Percentile CIs from resampling contracts with replacement.

    Returns {metric: (ci_low, ci_high, n_valid)}. A resample that leaves a
    metric undefined contributes nan and is excluded from that metric's
    percentiles, so n_valid can differ between metrics.
    """
    rng = np.random.default_rng(seed)
    n = len(joined)
    samples = []
    for _ in range(n_boot):
        picks = rng.integers(0, n, size=n)
        samples.append(all_metrics(joined.iloc[picks].reset_index(drop=True)))
    frame = pd.DataFrame(samples)
    out = {}
    for metric in frame.columns:
        values = frame[metric].to_numpy(dtype=float)
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            out[metric] = (float("nan"), float("nan"), 0)
            continue
        low, high = np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[metric] = (float(low), float(high), int(valid.size))
    return out


def validate(model, reference, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, alpha=0.05):
    """Join two rankings and return (metrics table, confusion matrix, per-bucket table).

    The metrics table has one row per scalar: metric, value, ci_low, ci_high,
    bootstrap_samples.
    """
    joined = join_rankings(model, reference)
    point = all_metrics(joined)
    intervals = (bootstrap_cis(joined, n_boot=n_boot, seed=seed, alpha=alpha)
                 if n_boot else {})
    rows = []
    for metric, value in point.items():
        low, high, valid = intervals.get(metric, (float("nan"), float("nan"), 0))
        rows.append({"metric": metric, "value": value,
                     "ci_low": low, "ci_high": high, "bootstrap_samples": valid})
    return pd.DataFrame(rows), confusion_matrix(joined), per_bucket_precision_recall(joined)


def align_against_reference(model, paired_model, reference):
    """Join both models to the same reference, on the contracts all three share.

    Returns two row-aligned joined frames. join_rankings sorts by title and both
    sides carry the same title set, so row i of each frame is the same contract.
    """
    shared = (set(model["contract_title"]) & set(paired_model["contract_title"])
              & set(reference["contract_title"]))
    if not shared:
        raise ValueError("The two models and the reference share no contract titles")

    def restrict(df):
        return df[df["contract_title"].isin(shared)]

    left = join_rankings(restrict(model), restrict(reference))
    right = join_rankings(restrict(paired_model), restrict(reference))
    if not left["contract_title"].equals(right["contract_title"]):
        raise ValueError("The two joined comparisons are not row aligned")
    return left, right


def paired_differences(model, paired_model, reference, n_boot=DEFAULT_BOOTSTRAP,
                       seed=DEFAULT_SEED, alpha=0.05):
    """Per-metric difference between two rankings scored against the same reference.

    The difference is `paired_model` minus `model`. Each bootstrap draw resamples
    contracts once and scores BOTH comparisons on that same draw, so the shared
    sampling noise cancels and the interval covers the gap itself. An interval
    that straddles zero means this test set cannot separate the two rankings.

    Returns a DataFrame: metric, value_model, value_paired_model, difference,
    ci_low, ci_high, bootstrap_samples.
    """
    left, right = align_against_reference(model, paired_model, reference)
    point_model, point_paired = all_metrics(left), all_metrics(right)

    rng = np.random.default_rng(seed)
    n = len(left)
    samples = []
    for _ in range(n_boot):
        picks = rng.integers(0, n, size=n)
        before = all_metrics(left.iloc[picks].reset_index(drop=True))
        after = all_metrics(right.iloc[picks].reset_index(drop=True))
        samples.append({metric: after[metric] - before[metric] for metric in before})
    replicates = pd.DataFrame(samples, columns=list(point_model))

    rows = []
    for metric in point_model:
        values = replicates[metric].to_numpy(dtype=float)
        valid = values[~np.isnan(values)]
        if valid.size:
            low, high = np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        else:
            low, high = float("nan"), float("nan")
        rows.append({"metric": metric, "value_model": point_model[metric],
                     "value_paired_model": point_paired[metric],
                     "difference": point_paired[metric] - point_model[metric],
                     "ci_low": float(low), "ci_high": float(high),
                     "bootstrap_samples": int(valid.size)})
    return pd.DataFrame(rows)


def write_paired_outputs(out_path, table, model_path, paired_model_path, reference_path,
                         n_contracts, n_bootstrap, seed):
    """Write the paired difference table to out_path, provenance on every row."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = table.copy()
    table["n_contracts"] = n_contracts
    table["n_bootstrap"] = n_bootstrap
    table["seed"] = seed
    table["model_path"] = str(model_path)
    table["paired_model_path"] = str(paired_model_path)
    table["reference_path"] = str(reference_path)
    table.to_csv(out_path, index=False)
    return out_path


def format_paired(table):
    """Right-aligned text table of the paired differences, nan shown as a dash."""
    def cell(value):
        return "-" if pd.isna(value) else f"{value:+.3f}"

    width = max(6, max(len(m) for m in table["metric"]))
    header = (f"{'metric':<{width}}  {'model':>7}  {'paired':>7}  "
              f"{'diff':>7}  {'ci_low':>7}  {'ci_high':>7}")
    lines = [header, "-" * len(header)]
    for _, row in table.iterrows():
        plain = "-" if pd.isna(row["value_model"]) else f"{row['value_model']:.3f}"
        other = "-" if pd.isna(row["value_paired_model"]) else f"{row['value_paired_model']:.3f}"
        lines.append(f"{row['metric']:<{width}}  {plain:>7}  {other:>7}  "
                     f"{cell(row['difference']):>7}  {cell(row['ci_low']):>7}  "
                     f"{cell(row['ci_high']):>7}")
    return "\n".join(lines)


OUTPUT_FILES = ("ranking_validation.csv", "bucket_confusion.csv", "per_bucket_metrics.csv")


def write_outputs(out_dir, metrics, confusion, per_bucket, model_path, reference_path,
                  n_contracts, n_bootstrap, seed):
    """Write the three CSVs into out_dir. Returns the paths written, in order.

    ranking_validation.csv repeats the provenance on every row so one row is
    enough to tell which comparison and which bootstrap settings produced it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = metrics.copy()
    table["n_contracts"] = n_contracts
    table["n_bootstrap"] = n_bootstrap
    table["seed"] = seed
    table["model_path"] = str(model_path)
    table["reference_path"] = str(reference_path)

    paths = [out_dir / name for name in OUTPUT_FILES]
    table.to_csv(paths[0], index=False)
    confusion.to_csv(paths[1])
    per_bucket.to_csv(paths[2], index=False)
    return paths


def format_metrics(table):
    """Right-aligned text table, with nan shown as a dash."""
    def cell(value):
        return "-" if pd.isna(value) else f"{value:.3f}"

    widths = {"metric": max(6, max(len(m) for m in table["metric"]))}
    lines = [f"{'metric':<{widths['metric']}}  {'value':>7}  {'ci_low':>7}  {'ci_high':>7}"]
    lines.append("-" * len(lines[0]))
    for _, row in table.iterrows():
        lines.append(f"{row['metric']:<{widths['metric']}}  {cell(row['value']):>7}  "
                     f"{cell(row['ci_low']):>7}  {cell(row['ci_high']):>7}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Compare a contract risk ranking against a reference ranking.")
    parser.add_argument("--model", required=True,
                        help="contract_scores.csv for the ranking under test")
    parser.add_argument("--reference", required=True,
                        help="contract_scores.csv for the reference ranking")
    parser.add_argument("--paired-model",
                        help="a second contract_scores.csv to score against the same "
                             "reference, with paired-bootstrap intervals on every "
                             "metric difference (paired model minus --model)")
    parser.add_argument("--out-dir",
                        help=f"write {', '.join(OUTPUT_FILES)} into this folder")
    parser.add_argument("--paired-out",
                        help="write the --paired-model difference table to this CSV")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help=f"bootstrap resamples (default {DEFAULT_BOOTSTRAP}; 0 to skip)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"bootstrap seed (default {DEFAULT_SEED})")
    args = parser.parse_args()
    if args.paired_out and not args.paired_model:
        parser.error("--paired-out needs --paired-model")

    model = load_scores(args.model)
    reference = load_scores(args.reference)
    metrics, confusion, per_bucket = validate(
        model, reference, n_boot=args.bootstrap, seed=args.seed)
    shared = int(confusion.to_numpy().sum())

    print(f"Model:     {args.model} ({len(model)} contracts)")
    print(f"Reference: {args.reference} ({len(reference)} contracts)")
    print(f"Compared on {shared} shared contracts", end="")
    if len(model) != shared or len(reference) != shared:
        print(f" (dropped {len(model) - shared} model-only, "
              f"{len(reference) - shared} reference-only)", end="")
    print()
    if args.bootstrap:
        print(f"95% percentile CIs from {args.bootstrap} contract resamples, seed {args.seed}")
    else:
        print("Bootstrap skipped (--bootstrap 0): point estimates only")

    print("\nMetrics:")
    print(format_metrics(metrics))
    print("\nConfusion matrix (rows = reference, cols = model):")
    print(confusion.to_string())
    print("\nPer bucket:")
    print(per_bucket.to_string(index=False))

    if args.out_dir:
        paths = write_outputs(args.out_dir, metrics, confusion, per_bucket,
                              model_path=args.model, reference_path=args.reference,
                              n_contracts=shared, n_bootstrap=args.bootstrap,
                              seed=args.seed)
        print(f"\nWrote {len(paths)} files to {Path(args.out_dir)}:")
        for path in paths:
            print(f"  {path.name}")

    if args.paired_model:
        paired_model = load_scores(args.paired_model)
        left, _ = align_against_reference(model, paired_model, reference)
        paired = paired_differences(model, paired_model, reference,
                                    n_boot=args.bootstrap, seed=args.seed)
        print(f"\nPaired against the same reference on {len(left)} shared contracts")
        print(f"  model:        {args.model}")
        print(f"  paired model: {args.paired_model} ({len(paired_model)} contracts)")
        print("Difference is the paired model minus --model; an interval covering 0 "
              "means\nthis test set cannot separate the two rankings.\n")
        print(format_paired(paired))
        if args.paired_out:
            out = write_paired_outputs(
                args.paired_out, paired, model_path=args.model,
                paired_model_path=args.paired_model, reference_path=args.reference,
                n_contracts=len(left), n_bootstrap=args.bootstrap, seed=args.seed)
            print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
