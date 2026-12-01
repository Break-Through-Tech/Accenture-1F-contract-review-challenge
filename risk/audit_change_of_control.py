#!/usr/bin/env python3
"""Issue #25: audit Change Of Control detections and test the keyword backstop.

For each run, scores validation and test contracts with risk/risk_rules.json and
writes, in --out:

  coc_sources_<run>.csv     one row per contract that is detected or annotated:
                            how the detection arose (model + evidence match,
                            downweighted model detection, keyword backstop, or
                            not detected), CUAD truth, confidences, evidence text
  coc_source_summary.csv    the same, counted by run, split, source and truth
  coc_backstop_candidate.csv  current rules vs the same rules without the keyword
                            backstop: Change Of Control precision/recall, rank
                            correlation, bucket agreement and bucket changes
                            against the CUAD-derived reference

The candidate is judged on validation and checked once on test, using the same
metrics as risk/calibrate_risk.py. Bucket cutoffs come from the training gold
scores, as in score_contracts.py.

Usage:
    python -m risk.audit_change_of_control \
        --run training/outputs/sqrt_weighted training/outputs/jasmin_epoch5
"""

import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from risk.calibrate_risk import score_metrics
from risk.score_contracts import assign_buckets, cutoffs, load_gold, load_model, norm, score_all

REPO_ROOT = Path(__file__).resolve().parents[1]
CATEGORY = "Change Of Control"


def thresholds_for(run):
    run = Path(run)
    for path in [run / f"thresholds_{run.name}.csv",
                 REPO_ROOT / f"training/outputs/evaluation/thresholds_{run.name}.csv"]:
        if path.exists():
            return path
    raise FileNotFoundError(f"No thresholds_{run.name}.csv in {run} or training/outputs/evaluation/")


def without_backstop(model):
    model = copy.deepcopy(model)
    for found in model.values():
        if found.get(CATEGORY, {}).get("source") == "keyword backstop":
            del found[CATEGORY]
    return model


def source_rows(run_name, split, model, gold):
    rows = []
    for title, found in model.items():
        entry = found.get(CATEGORY)
        truth = any(norm(c) == norm(CATEGORY) for c in gold[title])
        if entry is None and not truth:
            continue
        rows.append({
            "run": run_name, "split": split, "contract_title": title, "annotated": truth,
            "source": entry["source"] if entry else "not detected",
            "model_confidence": round(entry["model_confidence"], 3) if entry else None,
            "scoring_confidence": round(entry["confidence"], 3) if entry else None,
            "evidence": entry["evidence"] if entry else "",
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="run directories with predictions_{val,test}.npz")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "training/data"))
    ap.add_argument("--out", default=str(REPO_ROOT / "risk/outputs/coc_audit"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rubric = pd.read_csv(REPO_ROOT / "evaluation/risk_categories.csv")
    levels = {norm(c): (lvl, c) for c, lvl in zip(rubric["category"], rubric["initial_risk"])}
    rules = json.loads((REPO_ROOT / "risk/risk_rules.json").read_text(encoding="utf-8"))
    train_gold = load_gold(REPO_ROOT / "data/cuad/train_separate_questions.json")
    test_gold = load_gold(REPO_ROOT / "data/cuad/test.json")
    train_scores, _ = score_all(train_gold, levels, rules)
    cuts = cutoffs(train_scores["score"], rules)

    sources, candidates = [], []
    for run in map(Path, args.run):
        thresholds = thresholds_for(run)
        for split, gold_all, chunks in [("val", train_gold, "train_chunks.csv"),
                                        ("test", test_gold, "test_chunks.csv")]:
            model = load_model(run, thresholds, Path(args.data_dir) / chunks, "tuned",
                               rules["evidence_rules"], split=split)
            gold = {title: gold_all[title] for title in model}
            sources += source_rows(run.name, split, model, gold)

            gold_df, _ = score_all(gold, levels, rules)
            gold_df["risk_bucket"] = assign_buckets(gold_df, cuts, rules)
            current = score_metrics(model, gold, levels, rules, cuts, gold_df=gold_df)
            for name, variant in [("current rules", model), ("no keyword backstop", without_backstop(model))]:
                metrics = score_metrics(variant, gold, levels, rules, cuts, gold_df=gold_df,
                                        baseline_buckets=current["buckets"])
                metrics.pop("buckets")
                metrics.pop("selection_score")
                candidates.append({"run": run.name, "split": split, "candidate": name, **metrics})
            print(f"{run.name} {split}: scored {len(model)} contracts")

    sources_df = pd.DataFrame(sources)
    for run_name, df in sources_df.groupby("run"):
        df.to_csv(out / f"coc_sources_{run_name}.csv", index=False)
    summary = (sources_df.groupby(["run", "split", "source", "annotated"]).size()
               .unstack("annotated", fill_value=0)
               .rename(columns={True: "annotated", False: "not_annotated"}).reset_index())
    summary.to_csv(out / "coc_source_summary.csv", index=False)
    candidates_df = pd.DataFrame(candidates)
    candidates_df.to_csv(out / "coc_backstop_candidate.csv", index=False)

    print(summary.to_string(index=False))
    print()
    print(candidates_df.to_string(index=False))
    print(f"\nWrote audit to {out}")


if __name__ == "__main__":
    main()
