"""Compare the final quote localization with the published audit baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.trustworthiness import coverage_table
from risk.score_contracts import UNGROUNDED_EVIDENCE, load_gold, load_model, norm, run


def validate_quotes(register, sources):
    for row in register.itertuples(index=False):
        if row.evidence_status == "Needs Manual Review" and row.evidence == "":
            continue
        if row.evidence_status != "Grounded" or not row.evidence:
            raise ValueError(f"Unexpected quote status for {row.contract_title}, {row.category}")
        original = sources[row.contract_title, int(row.evidence_paragraph_index)]
        start, end = row.evidence_start_char, row.evidence_end_char
        if not (0 <= start < end <= len(original) and start == int(start) and end == int(end)
                and original[int(start):int(end)] == row.evidence):
            raise ValueError(f"Invalid quote offsets for {row.contract_title}, {row.category}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rubric = pd.read_csv("evaluation/risk_categories.csv")
    levels = {norm(category): (level, category) for category, level in zip(rubric.category, rubric.initial_risk)}
    rules = json.loads(Path("risk/risk_rules.json").read_text())
    sources = {}
    load_gold("data/cuad/test.json", sources)
    train = load_gold("data/cuad/train_separate_questions.json")

    def evaluate(additional_localization):
        contracts = load_model(
            args.run, args.thresholds, Path("training/data/test_chunks.csv"), "tuned",
            rules["evidence_rules"], source_texts=sources, additional_localization=additional_localization,
        )
        return run(contracts, train, levels, rules)

    scores_before, before, cuts_before = evaluate(False)
    scores_after, after, cuts_after = evaluate(True)
    pd.testing.assert_frame_equal(scores_before, scores_after, check_exact=True)
    pd.testing.assert_frame_equal(
        before.drop(columns=list(UNGROUNDED_EVIDENCE)), after.drop(columns=list(UNGROUNDED_EVIDENCE)),
        check_exact=True,
    )
    if cuts_before != cuts_after:
        raise ValueError("Risk cutoffs changed during grounding")
    validate_quotes(after, sources)
    after["grounded_before"] = before.evidence_status.eq("Grounded")
    after["grounded_after"] = after.evidence_status.eq("Grounded")
    pd.testing.assert_frame_equal(
        before.loc[after.grounded_before], after.loc[after.grounded_before, before.columns],
    )

    args.out.mkdir(parents=True)
    with np.load(args.run / "predictions_test.npz") as data:
        categories = [levels.get(norm(name), (None, name))[1] for name in data["categories"]]
    coverage_table(after, rubric.category, categories).to_csv(
        args.out / "coverage.csv", float_format="%.8f",
    )
    for column in ("evidence_paragraph_index", "evidence_start_char", "evidence_end_char",
                   "candidate_start_char", "candidate_end_char"):
        after[column] = after[column].astype("Int64")
    after.to_csv(args.out / "evidence_register.csv", index=False)


if __name__ == "__main__":
    main()
