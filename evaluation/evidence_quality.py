"""Measure verified quote overlap with expert-annotated CUAD spans."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd

from evaluation.evidence_validation import validate_quotes
from risk.score_contracts import get_category, norm

SPAN_METRICS = ("iou", "span_f1", "quote_precision", "annotation_recall")


def source_annotations(path):
    sources = {}
    annotations = defaultdict(set)
    for contract in json.loads(path.read_text())["data"]:
        title = contract["title"]
        for paragraph_index, paragraph in enumerate(contract["paragraphs"]):
            original = paragraph["context"]
            sources[title, paragraph_index] = original
            for question in paragraph["qas"]:
                category = norm(get_category(question))
                for answer in question["answers"]:
                    start = answer["answer_start"]
                    text = answer["text"]
                    end = start + len(text)
                    if not (0 <= start < end <= len(original) and original[start:end] == text):
                        raise ValueError(f"Invalid CUAD reference span for {title}, {category}")
                    annotations[title, category].add((paragraph_index, start, end))
    return sources, annotations


def span_overlap(quote, reference):
    quote_paragraph, quote_start, quote_end = quote
    ref_paragraph, ref_start, ref_end = reference
    intersection = (
        max(0, min(quote_end, ref_end) - max(quote_start, ref_start))
        if quote_paragraph == ref_paragraph else 0
    )
    quote_length, ref_length = quote_end - quote_start, ref_end - ref_start
    return {
        "iou": intersection / (quote_length + ref_length - intersection),
        "span_f1": 2 * intersection / (quote_length + ref_length),
        "quote_precision": intersection / quote_length,
        "annotation_recall": intersection / ref_length,
    }


def compare_quotes(register, annotations):
    matches = []
    grounded = register[register.evidence_status.eq("Grounded")]
    for row in grounded.itertuples(index=False):
        reference = annotations.get((row.contract_title, norm(row.category)))
        quote = tuple(map(int, (row.evidence_paragraph_index, row.evidence_start_char, row.evidence_end_char)))
        best = {}
        if reference:
            best = max(
                (span_overlap(quote, span) for span in sorted(reference)),
                key=lambda overlap: overlap["iou"],
            )
        matches.append({
            "category": row.category,
            "grounded_before": row.grounded_before,
            "has_annotation": bool(reference),
            "any_overlap": best.get("iou", 0) > 0,
            "exact_span_match": best.get("iou") == 1,
            **best,
        })
    columns = ("category", "grounded_before", "has_annotation", "any_overlap", "exact_span_match")
    return pd.DataFrame(matches, columns=[*columns, *SPAN_METRICS]).astype(
        {column: bool for column in columns[1:]},
    )


def summarize(quotes):
    return {
        "verified_offsets": len(quotes),
        "quotes_with_same_category_annotation": int(quotes.has_annotation.sum()),
        "quotes_with_overlap": int(quotes.any_overlap.sum()),
        "quotes_with_exact_span_match": int(quotes.exact_span_match.sum()),
        **{f"mean_{col}": quotes[col].mean() for col in SPAN_METRICS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuad", type=Path, default=Path("data/cuad/test.json"))
    args = parser.parse_args()

    register = pd.read_csv(args.register, keep_default_na=False)
    for field in ("evidence_paragraph_index", "evidence_start_char", "evidence_end_char"):
        register[field] = pd.to_numeric(register[field])
    sources, annotations = source_annotations(args.cuad)
    validate_quotes(register, sources)
    matches = compare_quotes(register, annotations)
    rows = [
        {"scope": "Prior grounded quotes", **summarize(matches[matches.grounded_before])},
        {"scope": "New grounded quotes", **summarize(matches[~matches.grounded_before])},
        {"scope": "All final grounded quotes", **summarize(matches)},
    ]
    for category in pd.read_csv("evaluation/risk_categories.csv").category.sort_values():
        rows.append({"scope": category, **summarize(matches[matches.category.eq(category)])})
    with args.out.open("x") as output:
        pd.DataFrame(rows).to_csv(output, index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
