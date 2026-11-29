import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from inference.infer_contract import chunk_contract, detect_clauses, get_or_compute_cutoffs, infer_contract, score_and_bucket
from risk.score_contracts import assign_buckets, norm, score_all


class FakeTokenizer:
    """A minimal stand-in for a HF fast tokenizer: one token per whitespace-
    separated word, offsets mapped back to character spans. Just enough for
    paragraph_token_chunks()'s tok_offsets()/token_count() calls - no real
    model or downloaded tokenizer needed to test chunking."""

    is_fast = True
    _WORD_RE = re.compile(r"\S+")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, truncation=False, **kwargs):
        spans = [(m.start(), m.end()) for m in self._WORD_RE.finditer(text)]
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


class ChunkContractTests(unittest.TestCase):
    def test_chunks_cover_raw_text_with_no_gaps(self):
        text = (
            "Alpha bravo charlie delta echo foxtrot golf hotel.\n\n"
            "India juliet kilo lima mike november oscar papa."
        )
        chunks = chunk_contract(text, FakeTokenizer(), max_tokens=4, overlap=1)
        total_tokens = len(FakeTokenizer()(text)["input_ids"])

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["start_char"], 0)
        self.assertEqual(chunks[-1]["end_char"], len(text))
        # Coverage guarantee is in token space, like prepare_dataset.py's
        # check_chunks(): no gap between one chunk's last token and the next
        # chunk's first token (a 1-char whitespace gap in char space is
        # expected and fine - whitespace isn't itself a token).
        token_starts = [c["token_start"] for c in chunks]
        token_ends = [c["token_end"] for c in chunks]
        self.assertEqual(token_starts[0], 0)
        self.assertEqual(token_ends[-1], total_tokens)
        for i in range(1, len(chunks)):
            self.assertLessEqual(token_starts[i], token_ends[i - 1], "chunks must not leave a token gap")

    def test_single_short_paragraph_is_one_chunk(self):
        text = "Short agreement text that fits in one chunk."
        chunks = chunk_contract(text, FakeTokenizer(), max_tokens=100, overlap=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], text)


class DetectClausesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rules_path = Path(__file__).parents[1] / "risk" / "risk_rules.json"
        cls.evidence_rules = json.loads(rules_path.read_text(encoding="utf-8"))["evidence_rules"]

    def detect(self, categories, probs, texts, **source):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        thresholds_csv = Path(temp_dir.name) / "thresholds.csv"
        pd.DataFrame({"category": categories, "level": ["contract"] * len(categories),
                      "threshold": [0.5] * len(categories)}).to_csv(thresholds_csv, index=False)
        return detect_clauses("sample-contract", categories, probs, texts, thresholds_csv, self.evidence_rules, **source)

    def test_below_threshold_category_is_not_detected(self):
        found = self.detect(["Anti-Assignment"], [[0.2]], ["No party may assign this agreement."])
        self.assertNotIn("Anti-Assignment", found)

    def test_above_threshold_without_evidence_rule_is_detected_as_is(self):
        found = self.detect(["Anti-Assignment"], [[0.8]], ["No party may assign this agreement without consent."])
        entry = found["Anti-Assignment"]
        self.assertEqual(entry["source"], "model")
        self.assertEqual(entry["confidence"], 0.8)

    def test_evidence_rule_missing_downweights_confidence(self):
        found = self.detect(
            ["Termination For Convenience"], [[0.8]],
            ["Either party may terminate for material breach."],
        )
        entry = found["Termination For Convenience"]
        self.assertEqual(entry["source"], "model, evidence rule missing (downweighted)")
        self.assertEqual(entry["confidence"], 0.2)

    def test_evidence_rule_matched_keeps_confidence(self):
        found = self.detect(
            ["Termination For Convenience"], [[0.8]],
            ["Either party may terminate this agreement at any time."],
        )
        entry = found["Termination For Convenience"]
        self.assertEqual(entry["source"], "model, evidence rule matched")
        self.assertEqual(entry["confidence"], 0.8)

    def test_localization_can_verify_another_qualifying_chunk_without_changing_detection(self):
        highest = "Reports are issued quarterly."
        supporting = "This agreement may not be assigned without prior written consent."
        original = highest + "\n\n" + supporting
        chunks = [{"start_char": 0, "end_char": len(highest)},
                  {"start_char": len(highest) + 2, "end_char": len(original)}]
        inputs = (["Anti-Assignment"], [[0.9], [0.7]], [highest, supporting])
        before = self.detect(*inputs)["Anti-Assignment"]
        after = self.detect(*inputs, original_text=original, chunks=chunks)["Anti-Assignment"]
        grounding = after.pop("grounding")

        self.assertEqual(before, after)
        self.assertEqual(grounding["evidence_status"], "Grounded")
        self.assertEqual(grounding["evidence"], supporting)
        self.assertEqual(original[grounding["evidence_start_char"]:grounding["evidence_end_char"]], supporting)

    def test_localization_ignores_a_cue_in_a_below_threshold_chunk(self):
        highest = "The agreement was signed on Monday."
        supporting = "This agreement may not be assigned without prior written consent."
        original = highest + "\n\n" + supporting
        chunks = [{"start_char": 0, "end_char": len(highest)},
                  {"start_char": len(highest) + 2, "end_char": len(original)}]
        found = self.detect(["Anti-Assignment"], [[0.9], [0.3]], [highest, supporting],
                            original_text=original, chunks=chunks)
        grounding = found["Anti-Assignment"]["grounding"]
        self.assertEqual(grounding["evidence_status"], "Needs Manual Review")
        self.assertEqual(grounding["evidence"], "")

    def test_existing_scoring_rule_can_ground_a_later_matching_chunk(self):
        first_match = "A merger is planned. The supplier may terminate."
        supporting = "Following a merger, the counterparty may terminate this agreement."
        original = first_match + "\n\n" + supporting
        chunks = [{"start_char": 0, "end_char": len(first_match)},
                  {"start_char": len(first_match) + 2, "end_char": len(original)}]
        inputs = (["Change Of Control"], [[0.9], [0.1]], [first_match, supporting])
        before = self.detect(*inputs)["Change Of Control"]
        after = self.detect(*inputs, original_text=original, chunks=chunks)["Change Of Control"]
        grounding = after.pop("grounding")

        self.assertEqual(before, after)
        self.assertEqual(grounding["evidence"], supporting)
        self.assertEqual(grounding["evidence_status"], "Grounded")


class EvidenceOutputTests(unittest.TestCase):
    def test_inference_json_keeps_exact_source_text_and_flags_ungrounded_prediction(self):
        root = Path(__file__).resolve().parents[1]
        categories = ["Termination For Convenience", "Anti-Assignment"]
        quote = "Either party may terminate\r\nthis agreement at any time."
        original = "Préface.\r\n\r\n" + quote + " The parties reserve other rights."
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "contract.txt"
            sample.write_bytes(original.encode("utf-8"))
            thresholds = Path(directory) / "thresholds.csv"
            pd.DataFrame({"category": categories, "level": "contract", "threshold": 0.5}).to_csv(
                thresholds, index=False,
            )
            with (
                patch("inference.infer_contract.load_categories", return_value=categories),
                patch("inference.infer_contract.load_classifier", return_value=(None, FakeTokenizer())),
                patch("inference.infer_contract.classify_chunks", return_value=np.array([[0.8, 0.9]])),
            ):
                result = infer_contract(
                    sample, "checkpoint", None, thresholds, root / "evaluation/risk_categories.csv",
                    root / "risk/risk_rules.json", (10.0, 16.0), model_id="registered-run",
                )
            saved = Path(directory) / "clauses.json"
            saved.write_text(json.dumps(result), encoding="utf-8")
            grounded, manual = json.loads(saved.read_text(encoding="utf-8"))["clauses"]

        self.assertEqual(grounded["evidence_status"], "Grounded")
        self.assertEqual(grounded["evidence"], quote)
        self.assertEqual(original[grounded["evidence_start_char"]:grounded["evidence_end_char"]], quote)
        self.assertEqual(grounded["model_confidence"], 0.8)
        self.assertEqual(grounded["model_id"], "registered-run")
        self.assertRegex(grounded["risk_rule_version"], "^sha256:[0-9a-f]{64}$")
        self.assertIn("Evidence rule matched", grounded["rule_reason"])
        self.assertEqual(manual["evidence_status"], "Needs Manual Review")
        self.assertEqual(manual["evidence"], "")
        self.assertIsNone(manual["evidence_start_char"])
        self.assertEqual(manual["points"], 0.9)


class ScoreAndBucketTests(unittest.TestCase):
    def setUp(self):
        self.levels = {
            norm("Cap On Liability"): ("Medium", "Cap On Liability"),
            norm("Uncapped Liability"): ("High", "Uncapped Liability"),
        }
        self.rules = {
            "level_weights": {"High": 3, "Medium": 1, "Low": 0.5},
            "missing_protections": [],
            "combinations": [],
            "severity_floor": {"min_confidence": 0.8, "floor_bucket": "Medium"},
        }
        self.cuts = (10.0, 16.0)

    def test_low_score_contract_is_low_bucket(self):
        found = {"Cap On Liability": {"confidence": 0.5, "evidence": "e", "source": "model"}}
        score, _, floor, _, bucket = score_and_bucket(found, self.levels, self.rules, self.cuts)
        self.assertLess(score, 10.0)
        self.assertFalse(floor)
        self.assertEqual(bucket, "Low")

    def test_high_confidence_high_risk_clause_floors_to_medium(self):
        found = {"Uncapped Liability": {"confidence": 0.9, "evidence": "e", "source": "model"}}
        score, _, floor, _, bucket = score_and_bucket(found, self.levels, self.rules, self.cuts)
        self.assertTrue(floor)
        self.assertEqual(bucket, "Medium")

    def test_score_above_high_cutoff_is_high_bucket(self):
        # 6 High-weighted clauses at full confidence: 6 * 3 = 18 >= the 16.0 high cutoff.
        found = {
            f"clause_{i}": {"confidence": 1.0, "evidence": "e", "source": "model"}
            for i in range(6)
        }
        levels = {f"clause_{i}": ("High", f"Clause {i}") for i in range(6)}
        score, _, _, _, bucket = score_and_bucket(found, levels, self.rules, self.cuts)
        self.assertGreaterEqual(score, 16.0)
        self.assertEqual(bucket, "High")


    def test_boundary_bucket_matches_batch_score_rounding(self):
        found = {"Cap On Liability": {"confidence": 0.9996, "evidence": "e", "source": "model"}}
        cuts = (1.0, 2.0)
        batch, _ = score_all({"example": found}, self.levels, self.rules)
        score, _, _, _, bucket = score_and_bucket(found, self.levels, self.rules, cuts)
        self.assertEqual(score, batch["score"].iloc[0])
        self.assertEqual(bucket, assign_buckets(batch, cuts, self.rules).iloc[0])
        self.assertEqual(bucket, "Medium")


class CutoffCachingTests(unittest.TestCase):
    def test_content_change_invalidates_cutoffs_at_the_same_path(self):
        repo = Path(__file__).resolve().parents[1]
        rubric = repo / "evaluation/risk_categories.csv"
        gold = repo / "data/cuad/train_separate_questions.json"
        rules = json.loads((repo / "risk/risk_rules.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rules.json"
            path.write_text(json.dumps(rules), encoding="utf-8")
            medium, high, info = get_or_compute_cutoffs({}, path, rubric, gold)
            manifest = {"stages": {"cutoffs": info}}
            self.assertEqual(get_or_compute_cutoffs(manifest, path, rubric, gold), (medium, high, None))

            rules["level_weights"]["High"] *= 2
            path.write_text(json.dumps(rules), encoding="utf-8")
            _, new_high, updated = get_or_compute_cutoffs(manifest, path, rubric, gold)
            self.assertGreater(new_high, high)
            self.assertNotEqual(updated["input_hashes"], info["input_hashes"])


if __name__ == "__main__":
    unittest.main()
