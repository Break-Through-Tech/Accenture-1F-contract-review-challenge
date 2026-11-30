import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from risk.score_contracts import ground_evidence, load_model, score_contract


class EvidenceRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rules_path = Path(__file__).parents[1] / "risk" / "risk_rules.json"
        cls.evidence_rules = json.loads(rules_path.read_text(encoding="utf-8"))["evidence_rules"]

    def load_predictions(self, categories, probabilities, texts, split="test", chunk_title="sample-contract",
                         *, original=None, offsets=None, additional_localization=True):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        np.savez(
            root / f"predictions_{split}.npz",
            categories=np.asarray(categories),
            probs=np.asarray(probabilities, dtype=float),
            contract_title=np.asarray(["sample-contract"] * len(texts)),
            chunk_index=np.arange(len(texts)),
        )
        chunks = pd.DataFrame({"chunk_text": texts, "contract_title": chunk_title})
        if offsets is not None:
            chunks["start_char"], chunks["end_char"] = zip(*offsets)
        chunks.to_csv(root / "chunks.csv", index=False)
        pd.DataFrame({"category": categories, "level": ["contract"] * len(categories),
                      "threshold": [0.5] * len(categories)}).to_csv(root / "thresholds.csv", index=False)
        return load_model(root, root / "thresholds.csv", root / "chunks.csv", "tuned",
                          self.evidence_rules, split=split,
                          source_texts={("sample-contract", 0): original} if original else None,
                          additional_localization=additional_localization)

    def test_new_cue_uses_verified_sentence_from_eligible_alternate_chunk(self):
        first = "General reporting applies."
        quote = "Buyer may\r\ninspect Supplier's books and records upon notice."
        original = first + "\r\n\r\n" + quote
        offsets = [(0, len(first)), (len(first) + 4, len(original))]
        kwargs = {"original": original, "offsets": offsets}
        args = (["Audit Rights"], [[0.95], [0.8]], [first, quote.replace("\r\n", "\n")])
        entry = self.load_predictions(*args, **kwargs)["sample-contract"]["Audit Rights"]
        prior = self.load_predictions(
            *args, **kwargs, additional_localization=False,
        )["sample-contract"]["Audit Rights"]

        self.assertEqual(prior["grounding"]["evidence_status"], "Needs Manual Review")
        span = entry.pop("grounding")
        prior.pop("grounding")
        self.assertEqual(entry, prior)
        self.assertEqual(span["evidence_status"], "Grounded")
        self.assertEqual(span["evidence_start_char"], offsets[1][0])
        self.assertEqual(span["evidence_end_char"], len(original))
        self.assertEqual(span["evidence"], quote)

    def test_new_cue_abstains_for_incomplete_unverified_or_ineligible_chunks(self):
        quote = "Buyer may inspect Supplier's books and records."
        original = "General reporting applies. " + quote
        start = len(original) - len(quote)
        cases = [
            (quote, "Without consent, " + quote, len("Without consent, "), 0.8),
            (quote[:-1], original, start, 0.8),
            (quote, original, start - 1, 0.8),
            (quote, original, start, 0.4),
            ("Buyer may not inspect Supplier's books and records.",
             "Buyer may not inspect Supplier's books and records.", 0, 0.8),
        ]
        for text, source, begin, probability in cases:
            with self.subTest(text=text, source=source, begin=begin, probability=probability):
                contracts = self.load_predictions(
                    ["Audit Rights"], [[0.9], [probability]], ["", text], original=source,
                    offsets=[(0, 0), (begin, begin + len(text))],
                )
                span = contracts["sample-contract"]["Audit Rights"]["grounding"]
                self.assertEqual(span["evidence_status"], "Needs Manual Review")
                self.assertEqual(span["evidence"], "")

    def test_mismatched_prediction_chunk_title_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "chunk titles do not align"):
            self.load_predictions(
                ["Change Of Control"], [[0.8]], ["Contract text."],
                chunk_title="different-contract",
            )

    def test_validation_predictions_can_be_loaded_separately(self):
        contracts = self.load_predictions(
            ["Change Of Control"], [[0.1]],
            ["Following a merger, the counterparty may terminate this agreement."],
            split="val",
        )

        self.assertEqual(contracts["sample-contract"]["Change Of Control"]["source"], "keyword backstop")

    def test_change_of_control_uses_matching_non_top_chunk_as_evidence(self):
        contracts = self.load_predictions(
            ["Change Of Control"], [[0.9], [0.4]],
            ["Ordinary termination language without a control event.",
             "Upon a change of control, the remaining advance shall be repaid."],
        )

        entry = contracts["sample-contract"]["Change Of Control"]
        self.assertEqual(entry["source"], "model, evidence rule matched")
        self.assertIn("change of control", entry["evidence"].lower())
        self.assertIn("contractual consequence", entry["rule_reason"])
        self.assertEqual(entry["confidence"], 0.9)

    def test_change_of_control_backstop_requires_trigger_and_consequence(self):
        contracts = self.load_predictions(
            ["Change Of Control"], [[0.1]],
            ["Following a merger, the counterparty may terminate this agreement."],
        )

        entry = contracts["sample-contract"]["Change Of Control"]
        self.assertEqual(entry["source"], "keyword backstop")
        self.assertEqual(entry["confidence"], 0.6)
        self.assertIn("Evidence backstop matched", entry["rule_reason"])
        self.assertEqual(entry["model_confidence"], 0.1)

    def test_rule_terms_in_separate_sentences_do_not_ground_a_quote(self):
        text = "A merger is planned. The supplier may terminate."
        pattern = self.evidence_rules[0]["pattern"]
        self.assertEqual(
            ground_evidence(text, 0, 0, len(text), text, pattern)["evidence_status"],
            "Needs Manual Review",
        )

    def test_mismatched_source_slice_does_not_publish_evidence(self):
        grounding = ground_evidence("Original quote.", 0, 0, 15, "Altered quote.", annotation=True)
        self.assertEqual(grounding["evidence_status"], "Needs Manual Review")
        self.assertEqual(grounding["evidence"], "")
        self.assertIsNone(grounding["candidate_start_char"])

    def test_change_of_control_detection_without_evidence_uses_calibrated_multiplier(self):
        contracts = self.load_predictions(
            ["Change Of Control"], [[0.8]],
            ["Either party may terminate for material breach."],
        )

        entry = contracts["sample-contract"]["Change Of Control"]
        self.assertEqual(entry["source"], "model, evidence rule missing (downweighted)")
        self.assertAlmostEqual(entry["confidence"], 0.08)

    def test_asset_assignment_exception_alone_does_not_trigger_change_of_control(self):
        contracts = self.load_predictions(
            ["Change Of Control"], [[0.1]],
            ["Assignment requires prior written consent, except to a person acquiring all or substantially all assets."],
        )

        self.assertNotIn("Change Of Control", contracts["sample-contract"])

    def test_category_specific_evidence_gates_downweight_unqualified_detections(self):
        examples = {
            "Termination For Convenience": "Either party may terminate for material breach.",
            "Notice Period To Terminate Renewal": "The agreement renews automatically after written notice.",
            "Post-Termination Services": "Services are provided until the termination date.",
            "Uncapped Liability": "Liability is subject to the cap set out in Section 8.",
        }
        for category, text in examples.items():
            with self.subTest(category=category):
                contracts = self.load_predictions([category], [[0.8]], [text])
                entry = contracts["sample-contract"][category]
                self.assertEqual(entry["source"], "model, evidence rule missing (downweighted)")
                self.assertEqual(entry["confidence"], 0.2)
                self.assertIn("Evidence rule not found", entry["rule_reason"])

    def test_category_specific_evidence_rules_retain_qualifying_chunks(self):
        examples = {
            "Termination For Convenience": "Either party may terminate this agreement at any time.",
            "Notice Period To Terminate Renewal": "Either party may terminate renewal by giving 60 days' notice.",
            "Post-Termination Services": "Following termination, supplier will continue to provide transition support.",
            "Uncapped Liability": "Liability for indemnification is without limitation.",
        }
        for category, text in examples.items():
            with self.subTest(category=category):
                contracts = self.load_predictions([category], [[0.8]], [text])
                entry = contracts["sample-contract"][category]
                self.assertEqual(entry["source"], "model, evidence rule matched")
                self.assertEqual(entry["confidence"], 0.8)
                self.assertIn("Evidence rule matched", entry["rule_reason"])
                self.assertEqual(entry["evidence"], text)

    def test_anti_assignment_remains_unmodified(self):
        contracts = self.load_predictions(
            ["Anti-Assignment"], [[0.8]], ["No party may assign this agreement without consent."],
        )

        entry = contracts["sample-contract"]["Anti-Assignment"]
        self.assertEqual(entry["source"], "model")
        self.assertNotIn("rule_reason", entry)
        self.assertEqual(entry["confidence"], 0.8)

    def test_gold_style_scoring_keeps_category_weight_and_confidence(self):
        found = {
            "Change Of Control": {
                "confidence": 1.0,
                "evidence": "Annotation evidence",
                "source": "annotation",
            }
        }
        levels = {"changeofcontrol": ("High", "Change Of Control")}
        rules = {
            "level_weights": {"High": 3, "Medium": 1, "Low": 0.5},
            "missing_protections": [],
            "combinations": [],
            "severity_floor": {"min_confidence": 0.8},
        }

        score, reasons, floor, register = score_contract(found, levels, rules)
        self.assertEqual(score, 3.0)
        self.assertEqual(reasons[0][1], 3.0)
        self.assertTrue(floor)
        self.assertEqual(register[0]["rule_reason"], "")


if __name__ == "__main__":
    unittest.main()
