import unittest

import numpy as np
import pandas as pd

from evaluation.trustworthiness import calibration_metrics, coverage_table, reliability_bins, risk_ranking


class TrustworthinessTests(unittest.TestCase):
    def test_brier_and_weighted_ece_with_endpoint(self):
        y = np.array([0, 1, 1])
        p = np.array([0.1, 0.3, 1.0])

        bins = reliability_bins(y, p, n_bins=2)
        self.assertEqual(bins["count"].tolist(), [2, 1])
        self.assertEqual(bins["positive_fraction"].tolist(), [0.5, 1.0])
        metrics = calibration_metrics(y, p)
        self.assertAlmostEqual(metrics["brier"], 1 / 6)
        self.assertAlmostEqual(metrics["ece"], (0.1 + 0.7) / 3)

    def test_ranked_capture_and_high_bucket_recall_are_different(self):
        model = pd.DataFrame({
            "contract_title": ["C", "B", "A", "D", "E"],
            "score": [3, 4, 5, 2, 1],
            "risk_bucket": ["Low", "Medium", "High", "Low", "Low"],
        })
        gold = pd.DataFrame({
            "contract_title": ["E", "A", "B", "C", "D"],
            "score": [1, 5, 3, 4, 2],
            "risk_bucket": ["Low", "High", "Medium", "High", "Low"],
        })

        ordered, confusion, metrics = risk_ranking(model, gold)

        self.assertEqual(ordered.index.tolist(), ["A", "B", "C", "D", "E"])
        self.assertEqual(confusion.loc["High", "Low"], 1)
        self.assertAlmostEqual(metrics["bucket_agreement"], 0.8)
        self.assertAlmostEqual(metrics["spearman"], 0.9)
        self.assertEqual(metrics["gold_high_recall"], 0.5)
        self.assertEqual(metrics["contracts_to_capture_80_percent"], 3)
        self.assertEqual([item["gold_high_capture"] for item in metrics["top_capture"]], [0.5, 0.5, 0.5])

    def test_coverage_keeps_zero_detection_risk_categories(self):
        register = pd.DataFrame({"category": ["A", "A", "B"], "grounded_before": [True, False, False],
                                 "grounded_after": [True, True, False]})
        result = coverage_table(register, ["A", "C"])

        self.assertEqual(result.loc["All detections", "grounded_after"], 2)
        self.assertEqual(result.loc["19 risk categories", "coverage_before"], 0.5)
        self.assertEqual(result.loc["19 risk categories", "coverage_after"], 1)
        self.assertTrue(np.isnan(result.loc["C", "coverage_after"]))
