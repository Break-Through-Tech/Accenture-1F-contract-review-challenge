import unittest

import numpy as np

from training.evaluate import average_precision_by_category, contract_level, macro


class AveragePrecisionTests(unittest.TestCase):
    def test_ap_uses_probability_ranking_and_ignores_masked_rows(self):
        # Unmasked order is positive, negative, positive: AP = (1 + 2/3) / 2.
        result = average_precision_by_category(
            np.array([[0.4], [0.2], [0.3], [0.9]]),
            np.array([[1], [1], [0], [0]]),
            np.array([[1], [1], [1], [0]]),
            ["Clause"],
        ).iloc[0]

        self.assertEqual(result["support"], 2)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)

    def test_macro_ap_excludes_categories_without_evaluable_positives(self):
        scores = average_precision_by_category(
            np.array([[0.9, 0.2, 0.4, 0.8], [0.1, 0.8, 0.6, 0.2]]),
            np.array([[1, 1, 0, 1], [0, 0, 0, 0]]),
            np.array([[1, 1, 1, 0], [1, 1, 1, 0]]),
            ["Strong", "Weak", "Absent", "Masked"],
        )

        self.assertEqual(scores["support"].tolist(), [1, 1, 0, 0])
        self.assertTrue(scores.loc[2:, "average_precision"].isna().all())
        self.assertEqual(macro(scores, metric="average_precision"), 0.75)
        self.assertEqual(macro(scores, ["weak", "Absent"], metric="average_precision"), 0.5)
        self.assertTrue(np.isnan(macro(scores, ["Absent"], metric="average_precision")))

    def test_contract_ap_uses_max_chunk_score_and_partial_overlap_labels(self):
        aggregated = contract_level(
            np.array([[0.1], [0.8], [0.7]]),
            np.array([[0], [0], [0]]),
            np.array([[1], [0], [1]]),
            ["A", "A", "B"],
        )
        result = average_precision_by_category(*aggregated, ["Clause"]).iloc[0]

        self.assertEqual(result["support"], 1)
        self.assertEqual(result["average_precision"], 1.0)
