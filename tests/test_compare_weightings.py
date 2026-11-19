import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from risk.compare_weightings import (
    DEFAULT_NAME,
    VARIANT_DIR,
    changed_buckets,
    compare,
    deep_merge,
    load_variants,
    pivot_summary,
    within_default_ci,
)
from risk.score_contracts import cutoffs, run, score_all

BASE_RULES = {
    "level_weights": {"High": 3, "Medium": 1, "Low": 0.5},
    "severity_floor": {"min_confidence": 0.8, "floor_bucket": "Medium"},
    "missing_protections": [
        {"name": "No cap on liability", "missing": "Cap On Liability", "points": 2}],
    "combinations": [
        {"name": "Exclusive and committed", "all_of": ["Exclusivity", "Minimum Commitment"],
         "points": 1}],
    "buckets": {"high_top_pct": 20, "medium_next_pct": 30},
    "evidence_rules": [],
}

LEVELS = {
    "exclusivity": ("High", "Exclusivity"),
    "noncompete": ("High", "Non-Compete"),
    "minimumcommitment": ("Medium", "Minimum Commitment"),
    "caponliability": ("Medium", "Cap On Liability"),
    "auditrights": ("Medium", "Audit Rights"),
}


def found(**categories):
    """Build a detection dict: found(Exclusivity=0.9) -> one clause at confidence 0.9."""
    return {name.replace("_", " "): {"confidence": conf, "evidence": f"{name} text",
                                     "source": "model"}
            for name, conf in categories.items()}


def synthetic_contracts(n, prefix="c"):
    """n contracts with steadily more clauses, so the scores spread out."""
    contracts = {}
    for i in range(n):
        detections = {}
        if i % 2 == 0:
            detections.update(found(Exclusivity=0.9))
        if i % 3 == 0:
            detections.update(found(Non_Compete=0.85))
        if i % 2 == 1:
            detections.update(found(Minimum_Commitment=0.7))
        if i % 4 == 0:
            detections.update(found(Cap_On_Liability=0.8))
        if i % 5 == 0:
            detections.update(found(Audit_Rights=0.6))
        contracts[f"{prefix}-{i:03d}"] = detections
    return contracts


class DeepMergeTests(unittest.TestCase):
    def test_nested_dicts_merge_without_dropping_siblings(self):
        merged = deep_merge(BASE_RULES, {"level_weights": {"High": 2}})
        self.assertEqual(merged["level_weights"], {"High": 2, "Medium": 1, "Low": 0.5})

    def test_lists_replace_wholesale(self):
        merged = deep_merge(BASE_RULES, {"missing_protections": []})
        self.assertEqual(merged["missing_protections"], [])
        self.assertEqual(len(merged["combinations"]), 1)

    def test_base_is_not_mutated(self):
        deep_merge(BASE_RULES, {"level_weights": {"High": 99}, "combinations": []})
        self.assertEqual(BASE_RULES["level_weights"]["High"], 3)
        self.assertEqual(len(BASE_RULES["combinations"]), 1)

    def test_new_keys_are_added(self):
        merged = deep_merge(BASE_RULES, {"severity_floor": {"floor_bucket": "Low"}})
        self.assertEqual(merged["severity_floor"],
                         {"min_confidence": 0.8, "floor_bucket": "Low"})


class LoadVariantsTests(unittest.TestCase):
    def write_variant(self, spec):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "variant.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def test_default_is_always_first_and_unmodified(self):
        path = self.write_variant({"name": "High 2", "override": {"level_weights": {"High": 2}}})
        variants = load_variants([path], BASE_RULES)
        self.assertEqual(variants[0][0], DEFAULT_NAME)
        self.assertEqual(variants[0][2]["level_weights"]["High"], 3)
        self.assertEqual(variants[1][0], "High 2")
        self.assertEqual(variants[1][2]["level_weights"]["High"], 2)

    def test_missing_override_key_is_rejected(self):
        path = self.write_variant({"name": "broken"})
        with self.assertRaisesRegex(ValueError, "no 'override' key"):
            load_variants([path], BASE_RULES)

    def test_reserved_default_name_is_rejected(self):
        path = self.write_variant({"name": DEFAULT_NAME, "override": {}})
        with self.assertRaisesRegex(ValueError, "reserved name"):
            load_variants([path], BASE_RULES)

    def test_name_falls_back_to_the_filename(self):
        path = self.write_variant({"override": {"combinations": []}})
        self.assertEqual(load_variants([path], BASE_RULES)[1][0], "variant")

    def test_committed_variant_files_all_load(self):
        paths = sorted(VARIANT_DIR.glob("*.json"))
        self.assertGreaterEqual(len(paths), 8)
        variants = load_variants(paths, BASE_RULES)
        self.assertEqual(len(variants), len(paths) + 1)
        names = [name for name, _, _ in variants]
        self.assertEqual(len(set(names)), len(names))
        for _, about, rules in variants:
            self.assertIn("level_weights", rules)

    def test_no_severity_floor_variant_makes_the_floor_a_no_op(self):
        path = VARIANT_DIR / "no_severity_floor.json"
        _, _, rules = load_variants([path], BASE_RULES)[1]
        # Flooring to Low is np.maximum(idx, 0), which never raises a bucket.
        self.assertEqual(rules["severity_floor"]["floor_bucket"], "Low")


class RunWithFixedCutoffsTests(unittest.TestCase):
    """The one edit to score_contracts.run(): an optional precomputed cutoff pair."""

    def setUp(self):
        self.contracts = synthetic_contracts(24)
        self.train = synthetic_contracts(40, prefix="t")

    def test_omitting_cuts_reproduces_the_original_behaviour(self):
        train_df, _ = score_all(self.train, LEVELS, BASE_RULES)
        expected = cutoffs(train_df["score"], BASE_RULES)
        _, _, got = run(self.contracts, self.train, LEVELS, BASE_RULES)
        self.assertEqual(got, expected)

    def test_passing_cuts_overrides_the_derived_ones(self):
        df, _, got = run(self.contracts, self.train, LEVELS, BASE_RULES, cuts=(0.0, 0.0))
        self.assertEqual(got, (0.0, 0.0))
        # Every contract clears a zero High cutoff.
        self.assertTrue((df["risk_bucket"] == "High").all())

    def test_fixed_cuts_make_a_lower_weighting_drop_contracts_down(self):
        train_df, _ = score_all(self.train, LEVELS, BASE_RULES)
        default_cuts = cutoffs(train_df["score"], BASE_RULES)
        lowered = deep_merge(BASE_RULES, {"level_weights": {"High": 1, "Medium": 0.5},
                                          "severity_floor": {"floor_bucket": "Low"}})
        default_df, _, _ = run(self.contracts, self.train, LEVELS, BASE_RULES,
                               cuts=default_cuts)
        lowered_df, _, _ = run(self.contracts, self.train, LEVELS, lowered,
                               cuts=default_cuts)
        self.assertLess(lowered_df["score"].sum(), default_df["score"].sum())
        self.assertGreaterEqual((lowered_df["risk_bucket"] == "Low").sum(),
                                (default_df["risk_bucket"] == "Low").sum())

    def test_scoring_is_unchanged_by_the_cutoffs(self):
        a, _, _ = run(self.contracts, self.train, LEVELS, BASE_RULES)
        b, _, _ = run(self.contracts, self.train, LEVELS, BASE_RULES, cuts=(1.0, 2.0))
        pd.testing.assert_series_equal(a["score"], b["score"])


class ChangedBucketsTests(unittest.TestCase):
    def test_counts_the_off_diagonal(self):
        confusion = pd.DataFrame([[5, 1, 0], [2, 4, 1], [0, 1, 3]],
                                 index=["Low", "Medium", "High"],
                                 columns=["Low", "Medium", "High"])
        self.assertEqual(changed_buckets(confusion), 5)

    def test_diagonal_matrix_changes_nothing(self):
        confusion = pd.DataFrame([[5, 0, 0], [0, 4, 0], [0, 0, 3]],
                                 index=["Low", "Medium", "High"],
                                 columns=["Low", "Medium", "High"])
        self.assertEqual(changed_buckets(confusion), 0)


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contracts = synthetic_contracts(24)
        train = synthetic_contracts(60, prefix="t")
        # The "gold" reference shares the titles but is fully confident.
        reference = {title: {c: {**e, "confidence": 1.0, "source": "annotation"}
                             for c, e in found_map.items()}
                     for title, found_map in contracts.items()}
        variants = [
            (DEFAULT_NAME, "", BASE_RULES),
            ("High weight 4", "", deep_merge(BASE_RULES, {"level_weights": {"High": 4}})),
            ("No combination points", "", deep_merge(BASE_RULES, {"combinations": []})),
        ]
        cls.table = compare(contracts, train, reference, LEVELS, BASE_RULES, variants,
                            n_boot=30, seed=5)

    def test_one_row_per_variant_comparison_and_metric(self):
        self.assertEqual(set(self.table["variant"]),
                         {DEFAULT_NAME, "High weight 4", "No combination points"})
        self.assertEqual(set(self.table["comparison"]),
                         {"vs_reference", "vs_default_model",
                          "vs_reference_variant_cutoffs"})
        grouped = self.table.groupby(["variant", "comparison"]).size()
        # 14 metrics from validate() plus the contracts_changing_bucket row.
        self.assertTrue((grouped == 15).all())

    def test_provenance_columns_are_present(self):
        for column in ["n_contracts", "n_bootstrap", "seed"]:
            self.assertIn(column, self.table.columns)
        self.assertTrue((self.table["n_contracts"] == 24).all())
        self.assertTrue((self.table["seed"] == 5).all())

    def test_default_variant_matches_the_default_model_exactly(self):
        stability = self.table[(self.table["variant"] == DEFAULT_NAME)
                               & (self.table["comparison"] == "vs_default_model")]
        spearman = stability[stability["metric"] == "spearman"]["value"].iloc[0]
        changed = stability[stability["metric"] == "contracts_changing_bucket"]["value"].iloc[0]
        self.assertAlmostEqual(spearman, 1.0, places=9)
        self.assertEqual(changed, 0.0)

    def test_bootstrapped_comparisons_have_intervals_and_the_recut_one_does_not(self):
        bootstrapped = self.table[(self.table["comparison"] == "vs_reference")
                                  & (self.table["metric"] == "spearman")]
        self.assertTrue(bootstrapped["ci_low"].notna().all())
        recut = self.table[(self.table["comparison"] == "vs_reference_variant_cutoffs")
                           & (self.table["metric"] == "spearman")]
        self.assertTrue(recut["ci_low"].isna().all())
        self.assertTrue((recut["bootstrap_samples"] == 0).all())

    def test_changing_only_the_combination_points_barely_reorders(self):
        stability = self.table[(self.table["variant"] == "No combination points")
                               & (self.table["comparison"] == "vs_default_model")
                               & (self.table["metric"] == "spearman")]
        self.assertGreater(float(stability["value"].iloc[0]), 0.9)

    def test_bootstrap_can_be_skipped_entirely(self):
        contracts = synthetic_contracts(12)
        train = synthetic_contracts(30, prefix="t")
        table = compare(contracts, train, contracts, LEVELS, BASE_RULES,
                        [(DEFAULT_NAME, "", BASE_RULES)], n_boot=0)
        self.assertTrue(table["ci_low"].isna().all())
        self.assertTrue((table["n_bootstrap"] == 0).all())


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contracts = synthetic_contracts(20)
        train = synthetic_contracts(50, prefix="t")
        reference = {title: {c: {**e, "confidence": 1.0, "source": "annotation"}
                             for c, e in found_map.items()}
                     for title, found_map in contracts.items()}
        variants = [
            (DEFAULT_NAME, "", BASE_RULES),
            ("Equal weights", "", deep_merge(
                BASE_RULES, {"level_weights": {"High": 1, "Medium": 1}})),
        ]
        cls.table = compare(contracts, train, reference, LEVELS, BASE_RULES, variants,
                            n_boot=30, seed=3)

    def test_summary_has_one_row_per_variant_with_both_views(self):
        summary = pivot_summary(self.table)
        self.assertEqual(list(summary["variant"]), [DEFAULT_NAME, "Equal weights"])
        for column in ["ref_spearman", "ref_bucket_agreement", "stab_spearman",
                       "stab_bucket_agreement", "stab_changed_buckets",
                       "ref_bucket_agreement_recut"]:
            self.assertIn(column, summary.columns)

    def test_default_row_is_self_consistent(self):
        summary = pivot_summary(self.table).set_index("variant")
        self.assertAlmostEqual(summary.loc[DEFAULT_NAME, "stab_spearman"], 1.0, places=9)
        self.assertAlmostEqual(summary.loc[DEFAULT_NAME, "stab_bucket_agreement"],
                               1.0, places=9)
        self.assertEqual(summary.loc[DEFAULT_NAME, "stab_changed_buckets"], 0)

    def test_default_always_sits_inside_its_own_interval(self):
        self.assertTrue(within_default_ci(self.table, DEFAULT_NAME, "spearman"))

    def test_within_default_ci_returns_none_for_unknown_entries(self):
        self.assertIsNone(within_default_ci(self.table, "nonexistent", "spearman"))
        self.assertIsNone(within_default_ci(self.table, "Equal weights", "nonexistent"))

    def test_within_default_ci_is_none_without_a_bootstrap(self):
        self.assertIsNone(within_default_ci(
            self.table, "Equal weights", "spearman",
            comparison="vs_reference_variant_cutoffs"))


if __name__ == "__main__":
    unittest.main()
