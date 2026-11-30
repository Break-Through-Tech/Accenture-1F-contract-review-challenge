import unittest

import numpy as np
import pandas as pd

from risk.validate_rankings import (
    OUTPUT_FILES,
    align_against_reference,
    all_metrics,
    bootstrap_cis,
    bucket_agreement,
    confusion_matrix,
    join_rankings,
    kendall_tau_b,
    kappa,
    load_scores,
    paired_differences,
    per_bucket_precision_recall,
    spearman,
    top_k_overlap,
    validate,
    write_outputs,
    write_paired_outputs,
)


def scores(titles, values, buckets):
    return pd.DataFrame({"contract_title": titles, "score": values, "risk_bucket": buckets})


def bucket_for(value, medium=10.0, high=16.0):
    return "High" if value >= high else ("Medium" if value >= medium else "Low")


def ladder(n, start=1.0, step=1.0):
    """n contracts with ascending scores and buckets derived from the usual cutoffs."""
    values = [start + step * i for i in range(n)]
    titles = [f"contract-{i:02d}" for i in range(n)]
    return scores(titles, values, [bucket_for(v) for v in values])


class PerfectAgreementTests(unittest.TestCase):
    def setUp(self):
        self.reference = ladder(25)
        self.model = self.reference.copy()
        self.joined = join_rankings(self.model, self.reference)

    def test_identical_rankings_score_one_on_every_metric(self):
        metrics = all_metrics(self.joined)
        for metric in ["spearman", "kendall_tau_b", "bucket_agreement", "cohens_kappa",
                       "quadratic_weighted_kappa", "top5_overlap", "top10_overlap",
                       "top20_overlap"]:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(metrics[metric], 1.0, places=9)

    def test_identical_rankings_give_perfect_precision_and_recall(self):
        metrics = all_metrics(self.joined)
        for bucket in ["low", "medium", "high"]:
            with self.subTest(bucket=bucket):
                self.assertAlmostEqual(metrics[f"precision_{bucket}"], 1.0, places=9)
                self.assertAlmostEqual(metrics[f"recall_{bucket}"], 1.0, places=9)

    def test_confusion_matrix_is_diagonal(self):
        table = confusion_matrix(self.joined)
        off_diagonal = table.to_numpy().sum() - np.trace(table.to_numpy())
        self.assertEqual(off_diagonal, 0)
        self.assertEqual(table.to_numpy().sum(), 25)


class ReversedRankingTests(unittest.TestCase):
    def test_reversed_scores_give_minus_one_rank_correlation(self):
        reference = ladder(12)
        model = reference.copy()
        model["score"] = -reference["score"].to_numpy()
        joined = join_rankings(model, reference)

        self.assertAlmostEqual(spearman(joined["score_model"], joined["score_reference"]),
                               -1.0, places=9)
        self.assertAlmostEqual(kendall_tau_b(joined["score_model"], joined["score_reference"]),
                               -1.0, places=9)

    def test_reversed_ranking_has_no_top_k_overlap(self):
        reference = ladder(20)
        model = reference.copy()
        model["score"] = -reference["score"].to_numpy()
        joined = join_rankings(model, reference)

        # The reference top 5 are the model's bottom 5, and vice versa.
        self.assertAlmostEqual(top_k_overlap(joined, 5), 0.0, places=9)
        # With k = 10 on 20 contracts the two halves are exactly disjoint.
        self.assertAlmostEqual(top_k_overlap(joined, 10), 0.0, places=9)


class TieHandlingTests(unittest.TestCase):
    def setUp(self):
        # Reference ties contracts b and c; the model ties c and d instead.
        titles = ["a", "b", "c", "d"]
        self.reference = scores(titles, [1.0, 2.0, 2.0, 3.0], ["Low"] * 4)
        self.model = scores(titles, [1.0, 2.0, 3.0, 3.0], ["Low"] * 4)
        self.joined = join_rankings(self.model, self.reference)

    def test_spearman_uses_average_ranks(self):
        # Average ranks are [1, 2.5, 2.5, 4] and [1, 2, 3.5, 3.5]; Pearson r = 3.75 / 4.5.
        self.assertAlmostEqual(
            spearman(self.joined["score_model"], self.joined["score_reference"]),
            0.8333333333, places=9)

    def test_kendall_tau_b_corrects_for_ties(self):
        # 4 concordant pairs, 0 discordant, one pair tied on each side:
        # (C - D) / sqrt((6 - 1)(6 - 1)) = 4 / 5.
        self.assertAlmostEqual(
            kendall_tau_b(self.joined["score_model"], self.joined["score_reference"]),
            0.8, places=9)

    def test_all_tied_scores_give_undefined_correlation(self):
        titles = ["a", "b", "c"]
        flat = scores(titles, [5.0, 5.0, 5.0], ["Low"] * 3)
        varied = scores(titles, [1.0, 2.0, 3.0], ["Low"] * 3)
        joined = join_rankings(flat, varied)
        self.assertTrue(np.isnan(spearman(joined["score_model"], joined["score_reference"])))
        self.assertTrue(np.isnan(kendall_tau_b(joined["score_model"],
                                               joined["score_reference"])))

    def test_top_k_overlap_breaks_ties_deterministically(self):
        # c and d tie at 3.0 in the model; the title order decides, repeatably.
        self.assertEqual(top_k_overlap(self.joined, 2), top_k_overlap(self.joined, 2))


class BucketOnlyDisagreementTests(unittest.TestCase):
    def setUp(self):
        # Identical scores, so the ranking agrees perfectly, but every bucket is
        # shifted one step down on the model side.
        titles = [f"c{i}" for i in range(6)]
        values = [1.0, 2.0, 11.0, 12.0, 17.0, 18.0]
        self.reference = scores(titles, values,
                                ["Low", "Low", "Medium", "Medium", "High", "High"])
        self.model = scores(titles, values,
                            ["Low", "Low", "Low", "Low", "Medium", "Medium"])
        self.joined = join_rankings(self.model, self.reference)

    def test_ranking_is_perfect_while_buckets_disagree(self):
        metrics = all_metrics(self.joined)
        self.assertAlmostEqual(metrics["spearman"], 1.0, places=9)
        self.assertAlmostEqual(metrics["kendall_tau_b"], 1.0, places=9)
        self.assertAlmostEqual(metrics["bucket_agreement"], 2 / 6, places=9)

    def test_quadratic_weighting_is_more_forgiving_than_plain_kappa(self):
        plain = kappa(self.joined["bucket_reference"], self.joined["bucket_model"])
        weighted = kappa(self.joined["bucket_reference"], self.joined["bucket_model"],
                         weights="quadratic")
        # Every error is one bucket wide, which quadratic weighting penalises less.
        self.assertGreater(weighted, plain)

    def test_confusion_matrix_rows_are_the_reference(self):
        table = confusion_matrix(self.joined)
        # Both reference-High contracts were called Medium by the model.
        self.assertEqual(int(table.loc["High", "Medium"]), 2)
        self.assertEqual(int(table.loc["Medium", "High"]), 0)
        self.assertEqual(int(table.loc["Medium", "Low"]), 2)
        self.assertEqual(list(table.index), ["Low", "Medium", "High"])
        self.assertEqual(list(table.columns), ["Low", "Medium", "High"])

    def test_per_bucket_recall_is_zero_for_missed_buckets(self):
        per_bucket = per_bucket_precision_recall(self.joined).set_index("bucket")
        self.assertAlmostEqual(per_bucket.loc["High", "recall"], 0.0, places=9)
        self.assertAlmostEqual(per_bucket.loc["Medium", "recall"], 0.0, places=9)
        self.assertAlmostEqual(per_bucket.loc["Low", "recall"], 1.0, places=9)
        # The model never predicts High, so its precision there is undefined.
        self.assertTrue(np.isnan(per_bucket.loc["High", "precision"]))

    def test_bucket_agreement_counts_matching_labels(self):
        self.assertAlmostEqual(
            bucket_agreement(["Low", "High", "Medium"], ["Low", "High", "Low"]),
            2 / 3, places=9)


class TopKOverlapTests(unittest.TestCase):
    def test_known_partial_overlap(self):
        titles = ["a", "b", "c", "d", "e", "f"]
        reference = scores(titles, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0], ["Low"] * 6)
        # The model promotes d and e over b and c, keeping a on top.
        model = scores(titles, [6.0, 1.0, 2.0, 5.0, 4.0, 3.0], ["Low"] * 6)
        joined = join_rankings(model, reference)

        # Reference top 3 is {a, b, c}; model top 3 is {a, d, e}; only a is shared.
        self.assertAlmostEqual(top_k_overlap(joined, 3), 1 / 3, places=9)

    def test_k_larger_than_the_set_is_undefined(self):
        joined = join_rankings(ladder(4), ladder(4))
        self.assertTrue(np.isnan(top_k_overlap(joined, 20)))
        self.assertAlmostEqual(top_k_overlap(joined, 4), 1.0, places=9)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        reference = ladder(30)
        model = reference.copy()
        # Nudge a few contracts so the metrics are not pinned at 1.0.
        model.loc[2, "score"] = 25.0
        model.loc[2, "risk_bucket"] = "High"
        model.loc[20, "score"] = 2.5
        model.loc[20, "risk_bucket"] = "Low"
        self.joined = join_rankings(model, reference)

    def test_same_seed_gives_identical_intervals(self):
        first = bootstrap_cis(self.joined, n_boot=60, seed=7)
        second = bootstrap_cis(self.joined, n_boot=60, seed=7)
        self.assertEqual(first, second)

    def test_different_seed_changes_at_least_one_interval(self):
        first = bootstrap_cis(self.joined, n_boot=60, seed=7)
        other = bootstrap_cis(self.joined, n_boot=60, seed=8)
        self.assertNotEqual(first, other)

    def test_intervals_bracket_the_point_estimate(self):
        point = all_metrics(self.joined)
        intervals = bootstrap_cis(self.joined, n_boot=200, seed=7)
        for metric in ["spearman", "kendall_tau_b", "bucket_agreement"]:
            with self.subTest(metric=metric):
                low, high, valid = intervals[metric]
                self.assertGreater(valid, 0)
                self.assertLessEqual(low, point[metric])
                self.assertGreaterEqual(high, point[metric])

    def test_validate_returns_a_row_per_metric_with_interval_columns(self):
        metrics, confusion, per_bucket = validate(
            self.joined[["contract_title", "score_model", "bucket_model"]].rename(
                columns={"score_model": "score", "bucket_model": "risk_bucket"}),
            self.joined[["contract_title", "score_reference", "bucket_reference"]].rename(
                columns={"score_reference": "score", "bucket_reference": "risk_bucket"}),
            n_boot=50, seed=7)

        self.assertEqual(list(metrics.columns),
                         ["metric", "value", "ci_low", "ci_high", "bootstrap_samples"])
        self.assertIn("quadratic_weighted_kappa", set(metrics["metric"]))
        # 5 agreement metrics + 3 top-k + precision and recall for 3 buckets.
        self.assertEqual(len(metrics), 14)
        self.assertEqual(confusion.to_numpy().sum(), 30)
        self.assertEqual(len(per_bucket), 3)

    def test_bootstrap_can_be_skipped(self):
        metrics, _, _ = validate(
            ladder(8), ladder(8), n_boot=0)
        self.assertTrue(metrics["ci_low"].isna().all())
        self.assertTrue((metrics["bootstrap_samples"] == 0).all())


class PairedDifferenceTests(unittest.TestCase):
    def setUp(self):
        self.reference = ladder(30)
        # One model reproduces the reference exactly; the other misplaces two
        # contracts, so the paired difference has a definite sign.
        self.perfect = self.reference.copy()
        self.worse = self.reference.copy()
        self.worse.loc[4, "score"] = 28.0
        self.worse.loc[4, "risk_bucket"] = "High"
        self.worse.loc[22, "score"] = 1.5
        self.worse.loc[22, "risk_bucket"] = "Low"

    def test_difference_is_the_paired_model_minus_the_model(self):
        table = paired_differences(self.worse, self.perfect, self.reference,
                                   n_boot=0).set_index("metric")
        for metric in ["spearman", "bucket_agreement"]:
            with self.subTest(metric=metric):
                row = table.loc[metric]
                self.assertAlmostEqual(row["value_paired_model"], 1.0, places=9)
                self.assertLess(row["value_model"], 1.0)
                self.assertAlmostEqual(
                    row["difference"], row["value_paired_model"] - row["value_model"],
                    places=9)
                self.assertGreater(row["difference"], 0)

    def test_point_values_match_the_unpaired_comparison(self):
        table = paired_differences(self.worse, self.perfect, self.reference,
                                   n_boot=0).set_index("metric")
        alone = all_metrics(join_rankings(self.worse, self.reference))
        for metric, value in alone.items():
            with self.subTest(metric=metric):
                if pd.isna(value):
                    self.assertTrue(pd.isna(table.loc[metric, "value_model"]))
                else:
                    self.assertAlmostEqual(table.loc[metric, "value_model"], value, places=9)

    def test_identical_models_give_a_zero_difference_and_a_zero_width_interval(self):
        table = paired_differences(self.worse, self.worse.copy(), self.reference,
                                   n_boot=40, seed=3).set_index("metric")
        for metric in ["spearman", "bucket_agreement", "cohens_kappa", "top10_overlap"]:
            with self.subTest(metric=metric):
                row = table.loc[metric]
                self.assertAlmostEqual(row["difference"], 0.0, places=9)
                self.assertAlmostEqual(row["ci_low"], 0.0, places=9)
                self.assertAlmostEqual(row["ci_high"], 0.0, places=9)

    def test_interval_brackets_the_difference(self):
        table = paired_differences(self.worse, self.perfect, self.reference,
                                   n_boot=200, seed=5).set_index("metric")
        for metric in ["spearman", "kendall_tau_b", "bucket_agreement"]:
            with self.subTest(metric=metric):
                row = table.loc[metric]
                self.assertGreater(row["bootstrap_samples"], 0)
                self.assertLessEqual(row["ci_low"], row["difference"])
                self.assertGreaterEqual(row["ci_high"], row["difference"])

    def test_same_seed_is_reproducible(self):
        first = paired_differences(self.worse, self.perfect, self.reference,
                                   n_boot=40, seed=9)
        second = paired_differences(self.worse, self.perfect, self.reference,
                                    n_boot=40, seed=9)
        pd.testing.assert_frame_equal(first, second)

    def test_both_comparisons_cover_the_same_contracts(self):
        # The paired model is missing one contract the other two share.
        trimmed = self.perfect[self.perfect["contract_title"] != "contract-07"]
        left, right = align_against_reference(self.worse, trimmed, self.reference)
        self.assertEqual(len(left), 29)
        self.assertEqual(len(right), 29)
        self.assertTrue(left["contract_title"].equals(right["contract_title"]))
        self.assertNotIn("contract-07", set(left["contract_title"]))

    def test_no_shared_contracts_is_rejected(self):
        other = scores(["z1", "z2"], [1.0, 2.0], ["Low", "Low"])
        with self.assertRaisesRegex(ValueError, "share no contract titles"):
            paired_differences(self.worse, other, self.reference, n_boot=0)

    def test_write_paired_outputs_records_provenance(self):
        import tempfile
        from pathlib import Path
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        out_path = Path(temp_dir.name) / "nested" / "paired.csv"
        table = paired_differences(self.worse, self.perfect, self.reference,
                                   n_boot=20, seed=4)

        written = write_paired_outputs(
            out_path, table, model_path="a.csv", paired_model_path="b.csv",
            reference_path="gold.csv", n_contracts=30, n_bootstrap=20, seed=4)
        self.assertEqual(written, out_path)

        reloaded = pd.read_csv(out_path)
        self.assertEqual(len(reloaded), len(table))
        for column in ["metric", "value_model", "value_paired_model", "difference",
                       "ci_low", "ci_high", "bootstrap_samples", "n_contracts",
                       "n_bootstrap", "seed", "model_path", "paired_model_path",
                       "reference_path"]:
            self.assertIn(column, reloaded.columns)
        self.assertTrue((reloaded["model_path"] == "a.csv").all())
        self.assertTrue((reloaded["paired_model_path"] == "b.csv").all())
        self.assertTrue((reloaded["reference_path"] == "gold.csv").all())
        self.assertTrue((reloaded["n_contracts"] == 30).all())


class WriteOutputsTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.out_dir = Path(temp_dir.name) / "nested" / "run"
        reference = ladder(20)
        model = reference.copy()
        model.loc[3, "score"] = 30.0
        model.loc[3, "risk_bucket"] = "High"
        self.metrics, self.confusion, self.per_bucket = validate(
            model, reference, n_boot=25, seed=11)

    def write(self):
        return write_outputs(
            self.out_dir, self.metrics, self.confusion, self.per_bucket,
            model_path="m.csv", reference_path="r.csv",
            n_contracts=20, n_bootstrap=25, seed=11)

    def test_writes_the_three_files_and_creates_the_folder(self):
        paths = self.write()
        self.assertEqual([p.name for p in paths], list(OUTPUT_FILES))
        for path in paths:
            with self.subTest(path=path.name):
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

    def test_metric_table_carries_provenance_on_every_row(self):
        self.write()
        table = pd.read_csv(self.out_dir / "ranking_validation.csv")
        self.assertEqual(len(table), len(self.metrics))
        for column in ["metric", "value", "ci_low", "ci_high", "bootstrap_samples",
                       "n_contracts", "n_bootstrap", "seed", "model_path", "reference_path"]:
            self.assertIn(column, table.columns)
        self.assertTrue((table["n_contracts"] == 20).all())
        self.assertTrue((table["n_bootstrap"] == 25).all())
        self.assertTrue((table["seed"] == 11).all())
        self.assertTrue((table["model_path"] == "m.csv").all())
        self.assertTrue((table["reference_path"] == "r.csv").all())

    def test_written_values_round_trip(self):
        self.write()
        table = pd.read_csv(self.out_dir / "ranking_validation.csv")
        reloaded = dict(zip(table["metric"], table["value"]))
        original = dict(zip(self.metrics["metric"], self.metrics["value"]))
        for metric, value in original.items():
            with self.subTest(metric=metric):
                if pd.isna(value):
                    self.assertTrue(pd.isna(reloaded[metric]))
                else:
                    self.assertAlmostEqual(reloaded[metric], value, places=9)

    def test_confusion_file_keeps_the_reference_row_labels(self):
        self.write()
        table = pd.read_csv(self.out_dir / "bucket_confusion.csv", index_col=0)
        self.assertEqual(list(table.index), ["Low", "Medium", "High"])
        self.assertEqual(list(table.columns), ["Low", "Medium", "High"])
        self.assertEqual(table.to_numpy().sum(), 20)

    def test_per_bucket_file_has_one_row_per_bucket(self):
        self.write()
        table = pd.read_csv(self.out_dir / "per_bucket_metrics.csv")
        self.assertEqual(list(table["bucket"]), ["Low", "Medium", "High"])
        self.assertIn("precision", table.columns)
        self.assertIn("recall", table.columns)

    def test_rewriting_overwrites_rather_than_appends(self):
        self.write()
        self.write()
        table = pd.read_csv(self.out_dir / "ranking_validation.csv")
        self.assertEqual(len(table), len(self.metrics))


class LoadAndJoinTests(unittest.TestCase):
    def write(self, frame):
        import tempfile
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        from pathlib import Path
        path = Path(temp_dir.name) / "contract_scores.csv"
        frame.to_csv(path, index=False)
        return path

    def test_load_keeps_only_the_needed_columns(self):
        frame = ladder(3)
        frame["reasons"] = "something"
        frame["rank"] = [1, 2, 3]
        loaded = load_scores(self.write(frame))
        self.assertEqual(list(loaded.columns), ["contract_title", "score", "risk_bucket"])

    def test_missing_column_is_rejected(self):
        frame = ladder(3).drop(columns=["risk_bucket"])
        with self.assertRaisesRegex(ValueError, "missing required column"):
            load_scores(self.write(frame))

    def test_duplicate_titles_are_rejected(self):
        frame = scores(["a", "a"], [1.0, 2.0], ["Low", "Low"])
        with self.assertRaisesRegex(ValueError, "repeats contract title"):
            load_scores(self.write(frame))

    def test_unexpected_bucket_is_rejected(self):
        frame = scores(["a"], [1.0], ["Critical"])
        with self.assertRaisesRegex(ValueError, "unexpected risk_bucket"):
            load_scores(self.write(frame))

    def test_join_matches_on_title_not_row_order(self):
        reference = scores(["a", "b", "c"], [3.0, 2.0, 1.0], ["Low"] * 3)
        model = scores(["c", "b", "a"], [1.0, 2.0, 3.0], ["Low"] * 3)
        joined = join_rankings(model, reference)
        self.assertEqual(list(joined["contract_title"]), ["a", "b", "c"])
        self.assertAlmostEqual(
            spearman(joined["score_model"], joined["score_reference"]), 1.0, places=9)

    def test_join_keeps_only_shared_contracts(self):
        reference = scores(["a", "b", "c"], [3.0, 2.0, 1.0], ["Low"] * 3)
        model = scores(["b", "c", "d"], [2.0, 1.0, 9.0], ["Low"] * 3)
        joined = join_rankings(model, reference)
        self.assertEqual(list(joined["contract_title"]), ["b", "c"])

    def test_join_with_no_shared_contracts_is_rejected(self):
        reference = scores(["a"], [1.0], ["Low"])
        model = scores(["z"], [1.0], ["Low"])
        with self.assertRaisesRegex(ValueError, "share no contract titles"):
            join_rankings(model, reference)


if __name__ == "__main__":
    unittest.main()
