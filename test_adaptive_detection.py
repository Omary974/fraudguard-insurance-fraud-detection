"""Regression checks for the opt-in adaptive scorer and fold protocol."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from adaptive_detection import (
    FittingFold, ScoreOptions, ValidationFold, directional_mi, pair_statistics,
    select_ranked_features,
)
from detection import RiskScorer
from phase12b import METHODS, choose_threshold, load_course_partition, load_external_partition, main, run_nested
from pipeline import DatasetError, FeatureAnalysis, FeatureSchema, PipelineConfig
from test_detection import ORIGINAL_CSV, OTHER_CONFIG, other_claims


class AdaptiveDetectionTests(unittest.TestCase):
    def test_direction_and_sparse_categories(self):
        detailed = pd.Series(np.repeat(["A1", "A2", "A3", "B1", "B2", "B3"], 10))
        broad = detailed.str[0]
        self.assertAlmostEqual(directional_mi(broad, detailed), 1)
        self.assertLess(directional_mi(detailed, broad), 0.95)
        self.assertIsNone(directional_mi(pd.Series(["same"] * 60), detailed))
        self.assertIsNone(directional_mi(pd.Series([f"id-{row}" for row in range(60)]), detailed))

    def test_refill_and_rejection_reasons(self):
        detailed = np.repeat(["A1", "A2", "A3", "B1", "B2", "B3"], 10)
        data = pd.DataFrame({
            "loss": np.arange(60), "duplicate_loss": np.arange(60) * 2,
            "detail": detailed, "alias": [value[0] for value in detailed],
            "ticket": [f"id-{row}" for row in range(60)],
            "region": ["east", "west"] * 30, "product": ["x", "y", "z"] * 20,
            "constant": "fixed",
        })
        numeric = data[["loss", "duplicate_loss"]]
        ranking = pd.DataFrame({
            "feature": list(data.columns[:-1]), "mi_score": np.arange(7, 0, -1) / 10,
        })
        analysis = FeatureAnalysis(FeatureSchema.fit(data), ranking, numeric.corr(),
                                   pd.DataFrame(), (), ("constant",))
        config = PipelineConfig("label", 1)
        baseline = select_ranked_features(analysis, data, config, 4, "baseline", {})
        self.assertEqual(baseline.features, ("loss", "detail", "alias"))
        refill = select_ranked_features(analysis, data, config, 4, "refill", {})
        self.assertEqual(refill.features, ("loss", "detail", "alias", "ticket"))
        selected = select_ranked_features(analysis, data, config, 4, "categorical", {})
        self.assertEqual(selected.features, ("loss", "detail", "region", "product"))
        decisions = selected.decisions.set_index("feature")
        self.assertEqual(decisions.at["duplicate_loss", "retained_feature"], "loss")
        self.assertEqual(decisions.at["alias", "retained_feature"], "detail")
        self.assertAlmostEqual(decisions.at["alias", "association"], 1)
        self.assertIn("identifier", decisions.at["ticket", "reason"])
        self.assertEqual(decisions.at["constant", "reason"], "No fitting variation")

    @unittest.skipUnless(ORIGINAL_CSV.is_file(), "Download the course CSV using DATASETS.md")
    def test_course_baseline_matches_existing_risk_scorer(self):
        X, y, config = load_course_partition()
        self.assertEqual(len(X), 800)
        fold = FittingFold(X, y, config)
        scorer = fold.fit(ScoreOptions(top_k=config.top_k), "baseline")
        analysis = fold.analysis
        self.assertEqual(scorer.selection.features, analysis.selected_features)
        fitted_data = analysis.schema.transform(X, analysis.selected_features)
        existing = RiskScorer.fit(fitted_data, y, analysis, config)
        sample = X.iloc[::23]
        expected = existing.score(analysis.schema.transform(sample, analysis.selected_features))
        actual = scorer.predict(sample)
        np.testing.assert_allclose(actual.score, expected["risk_score"], rtol=0, atol=1e-15)
        self.assertTrue(actual.score.index.equals(sample.index))
        self.assertTrue(actual.interaction_contributions.empty)

    def test_pair_smoothing_fallback_and_additive_contributions(self):
        groups = [("A", "X", 3), ("A", "Y", 27), ("B", "X", 22), ("B", "Y", 7), ("C", "X", 8)]
        X = pd.DataFrame([(left, right) for left, right, _ in groups for _ in range(30)],
                         columns=["first", "second"])
        y = pd.Series([int(row < positives) for _, _, positives in groups for row in range(30)])
        fold = FittingFold(X, y, PipelineConfig("label", 1))
        options = ScoreOptions(top_k=2, smoothing=30)
        scorer = fold.fit(options, "categorical", blend=0.30)
        baseline = fold.fit(options, "categorical")
        self.assertEqual(len(scorer.pairs), 1)
        self.assertGreater(scorer.pairs[0].incremental_mi, 0)
        sample = pd.DataFrame({"first": ["A", "C", "new"], "second": ["X", "Y", "Y"]}, index=[19, 7, 4])
        scored = scorer.predict(sample)
        self.assertTrue(scored.score.index.equals(sample.index))

        def marginal(name, value):
            position = scorer.groupings[name].levels.get_indexer([value])[0]
            return scorer.rates[name][position] if position >= 0 else scorer.baseline

        supported = (marginal("first", "A") + marginal("second", "X")) / 2
        unseen_pair = (marginal("first", "C") + marginal("second", "Y")) / 2
        unseen_level = (scorer.baseline + marginal("second", "Y")) / 2
        np.testing.assert_allclose(scored.interaction_contributions.iloc[:, 0],
                                   0.30 * np.array([(3 + 30 * supported) / 60, unseen_pair, unseen_level]))
        np.testing.assert_allclose(scored.single_contributions, baseline.predict(sample).single_contributions * 0.70)
        np.testing.assert_allclose(scored.score, scored.single_contributions.sum(axis=1)
                                   + scored.interaction_contributions.sum(axis=1))
        scores, _ = ValidationFold(fold, sample).score(options, "categorical", 0.30)
        np.testing.assert_array_equal(scored.score, scores)
        self.assertIsNone(pair_statistics("left", "right", np.array([0, 1]), np.array([0, 1]), 2,
                                          np.array([0, 1])))

    def test_nested_folds_never_fit_on_their_validation_rows(self):
        X, y = load_external_partition(other_claims(), OTHER_CONFIG)
        fit_records = []
        original_score = ValidationFold.score

        def record_fit(features, target, config):
            fit_records.append((tuple(features.index), tuple(target.index)))
            return FittingFold(features, target, config)

        def check_score(fold, *args, **kwargs):
            self.assertTrue(fold.fitting.fitting.index.intersection(fold.validation.index).empty)
            return original_score(fold, *args, **kwargs)

        with (
            patch("phase12b.FittingFold", side_effect=record_fit),
            patch.object(ValidationFold, "score", autospec=True, side_effect=check_score),
        ):
            result = run_nested(X, y, OTHER_CONFIG, grid=(ScoreOptions(4), ScoreOptions(6, 0.5, 30, 8)))
        self.assertEqual(len(fit_records), 25)
        self.assertTrue(all(features == labels for features, labels in fit_records))
        outer_decisions = result.predictions[result.predictions["ablation"].eq("Baseline")]
        for outer_fold, validation in outer_decisions.groupby("outer_fold"):
            start = (outer_fold - 1) * 5
            outer_fit = set(fit_records[start + 4][0])
            self.assertEqual(outer_fit, set(X.index) - set(validation["source_row"]))
            self.assertTrue(all(set(records[0]) < outer_fit for records in fit_records[start:start + 4]))
        for method, predictions in result.predictions.groupby("ablation"):
            self.assertEqual(predictions["source_row"].tolist(), X.index.tolist())
            cutoffs = result.configurations[result.configurations["ablation"].eq(method)].set_index("outer_fold")
            flags = predictions["risk_score"].ge(predictions["outer_fold"].map(cutoffs["threshold"]))
            np.testing.assert_array_equal(flags, predictions["prediction"])
        self.assertEqual(result.pooled_metrics["ablation"].tolist(), list(METHODS))
        self.assertEqual(result.confusion_matrices.groupby("ablation")["claims"].sum().tolist(), [len(X)] * 5)

    def test_original_training_manifest_and_threshold_tie(self):
        data = pd.DataFrame({"label": ["no", "unexpected holdout value", "yes"], "amount": [1, 2, 3]})
        config = PipelineConfig("label", "yes")
        X, labels = load_external_partition(data, config, training_rows=[2, 0])
        self.assertEqual(X.index.tolist(), [2, 0])
        self.assertEqual(labels.tolist(), [1, 0])
        with self.assertRaisesRegex(DatasetError, "Training-row manifest"):
            load_external_partition(data, config, training_rows=[0, 0])
        threshold, f1 = choose_threshold([1, 0, 0, 1], [0.9, 0.7, 0.4, 0.1])
        self.assertEqual(threshold, 0.1)
        self.assertAlmostEqual(f1, 2 / 3)

    def test_cli_runs_with_external_training_manifest(self):
        claims = other_claims()
        training_rows = list(claims.index)
        claims.loc[len(claims)] = {"decision": "holdout label", "loss_estimate": 100}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, manifest, configuration, output = (
                root / name for name in ("claims.csv", "rows.json", "config.json", "results")
            )
            claims.to_csv(source, index=False)
            manifest.write_text(json.dumps(training_rows), encoding="utf-8")
            configuration.write_text(json.dumps(asdict(OTHER_CONFIG)), encoding="utf-8")
            args = ["phase12b", "--csv", str(source), "--training-rows", str(manifest),
                    "--config", str(configuration), "--output", str(output)]
            with (
                patch("sys.argv", args),
                patch("phase12b.run_nested",
                      side_effect=lambda X, y, config: run_nested(X, y, config, grid=(ScoreOptions(4),))),
                redirect_stdout(io.StringIO()),
            ):
                main()
            predictions = pd.read_csv(output / "predictions.csv")
            self.assertEqual(set(predictions["source_row"]), set(training_rows))


if __name__ == "__main__":
    unittest.main()
