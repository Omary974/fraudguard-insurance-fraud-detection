"""Exercise the backend with the course CSV and a different claims schema."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from detection import Detector, train_detector
from pipeline import (
    DatasetError, FeatureSchema, PipelineConfig, insurance_claims_adapter, read_claims, select_features,
)


ORIGINAL_CSV = Path(__file__).with_name("insurance_claims.csv")
COURSE_CONFIG = PipelineConfig(
    target_column="fraud_reported",
    positive_label="Y",
    excluded_features=(
        "insured_hobbies", "insured_education_level", "insured_occupation",
        "insured_relationship", "age", "capital-gains", "capital-loss",
        "incident_state", "incident_city", "policy_state", "auto_model", "auto_make",
    ),
    discrete_numerical_features=(
        "policy_deductable", "umbrella_limit", "incident_hour_of_the_day",
        "number_of_vehicles_involved", "bodily_injuries", "witnesses",
    ),
)


def other_claims():
    rows = []
    for row in range(72):
        positive = row % 4 < 2
        amount = 500 + row * 7 + 350 * positive
        rows.append({
            "decision": "confirmed" if positive else "clear",
            "loss_estimate": amount,
            "shadow_estimate": amount * 2,
            "report_band": "rush" if positive else "routine",
            "review_count": row % 5,
            "claim_key": f"case-{row}",
            "same_value": "fixed",
            "empty_value": "MISSING",
        })
    claims = pd.DataFrame(rows)
    claims.loc[3, "report_band"] = "MISSING"
    claims.loc[7, "loss_estimate"] = np.nan
    return claims


OTHER_CONFIG = PipelineConfig(
    target_column="decision",
    positive_label="confirmed",
    excluded_features=("claim_key",),
    discrete_numerical_features=("review_count",),
    missing_values=("", "MISSING"),
    top_k=5,
    cv_splits=3,
)


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.other_csv = Path(cls.directory.name) / "other_claims.csv"
        other_claims().to_csv(cls.other_csv, index=False)

    @unittest.skipUnless(ORIGINAL_CSV.is_file(), "Download the course CSV using DATASETS.md")
    def test_original_course_csv_and_adapter(self):
        raw = read_claims(ORIGINAL_CSV, COURSE_CONFIG)
        adapter = insurance_claims_adapter()
        cleaned = adapter.apply(raw)
        self.assertEqual(cleaned.shape, (1000, 32))
        self.assertEqual(cleaned["authorities_contacted"].eq("None").sum(), 91)
        self.assertEqual(cleaned["collision_type"].eq("Not Applicable").sum(), 178)
        self.assertEqual(cleaned.isna().sum().sum(), 0)
        result = train_detector(ORIGINAL_CSV, COURSE_CONFIG, adapter=adapter)
        self.assertEqual(result.profile.missing_counts["_c39"], 1000)
        self.assertEqual(len(result.cv_scores), 800)
        self.assertEqual(len(result.test_predictions), 200)
        self.assertTrue(result.cv_scores.index.intersection(result.test_predictions.index).empty)
        self.assertEqual(result.confusion_matrix.to_numpy().sum(), 200)
        self.assertAlmostEqual(result.detector.scorer.weights.sum(), 1)
        self.assertTrue(set(result.selected_features).isdisjoint(COURSE_CONFIG.excluded_features))
        self.assertIn("incident_severity", result.selected_features)
        expected = result.test_predictions.drop(columns="actual_fraud")
        columns = list(result.selected_features)
        pd.testing.assert_frame_equal(
            expected, result.detector.predict(raw.loc[expected.index, columns])
        )
        pd.testing.assert_frame_equal(
            expected, self.round_trip(result.detector, raw.loc[expected.index, columns], "course-risk")
        )

    def test_other_schema_profile_selection_and_risk_predictions(self):
        claims = read_claims(self.other_csv, OTHER_CONFIG)
        result = train_detector(self.other_csv, OTHER_CONFIG)
        self.assertEqual(result.profile.shape, (72, 8))
        self.assertEqual(result.profile.missing_counts["report_band"], 1)
        self.assertEqual(result.profile.missing_counts["loss_estimate"], 1)
        self.assertEqual(result.profile.constant_columns, ("same_value",))
        self.assertEqual(result.profile.empty_columns, ("empty_value",))
        self.assertIn("claim_key", result.profile.possible_identifiers)
        self.assertEqual(set(result.unusable_features), {"same_value", "empty_value"})
        self.assertNotIn("claim_key", result.selected_features)
        self.assertFalse({"loss_estimate", "shadow_estimate"}.issubset(result.selected_features))
        self.assertIn("report_band", result.selected_features)
        self.assertGreater(result.metrics["roc_auc"], 0.8)
        self.assertTrue(result.cv_scores.notna().all())
        self.assertEqual(len(result.cv_scores) + len(result.test_predictions), 72)
        self.assertTrue(result.pearson_target_ranking["absolute_r"].is_monotonic_decreasing)
        self.assertTrue(result.feature_rankings["mi_score"].is_monotonic_decreasing)

        sample = claims.iloc[:3].drop(columns="decision").copy()
        sample.index = pd.Index([913, 47, 47], name="external_row")
        sample["report_band"] = "new category"
        predictions = result.detector.predict(sample)
        self.assertTrue(predictions.index.equals(sample.index))
        baseline_contribution = (
            result.detector.scorer.weights["report_band"] * result.detector.scorer.baseline_rate
        )
        np.testing.assert_allclose(predictions["report_band_contribution"], baseline_contribution)
        contributions = predictions.filter(like="_contribution")
        np.testing.assert_allclose(contributions.sum(axis=1), predictions["risk_score"])
        self.assertEqual(
            predictions["prediction"].tolist(),
            predictions["risk_score"].ge(result.detector.threshold).astype(int).tolist(),
        )
        pd.testing.assert_frame_equal(predictions, self.round_trip(result.detector, sample, "other-risk"))

    def test_every_cv_fit_excludes_its_validation_and_final_holdout(self):
        records = []

        def record_fitting_rows(X, y, config):
            records.append(set(X.index))
            return select_features(X, y, config)

        with patch("detection.select_features", side_effect=record_fitting_rows):
            result = train_detector(self.other_csv, OTHER_CONFIG)
        training_rows = set(result.cv_scores.index)
        self.assertEqual(records[-1], training_rows)
        self.assertEqual(len(records), OTHER_CONFIG.cv_splits + 1)
        for fold_fit in records[:-1]:
            self.assertTrue(fold_fit < training_rows)
            self.assertTrue(fold_fit.isdisjoint(result.test_predictions.index))
        validation_rows = [row for fit in records[:-1] for row in training_rows - fit]
        self.assertEqual(len(validation_rows), len(set(validation_rows)))
        self.assertEqual(set(validation_rows), training_rows)

    def test_anomaly_mode_and_round_trip(self):
        result = train_detector(self.other_csv, OTHER_CONFIG, mode="anomaly")
        detector = result.detector
        self.assertEqual(detector.scorer.forest.n_estimators, 250)
        self.assertEqual(detector.threshold, 0.50)
        self.assertIsNone(result.cv_scores)
        claims = read_claims(self.other_csv, OTHER_CONFIG)
        normal_training = claims.drop(index=result.test_predictions.index).query("decision == 'clear'")
        transformed_normal = detector.schema.transform(normal_training, detector.features)
        scaler = detector.scorer.preprocessing.named_transformers_["numerical"]
        np.testing.assert_allclose(scaler.mean_, transformed_normal[list(detector.schema.numerical)].mean())
        sample = other_claims().iloc[:5]
        sample["report_band"] = "unseen by encoder"
        predicted = detector.predict(sample)
        self.assertEqual(predicted.columns.tolist(), ["anomaly_score", "prediction"])
        np.testing.assert_array_equal(predicted["prediction"], predicted["anomaly_score"].gt(0.50))
        pd.testing.assert_frame_equal(predicted, self.round_trip(detector, sample, "other-anomaly"))

    def test_invalid_training_data(self):
        good = other_claims()
        for claims, config, error in (
            (good.drop(columns="decision"), OTHER_CONFIG, "Required target column is missing"),
            (good.assign(decision="confirmed"), OTHER_CONFIG, "exactly two"),
            (good.assign(decision=good["decision"].mask(good.index == 0)), OTHER_CONFIG, "non-missing"),
            (good, replace(OTHER_CONFIG, positive_label="absent"), "Positive fraud label"),
            (good.iloc[[0, 2, 3, 6]], OTHER_CONFIG, "at least two records"),
            (good, replace(OTHER_CONFIG, cv_splits=40), "at least 40 training records"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(DatasetError, error):
                train_detector(claims, config)

    def test_incompatible_new_claims(self):
        result = train_detector(self.other_csv, OTHER_CONFIG)
        detector = result.detector
        with self.assertRaisesRegex(DatasetError, "Required feature columns are missing"):
            detector.predict(other_claims().drop(columns="report_band"))
        numerical = next(name for name in detector.features if name in detector.schema.numerical)
        invalid = other_claims().assign(**{numerical: "not a number"})
        with self.assertRaisesRegex(DatasetError, "must contain numerical values"):
            detector.predict(invalid)

    def test_type_and_imputation_are_inferred_from_fitting_rows(self):
        claims = pd.DataFrame({"loss": ["12", "20", None, "invalid held-out value"]})
        schema = FeatureSchema.fit(claims.iloc[:3])
        self.assertEqual(schema.numerical, ("loss",))
        self.assertEqual(schema.medians["loss"], 16.0)
        self.assertEqual(schema.transform(claims.iloc[:3], ("loss",))["loss"].tolist(), [12, 20, 16])
        with self.assertRaisesRegex(DatasetError, "must contain numerical values"):
            schema.transform(claims.iloc[3:], ("loss",))

    def test_deduplication_and_categorical_only_dataset(self):
        claims = other_claims()[["decision", "report_band", "claim_key"]]
        duplicate = claims.iloc[[0]].copy()
        claims = pd.concat([claims, duplicate], ignore_index=True)
        result = train_detector(claims, OTHER_CONFIG)
        self.assertEqual(result.profile.duplicate_rows, 1)
        self.assertEqual(result.dropped_duplicates, 1)
        self.assertEqual(result.selected_features, ("report_band",))
        self.assertTrue(result.pearson_matrix.empty)

    def round_trip(self, detector, sample, name):
        artifact = detector.save(Path(self.directory.name) / f"{name}.joblib")
        self.assertTrue(artifact.is_file())
        return Detector.load_trusted(artifact).predict(sample)


if __name__ == "__main__":
    unittest.main()
