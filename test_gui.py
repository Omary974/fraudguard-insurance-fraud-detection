"""Exercise FraudGuard's Streamlit navigation, widgets, and result states."""

import io
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from detection import Detector, evaluate_predictions, train_detector
from pipeline import encode_target, insurance_claims_adapter, read_claims
from test_detection import COURSE_CONFIG, ORIGINAL_CSV, other_claims

APP = Path(__file__).with_name("app.py")


@lru_cache(maxsize=2)
def course_detector(mode):
    return train_detector(ORIGINAL_CSV, COURSE_CONFIG, mode=mode, adapter=insurance_claims_adapter()).detector


def widget(app, group, label):
    return next(item for item in getattr(app, group) if item.label == label)


class FraudGuardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=100).run()
        self.assert_page_healthy()

    def assert_page_healthy(self):
        self.assertFalse(self.app.exception, [element.message for element in self.app.exception])

    def navigate(self, page):
        self.app.radio(key="page").set_value(page).run()
        self.assert_page_healthy()

    def select(self, label, value):
        widget(self.app, "selectbox", label).set_value(value).run()
        self.assert_page_healthy()

    def upload(self, filename, contents):
        self.app.file_uploader(key="csv_upload").set_value((filename, contents, "text/csv")).run()
        self.assert_page_healthy()

    def test_empty_dashboard_and_claim_review_pages(self):
        self.assertIn("No detector yet", [item.value for item in self.app.subheader])
        for page in ("Analyze Claim", "Batch Analysis"):
            self.navigate(page)
            self.assertIn("No detector yet", [item.value for item in self.app.subheader])

    def test_uploaded_csv_training_analytics_and_configuration_invalidation(self):
        claims = other_claims()
        self.navigate("Train Dataset")
        self.upload("different_schema.csv", claims.to_csv(index=False).encode())
        self.assertFalse(widget(self.app, "button", "Train & Analyze").disabled)
        self.assertEqual(widget(self.app, "selectbox", "Target column").value, "decision")
        self.assertEqual(widget(self.app, "selectbox", "Positive fraud label").value, "confirmed")
        self.assertEqual(widget(self.app, "multiselect", "Excluded columns").value, ["claim_key"])
        self.select("Target column", "decision")
        self.select("Positive fraud label", "confirmed")
        widget(self.app, "text_area", "Missing-value placeholders").set_value("\nMISSING").run()
        widget(self.app, "multiselect", "Excluded columns").set_value(["claim_key"]).run()
        widget(self.app, "multiselect", "Discrete numerical features").set_value(["review_count"]).run()

        with patch("detection.train_detector", wraps=train_detector) as fit:
            widget(self.app, "button", "Train & Analyze").click().run()
            self.assert_page_healthy()
            self.assertFalse(self.app.error, [item.value for item in self.app.error])
            self.assertEqual(fit.call_count, 1)
            result = self.app.session_state["training_run"]["result"]
            self.assertEqual(result.detector.config.target_column, "decision")
            self.assertEqual(result.detector.config.excluded_features, ("claim_key",))
            self.assertEqual(result.profile.missing_counts["report_band"], 1)
            self.assertIn("report_band", result.selected_features)

            self.navigate("Dashboard")
            self.assertIn("Held-out test evaluation", [item.value for item in self.app.subheader])
            self.assertIn("Training cross-validation", [item.value for item in self.app.subheader])
            self.assertGreaterEqual(len(self.app.get("vega_lite_chart")), 4)
            self.navigate("Data Mining Analytics")
            self.assertIn("MI-normalized weights", [item.value for item in self.app.subheader])
            self.assertGreaterEqual(len(self.app.get("vega_lite_chart")), 2)
            decisions = result.feature_decisions.set_index("feature")
            self.assertEqual(decisions.loc["claim_key", "reason"], "Excluded by configuration")
            self.assertTrue(decisions["reason"].str.contains("Pearson overlap").any())
            self.navigate("Analyze Claim")
            widget(self.app, "text_input", "report_band").set_value("rush")
            widget(self.app, "form_submit_button", "Score claim").click().run()
            self.assert_page_healthy()
            review = self.app.session_state["claim_review"]
            expected = result.detector.predict(pd.DataFrame([review["values"]]))
            pd.testing.assert_frame_equal(review["predictions"], expected, check_exact=True)
            self.navigate("Batch Analysis")
            payload = claims.head(9).drop(columns="decision").to_csv(index=False).encode()
            self.upload_batch(payload)
            self.score_batch()
            pd.testing.assert_frame_equal(
                self.app.session_state["batch_review"]["predictions"],
                result.detector.predict(io.BytesIO(payload)), check_exact=True,
            )
            self.navigate("Train Dataset")
            self.assertEqual(widget(self.app, "selectbox", "Target column").value, "decision")
            self.assertIn("training_run", self.app.session_state)
            widget(self.app, "number_input", "Random seed").set_value(43).run()
            self.assert_page_healthy()
            self.navigate("Dashboard")
            self.assertIn("No detector yet", [item.value for item in self.app.subheader])
            self.assertEqual(fit.call_count, 1)

    def test_upload_replacement_invalidates_existing_detector(self):
        self.navigate("Train Dataset")
        self.upload("initial.csv", other_claims().to_csv(index=False).encode())
        self.select("Target column", "decision")
        self.select("Positive fraud label", "confirmed")
        widget(self.app, "button", "Train & Analyze").click().run()
        self.assert_page_healthy()
        self.assertIn("training_run", self.app.session_state)
        self.navigate("Train Dataset")
        self.upload("replacement.csv", b"label,amount\nno,30\nyes,50\n")
        self.assertNotIn("training_run", self.app.session_state)
        self.assertEqual(widget(self.app, "selectbox", "Target column").value, "label")

    @unittest.skipUnless(ORIGINAL_CSV.is_file(), "Download the course CSV using DATASETS.md")
    def test_course_adapter_and_isolation_forest(self):
        self.navigate("Train Dataset")
        self.upload("insurance_claims.csv", (APP.parent / "insurance_claims.csv").read_bytes())
        self.assert_page_healthy()
        self.assertTrue(widget(self.app, "checkbox", "Apply course dataset adapter").value)
        self.select("Target column", "fraud_reported")
        self.select("Positive fraud label", "Y")
        self.select("Detector mode", "anomaly")
        widget(self.app, "button", "Train & Analyze").click().run()
        self.assert_page_healthy()
        result = self.app.session_state["training_run"]["result"]
        self.assertEqual(result.detector.mode, "anomaly")
        self.assertEqual(len(result.test_predictions), 200)
        self.assertIn("Removed by the dataset adapter", result.feature_decisions["reason"].values)
        self.navigate("Dashboard")
        self.assertTrue(any("default outlier cutoff" in info.value for info in self.app.info))

    def test_validation_and_bundled_artifact_states(self):
        self.load_detector("risk")
        self.assert_page_healthy()
        self.assertTrue(any("contains a fitted detector only" in item.value for item in self.app.info))
        self.assertEqual(len(self.app.get("vega_lite_chart")), 0)
        self.navigate("Train Dataset")
        self.upload("invalid.csv", b"label,amount\nyes,10\nyes,40\n")
        self.select("Target column", "label")
        self.assertTrue(widget(self.app, "button", "Train & Analyze").disabled)
        self.assertTrue(any("exactly two distinct labels" in item.value for item in self.app.error))
        self.assertNotIn("loaded_detector", self.app.session_state)

    def test_navigation_has_no_artifact_loader(self):
        self.assertFalse(any(item.label == "Bundled detectors" for item in self.app.expander))
        self.assertFalse(any(item.label == "Load local detector" for item in self.app.button))

    def load_detector(self, mode):
        if not ORIGINAL_CSV.is_file():
            self.skipTest("Download the course CSV using DATASETS.md")
        choice, filename = {
            "risk": ("Course MI-weighted scorer", "insurance_risk.joblib"),
            "anomaly": ("Course Isolation Forest", "insurance_anomaly.joblib"),
        }[mode]
        artifact = APP.parent / "artifacts" / filename
        if artifact.is_file():
            detector = Detector.load_trusted(artifact)
        else:
            detector = course_detector(mode)
        current = self.app.session_state
        for key in ("training_run", "claim_review", "batch_source", "batch_review"):
            if key in current:
                del current[key]
        current["loaded_detector"] = (choice, detector)
        current["detector_version"] = (current["detector_version"] if "detector_version" in current else 0) + 1
        self.app.run()
        self.assert_page_healthy()
        return detector

    def upload_batch(self, payload, filename="claims.csv"):
        self.app.file_uploader[0].set_value((filename, payload, "text/csv")).run()
        self.assert_page_healthy()

    def score_batch(self):
        widget(self.app, "button", "Score batch").click().run()
        self.assert_page_healthy()

    def test_individual_risk_matches_backend_with_unseen_and_missing_values(self):
        detector = self.load_detector("risk")
        self.navigate("Analyze Claim")
        values = dict.fromkeys(detector.features)
        numeric = next(name for name in detector.features if name in detector.schema.numerical)
        values[numeric] = 1357.5
        values["incident_severity"] = "unseen category"
        widget(self.app, "number_input", numeric).set_value(values[numeric])
        widget(self.app, "text_input", "incident_severity").set_value(values["incident_severity"])
        with patch("detection.train_detector") as fit:
            widget(self.app, "form_submit_button", "Score claim").click().run()
        fit.assert_not_called()
        self.assert_page_healthy()
        expected = detector.predict(pd.DataFrame([values]))
        review = self.app.session_state["claim_review"]
        pd.testing.assert_frame_equal(review["predictions"], expected, check_exact=True)
        self.assertIn("Risk score", [item.label for item in self.app.metric])
        self.assertEqual(len(self.app.get("vega_lite_chart")), 1)
        explanation = next(table.value for table in self.app.dataframe if "change" in table.value)
        self.assertAlmostEqual(explanation["change"].sum() + detector.scorer.baseline_rate,
                               expected["risk_score"].iloc[0])
        self.assertEqual(explanation.set_index("feature").loc["incident_severity", "change"], 0)
        handling = next(table.value for table in self.app.dataframe if "Handling" in table.value)
        self.assertIn("Unseen category", handling["Status"].values)
        self.assertIn("Missing", handling["Status"].values)

    def test_batch_scores_exports_and_evaluates_existing_labels_without_fitting(self):
        detector = self.load_detector("risk")
        course = pd.read_csv(APP.parent / "insurance_claims.csv", dtype=str, keep_default_na=False)
        claims = course.head(35).copy()
        claims.insert(0, "external_id", [f"{number:05d}" for number in claims.index])
        claims["fraudguard_prediction"] = "Original column"
        claims.loc[34] = claims.iloc[0]
        payload = claims.to_csv(index=False).encode()
        expected = detector.predict(io.BytesIO(payload))
        self.assertGreater(expected["prediction"].sum(), 0)
        self.assertLess(expected["prediction"].sum(), len(expected))
        self.navigate("Batch Analysis")
        self.upload_batch(payload)
        original_download = DeltaGenerator.download_button
        with (
            patch("detection.train_detector") as fit,
            patch.object(DeltaGenerator, "download_button", autospec=True, side_effect=original_download) as downloads,
        ):
            self.score_batch()
        fit.assert_not_called()
        review = self.app.session_state["batch_review"]
        pd.testing.assert_frame_equal(review["predictions"], expected, check_exact=True)
        pd.testing.assert_frame_equal(review["original"], claims)
        prefix = review["prefix"]
        self.assertNotEqual(prefix, "fraudguard_")
        all_csv, flagged_csv = [
            pd.read_csv(io.BytesIO(call.kwargs["data"]()), dtype=str, keep_default_na=False)
            for call in downloads.call_args_list
        ]
        self.assertEqual(all_csv["external_id"].tolist(), claims["external_id"].tolist())
        self.assertEqual(all_csv["fraudguard_prediction"].unique().tolist(), ["Original column"])
        self.assertEqual(all_csv[prefix + "source_row"].astype(int).tolist(), list(range(1, 36)))
        np.testing.assert_allclose(all_csv[prefix + "risk_score"].astype(float), expected["risk_score"])
        self.assertEqual(
            flagged_csv["external_id"].tolist(), claims.loc[expected["prediction"].eq(1), "external_id"].tolist()
        )

        widget(self.app, "checkbox", "Show flagged claims only").check().run()
        visible = next(table.value for table in self.app.dataframe if "external_id" in table.value)
        self.assertEqual(visible["external_id"].tolist(), flagged_csv["external_id"].tolist())
        self.select("Claim row to explain", expected["prediction"].eq(1)[lambda prediction: prediction].index[0])
        self.assertIn("Contributions relative to the training baseline", [item.value for item in self.app.subheader])
        with patch.object(Detector, "predict", side_effect=AssertionError("Evaluation must not rescore")):
            widget(self.app, "checkbox", "Evaluate against supplied labels").check().run()
        self.assert_page_healthy()
        labels = encode_target(read_claims(io.BytesIO(payload), detector.config), detector.config)
        metrics, _ = evaluate_predictions(labels, expected, detector.score_column)
        self.assertEqual(widget(self.app, "metric", "Accuracy").value, f"{metrics['accuracy']:.1%}")
        self.assertEqual(self.app.session_state["loaded_detector"][1].threshold, detector.threshold)

    def test_batch_missing_columns_and_invalid_labels(self):
        detector = self.load_detector("risk")
        self.navigate("Batch Analysis")
        self.upload_batch(b"unrelated_column\n1\n2\n")
        self.score_batch()
        self.assertTrue(any("Required feature columns are missing" in error.value for error in self.app.error))
        self.assertNotIn("batch_review", self.app.session_state)
        self.assertFalse(self.app.download_button)

        claims = pd.read_csv(APP.parent / "insurance_claims.csv").head(3)
        claims[detector.config.target_column] = "unknown"
        self.upload_batch(claims.to_csv(index=False).encode(), "invalid_labels.csv")
        self.score_batch()
        widget(self.app, "checkbox", "Evaluate against supplied labels").check().run()
        self.assert_page_healthy()
        self.assertTrue(any("Batch evaluation unavailable" in warning.value for warning in self.app.warning))
        self.assertIn("batch_review", self.app.session_state)
        self.assertNotIn("Accuracy", [item.label for item in self.app.metric])

    def test_isolation_forest_individual_and_targetless_batch_match_backend(self):
        detector = self.load_detector("anomaly")
        self.navigate("Analyze Claim")
        widget(self.app, "form_submit_button", "Score claim").click().run()
        self.assert_page_healthy()
        expected = detector.predict(pd.DataFrame([dict.fromkeys(detector.features)]))
        pd.testing.assert_frame_equal(self.app.session_state["claim_review"]["predictions"], expected, check_exact=True)
        self.assertIn("Anomaly score", [item.label for item in self.app.metric])
        self.assertNotIn("Risk score", [item.label for item in self.app.metric])
        self.assertFalse(self.app.get("vega_lite_chart"))

        self.navigate("Batch Analysis")
        claims = pd.read_csv(APP.parent / "insurance_claims.csv").head(8).drop(columns=detector.config.target_column)
        payload = claims.to_csv(index=False).encode()
        self.upload_batch(payload)
        self.score_batch()
        review = self.app.session_state["batch_review"]
        pd.testing.assert_frame_equal(review["predictions"], detector.predict(io.BytesIO(payload)), check_exact=True)
        self.assertEqual(review["predictions"].columns.tolist(), ["anomaly_score", "prediction"])
        self.assertFalse(any(item.label == "Evaluate against supplied labels" for item in self.app.checkbox))
        self.assertFalse(any(item.label == "Claim row to explain" for item in self.app.selectbox))
        self.load_detector("risk")
        self.assertNotIn("batch_review", self.app.session_state)
        self.assertNotIn("claim_review", self.app.session_state)

    def test_oracle_upload_automatically_checks_training_validation(self):
        path = APP.parent / "fraud_oracle.csv"
        if not path.is_file():
            self.skipTest("The optional Oracle source snapshot is unavailable")
        self.navigate("Train Dataset")
        self.upload(path.name, path.read_bytes())
        self.assertEqual(widget(self.app, "selectbox", "Target column").value, "FraudFound_P")
        self.assertEqual(widget(self.app, "selectbox", "Positive fraud label").value, 1)
        self.assertFalse(any(item.label == "Apply course dataset adapter" for item in self.app.checkbox))
        self.assertTrue(any("Training-validated optimization" in item.value for item in self.app.caption))
        widget(self.app, "button", "Train & Analyze").click().run()
        self.assert_page_healthy()
        result = self.app.session_state["training_run"]["result"]
        details = result.selected_configuration
        self.assertEqual(details["Method"], "Training-validated MI-weighted scorer")
        self.assertGreater(result.threshold_metrics["f1"], details["Baseline validation F1"])
        self.assertGreaterEqual(result.threshold_metrics["average_precision"], details["Baseline validation average precision"])
        self.assertTrue(result.cv_scores.index.intersection(result.test_predictions.index).empty)
        claims = read_claims(path, result.detector.config)
        expected = result.test_predictions.drop(columns="actual_fraud")
        pd.testing.assert_frame_equal(result.detector.predict(claims.loc[expected.index]), expected, check_exact=True)


if __name__ == "__main__":
    unittest.main()
