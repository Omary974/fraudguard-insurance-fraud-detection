"""Fit, evaluate, and reuse the MI-weighted and Isolation Forest detectors."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from adaptive_detection import AdaptiveScorer
from pipeline import (
    DatasetAdapter, DatasetError, DatasetProfile, FeatureAnalysis, FeatureSchema,
    PipelineConfig, encode_target, profile_claims, read_claims, select_features,
)

DetectionMode = Literal["risk", "anomaly"]
ClaimsSource = str | Path | pd.DataFrame


@dataclass(frozen=True)
class RiskScorer:
    weights: pd.Series
    bin_boundaries: dict[str, list[float]]
    risk_lookup_tables: dict[str, pd.DataFrame]
    baseline_rate: float

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series, analysis: FeatureAnalysis, config: PipelineConfig):
        selected = analysis.selected_features
        scores = analysis.mi_ranking.set_index("feature").loc[list(selected), "mi_score"]
        total_mi = scores.sum()
        if not np.isfinite(total_mi) or total_mi <= 0:
            raise DatasetError(
                "Selected MI scores sum to zero or are invalid; normalized risk weights cannot be fitted."
            )

        baseline = float(y.mean())
        bin_boundaries = {}
        lookups = {}
        for name in selected:
            groups = X[name]
            if name in analysis.schema.numerical and name not in config.discrete_numerical_features:
                quartiles = groups.quantile([0, 0.25, 0.50, 0.75, 1]).drop_duplicates()
                edges = [-np.inf, *quartiles.iloc[1:-1], np.inf]
                bin_boundaries[name] = edges
                groups = pd.cut(groups, edges)

            lookup = y.groupby(groups, observed=True).agg(fraud_count="sum", total_count="size")
            lookup["smoothed_risk"] = (lookup["fraud_count"] + 10 * baseline) / (lookup["total_count"] + 10)
            lookups[name] = lookup
        return cls(scores / total_mi, bin_boundaries, lookups, baseline)

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        contributions = pd.DataFrame(index=X.index)
        for name, weight in self.weights.items():
            groups = X[name]
            if name in self.bin_boundaries:
                groups = pd.cut(groups, self.bin_boundaries[name])
            feature_risk = groups.map(self.risk_lookup_tables[name]["smoothed_risk"])
            contributions[f"{name}_contribution"] = weight * feature_risk.astype(float).fillna(
                self.baseline_rate
            )
        contributions.insert(0, "risk_score", contributions.sum(axis=1))
        return contributions


@dataclass(frozen=True)
class AnomalyScorer:
    preprocessing: ColumnTransformer
    forest: IsolationForest

    @classmethod
    def fit(cls, normal_claims: pd.DataFrame, schema: FeatureSchema, random_state: int):
        numerical = [name for name in normal_claims if name in schema.numerical]
        categorical = [name for name in normal_claims if name in schema.categorical]
        preprocessing = ColumnTransformer([
            ("numerical", StandardScaler(), numerical),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        transformed = preprocessing.fit_transform(normal_claims)
        forest = IsolationForest(n_estimators=250, random_state=random_state).fit(transformed)
        return cls(preprocessing, forest)

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        values = -self.forest.score_samples(self.preprocessing.transform(X))
        return pd.DataFrame({"anomaly_score": values}, index=X.index)


@dataclass(frozen=True)
class Detector:
    """Fitted preprocessing, scorer, and decision threshold for compatible claims."""

    config: PipelineConfig
    adapter: DatasetAdapter | None
    mode: DetectionMode
    features: tuple[str, ...]
    schema: FeatureSchema
    scorer: RiskScorer | AnomalyScorer | AdaptiveScorer
    threshold: float

    @property
    def score_column(self) -> str:
        return "risk_score" if self.mode == "risk" else "anomaly_score"

    def predict(self, source: ClaimsSource) -> pd.DataFrame:
        """Score new rows and return 0/1 flags, preserving the original row index."""
        claims = read_claims(source, self.config)
        if self.adapter is not None:
            claims = self.adapter.apply(claims)
        return self._predict_prepared(claims)

    def _predict_prepared(self, claims: pd.DataFrame) -> pd.DataFrame:
        X = self.schema.transform(claims, self.features)
        if X.empty and self.mode == "anomaly":
            predictions = pd.DataFrame({"anomaly_score": pd.Series(dtype=float)}, index=X.index)
        else:
            predictions = self.scorer.score(X)
        scores = predictions[self.score_column]
        flagged = scores.ge(self.threshold) if self.mode == "risk" else scores.gt(self.threshold)
        predictions["prediction"] = flagged.astype(int)
        return predictions

    def save(self, path: str | Path) -> Path:
        """Save the fitted detector, replacing the destination only after a complete write."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            joblib.dump(self, temporary_path, compress=3)
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
        return destination

    @classmethod
    def load_trusted(cls, path: str | Path) -> "Detector":
        """Load an artifact from a trusted local training run. Joblib can execute code on load."""
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise DatasetError("The artifact does not contain a fitted Detector.")
        return model


@dataclass(frozen=True)
class TrainingResult:
    detector: Detector
    profile: DatasetProfile
    metrics: dict[str, float | int]
    confusion_matrix: pd.DataFrame
    feature_rankings: pd.DataFrame
    pearson_matrix: pd.DataFrame
    pearson_target_ranking: pd.DataFrame
    selected_features: tuple[str, ...]
    unusable_features: tuple[str, ...]
    test_predictions: pd.DataFrame
    cv_scores: pd.Series | None
    threshold_metrics: dict[str, float] | None
    dropped_duplicates: int
    feature_decisions: pd.DataFrame | None = None
    selected_configuration: dict | None = None


@dataclass(frozen=True)
class TrainingSplit:
    profile: DatasetProfile
    adapter_drops: pd.Index
    dropped_duplicates: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def _fit_risk(X: pd.DataFrame, y: pd.Series, config: PipelineConfig):
    analysis = select_features(X, y, config)
    prepared = analysis.schema.transform(X, analysis.selected_features)
    return analysis, RiskScorer.fit(prepared, y, analysis, config)


def _risk_cv_threshold(X: pd.DataFrame, y: pd.Series, config: PipelineConfig):
    if y.value_counts().min() < config.cv_splits:
        raise DatasetError(
            f"Risk threshold selection needs at least {config.cv_splits} training records "
            "in each fraud class. Use more data or fewer CV folds."
        )
    cv = StratifiedKFold(n_splits=config.cv_splits, shuffle=True, random_state=config.random_state)
    scores = np.full(len(y), np.nan)
    for fold, (fit, validation) in enumerate(cv.split(X, y), start=1):
        try:
            analysis, scorer = _fit_risk(X.iloc[fit], y.iloc[fit], config)
        except DatasetError as exc:
            raise DatasetError(f"Risk threshold CV fold {fold}: {exc}") from exc
        prepared = analysis.schema.transform(X.iloc[validation], analysis.selected_features)
        scores[validation] = scorer.score(prepared)["risk_score"].to_numpy()

    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The last precision-recall point has no threshold.
    points = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1]})
    total = points["precision"] + points["recall"]
    points["f1"] = (2 * points["precision"] * points["recall"] / total.where(total > 0)).fillna(0)
    best = points.sort_values(["f1", "recall", "threshold"], ascending=[False, False, True]).iloc[0]
    return pd.Series(scores, index=y.index, name="risk_score"), best.to_dict()


def evaluate_predictions(actual: pd.Series, predictions: pd.DataFrame, score_column: str):
    """Report binary metrics for already-scored claims and aligned 0/1 labels."""
    if not actual.index.equals(predictions.index):
        raise DatasetError("Evaluation labels and predictions must have matching row indices and order.")
    predicted = predictions["prediction"]
    scores = predictions[score_column]
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "roc_auc": roc_auc_score(actual, scores),
        "average_precision": average_precision_score(actual, scores),
        "flagged_claims": int(predicted.sum()),
    }
    confusion = pd.DataFrame(
        confusion_matrix(actual, predicted, labels=[0, 1]),
        index=pd.Index([0, 1], name="actual"),
        columns=pd.Index([0, 1], name="prediction"),
    )
    return metrics, confusion


def prepare_training_split(source, config, adapter=None) -> TrainingSplit:
    """Apply known cleanup rules and reconstruct the configured stratified split."""
    claims = read_claims(source, config)
    profile = profile_claims(claims)
    if adapter is not None:
        claims = adapter.apply(claims)
    # Exact duplicates are removed before splitting so they cannot cross the split.
    unique_claims = claims.drop_duplicates()
    dropped_duplicates = len(claims) - len(unique_claims)
    y = encode_target(unique_claims, config)
    X = unique_claims.drop(columns=config.target_column)
    if y.value_counts().min() < 2:
        raise DatasetError("A stratified split needs at least two records of each fraud class.")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
        )
    except ValueError as exc:
        raise DatasetError(f"Cannot create a stratified split: {exc}") from exc
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise DatasetError("Both splits must contain each fraud class. Add records or adjust test_size.")
    adapter_drops = profile.missing_counts.index.difference(claims.columns, sort=False)
    return TrainingSplit(profile, adapter_drops, dropped_duplicates, X_train, X_test, y_train, y_test)


def train_detector(
    source: ClaimsSource,
    config: PipelineConfig,
    *,
    mode: DetectionMode = "risk",
    adapter: DatasetAdapter | None = None,
) -> TrainingResult:
    """Train on a stratified fitting split and report evaluation on the untouched holdout."""
    if mode not in ("risk", "anomaly"):
        raise DatasetError("Detection mode must be 'risk' or 'anomaly'.")
    split = prepare_training_split(source, config, adapter)
    X_train, y_train = split.X_train, split.y_train

    cv_scores = None
    threshold_metrics = None
    if mode == "risk":
        cv_scores, threshold_metrics = _risk_cv_threshold(X_train, y_train, config)
        threshold_metrics.update({
            "roc_auc": roc_auc_score(y_train, cv_scores),
            "average_precision": average_precision_score(y_train, cv_scores),
        })
        analysis, scorer = _fit_risk(X_train, y_train, config)
        schema = analysis.schema
        threshold = threshold_metrics["threshold"]
    else:
        analysis = select_features(X_train, y_train, config)
        normal = X_train.loc[y_train.eq(0), list(analysis.selected_features)]
        schema = FeatureSchema.fit(normal, numerical_columns=analysis.schema.numerical)
        scorer = AnomalyScorer.fit(
            schema.transform(normal, analysis.selected_features), schema, config.random_state
        )
        threshold = float(-scorer.forest.offset_)

    detector = Detector(config, adapter, mode, analysis.selected_features, schema, scorer, threshold)
    details = {
        "Method": "Fixed MI-weighted risk scorer" if mode == "risk" else "Isolation Forest",
        "MI shortlist": config.top_k,
        "Pearson cutoff": config.correlation_threshold,
    }
    if mode == "risk":
        details.update({"MI exponent": 1, "Smoothing": 10, "Quantile bins": 4})
    return score_training_holdout(detector, split, analysis, cv_scores, threshold_metrics, details)


def score_training_holdout(detector, split, analysis, cv_scores, threshold_metrics, details):
    """Evaluate the selected detector once and package its fitting diagnostics."""
    predictions = detector._predict_prepared(split.X_test)
    predictions["actual_fraud"] = split.y_test.to_numpy()
    metrics, confusion = evaluate_predictions(split.y_test, predictions, detector.score_column)
    decisions = analysis.feature_decisions
    if len(split.adapter_drops):
        dropped = pd.DataFrame({
            "feature": split.adapter_drops, "mi_score": np.nan, "status": "Rejected",
            "reason": "Removed by the dataset adapter",
        })
        decisions = pd.concat([decisions, dropped], ignore_index=True)
    return TrainingResult(
        detector, split.profile, metrics, confusion, analysis.mi_ranking, analysis.pearson_matrix,
        analysis.pearson_target_ranking, analysis.selected_features, analysis.unusable_features,
        predictions, cv_scores, threshold_metrics, split.dropped_duplicates, decisions, details,
    )
