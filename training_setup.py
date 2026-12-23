"""Reviewable training suggestions and the Phase 12B activation policy."""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from adaptive_detection import FittingFold, ScoreOptions, ValidationFold
from detection import Detector, evaluate_predictions, prepare_training_split, score_training_holdout, train_detector
from phase12b import GRID, choose_threshold, collect_validation_scores
from pipeline import DatasetError, PipelineConfig, insurance_claims_adapter

RESULTS = Path(__file__).resolve().parent / "phase12b_results"
TARGET_NAMES = ("fraudreported", "fraudfoundp", "isfraud", "fraud", "target", "label", "decision")
PERSONAL_ATTRIBUTES = {
    "age", "ageofpolicyholder", "sex", "insuredsex", "gender", "maritalstatus",
    "insuredhobbies", "hobbies", "insurededucationlevel", "insuredoccupation",
    "insuredrelationship",
}


def _token(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _evidence(relative):
    path = RESULTS / relative / "run.json"
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def evidence_profile(digest):
    for study in ("insurance_claims", "fraud_oracle_confirmed"):
        evidence = _evidence(study)
        if evidence.get("source_sha256") == digest:
            return study, evidence["config"]
    return None, {}


def compatible_course_schema(columns):
    adapter = insurance_claims_adapter()
    required = set(adapter.drop_columns) | set(adapter.missing_replacements) | {"fraud_reported"}
    return required.issubset(columns)


@dataclass(frozen=True)
class Suggestions:
    target: str | None
    identifiers: tuple[str, ...]
    excluded: tuple[str, ...]
    discrete: tuple[str, ...]


def suggest_columns(claims, preferred=None, target=None):
    preferred = preferred or {}
    counts = claims.nunique()
    if target is None:
        binary = list(counts.index[counts.eq(2) & claims.notna().all()])
        named = {_token(name): name for name in binary}
        target = preferred.get("target_column")
        if target not in binary:
            target = next((named[alias] for alias in TARGET_NAMES if alias in named), None)
        if target is None and len(binary) == 1:
            target = binary[0]

    numerical = claims.select_dtypes(include="number")
    identifiers = []
    for name in claims:
        token = _token(name)
        if name != target and counts[name] > 1 and (
            token in {"id", "uid", "index", "rowid"}
            or re.fullmatch(r"(policy|claim|customer|record|case|transaction|rep)(id|number|key|no|reference)", token)
            or (name not in numerical and len(claims) >= 20 and counts[name] == len(claims))
        ):
            identifiers.append(name)
    exclusions = preferred.get("excluded_features")
    if exclusions is None:
        exclusions = [name for name in claims if name in identifiers or _token(name) in PERSONAL_ATTRIBUTES]
    excluded = tuple(name for name in exclusions if name in claims and name != target)
    discrete = preferred.get("discrete_numerical_features")
    if discrete is None:
        discrete = []
        for name in numerical:
            values = numerical[name].dropna()
            if 1 < counts[name] <= 12 and counts[name] <= len(values) / 4 and values.mod(1).eq(0).all():
                discrete.append(name)
    return Suggestions(target, tuple(identifiers), excluded,
                       tuple(name for name in discrete if name in numerical and name != target))


def suggest_positive(labels, preferred=None):
    if len(labels) != 2:
        return None
    if preferred is not None and preferred in labels:
        return preferred
    positive_names = {"1", "y", "yes", "true", "fraud", "fraudulent", "confirmed", "positive"}
    matches = [label for label in labels if _token(label) in positive_names]
    return matches[0] if len(matches) == 1 else None


def validated_optimization_supported(digest, config, adapter):
    study, original = evidence_profile(digest)
    if study != "fraud_oracle_confirmed" or adapter is not None:
        return False
    original = dict(original)
    for name in ("excluded_features", "discrete_numerical_features", "missing_values"):
        original[name] = tuple(original[name])
    return config == PipelineConfig(**original)


def train_validated_detector(source, config, *, progress):
    """Choose a single-feature scorer on training CV, then score the holdout once."""
    split = prepare_training_split(source, config)
    X, y = split.X_train, split.y_train
    if y.value_counts().min() < config.cv_splits:
        raise DatasetError("There are too few training claims of either class for validation.")
    splitter = StratifiedKFold(n_splits=config.cv_splits, shuffle=True, random_state=config.random_state)
    folds = []
    for number, (fit, validation) in enumerate(splitter.split(X, y), 1):
        progress(15 + 8 * number, f"Preparing training validation fold {number} of {config.cv_splits}")
        folds.append((validation, ValidationFold(
            FittingFold(X.iloc[fit], y.iloc[fit], config), X.iloc[validation],
        )))
    progress(60, "Comparing fixed and tuned single-feature settings on training folds")
    defaults = ScoreOptions(top_k=config.top_k)
    baseline_scores = collect_validation_scores(folds, y, defaults, "baseline")
    baseline_cutoff, baseline_f1 = choose_threshold(y, baseline_scores)
    baseline_ap = average_precision_score(y, baseline_scores)
    best = None
    for options in GRID:
        try:
            scores = collect_validation_scores(folds, y, options, "categorical")
        except DatasetError:
            continue
        cutoff, f1 = choose_threshold(y, scores)
        ap = average_precision_score(y, scores)
        if f1 > baseline_f1 + 1e-12 and ap >= baseline_ap - 1e-12:
            if best is None or (f1, ap) > best[:2]:
                best = (f1, ap, cutoff, options, scores)
    if best:
        _, _, cutoff, chosen, scores = best
        rule, method = "categorical", "Training-validated MI-weighted scorer"
    else:
        cutoff, chosen, scores = baseline_cutoff, defaults, baseline_scores
        rule, method = "baseline", "Fixed MI-weighted risk scorer"

    progress(86, "Refitting the chosen configuration on all training claims")
    fitting = FittingFold(X, y, config)
    scorer = fitting.fit(chosen, rule)
    features = scorer.selection.features
    decisions = scorer.selection.decisions.assign(status=lambda rows: np.where(rows.selected, "Selected", "Rejected"))
    analysis = replace(fitting.analysis, selected_features=features, feature_decisions=decisions)
    detector = Detector(config, None, "risk", features, scorer.schema, scorer, cutoff)
    cv_scores = pd.Series(scores, index=y.index, name="risk_score")
    cv_predictions = pd.DataFrame({"risk_score": cv_scores, "prediction": cv_scores.ge(cutoff).astype(int)})
    validation, _ = evaluate_predictions(y, cv_predictions, "risk_score")
    validation["threshold"] = cutoff
    details = {
        "Method": method, "MI shortlist": chosen.top_k, "Pearson cutoff": config.correlation_threshold,
        "MI exponent": chosen.exponent, "Smoothing": chosen.smoothing, "Quantile bins": chosen.bins,
        "Baseline validation F1": baseline_f1, "Baseline validation average precision": baseline_ap,
    }
    if best:
        details["Categorical redundancy cutoff"] = 0.95
    progress(95, "Evaluating the selected scorer on the held-out split")
    return score_training_holdout(detector, split, analysis, cv_scores, validation, details)
