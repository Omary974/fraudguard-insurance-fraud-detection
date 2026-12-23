"""Run bounded, nested Phase 12B ablations on a known original training partition."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

from adaptive_detection import FittingFold, ScoreOptions, SelectionRule, ValidationFold
from detection import evaluate_predictions
from pipeline import DatasetError, PipelineConfig, encode_target, insurance_claims_adapter, read_claims

ROOT = Path(__file__).resolve().parent
COURSE_SHA256 = "be11b9370c0cda353a4519832803d07bb90a494e91dfd9d56a85aa4093ba5378"
COURSE_RUN = ROOT / "phase12b_results" / "insurance_claims" / "run.json"
GRID = tuple(ScoreOptions(*values) for values in product((4, 6, 10, 15), (0.5, 1), (10, 30, 50), (4, 8)))
BLENDS = (0.0, 0.15, 0.30)
METHODS = ("Baseline", "Pearson + refill", "Categorical NMI", "Tuned singles", "Conditional interactions")


@dataclass(frozen=True)
class Trial:
    options: ScoreOptions
    rule: SelectionRule
    blend: float
    threshold: float
    f1: float
    average_precision: float


def choose_threshold(target, scores):
    precision, recall, thresholds = precision_recall_curve(target, scores)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    # Primary key F1, followed by higher recall and lower threshold.
    best = np.lexsort((thresholds, -recall, -f1))[0]
    return float(thresholds[best]), float(f1[best])


def collect_validation_scores(folds, y, options, rule, blend=0.0):
    scores = np.full(len(y), np.nan)
    for indices, fold in folds:
        scores[indices], _ = fold.score(options, rule, blend)
    if not np.isfinite(scores).all():
        raise DatasetError("Every inner validation row must have a finite score.")
    return scores


def _trial(folds, y, options, rule, blend=0.0):
    scores = collect_validation_scores(folds, y, options, rule, blend)
    threshold, f1 = choose_threshold(y, scores)
    return Trial(options, rule, blend, threshold, f1, float(average_precision_score(y, scores)))


def _trial_row(fold, ablation, trial):
    return {
        "outer_fold": fold, "ablation": ablation, **asdict(trial.options),
        "selection_rule": trial.rule, "blend": trial.blend, "threshold": trial.threshold,
        "inner_f1": trial.f1, "inner_average_precision": trial.average_precision,
    }


def _select_trials(folds, target, config, fold_number, grid):
    defaults = ScoreOptions(top_k=config.top_k)
    choices = {
        method: _trial(folds, target, defaults, rule)
        for method, rule in zip(METHODS[:3], ("baseline", "refill", "categorical"))
    }
    rows = [_trial_row(fold_number, name, trial) for name, trial in choices.items()]
    singles = []
    for options in grid:
        try:
            trial = _trial(folds, target, options, "categorical")
        except DatasetError as exc:
            rows.append({"outer_fold": fold_number, "ablation": "Single-score grid", **asdict(options),
                         "selection_rule": "categorical", "blend": 0.0, "unavailable_reason": str(exc)})
            continue
        singles.append(trial)
        rows.append(_trial_row(fold_number, "Single-score grid", trial))
    if not singles:
        raise DatasetError("No single-score search configuration could be fitted in every inner fold.")
    single = max(singles, key=lambda trial: (trial.f1, trial.average_precision))
    choices["Tuned singles"] = single

    # Compare only against the winning single-feature settings. The AP guard
    # keeps a blend from improving one cutoff while degrading the inner ranking.
    interactions = [single]
    rows.append(_trial_row(fold_number, "Interaction grid", single))
    for blend in BLENDS[1:]:
        trial = _trial(folds, target, single.options, "categorical", blend)
        rows.append(_trial_row(fold_number, "Interaction grid", trial))
        if trial.f1 > single.f1 + 1e-12 and trial.average_precision >= single.average_precision - 1e-12:
            interactions.append(trial)
    choices["Conditional interactions"] = max(interactions, key=lambda trial: (trial.f1, trial.average_precision))
    return choices, rows


@dataclass(frozen=True)
class NestedResults:
    pooled_metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    fold_variability: pd.DataFrame
    confusion_matrices: pd.DataFrame
    configurations: pd.DataFrame
    trials: pd.DataFrame
    feature_decisions: pd.DataFrame
    predictions: pd.DataFrame
    runtime: pd.DataFrame


def run_nested(
    X: pd.DataFrame, y: pd.Series, config: PipelineConfig, *, grid: tuple[ScoreOptions, ...] = GRID,
) -> NestedResults:
    """Evaluate all ablations on the same 5 outer and 4 inner training-only folds."""
    if not X.index.is_unique or not X.index.equals(y.index):
        raise DatasetError("Research training rows need unique, aligned feature and target indices.")
    if not y.isin([0, 1]).all() or y.value_counts().reindex([0, 1], fill_value=0).min() < 5:
        raise DatasetError("Nested validation needs at least five original training records in each encoded class.")
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.random_state)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=config.random_state)
    counts = np.zeros(len(X), dtype=int)
    pooled_scores = {method: np.full(len(X), np.nan) for method in METHODS}
    pooled_flags = {method: np.zeros(len(X), dtype=int) for method in METHODS}
    fold_numbers = np.zeros(len(X), dtype=int)
    config_rows, trial_rows, metric_rows, decisions, runtime = [], [], [], [], []

    for number, (fit, validation) in enumerate(outer.split(X, y), start=1):
        start = perf_counter()
        X_fit, y_fit = X.iloc[fit], y.iloc[fit]
        folds = []
        inner_counts = np.zeros(len(X_fit), dtype=int)
        for inner_fit, inner_validation in inner.split(X_fit, y_fit):
            learned = FittingFold(X_fit.iloc[inner_fit], y_fit.iloc[inner_fit], config)
            folds.append((inner_validation, ValidationFold(learned, X_fit.iloc[inner_validation])))
            inner_counts[inner_validation] += 1
        if not (inner_counts == 1).all():
            raise DatasetError("Inner validation rows must be scored exactly once.")

        selected, trials = _select_trials(folds, y_fit, config, number, grid)
        trial_rows.extend(trials)
        inner_seconds = perf_counter() - start
        outer_fit = ValidationFold(FittingFold(X_fit, y_fit, config), X.iloc[validation])
        for method, trial in selected.items():
            scores, scorer = outer_fit.score(trial.options, trial.rule, trial.blend)
            flags = (scores >= trial.threshold).astype(int)
            predictions = pd.DataFrame({"risk_score": scores, "prediction": flags}, index=X.index[validation])
            metrics, _ = evaluate_predictions(y.iloc[validation], predictions, "risk_score")
            metric_rows.append({"outer_fold": number, "ablation": method, **metrics})
            pooled_scores[method][validation] = scores
            pooled_flags[method][validation] = flags
            config_rows.append({
                **_trial_row(number, method, trial), "effective_blend": scorer.blend,
                "selected_features": json.dumps(scorer.selection.features),
                "selected_pairs": json.dumps([
                    [pair.first, pair.second, pair.incremental_mi] for pair in scorer.pairs
                ]),
            })
            decisions.append(scorer.selection.decisions.assign(outer_fold=number, ablation=method))
        counts[validation] += 1
        fold_numbers[validation] = number
        elapsed = perf_counter() - start
        runtime.append({
            "outer_fold": number, "inner_fits_and_search_seconds": inner_seconds,
            "outer_fit_and_evaluation_seconds": elapsed - inner_seconds, "total_seconds": elapsed,
        })

    if not (counts == 1).all():
        raise DatasetError("Outer validation rows must be scored exactly once.")
    pooled, matrices, predictions = [], [], []
    for method in METHODS:
        frame = pd.DataFrame({"risk_score": pooled_scores[method], "prediction": pooled_flags[method]}, index=X.index)
        metrics, matrix = evaluate_predictions(y, frame, "risk_score")
        pooled.append({"ablation": method, **metrics})
        matrices.append(matrix.stack().rename("claims").reset_index().assign(ablation=method))
        predictions.append(frame.assign(source_row=X.index, actual=y.to_numpy(), outer_fold=fold_numbers, ablation=method))
    fold_metrics = pd.DataFrame(metric_rows)
    variability = fold_metrics.drop(columns="outer_fold").groupby("ablation", sort=False).agg(["mean", "std"])
    variability.columns = [f"{metric}_{stat}" for metric, stat in variability.columns]
    return NestedResults(
        pd.DataFrame(pooled), fold_metrics, variability.reset_index(), pd.concat(matrices, ignore_index=True),
        pd.DataFrame(config_rows), pd.DataFrame(trial_rows), pd.concat(decisions, ignore_index=True),
        pd.concat(predictions, ignore_index=True), pd.DataFrame(runtime),
    )


def load_course_partition():
    source = ROOT / "insurance_claims.csv"
    if not source.is_file():
        raise DatasetError("Download insurance_claims.csv as described in DATASETS.md.")
    if hashlib.sha256(source.read_bytes()).hexdigest() != COURSE_SHA256:
        raise DatasetError("The course CSV differs from the original snapshot. Supply an original training-row manifest.")
    run = json.loads(COURSE_RUN.read_text(encoding="utf-8"))
    if run["source_sha256"] != COURSE_SHA256:
        raise DatasetError("The course run configuration refers to a different CSV snapshot.")
    config = PipelineConfig(**run["config"])
    claims = insurance_claims_adapter().apply(read_claims(source, config)).drop_duplicates()
    y = encode_target(claims, config)
    train, _ = train_test_split(
        np.arange(len(claims)), test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    # Original labels are used above only to reproduce the already-established membership.
    return claims.iloc[train].drop(columns=config.target_column), y.iloc[train], config


def load_external_partition(source, config, *, training_rows=None, course_adapter=False):
    claims = read_claims(source, config)
    if training_rows is not None:
        if (
            not isinstance(training_rows, list) or not training_rows
            or any(type(row) is not int or not 0 <= row < len(claims) for row in training_rows)
            or len(set(training_rows)) != len(training_rows)
        ):
            raise DatasetError("Training-row manifest must be a JSON array of unique, valid zero-based data row positions.")
        claims = claims.iloc[training_rows]
    if course_adapter:
        claims = insurance_claims_adapter().apply(claims)
    y = encode_target(claims, config)
    return claims.drop(columns=config.target_column), y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    partition = parser.add_mutually_exclusive_group(required=True)
    partition.add_argument("--course", action="store_true", help="Use the verified original course split.")
    partition.add_argument("--training-only", action="store_true", help="The supplied CSV already contains only original training rows.")
    partition.add_argument("--training-rows", type=Path, help="JSON array of original training row positions in their original split order.")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--config", type=Path, help="JSON object of PipelineConfig arguments.")
    parser.add_argument("--course-adapter", action="store_true", help="Apply the existing course cleanup adapter to an external CSV.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output directory to preserve existing results.")
    try:
        if args.course:
            if args.csv or args.config or args.course_adapter:
                parser.error("--course already specifies its CSV, configuration, and adapter.")
            X, y, config = load_course_partition()
            source = ROOT / "insurance_claims.csv"
        else:
            if args.csv is None or args.config is None:
                parser.error("External training data need --csv and --config.")
            source = args.csv
            config = PipelineConfig(**json.loads(args.config.read_text(encoding="utf-8-sig")))
            rows = json.loads(args.training_rows.read_text(encoding="utf-8-sig")) if args.training_rows else None
            if args.training_rows is not None and rows is None:
                raise DatasetError("Training-row manifest cannot be null.")
            X, y = load_external_partition(source, config, training_rows=rows, course_adapter=args.course_adapter)
        result = run_nested(X, y, config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in vars(result).items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    metadata = {
        "source": source.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "training_rows": len(X), "training_features": X.shape[1], "positive_training_rows": int(y.sum()),
        "outer_folds": 5, "inner_folds": 4, "scoring_grid_size": len(GRID), "interaction_blends": BLENDS,
        "config": asdict(config), "runtime_seconds": float(result.runtime["total_seconds"].sum()),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(result.pooled_metrics.round(4).to_string(index=False))
    print(f"Completed {len(X):,} original training rows in {metadata['runtime_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
