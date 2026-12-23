"""Dataset preparation and training-only feature selection for insurance claims."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder


class DatasetError(ValueError):
    """An input dataset or configuration cannot be used by the pipeline."""


@dataclass(frozen=True)
class PipelineConfig:
    target_column: str
    positive_label: object
    excluded_features: tuple[str, ...] = ()
    discrete_numerical_features: tuple[str, ...] = ()
    missing_values: tuple[str, ...] = ("", "?")
    top_k: int = 10
    correlation_threshold: float = 0.80
    test_size: float = 0.20
    cv_splits: int = 5
    random_state: int = 42

    def __post_init__(self):
        if not isinstance(self.target_column, str) or not self.target_column:
            raise DatasetError("Provide a non-empty target column name.")
        if (
            not isinstance(self.top_k, int) or self.top_k < 1
            or not isinstance(self.cv_splits, int) or self.cv_splits < 2
        ):
            raise DatasetError("top_k must be positive and cv_splits must be at least 2.")
        if not 0 <= self.correlation_threshold <= 1:
            raise DatasetError("correlation_threshold must be between 0 and 1.")
        if not 0 < self.test_size < 1:
            raise DatasetError("test_size must be between 0 and 1, exclusive.")


@dataclass(frozen=True)
class DatasetAdapter:
    """Optional deterministic cleaning rules for a particular source schema."""

    drop_columns: tuple[str, ...] = ()
    missing_replacements: dict[str, str] = field(default_factory=dict)

    def apply(self, claims: pd.DataFrame) -> pd.DataFrame:
        return claims.drop(columns=list(self.drop_columns), errors="ignore").fillna(
            self.missing_replacements
        )


def insurance_claims_adapter() -> DatasetAdapter:
    """Apply the course CSV's fixed cleaning rules without deriving new features."""
    return DatasetAdapter(
        drop_columns=(
            "_c39", "policy_number", "insured_zip", "incident_location",
            "policy_bind_date", "incident_date", "auto_year", "insured_sex",
        ),
        missing_replacements={
            "collision_type": "Not Applicable",
            "property_damage": "Unknown",
            "police_report_available": "Unknown",
        },
    )


def read_claims(source: str | Path | pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """Read a CSV or copy a DataFrame, recognizing only the configured text markers."""
    if isinstance(source, pd.DataFrame):
        claims = source.copy()
        if config.missing_values:
            claims = claims.replace(list(config.missing_values), np.nan).infer_objects()
    else:
        try:
            claims = pd.read_csv(source, keep_default_na=False, na_values=list(config.missing_values))
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise DatasetError(f"Cannot read the claims CSV: {exc}") from exc
    if not claims.columns.is_unique or any(not isinstance(name, str) for name in claims.columns):
        raise DatasetError("Dataset column names must be unique strings.")
    return claims


@dataclass(frozen=True)
class DatasetProfile:
    shape: tuple[int, int]
    numerical_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    missing_counts: pd.Series
    duplicate_rows: int
    constant_columns: tuple[str, ...]
    empty_columns: tuple[str, ...]
    possible_identifiers: tuple[str, ...]


def profile_claims(claims: pd.DataFrame) -> DatasetProfile:
    numerical = tuple(claims.select_dtypes(include="number").columns)
    missing = claims.isna().sum()
    unique = claims.nunique(dropna=True)
    # Full uniqueness is a screening clue; it does not automatically exclude a column.
    identifiers = unique.eq(len(claims)) & missing.eq(0) & (len(claims) > 1)
    return DatasetProfile(
        shape=claims.shape,
        numerical_columns=numerical,
        categorical_columns=tuple(name for name in claims if name not in numerical),
        missing_counts=missing,
        duplicate_rows=int(claims.duplicated().sum()),
        constant_columns=tuple(unique.index[unique.eq(1)]),
        empty_columns=tuple(unique.index[unique.eq(0)]),
        possible_identifiers=tuple(unique.index[identifiers]),
    )


def encode_target(claims: pd.DataFrame, config: PipelineConfig) -> pd.Series:
    if config.target_column not in claims:
        raise DatasetError(f"Required target column is missing: {config.target_column!r}.")
    target = claims[config.target_column]
    if target.isna().any() or target.nunique() != 2:
        raise DatasetError("The fraud target must have exactly two distinct, non-missing labels.")
    positive = target.eq(config.positive_label)
    if not positive.any() or positive.all():
        raise DatasetError(f"Positive fraud label {config.positive_label!r} must match one parsed target label.")
    return positive.astype(int).rename(config.target_column)


@dataclass(frozen=True)
class FeatureSchema:
    numerical: tuple[str, ...]
    categorical: tuple[str, ...]
    medians: dict[str, float]
    missing_category: dict[str, str]

    @classmethod
    def fit(
        cls, features: pd.DataFrame, *, numerical_columns: tuple[str, ...] | None = None
    ) -> "FeatureSchema":
        medians = {}
        missing_category = {}
        for name in features:
            column = features[name]
            observed = column.dropna()
            # A held-out text value can make the CSV parser give the entire column
            # a string dtype. Decide whether values are numerical from fitting rows.
            values = pd.to_numeric(observed, errors="coerce")
            numeric_dtype = (
                pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
            )
            numeric_text = (
                pd.api.types.is_string_dtype(column.dtype) and len(observed) and values.notna().all()
            )
            if numerical_columns is None:
                is_numerical = numeric_dtype or numeric_text
            else:
                is_numerical = name in numerical_columns
            if not is_numerical:
                observed_categories = set(observed.astype("string"))
                marker = "<missing>"
                while marker in observed_categories:
                    marker += "_"
                missing_category[name] = marker
                continue
            if not np.isfinite(values).all():
                raise DatasetError(f"Numerical feature {name!r} contains infinity.")
            medians[name] = float(values.median()) if len(values) else 0.0
        return cls(tuple(medians), tuple(missing_category), medians, missing_category)

    def transform(self, claims: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
        missing = [name for name in columns if name not in claims]
        if missing:
            raise DatasetError(f"Required feature columns are missing: {', '.join(map(repr, missing))}.")
        transformed = pd.DataFrame(index=claims.index)
        for name in columns:
            values = claims[name]
            if name in self.medians:
                try:
                    numeric = pd.to_numeric(values, errors="raise").astype(float)
                except (TypeError, ValueError) as exc:
                    raise DatasetError(f"Feature {name!r} must contain numerical values.") from exc
                if np.isinf(numeric).any():
                    raise DatasetError(f"Numerical feature {name!r} contains infinity.")
                transformed[name] = numeric.fillna(self.medians[name])
            else:
                transformed[name] = values.astype("string").fillna(self.missing_category[name])
        return transformed


@dataclass(frozen=True)
class FeatureAnalysis:
    schema: FeatureSchema
    mi_ranking: pd.DataFrame
    pearson_matrix: pd.DataFrame
    pearson_target_ranking: pd.DataFrame
    selected_features: tuple[str, ...]
    unusable_features: tuple[str, ...]
    feature_decisions: pd.DataFrame | None = None


def select_features(X_fit: pd.DataFrame, y_fit: pd.Series, config: PipelineConfig) -> FeatureAnalysis:
    """Calculate MI and Pearson statistics on fitting rows and screen the top candidates."""
    if not X_fit.index.equals(y_fit.index):
        raise DatasetError("Fitting labels and features must have matching row indices and order.")
    if not y_fit.isin([0, 1]).all():
        raise DatasetError("Feature selection requires fitting labels encoded as 0 or 1.")
    if y_fit.value_counts().reindex([0, 1], fill_value=0).min() < 2:
        raise DatasetError("Feature selection needs at least two fitting records of each fraud class.")
    if X_fit.shape[1] == 0:
        raise DatasetError("No feature columns are available.")

    schema = FeatureSchema.fit(X_fit)
    cleaned = schema.transform(X_fit, tuple(X_fit.columns))
    active = tuple(cleaned.columns[cleaned.nunique().gt(1)])
    unusable = tuple(name for name in X_fit if name not in active)
    if not active:
        raise DatasetError("No features vary in the fitting data.")

    encoded = cleaned.loc[:, list(active)].copy()
    categorical = [name for name in active if name in schema.categorical]
    if categorical:
        encoded[categorical] = OrdinalEncoder().fit_transform(encoded[categorical])
    discrete = encoded.columns.isin(categorical + list(config.discrete_numerical_features))
    scores = mutual_info_classif(
        encoded, y_fit, discrete_features=discrete, n_neighbors=3, random_state=config.random_state
    )
    ranking = pd.DataFrame({"feature": active, "mi_score": scores}).sort_values(
        "mi_score", ascending=False, kind="stable", ignore_index=True
    )

    numerical = cleaned.loc[:, [name for name in active if name in schema.numerical]]
    pearson = numerical.corr(method="pearson")
    signed = numerical.corrwith(y_fit, method="pearson")
    target_ranking = pd.DataFrame({"pearson_r": signed, "absolute_r": signed.abs()}).sort_values(
        "absolute_r", ascending=False, kind="stable"
    ).rename_axis("feature")

    eligible = ~ranking["feature"].isin(config.excluded_features)
    candidates = ranking.loc[eligible, "feature"].head(config.top_k)
    reasons = dict.fromkeys(ranking.loc[~eligible, "feature"], "Excluded by configuration")
    reasons.update(dict.fromkeys(ranking.loc[eligible, "feature"], "Outside the eligible MI shortlist"))
    selected = []
    retained_numerical = []
    for name in candidates:
        if name in pearson.columns:
            correlations = pearson.loc[name, retained_numerical]
            overlaps = correlations[correlations.abs().ge(config.correlation_threshold)]
            if not overlaps.empty:
                reasons[name] = f"Pearson overlap with {overlaps.index[0]} (r = {overlaps.iloc[0]:+.4f})"
                continue
            retained_numerical.append(name)
        selected.append(name)
        reasons[name] = "Retained after MI ranking and Pearson screening"
    if not selected:
        raise DatasetError("No eligible features remain after filtering fitting features.")
    decisions = ranking.assign(
        status=np.where(ranking["feature"].isin(selected), "Selected", "Rejected"),
        reason=ranking["feature"].map(reasons),
    )
    if unusable:
        unavailable = pd.DataFrame({
            "feature": unusable, "mi_score": np.nan, "status": "Rejected",
            "reason": "No variation in fitting data",
        })
        decisions = pd.concat([decisions, unavailable], ignore_index=True)
    return FeatureAnalysis(schema, ranking, pearson, target_ranking, tuple(selected), unusable, decisions)
