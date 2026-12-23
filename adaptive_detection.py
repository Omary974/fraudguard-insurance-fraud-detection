"""Opt-in correlation/MI research scorer. The production detector is unchanged."""

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score

from pipeline import DatasetError, FeatureAnalysis, FeatureSchema, PipelineConfig, select_features

SelectionRule = Literal["baseline", "refill", "categorical"]
CATEGORICAL_CUTOFF = 0.95
MIN_CATEGORY_SUPPORT = 3
MIN_CATEGORY_COVERAGE = 0.80
MIN_PAIR_SUPPORT = 15
MIN_PAIR_COVERAGE = 0.60
MAX_PAIRS = 2


def directional_mi(candidate: pd.Series, retained: pd.Series) -> float | None:
    """Estimate I(candidate; retained) / H(candidate) for supported fitting levels."""
    supported = (
        candidate.map(candidate.value_counts()).ge(MIN_CATEGORY_SUPPORT)
        & retained.map(retained.value_counts()).ge(MIN_CATEGORY_SUPPORT)
    )
    if not len(supported) or supported.mean() < MIN_CATEGORY_COVERAGE:
        return None
    left, right = candidate[supported], retained[supported]
    entropy = mutual_info_score(left, left)
    if entropy <= 1e-12 or right.nunique() < 2:
        return None
    return float(np.clip(mutual_info_score(left, right) / entropy, 0, 1))


def sparse_identifier(values: pd.Series) -> bool:
    counts = values.value_counts()
    return len(counts) >= 20 and (
        len(counts) / len(values) >= 0.50
        or counts[counts.lt(MIN_CATEGORY_SUPPORT)].sum() / len(values) >= 0.50
    )


@dataclass(frozen=True)
class Selection:
    features: tuple[str, ...]
    decisions: pd.DataFrame


def select_ranked_features(
    analysis: FeatureAnalysis, fitting: pd.DataFrame, config: PipelineConfig,
    top_k: int, rule: SelectionRule, associations: dict[tuple[str, str], float | None],
) -> Selection:
    """Screen candidates in MI order, optionally refilling rejected slots."""
    if rule not in ("baseline", "refill", "categorical") or top_k < 1:
        raise DatasetError("Choose a valid selection rule and positive shortlist size.")
    retained, rows = [], []
    eligible_seen = 0
    numerical = set(analysis.schema.numerical)
    categorical = set(analysis.schema.categorical)
    identifier_candidates = categorical | set(config.discrete_numerical_features)
    excluded = set(config.excluded_features)
    for feature, mi in analysis.mi_ranking.itertuples(index=False, name=None):
        kept = False
        overlap = None
        association = None
        if feature in excluded:
            reason = "Excluded by configuration"
        elif (rule == "baseline" and eligible_seen >= top_k) or len(retained) >= top_k:
            reason = "Outside the MI shortlist"
        else:
            eligible_seen += 1
            if rule == "categorical" and feature in identifier_candidates and sparse_identifier(fitting[feature]):
                reason = "Sparse high-cardinality attribute or possible identifier"
            else:
                for previous in retained:
                    if feature in numerical and previous in numerical:
                        value = float(analysis.pearson_matrix.at[feature, previous])
                        if abs(value) >= config.correlation_threshold:
                            overlap, association = previous, value
                            reason = "Numerical Pearson redundancy"
                            break
                    elif rule == "categorical" and feature in categorical and previous in categorical:
                        key = (feature, previous)
                        if key not in associations:
                            associations[key] = directional_mi(fitting[feature], fitting[previous])
                        value = associations[key]
                        if value is not None and value >= CATEGORICAL_CUTOFF:
                            overlap, association = previous, value
                            reason = "Directional categorical MI redundancy"
                            break
                if overlap is None:
                    kept, reason = True, "Retained"
                    retained.append(feature)
        rows.append((feature, mi, kept, reason, overlap, association))
    rows.extend((name, np.nan, False, "No fitting variation", None, None) for name in analysis.unusable_features)
    decisions = pd.DataFrame(rows, columns=[
        "feature", "mi_score", "selected", "reason", "retained_feature", "association"
    ])
    return Selection(tuple(retained), decisions)


@dataclass(frozen=True)
class ScoreOptions:
    top_k: int = 10
    exponent: float = 1
    smoothing: float = 10
    bins: int = 4

    def __post_init__(self):
        if self.top_k < 1 or self.bins < 2 or not np.isfinite([self.exponent, self.smoothing]).all():
            raise DatasetError("Scoring needs a positive shortlist and at least two quantile bins.")
        if self.exponent <= 0 or self.smoothing <= 0:
            raise DatasetError("MI exponent and smoothing must be positive.")


@dataclass(frozen=True)
class Grouping:
    edges: tuple[float, ...] | None
    levels: pd.Index | None

    @property
    def size(self):
        return len(self.edges) - 1 if self.edges is not None else len(self.levels)

    @classmethod
    def fit(cls, values, bins, continuous):
        if continuous:
            quantiles = values.quantile(np.linspace(0, 1, bins + 1)).drop_duplicates()
            return cls((-np.inf, *quantiles.iloc[1:-1], np.inf), None)
        return cls(None, pd.Index(values.unique()))

    def codes(self, values):
        if self.edges is not None:
            return pd.cut(values, self.edges, labels=False).fillna(-1).to_numpy(dtype=np.int64)
        return self.levels.get_indexer(values)


@dataclass(frozen=True)
class GroupStats:
    grouping: Grouping
    fitting_codes: np.ndarray
    counts: np.ndarray
    fraud_counts: np.ndarray

    def rates(self, baseline: float, smoothing: float) -> np.ndarray:
        return (self.fraud_counts + smoothing * baseline) / (self.counts + smoothing)


@dataclass(frozen=True)
class PairStats:
    first: str
    second: str
    stride: int
    keys: pd.Index
    counts: np.ndarray
    fraud_counts: np.ndarray
    incremental_mi: float

    def smoothed(self, marginal_rates, smoothing):
        ids = self.keys.to_numpy()
        marginal = (marginal_rates[self.first][ids // self.stride]
                    + marginal_rates[self.second][ids % self.stride]) / 2
        return (self.fraud_counts + smoothing * marginal) / (self.counts + smoothing)


def pair_statistics(first, second, first_codes, second_codes, stride, target):
    keys = first_codes * stride + second_codes
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    kept = counts >= MIN_PAIR_SUPPORT
    supported = kept[inverse]
    if kept.sum() < 2 or supported.mean() < MIN_PAIR_COVERAGE:
        return None
    y = target[supported]
    if np.unique(y).size < 2:
        return None
    joint_mi = mutual_info_score(keys[supported], y)
    marginal_mi = max(mutual_info_score(first_codes[supported], y), mutual_info_score(second_codes[supported], y))
    gain = float(joint_mi - marginal_mi)
    if gain <= 1e-12:
        return None
    fraud = np.bincount(inverse, weights=target, minlength=len(unique))
    return PairStats(first, second, stride, pd.Index(unique[kept]), counts[kept], fraud[kept], gain)


@dataclass(frozen=True)
class ScoreDetails:
    score: pd.Series
    single_contributions: pd.DataFrame
    interaction_contributions: pd.DataFrame


@dataclass(frozen=True)
class AdaptiveScorer:
    schema: FeatureSchema
    selection: Selection
    groupings: dict[str, Grouping]
    rates: dict[str, np.ndarray]
    weights: pd.Series
    baseline: float
    blend: float
    pairs: tuple[PairStats, ...]
    pair_rates: tuple[np.ndarray, ...]
    pair_weights: np.ndarray

    @property
    def baseline_rate(self):
        return self.baseline

    def _components(self, codes):
        rates = {}
        for name, group in codes.items():
            known = group >= 0
            values = np.full(len(group), self.baseline)
            values[known] = self.rates[name][group[known]]
            rates[name] = values
        singles = {name: (1 - self.blend) * self.weights[name] * rates[name] for name in rates}

        interactions = {}
        for pair, learned, weight in zip(self.pairs, self.pair_rates, self.pair_weights):
            first, second = codes[pair.first], codes[pair.second]
            keys = first * pair.stride + second
            where = pair.keys.get_indexer(keys)
            known = (first >= 0) & (second >= 0) & (where >= 0)
            values = (rates[pair.first] + rates[pair.second]) / 2
            values[known] = learned[where[known]]
            interactions[(pair.first, pair.second)] = self.blend * weight * values
        score = np.sum(list(singles.values()) + list(interactions.values()), axis=0)
        return score, singles, interactions

    def _scores(self, codes):
        return self._components(codes)[0]

    def predict(self, X: pd.DataFrame) -> ScoreDetails:
        features = self.selection.features
        cleaned = self.schema.transform(X, features)
        return self._details(cleaned)

    def _details(self, cleaned: pd.DataFrame) -> ScoreDetails:
        features = self.selection.features
        codes = {name: self.groupings[name].codes(cleaned[name]) for name in features}
        total, singles, pairs = self._components(codes)
        individual = pd.DataFrame(singles, index=cleaned.index)
        interactions = pd.DataFrame(pairs, index=cleaned.index)
        score = pd.Series(total, index=cleaned.index, name="risk_score")
        return ScoreDetails(score, individual, interactions)

    def score(self, cleaned: pd.DataFrame) -> pd.DataFrame:
        """Return the single-feature result in Detector's existing scoring format."""
        if self.blend:
            raise DatasetError("The app's score interface supports single-feature adaptive scoring.")
        details = self._details(cleaned)
        return pd.concat([details.score, details.single_contributions.add_suffix("_contribution")], axis=1)


class FittingFold:
    """Reuse fitting-only rankings, preprocessing, group statistics, and associations."""

    def __init__(self, X_fit: pd.DataFrame, y_fit: pd.Series, config: PipelineConfig):
        self.config = config
        self.analysis = select_features(X_fit, y_fit, config)
        self.mi = self.analysis.mi_ranking.set_index("feature")["mi_score"]
        self.fitting = self.analysis.schema.transform(X_fit, tuple(self.mi.index))
        self.target = y_fit.to_numpy()
        self.baseline = float(y_fit.mean())
        self.associations = {}
        self.selections = {}
        self.groups = {}
        self.pair_cache = {}

    def selection(self, options, rule):
        key = (options.top_k, rule)
        if key not in self.selections:
            self.selections[key] = select_ranked_features(
                self.analysis, self.fitting, self.config, options.top_k, rule, self.associations
            )
        return self.selections[key]

    def group_key(self, name, bins):
        continuous = name in self.analysis.schema.numerical and name not in self.config.discrete_numerical_features
        return name, bins if continuous else 0

    def group(self, name, bins):
        key = self.group_key(name, bins)
        if key not in self.groups:
            grouping = Grouping.fit(self.fitting[name], bins, continuous=bool(key[1]))
            codes = grouping.codes(self.fitting[name])
            counts = np.bincount(codes, minlength=grouping.size)
            fraud = np.bincount(codes, weights=self.target, minlength=grouping.size)
            self.groups[key] = GroupStats(grouping, codes, counts, fraud)
        return self.groups[key]

    def fit(self, options: ScoreOptions, rule: SelectionRule, blend: float = 0) -> AdaptiveScorer:
        if not 0 <= blend <= 1:
            raise DatasetError("Interaction blend must be in [0, 1].")
        selection = self.selection(options, rule)
        weights = self.mi.loc[list(selection.features)].pow(options.exponent)
        if weights.sum() <= 0:
            raise DatasetError("Selected features must have a positive total MI weight.")
        weights /= weights.sum()
        groups = {name: self.group(name, options.bins) for name in selection.features}
        rates = {name: stats.rates(self.baseline, options.smoothing) for name, stats in groups.items()}
        pairs = []
        if blend:
            for first, second in combinations(selection.features, 2):
                key = (self.group_key(first, options.bins), self.group_key(second, options.bins))
                if key not in self.pair_cache:
                    self.pair_cache[key] = pair_statistics(
                        first, second, groups[first].fitting_codes, groups[second].fitting_codes,
                        groups[second].grouping.size, self.target,
                    )
                stats = self.pair_cache[key]
                if stats is not None:
                    pairs.append(stats)
            pairs.sort(key=lambda pair: -pair.incremental_mi)
        pairs = tuple(pairs[:MAX_PAIRS])
        pair_weights = np.array([pair.incremental_mi for pair in pairs])
        if pairs:
            pair_weights /= pair_weights.sum()
        return AdaptiveScorer(
            self.analysis.schema, selection, {name: stats.grouping for name, stats in groups.items()},
            rates, weights, self.baseline, blend if pairs else 0, pairs,
            tuple(pair.smoothed(rates, options.smoothing) for pair in pairs), pair_weights,
        )


class ValidationFold:
    """Cache validation group codes without inspecting validation labels."""

    def __init__(self, fitting: FittingFold, validation: pd.DataFrame):
        self.fitting = fitting
        self.validation = validation
        self.prepared = {}
        self.codes = {}

    def score(self, options: ScoreOptions, rule: SelectionRule, blend: float = 0):
        scorer = self.fitting.fit(options, rule, blend)
        codes = {}
        for name, grouping in scorer.groupings.items():
            key = self.fitting.group_key(name, options.bins)
            if key not in self.codes:
                if name not in self.prepared:
                    self.prepared[name] = scorer.schema.transform(self.validation, (name,))[name]
                self.codes[key] = grouping.codes(self.prepared[name])
            codes[name] = self.codes[key]
        return scorer._scores(codes), scorer
