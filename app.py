"""FraudGuard's local Streamlit interface."""

import csv
import hashlib
import io
import logging
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from adaptive_detection import AdaptiveScorer
from detection import RiskScorer, evaluate_predictions, train_detector
from pipeline import DatasetError, PipelineConfig, encode_target, insurance_claims_adapter, read_claims
from training_setup import (
    compatible_course_schema, evidence_profile, suggest_columns, suggest_positive,
    train_validated_detector, validated_optimization_supported,
)

MODES = {"risk": "MI-weighted risk scorer", "anomaly": "Isolation Forest"}
NAVIGATION = ("Dashboard", "Train Dataset", "Data Mining Analytics", "Analyze Claim", "Batch Analysis")
BLUE = "#255CA7"
AMBER = "#976006"
LOG = logging.getLogger(__name__)

st.set_page_config(page_title="FraudGuard | Insurance Fraud Analytics", layout="wide")


def apply_layout():
    st.html("""
        <style>
        [data-testid="stMainBlockContainer"] { max-width: 85rem; padding-top: 2.5rem; }
        [data-testid="stMetric"] { background: #fff; border-radius: 0.75rem; }
        @media (max-width: 720px) {
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important; min-width: 0 !important;
            }
            [data-testid="stMainBlockContainer"] { padding-top: 1.5rem; }
        }
        </style>
    """)


def clear_results():
    for key in ("training_run", "loaded_detector", "claim_review", "batch_source", "batch_review"):
        st.session_state.pop(key, None)
    st.session_state["detector_version"] = st.session_state.get("detector_version", 0) + 1


def activate_dataset(name, content):
    identity = hashlib.sha256(content).hexdigest()
    current = st.session_state.get("dataset")
    if current is None or current["identity"] != identity:
        clear_results()
        st.session_state.pop("configuration", None)
        st.session_state.pop("parsed_preview", None)
    st.session_state["dataset"] = {"name": name, "content": content, "identity": identity}


def use_uploaded_csv():
    upload = st.session_state.get("csv_upload")
    if upload is not None:
        activate_dataset(upload.name, upload.getvalue())
    elif st.session_state.get("dataset"):
        st.session_state.pop("dataset")
        st.session_state.pop("configuration", None)
        st.session_state.pop("parsed_preview", None)
        clear_results()


def open_training():
    st.session_state["page"] = "Train Dataset"


def active_run():
    run = st.session_state.get("training_run")
    source = st.session_state.get("dataset")
    configuration = st.session_state.get("configuration")
    if run and source and run["signature"] == (source["identity"], configuration):
        return run
    return None


def active_detector():
    run = active_run()
    if run:
        return run["name"], run["result"].detector
    return st.session_state.get("loaded_detector", (None, None))


def sidebar():
    with st.sidebar:
        st.title("FraudGuard")
        st.caption("Insurance Fraud Analytics")
        st.divider()
        next_page = st.session_state.pop("next_page", None)
        if next_page:
            st.session_state["page"] = next_page
        page = st.radio("Navigation", NAVIGATION, key="page")
        detector_name, model = active_detector()
        if model is not None:
            st.caption("Active detector")
            st.text(detector_name)
            st.caption(f"{MODES[model.mode]} · cutoff {model.threshold:.6f}")
        source = st.session_state.get("dataset")
        if source:
            st.caption("Active CSV")
            st.text(source["name"])
    return page


def missing_markers(text):
    # Keep an empty line as the marker for empty fields. Each other line is literal.
    return tuple(dict.fromkeys(text.split("\n")))


def preview_claims(source, markers):
    cache_key = (source["identity"], markers)
    stored = st.session_state.get("parsed_preview")
    if stored and stored[0] == cache_key:
        return stored[1]
    preview_config = PipelineConfig(target_column="preview", positive_label=None, missing_values=markers)
    claims = read_claims(io.BytesIO(source["content"]), preview_config)
    st.session_state["parsed_preview"] = (cache_key, claims)
    return claims


def train_page():
    st.title("Train Dataset")
    st.caption("Upload a labeled claims CSV, confirm the fraud label, and train.")
    st.file_uploader("Claims CSV", type=["csv"], key="csv_upload", on_change=use_uploaded_csv)
    source = st.session_state.get("dataset")
    if source is None:
        st.info("Choose a CSV with a column that records whether fraud was reported.")
        return

    key = source["identity"]
    saved = st.session_state.get("configuration") or {}
    _, preferred = evidence_profile(key)
    st.subheader("Confirm the labels")
    settings = st.container()
    advanced = st.expander("Advanced settings")
    marker_text = advanced.text_area(
        "Missing-value placeholders",
        value=saved.get("marker_text", "\n".join(preferred.get("missing_values", ("", "?")))),
        key=f"markers:{key}",
        help="Enter one literal placeholder per line. An empty line represents a blank cell.",
    )
    markers = missing_markers(marker_text)
    try:
        claims = preview_claims(source, markers)
    except (DatasetError, UnicodeError, ValueError) as exc:
        clear_results()
        st.error(f"Unable to preview CSV. {exc}")
        return

    course = compatible_course_schema(claims.columns)
    apply_adapter = course and advanced.checkbox(
        "Apply course dataset adapter", value=saved.get("adapter", True), key=f"adapter:{key}",
        help="The uploaded columns match the course adapter's schema.",
    )
    adapter = insurance_claims_adapter() if apply_adapter else None
    working = adapter.apply(claims) if adapter else claims
    fields = list(working)
    suggested = suggest_columns(working, preferred)
    target_default = saved.get("target", suggested.target)
    with settings:
        target_column, positive_column = st.columns(2)
        target = target_column.selectbox(
            "Target column", fields, index=fields.index(target_default) if target_default in fields else None,
            placeholder="Choose a binary label column", key=f"target:{key}:{apply_adapter}",
        )
        labels = list(working[target].dropna().unique()) if target is not None else []
        matching_profile = preferred if preferred.get("target_column") == target else {}
        positive_default = suggest_positive(labels, matching_profile.get("positive_label"))
        if saved.get("target") == target and "positive" in saved:
            positive_default = saved["positive"]
        positive = positive_column.selectbox(
            "Positive fraud label", labels,
            index=labels.index(positive_default) if positive_default in labels else None,
            placeholder="Choose the label that means fraud", disabled=len(labels) != 2,
            key=f"positive:{key}:{apply_adapter}:{target}:{marker_text}",
        )
        st.caption("Review both selections before training.")
    suggestions = suggest_columns(working, matching_profile, target)
    removed_ids = [name for name in suggest_columns(claims, preferred, target).identifiers if name not in working]
    with advanced:
        mode = st.selectbox(
            "Detector mode", tuple(MODES), index=int(saved.get("mode") == "anomaly"),
            format_func=MODES.get, key=f"mode:{key}",
        )
        ids = [*suggestions.identifiers, *removed_ids]
        st.caption("Possible identifiers · " + (", ".join(ids) if ids else "None suggested"))
        if removed_ids:
            st.caption("Course adapter removes " + ", ".join(removed_ids) + ".")
        available = [name for name in fields if name != target]
        numerical = [name for name in working.select_dtypes(include="number") if name != target]
        exclusions_col, numerical_col = st.columns(2)
        excluded = exclusions_col.multiselect(
            "Excluded columns", available,
            default=[name for name in saved.get("excluded", suggestions.excluded) if name in available],
            key=f"excluded:{key}:{apply_adapter}:{target}",
        )
        discrete = numerical_col.multiselect(
            "Discrete numerical features", numerical,
            default=[name for name in saved.get("discrete", suggestions.discrete) if name in numerical],
            key=f"discrete:{key}:{apply_adapter}:{target}:{marker_text}",
        )
        controls = st.columns(4)
        top_k = controls[0].number_input("MI top-k", 1, value=saved.get("top_k", 10), step=1, key=f"topk:{key}")
        correlation = controls[1].number_input(
            "Pearson threshold", 0.0, 1.0, saved.get("correlation", 0.80), 0.01, key=f"pearson:{key}"
        )
        test_size = controls[2].number_input(
            "Held-out test share", 0.01, 0.99, saved.get("test_size", 0.20), 0.01, key=f"test:{key}"
        )
        seed = controls[3].number_input(
            "Random seed", 0, 2**32 - 1, saved.get("seed", 42), step=1, key=f"seed:{key}"
        )
        auto = st.checkbox(
            "Use automatic optimization when supported", value=saved.get("auto", True), key=f"auto:{key}",
            disabled=mode != "risk",
            help="The verified Oracle setup can compare tuned singles with the fixed scorer on training validation.",
        )
    configuration = {
        "target": target, "positive": positive, "mode": mode, "excluded": tuple(excluded),
        "discrete": tuple(discrete), "marker_text": marker_text, "adapter": apply_adapter, "top_k": top_k,
        "correlation": correlation, "test_size": test_size, "seed": seed, "auto": auto,
    }
    if configuration != saved:
        clear_results()
    st.session_state["configuration"] = configuration

    with st.expander(f"Dataset preview · {len(claims):,} rows and {len(claims.columns):,} columns"):
        st.dataframe(claims.head(12), width="stretch", hide_index=True)

    target_ready = target is not None and len(labels) == 2 and positive is not None
    if target is not None and (len(labels) != 2 or working[target].isna().any()):
        st.error("The target must have exactly two distinct labels and no missing entries.")
        target_ready = False
    if target_ready:
        config = PipelineConfig(
            target_column=target, positive_label=positive, excluded_features=tuple(excluded),
            discrete_numerical_features=tuple(discrete), missing_values=markers,
            top_k=top_k, correlation_threshold=correlation, test_size=test_size, random_state=seed,
        )
        optimize = mode == "risk" and auto and validated_optimization_supported(key, config, adapter)
        path = "Training-validated optimization" if optimize else (
            "Fixed MI-weighted scorer" if mode == "risk" else "Isolation Forest"
        )
        st.caption(f"{path} · {len(excluded)} configured exclusions · {len(discrete)} discrete numerical features")
    if not st.button("Train & Analyze", type="primary", disabled=not target_ready):
        return

    clear_results()
    with st.status("Training detector…", expanded=True) as status:
        bar = st.progress(5, text="Checking labels and training settings")
        try:
            labels_before_deduplication = encode_target(working, config)
            if optimize:
                result = train_validated_detector(io.BytesIO(source["content"]), config,
                                                  progress=lambda value, message: bar.progress(value, text=message))
            else:
                bar.progress(25, text="Fitting on training rows and evaluating the held-out split")
                result = train_detector(io.BytesIO(source["content"]), config, mode=mode, adapter=adapter)
        except (DatasetError, ValueError) as exc:
            status.update(label="Training could not complete", state="error")
            st.error(str(exc))
            return
        except Exception:
            LOG.exception("Detector training failed")
            status.update(label="Training could not complete", state="error")
            st.error("Training failed unexpectedly. Check the application logs and CSV format.")
            return
        st.session_state["training_run"] = {
            "signature": (source["identity"], configuration),
            "name": source["name"], "result": result, "class_counts": labels_before_deduplication.value_counts(),
        }
        bar.progress(100, text="Training and evaluation complete")
        status.update(label="Training and held-out evaluation complete", state="complete", expanded=False)
    st.session_state["next_page"] = "Dashboard"
    st.rerun()


def empty_state(noun):
    with st.container(border=True):
        st.subheader(f"No {noun} yet")
        st.write("Train a detector on a labeled claims CSV.")
        st.button("Go to Train Dataset", type="primary", on_click=open_training)


def metric_cards(metrics):
    sections = (metrics,) if len(metrics) <= 4 else (metrics[:3], metrics[3:])
    for section in sections:
        for column, (label, value) in zip(st.columns(len(section)), section):
            column.metric(label, value, border=True)


def evaluation_cards(metrics):
    st.markdown("**Decision metrics**")
    metric_cards([(label, f"{metrics[key]:.1%}") for key, label in (
        ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
    ) if key in metrics])
    st.markdown("**Ranking metrics**")
    metric_cards([(label, f"{metrics[key]:.1%}") for key, label in (
        ("roc_auc", "ROC-AUC"), ("average_precision", "Average precision"),
    ) if key in metrics])


def show_fitted_configuration(result):
    model = result.detector
    details = result.selected_configuration or {}
    method = details.get("Method", MODES[model.mode])
    st.caption(f"{method} · Cutoff {model.threshold:.6g}")
    with st.expander("Fitted detector configuration"):
        st.dataframe(pd.DataFrame({
            "Setting": [*details, "Target", "Positive label", "Selected features", "Course adapter"],
            "Value": [*(str(value) for value in details.values()), model.config.target_column,
                      str(model.config.positive_label), ", ".join(result.selected_features),
                      "Applied" if model.adapter else "Off"],
        }), width="stretch", hide_index=True)


def class_chart(counts, positive_label):
    category = ["No fraud label", f"Fraud label · {positive_label}"]
    data = pd.DataFrame({"label": category, "claims": counts.reindex([0, 1], fill_value=0).to_numpy()})
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("claims:Q", title="Claims"),
        y=alt.Y("label:N", sort=category, title=None),
        color=alt.Color("label:N", scale=alt.Scale(domain=category, range=[BLUE, AMBER]), legend=None),
        tooltip=[alt.Tooltip("label:N", title="Class"), alt.Tooltip("claims:Q", title="Claims")],
    ).properties(height=115)


def confusion_chart(matrix):
    names = {0: "No fraud", 1: "Fraud"}
    decisions = {0: "Unflagged", 1: "Flagged"}
    data = matrix.stack().rename("claims").reset_index()
    data["actual"] = data["actual"].map(names)
    data["prediction"] = data["prediction"].map(decisions)
    base = alt.Chart(data).encode(
        x=alt.X("prediction:N", title="Decision", sort=list(decisions.values())),
        y=alt.Y("actual:N", title="Actual label", sort=list(names.values())),
        tooltip=["actual:N", "prediction:N", "claims:Q"],
    )
    text_color = alt.condition(alt.datum.claims > float(data["claims"].max() / 2),
                               alt.value("white"), alt.value("#15263B"))
    cells = base.mark_rect(stroke="white").encode(color=alt.Color("claims:Q", scale=alt.Scale(scheme="blues"), legend=None))
    labels = base.mark_text(fontSize=19, fontWeight="bold").encode(text="claims:Q", color=text_color)
    return (cells + labels).properties(height=220)


def curve_chart(x, y, *, x_title, y_title, reference=None):
    points = np.linspace(0, len(x) - 1, min(len(x), 1500), dtype=int)
    data = pd.DataFrame({"x": x[points], "y": y[points], "order": points})
    chart = alt.Chart(data).mark_line(color=BLUE, strokeWidth=2.5).encode(
        x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0, 1])),
        order="order:Q",
        tooltip=[alt.Tooltip("x:Q", title=x_title, format=".3f"), alt.Tooltip("y:Q", title=y_title, format=".3f")],
    )
    if reference is not None:
        baseline = alt.Chart(pd.DataFrame({"x": [0, 1], "y": reference})).mark_line(
            color="#788697", strokeDash=[5, 5]
        ).encode(x="x:Q", y="y:Q")
        chart = baseline + chart
    return chart.properties(height=230)


def dashboard():
    st.title("Insurance Fraud Analytics")
    run = active_run()
    loaded = st.session_state.get("loaded_detector")
    if run is None and loaded is None:
        empty_state("detector")
        return
    if run is None:
        name, model = loaded
        st.caption("Local detector · " + name)
        metric_cards([("Selected features", len(model.features)), ("Decision cutoff", f"{model.threshold:.4f}")])
        st.dataframe(pd.DataFrame({"Selected feature": model.features}), hide_index=True, width="stretch")
        st.info("This artifact contains a fitted detector only. Train on a CSV to generate a dataset profile and evaluation.")
        return

    result = run["result"]
    model = result.detector
    profile = result.profile
    st.caption(run["name"])
    show_fitted_configuration(result)
    metric_cards([
        ("Source rows", f"{profile.shape[0]:,}"), ("Source columns", profile.shape[1]),
        ("Missing cells", f"{profile.missing_counts.sum():,}"), ("Selected features", len(result.selected_features)),
    ])
    left, right = st.columns(2)
    with left:
        st.subheader("Dataset class distribution")
        st.caption("Target labels before duplicate removal.")
        st.altair_chart(class_chart(run["class_counts"], model.config.positive_label), width="stretch")
    with right:
        st.subheader("Selected features")
        st.dataframe(pd.DataFrame({"Feature": result.selected_features}), hide_index=True, height=155, width="stretch")
    with st.expander("Source data quality"):
        st.caption(f"{profile.duplicate_rows:,} exact source duplicates · {result.dropped_duplicates:,} removed before splitting")
        missing = profile.missing_counts[profile.missing_counts.gt(0)].sort_values(ascending=False)
        if len(missing):
            st.dataframe(missing.rename("Missing cells").to_frame(), width="stretch")
        else:
            st.write("The source has no missing cells under the configured placeholders.")
        st.write("Possible identifiers", list(profile.possible_identifiers))
        st.write("Constant columns", list(profile.constant_columns))

    held_out, validation = st.tabs(["Held-out test", "Training validation"])
    with held_out:
        st.subheader("Held-out test evaluation")
        st.caption(f"{len(result.test_predictions):,} claims reserved before fitting · Decision cutoff {model.threshold:.4f}")
        metrics = result.metrics
        evaluation_cards(metrics)
        st.badge(f"{metrics['flagged_claims']:,} claims flagged", color="orange")
        st.caption("Flags surface claims for review. Scores are uncalibrated indicators. An anomaly indicates an unusual pattern.")
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(result.confusion_matrix), width="stretch")
        score_frame = result.test_predictions
        labels = score_frame["actual_fraud"]
        scores = score_frame[model.score_column]
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        roc_col, pr_col = st.columns(2)
        roc_col.subheader("ROC curve")
        roc_col.altair_chart(curve_chart(fpr, tpr, x_title="False positive rate", y_title="True positive rate",
                                        reference=[0, 1]), width="stretch")
        pr_col.subheader("Precision–recall curve")
        pr_col.altair_chart(curve_chart(recall, precision, x_title="Recall", y_title="Precision",
                                       reference=[labels.mean(), labels.mean()]), width="stretch")
    with validation:
        st.subheader("Training cross-validation")
        if result.threshold_metrics is None:
            st.info("This Isolation Forest fit uses its default outlier cutoff. Training threshold validation is available for the risk scorer.")
        else:
            st.caption(f"{len(result.cv_scores):,} out-of-fold training claims · {model.config.cv_splits} stratified folds")
            evaluation_cards(result.threshold_metrics)
            st.write(f"Threshold selected from training validation scores: **{model.threshold:.4f}**")
            st.caption("Training validation guides cutoff and configuration selection. The held-out tab reports evaluation on the separate test split.")


def show_weights(model):
    if model.mode == "risk":
        st.subheader("MI-normalized weights")
        st.caption("Each weight controls a feature's share of the weighted risk score. The weights sum to one.")
        st.dataframe(model.scorer.weights.rename("Normalized weight").to_frame(), width="stretch")


def pearson_chart(matrix, features):
    work = matrix.loc[features, features].rename_axis(index="row", columns="column")
    values = work.stack().rename("correlation").reset_index()
    hover = alt.selection_point(on="pointerover", fields=["row", "column"], clear="pointerout", empty=False)
    base = alt.Chart(values).encode(
        x=alt.X("column:N", sort=features, title=None, axis=alt.Axis(labelAngle=-38)),
        y=alt.Y("row:N", sort=features, title=None),
        tooltip=[alt.Tooltip("row:N", title="Feature 1"), alt.Tooltip("column:N", title="Feature 2"),
                 alt.Tooltip("correlation:Q", title="Pearson r", format="+.3f")],
    )
    grid = base.mark_rect().encode(
        color=alt.Color("correlation:Q", title="Pearson r", scale=alt.Scale(domain=[-1, 0, 1],
                       range=["#9A4E12", "#F2F5F9", "#2158A6"])),
        stroke=alt.condition(hover, alt.value("#14273D"), alt.value("white")),
    ).add_params(hover)
    if len(features) <= 10:
        text = base.mark_text(fontSize=11).encode(
            text=alt.Text("correlation:Q", format=".2f"),
            color=alt.condition("abs(datum.correlation) > 0.64", alt.value("white"), alt.value("#15263B")),
        )
        grid = grid + text
    return grid.properties(height=min(680, max(170, 30 * len(features))))


def correlation_pairs(matrix, threshold):
    row, column = np.where(np.triu(matrix.abs().ge(threshold).to_numpy(), k=1))
    values = matrix.to_numpy()[row, column]
    return pd.DataFrame({
        "Feature 1": matrix.index.take(row), "Feature 2": matrix.columns.take(column),
        "Pearson r": values, "Absolute r": abs(values),
    }).sort_values("Absolute r", ascending=False, ignore_index=True)


def analytics_page():
    st.title("Data Mining Analytics")
    run = active_run()
    if run is None:
        loaded = st.session_state.get("loaded_detector")
        if loaded:
            st.caption(loaded[0])
            st.info("The bundled artifact has no feature ranking or correlation report. Train a detector to populate this page.")
            show_weights(loaded[1])
        else:
            empty_state("analytics report")
        return
    result = run["result"]
    st.caption(f"{run['name']} · Feature statistics fitted on training rows")
    st.subheader("Mutual information ranking")
    st.caption("Mutual information estimates how much knowing a feature reduces uncertainty about the fraud label. Larger scores indicate a stronger association in the fitting data.")
    limit = st.slider("Features displayed", 1, min(50, len(result.feature_rankings)),
                      value=min(15, len(result.feature_rankings))) if len(result.feature_rankings) > 1 else 1
    ranking = result.feature_rankings.head(limit).assign(
        status=lambda rows: np.where(rows["feature"].isin(result.selected_features), "Selected", "Rejected")
    )
    chart = alt.Chart(ranking).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("mi_score:Q", title="Mutual information (nats)"),
        y=alt.Y("feature:N", sort=ranking["feature"].tolist(), title=None),
        color=alt.Color("status:N", scale=alt.Scale(domain=["Selected", "Rejected"], range=[BLUE, "#8494AA"]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("mi_score:Q", title="MI", format=".4f"), "status:N"],
    ).properties(height=max(140, limit * 25))
    st.altair_chart(chart, width="stretch")

    st.subheader("Feature selection decisions")
    st.caption("The selector screens the eligible MI shortlist in rank order. A numerical feature can be rejected when its Pearson overlap with a retained feature reaches the cutoff.")
    st.dataframe(result.feature_decisions, width="stretch", hide_index=True,
                 column_config={"mi_score": st.column_config.NumberColumn("MI (nats)", format="%.4f")})
    show_weights(result.detector)

    st.subheader("Pearson correlation")
    st.caption("Pearson r measures linear association between numerical features on a scale from −1 to +1. Large absolute values can signal overlap.")
    matrix = result.pearson_matrix
    if matrix.empty:
        st.info("This training dataset has no varying numerical features for a Pearson heatmap.")
        return
    features = st.multiselect("Heatmap features", list(matrix.columns),
                              default=list(matrix.columns[:10]), max_selections=min(24, len(matrix)))
    if features:
        st.altair_chart(pearson_chart(matrix, features), width="stretch")
    else:
        st.info("Choose numerical features to show the heatmap.")
    cutoff = result.detector.config.correlation_threshold
    st.subheader("Highly correlated pairs")
    pairs = correlation_pairs(matrix, cutoff)
    if pairs.empty:
        st.write(f"No unique pairs met the configured absolute correlation cutoff of {cutoff:.2f}.")
    else:
        st.caption(f"Absolute Pearson correlation ≥ {cutoff:.2f}")
        st.dataframe(pairs.round(4), hide_index=True, width="stretch")


def detector_schema_panel(name, model):
    st.caption(f"{name} · {MODES[model.mode]} · Decision cutoff {model.threshold:.6g}")
    with st.expander(f"Required input schema · {len(model.features)} selected features"):
        replacements = model.adapter.missing_replacements if model.adapter else {}
        st.dataframe(pd.DataFrame([
            {
                "Required column": feature,
                "Input type": "Numerical" if feature in model.schema.numerical else "Categorical",
                "Missing value": (
                    f"Adapter fills with {replacements[feature]}" if feature in replacements
                    else "Fitted median" if feature in model.schema.numerical
                    else "Fitted missing category"
                ),
            }
            for feature in model.features
        ]), width="stretch", hide_index=True)
        st.caption("Each selected column must be present. Individual values may be left blank.")


def categorical_examples(model):
    if isinstance(model.scorer, AdaptiveScorer):
        return {
            feature: model.scorer.groupings[feature].levels.tolist()
            for feature in model.features if feature in model.schema.categorical
        }
    if isinstance(model.scorer, RiskScorer):
        return {
            feature: model.scorer.risk_lookup_tables[feature].index.tolist()
            for feature in model.features if feature in model.schema.categorical
        }
    for name, encoder, features in model.scorer.preprocessing.transformers_:
        if name == "categorical" and len(features):
            return dict(zip(features, encoder.categories_))
    return {}


def show_contributions(model, prediction, submitted):
    if model.mode != "risk":
        st.info("Isolation Forest reports how unusual the overall pattern is. Feature-level risk contributions are available with the MI-weighted scorer.")
        return

    st.subheader("Contributions relative to the training baseline")
    weights = model.scorer.weights
    baseline = model.scorer.baseline_rate
    weighted = pd.Series({
        feature: prediction[f"{feature}_contribution"] for feature in weights.index
    })
    change = weighted - weights * baseline
    details = pd.DataFrame({
        "feature": weights.index,
        "input": [str(submitted[feature]) if pd.notna(submitted[feature]) and submitted[feature] != "" else "Blank"
                  for feature in weights.index],
        "change": change.to_numpy(),
        "weighted_contribution": weighted.to_numpy(),
    }).sort_values("change", key=lambda values: values.abs(), ascending=False, kind="stable")
    st.caption(
        f"Training baseline score {baseline:.6g}. Amber raises the score and blue lowers it. "
        "Adding these signed changes to the baseline gives the claim score."
    )
    bars = alt.Chart(details.head(15)).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("feature:N", title=None, sort=details["feature"].tolist()),
        x=alt.X("change:Q", title="Change in weighted risk score", scale=alt.Scale(zero=True)),
        color=alt.condition("datum.change > 0", alt.value(AMBER), alt.value(BLUE)),
        tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("input:N", title="Submitted value"),
                 alt.Tooltip("change:Q", title="Change from baseline", format="+.6f")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#788697").encode(x="zero:Q")
    st.altair_chart((zero + bars).properties(height=max(130, 28 * min(15, len(details)))), width="stretch")
    for label, values in (
        ("Largest increases", details[details["change"].gt(0)].nlargest(3, "change")),
        ("Largest decreases", details[details["change"].lt(0)].nsmallest(3, "change")),
    ):
        summary = ", ".join(f"{row.feature} ({row.change:+.6g})" for row in values.itertuples())
        st.caption(f"{label} · {summary or 'None'}")
    with st.expander("All feature contributions"):
        st.dataframe(details, hide_index=True, width="stretch", column_config={
            "feature": "Feature", "input": "Submitted value",
            "change": st.column_config.NumberColumn("Change from baseline", format="%.6f"),
            "weighted_contribution": st.column_config.NumberColumn("Weighted risk contribution", format="%.6f"),
        })


def show_claim_input_handling(model, values, known):
    missing_markers = model.config.missing_values
    replacements = model.adapter.missing_replacements if model.adapter else {}
    changes = []
    for feature, value in values.items():
        if value is None or value in missing_markers:
            if feature in replacements:
                applied = f"Course adapter filled {replacements[feature]}"
            elif feature in model.schema.numerical:
                applied = "Fitted median"
            else:
                applied = "Fitted missing category"
            changes.append((feature, "Missing", applied))
        elif feature in known and str(value) not in {str(level) for level in known[feature]}:
            applied = "Training baseline" if model.mode == "risk" else "Encoder ignored the unseen category"
            changes.append((feature, "Unseen category", applied))
    if changes:
        st.subheader("Input handling")
        st.dataframe(pd.DataFrame(changes, columns=["Feature", "Status", "Handling"]),
                     hide_index=True, width="stretch")


def analyze_claim_page():
    st.title("Analyze Claim")
    name, model = active_detector()
    if model is None:
        empty_state("detector")
        return
    detector_schema_panel(name, model)
    st.caption("Enter the selected claim fields. Blank inputs are treated as missing.")
    previous = st.session_state.get("claim_review")
    previous_values = previous["values"] if previous else {}
    examples = categorical_examples(model)
    values = {}
    version = st.session_state["detector_version"]
    with st.form(f"claim_form:{version}"):
        columns = st.columns(2)
        for index, feature in enumerate(model.features):
            widget_key = f"claim:{version}:{index}"
            column = columns[index % len(columns)]
            if feature in model.schema.numerical:
                values[feature] = column.number_input(
                    feature, value=previous_values.get(feature), format="%.8g",
                    placeholder="Missing", key=widget_key,
                )
            else:
                known = [str(value) for value in examples.get(feature, [])
                         if value != model.schema.missing_category.get(feature)]
                help_text = f"Examples include {', '.join(known[:5])}." if known else None
                values[feature] = column.text_input(
                    feature, value=previous_values.get(feature) or "",
                    placeholder="Category or missing", key=widget_key, help=help_text,
                ) or None
        submitted = st.form_submit_button("Score claim", type="primary")
    if submitted:
        st.session_state.pop("claim_review", None)
        try:
            predictions = model.predict(pd.DataFrame([values]))
        except (DatasetError, ValueError) as exc:
            st.error(f"Unable to score the claim. {exc}")
            return
        st.session_state["claim_review"] = {"values": values, "predictions": predictions}

    review = st.session_state.get("claim_review")
    if review is None:
        return
    row = review["predictions"].iloc[0]
    flagged = bool(row["prediction"])
    st.subheader("Last submitted claim")
    metric_cards([
        ("Risk score" if model.mode == "risk" else "Anomaly score", f"{row[model.score_column]:.6g}"),
        ("Decision cutoff", f"{model.threshold:.6g}"),
    ])
    st.badge("Flagged" if flagged else "Unflagged", color="orange" if flagged else "blue")
    if model.mode == "risk":
        st.caption("Risk scores are uncalibrated indicators. A flag recommends review. Confirming fraud requires independent evidence.")
    else:
        st.caption("Anomaly scores measure unusual patterns. An anomaly flag can guide review and requires independent evidence to establish fraud.")
    show_claim_input_handling(model, review["values"], examples)
    show_contributions(model, row, review["values"])


def remember_batch_upload(widget_key):
    upload = st.session_state.get(widget_key)
    st.session_state.pop("batch_review", None)
    st.session_state["batch_version"] = st.session_state.get("batch_version", 0) + 1
    if upload is None:
        st.session_state.pop("batch_source", None)
    else:
        st.session_state["batch_source"] = {"name": upload.name, "payload": upload.getvalue()}


def score_batch(model, payload):
    """Keep source text for export and use the backend's own CSV parsing for scoring."""
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="") as stream:
        header = next((row for row in csv.reader(stream) if row), [])
    if not header or any(not name.strip() for name in header) or len(header) != len(set(header)):
        raise DatasetError("The CSV must have unique, nonempty column names.")
    original = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
    if not isinstance(original.index, pd.RangeIndex):
        raise DatasetError("CSV rows must match the number of columns in the header.")
    if original.empty:
        raise DatasetError("The batch CSV has no claim rows.")
    predictions = model.predict(io.BytesIO(payload))
    if not original.index.equals(predictions.index):
        raise DatasetError("The CSV rows could not be aligned with the detector's predictions.")

    outputs = predictions.assign(source_row=np.arange(1, len(original) + 1))
    prefix = "fraudguard_"
    while any(prefix + name in original.columns for name in outputs.columns):
        prefix = "_" + prefix
    return {
        "original": original, "predictions": predictions,
        "results": pd.concat([original, outputs.add_prefix(prefix)], axis=1), "prefix": prefix,
    }


def score_distribution(model, predictions):
    scores = predictions[model.score_column].to_numpy()
    edges = np.histogram_bin_edges(np.append(scores, model.threshold), bins=24)
    rows = []
    for flag, status in ((0, "Unflagged"), (1, "Flagged")):
        counts, _ = np.histogram(scores[predictions["prediction"].eq(flag)], bins=edges)
        rows.extend({"start": left, "end": right, "claims": count, "status": status}
                    for left, right, count in zip(edges[:-1], edges[1:], counts))
    bars = alt.Chart(pd.DataFrame(rows)).mark_rect(opacity=0.72).encode(
        x=alt.X("start:Q", title="Risk score" if model.mode == "risk" else "Anomaly score",
                scale=alt.Scale(zero=False)),
        x2="end:Q", y=alt.Y("claims:Q", title="Claims"), y2=alt.datum(0),
        color=alt.Color("status:N", title=None, scale=alt.Scale(domain=["Unflagged", "Flagged"], range=[BLUE, AMBER])),
        tooltip=[alt.Tooltip("start:Q", title="Bin start", format=".4f"),
                 alt.Tooltip("end:Q", title="Bin end", format=".4f"), "status:N", "claims:Q"],
    )
    cutoff = alt.Chart(pd.DataFrame({"cutoff": [model.threshold]})).mark_rule(
        color="#15263B", strokeDash=[5, 4]
    ).encode(x="cutoff:Q", tooltip=alt.Tooltip("cutoff:Q", title="Decision cutoff", format=".6f"))
    return (bars + cutoff).properties(height=230)


def show_batch_evaluation(model, source, review):
    target = model.config.target_column
    if target not in review["original"]:
        st.caption("A target column is optional for batch scoring.")
        return
    if not st.checkbox("Evaluate against supplied labels", key=f"batch_evaluate:{st.session_state['batch_version']}"):
        return
    try:
        labeled = read_claims(io.BytesIO(source["payload"]), model.config)
        if model.adapter is not None:
            labeled = model.adapter.apply(labeled)
        labels = encode_target(labeled, model.config)
        metrics, matrix = evaluate_predictions(labels, review["predictions"], model.score_column)
    except (DatasetError, ValueError) as exc:
        st.warning(f"Batch evaluation unavailable. {exc}")
        return
    st.subheader("Evaluation on supplied batch labels")
    st.caption("This evaluates the existing decisions using the fitted label mapping and cutoff.")
    evaluation_cards(metrics)
    st.altair_chart(confusion_chart(matrix), width="stretch")


def batch_analysis_page():
    st.title("Batch Analysis")
    name, model = active_detector()
    if model is None:
        empty_state("detector")
        return
    detector_schema_panel(name, model)
    version = st.session_state["detector_version"]
    uploader_key = f"batch_upload:{version}"
    st.file_uploader("New claims CSV", type=["csv"], key=uploader_key,
                     on_change=remember_batch_upload, args=(uploader_key,))
    source = st.session_state.get("batch_source")
    if source is None:
        st.info("Upload a CSV with the selected feature columns. Include identifiers you want to keep in the export.")
        return
    st.caption(f"Selected batch · {source['name']}")
    if st.button("Score batch", type="primary"):
        st.session_state.pop("batch_review", None)
        with st.spinner("Validating columns and scoring claims…"):
            try:
                st.session_state["batch_review"] = score_batch(model, source["payload"])
            except (DatasetError, ValueError, UnicodeError, csv.Error) as exc:
                st.error(f"Unable to score the batch. {exc}")
                return
    review = st.session_state.get("batch_review")
    if review is None:
        return

    predictions = review["predictions"]
    results = review["results"]
    prefix = review["prefix"]
    flagged = predictions["prediction"].eq(1)
    flagged_count = int(flagged.sum())
    metric_cards([
        ("Total claims", f"{len(results):,}"), ("Flagged claims", f"{flagged_count:,}"),
        ("Unflagged claims", f"{len(results) - flagged_count:,}"),
    ])
    st.badge("Flags recommend review", color="orange")
    st.subheader("Score distribution")
    st.altair_chart(score_distribution(model, predictions), width="stretch")
    st.caption("Scores are uncalibrated. The dashed line marks the fitted decision cutoff.")
    st.subheader("Scored claims")
    batch_version = st.session_state["batch_version"]
    flagged_only = st.checkbox("Show flagged claims only", key=f"batch_filter:{batch_version}")
    visible = results.loc[flagged] if flagged_only else results
    first_columns = [prefix + "source_row", prefix + model.score_column, prefix + "prediction"]
    st.dataframe(visible, width="stretch", hide_index=True,
                 column_order=first_columns + [column for column in visible if column not in first_columns],
                 column_config={
                     prefix + "source_row": "Source row",
                     prefix + "prediction": st.column_config.NumberColumn("Flagged (1 = yes)", format="%d"),
                 })
    export_all, export_flagged = st.columns(2)
    stem = Path(source["name"]).stem
    export_all.download_button("Download all results", data=lambda: results.to_csv(index=False).encode("utf-8"),
                               file_name=f"{stem}-scored.csv", mime="text/csv", on_click="ignore")
    export_flagged.download_button(
        "Download flagged claims", data=lambda: results.loc[flagged].to_csv(index=False).encode("utf-8"),
        file_name=f"{stem}-flagged.csv", mime="text/csv", on_click="ignore",
    )
    if model.mode == "risk" and len(visible):
        chosen = st.selectbox("Claim row to explain", list(visible.index), index=None,
                              format_func=lambda index: f"Source row {index + 1}",
                              key=f"batch_claim:{batch_version}:{flagged_only}")
        if chosen is not None:
            show_contributions(model, predictions.loc[chosen], review["original"].loc[chosen])
    show_batch_evaluation(model, source, review)


def main():
    apply_layout()
    page = sidebar()
    if page == "Dashboard":
        dashboard()
    elif page == "Train Dataset":
        train_page()
    elif page == "Data Mining Analytics":
        analytics_page()
    elif page == "Analyze Claim":
        analyze_claim_page()
    elif page == "Batch Analysis":
        batch_analysis_page()


if __name__ == "__main__":
    main()
