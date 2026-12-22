"""
Lab 12 - Streamlit Prediction Website
Delivery Time Estimator & 45-Minute Delay Alert System

Loads pre-fitted regression and classification pipelines from model/models.joblib
using st.cache_resource and serves validated, live predictions without retraining.
"""

import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "models.joblib"

st.set_page_config(
    page_title="Delivery Time Estimator & Delay Alert",
    page_icon="🚚",
    layout="centered",
)


@st.cache_resource
def load_model_bundle(path: Path) -> dict:
    """Load the saved pipelines and metadata once per server session."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run `python train_model.py` first."
        )
    return joblib.load(path)


def validate_numeric_input(
    raw_value: str, field_label: str, unit: str, min_val: float, max_val: float
) -> tuple[float | None, str | None]:
    """Validate that a text field is non-empty, finite numeric, and within range."""
    cleaned = raw_value.strip()
    if cleaned == "":
        return None, (
            f"**{field_label}** is missing. Please enter a number between "
            f"{min_val:g} and {max_val:g} {unit}."
        )
    try:
        parsed = float(cleaned)
    except ValueError:
        return None, (
            f"**{field_label}** must be a valid number (received `{raw_value}`). "
            f"Enter a value between {min_val:g} and {max_val:g} {unit}."
        )
    if not math.isfinite(parsed):
        return None, f"**{field_label}** must be a finite number."
    if parsed < min_val or parsed > max_val:
        return None, (
            f"**{field_label}** is out of range (received `{parsed:g} {unit}`). "
            f"Allowed range: {min_val:g} to {max_val:g} {unit}."
        )
    return parsed, None


def main() -> None:
    try:
        bundle = load_model_bundle(MODEL_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    reg_pipeline = bundle["regression_pipeline"]
    clf_pipeline = bundle["classification_pipeline"]
    reg_model_name = bundle["regression_model_name"]
    clf_model_name = bundle["classification_model_name"]
    feature_columns = bundle["feature_columns"]
    feature_ranges = bundle["feature_ranges"]
    feature_units = bundle["feature_units"]
    categorical_options = bundle["categorical_options"]
    target_unit = bundle["target_unit"]
    cutoff = float(bundle["cutoff"])
    class_labels = bundle["class_labels"]
    test_metrics = bundle.get("test_metrics", {})

    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "validation_errors" not in st.session_state:
        st.session_state["validation_errors"] = []

    # -----------------------------------------------------------------------
    # Header & Context
    # -----------------------------------------------------------------------
    st.title("🚚 Delivery Time Estimator & Delay Alert")
    st.markdown(
        f"""
        **Who should use this tool:** Delivery dispatch coordinators and restaurant
        operations managers planning courier assignments before an order leaves the kitchen.

        **What the {cutoff:g}-{target_unit[:-1]} cutoff means:** Orders taking
        **{cutoff:g} {target_unit} or more** breach the standard delivery SLA and trigger
        a **Delay Alert**, helping staff assign a priority courier, adjust routing, or
        proactively notify the customer.
        """
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Input Form with Units & Allowed Ranges
    # -----------------------------------------------------------------------
    dist_min, dist_max = feature_ranges["Distance_km"]
    prep_min, prep_max = feature_ranges["Preparation_Time_min"]
    exp_min, exp_max = feature_ranges["Courier_Experience_yrs"]

    with st.form("delivery_prediction_form"):
        st.subheader("Order & Dispatch Inputs")
        st.caption(
            "Enter all known order details before dispatch. Each field shows its "
            "unit and valid training range."
        )

        col1, col2 = st.columns(2)
        with col1:
            distance_raw = st.text_input(
                label=f"Distance ({feature_units['Distance_km']}) — allowed: {dist_min:g} to {dist_max:g}",
                value="8.0",
                placeholder=f"e.g., 8.0 ({dist_min:g}–{dist_max:g})",
            )
            prep_raw = st.text_input(
                label=(
                    f"Preparation Time ({feature_units['Preparation_Time_min']}) — "
                    f"allowed: {prep_min:g} to {prep_max:g}"
                ),
                value="15",
                placeholder=f"e.g., 15 ({prep_min:g}–{prep_max:g})",
            )
            exp_raw = st.text_input(
                label=(
                    f"Courier Experience ({feature_units['Courier_Experience_yrs']}) — "
                    f"allowed: {exp_min:g} to {exp_max:g}"
                ),
                value="4.0",
                placeholder=f"e.g., 4.0 ({exp_min:g}–{exp_max:g})",
            )

        with col2:
            weather = st.selectbox(
                label="Weather (condition) — allowed: " + ", ".join(categorical_options["Weather"]),
                options=categorical_options["Weather"],
                index=0,
            )
            traffic = st.selectbox(
                label="Traffic Level (congestion) — allowed: " + ", ".join(categorical_options["Traffic_Level"]),
                options=categorical_options["Traffic_Level"],
                index=1,
            )
            time_of_day = st.selectbox(
                label="Time of Day (period) — allowed: " + ", ".join(categorical_options["Time_of_Day"]),
                options=categorical_options["Time_of_Day"],
                index=1,
            )
            vehicle = st.selectbox(
                label="Vehicle Type (mode) — allowed: " + ", ".join(categorical_options["Vehicle_Type"]),
                options=categorical_options["Vehicle_Type"],
                index=0,
            )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    # -----------------------------------------------------------------------
    # Validation & Prediction Handling
    # -----------------------------------------------------------------------
    if submitted:
        errors: list[str] = []

        distance_val, err = validate_numeric_input(
            distance_raw, "Distance", feature_units["Distance_km"], dist_min, dist_max
        )
        if err:
            errors.append(err)

        prep_val, err = validate_numeric_input(
            prep_raw, "Preparation Time", feature_units["Preparation_Time_min"], prep_min, prep_max
        )
        if err:
            errors.append(err)

        exp_val, err = validate_numeric_input(
            exp_raw, "Courier Experience", feature_units["Courier_Experience_yrs"], exp_min, exp_max
        )
        if err:
            errors.append(err)

        if weather not in categorical_options["Weather"]:
            errors.append("**Weather** must be one of the allowed conditions.")
        if traffic not in categorical_options["Traffic_Level"]:
            errors.append("**Traffic Level** must be one of the allowed levels.")
        if time_of_day not in categorical_options["Time_of_Day"]:
            errors.append("**Time of Day** must be one of the allowed periods.")
        if vehicle not in categorical_options["Vehicle_Type"]:
            errors.append("**Vehicle Type** must be one of the allowed vehicle types.")

        if errors:
            # Hide any previous prediction immediately after an invalid submission
            st.session_state["prediction_result"] = None
            st.session_state["validation_errors"] = errors
        else:
            st.session_state["validation_errors"] = []
            row = {
                "Distance_km": distance_val,
                "Preparation_Time_min": prep_val,
                "Courier_Experience_yrs": exp_val,
                "Weather": weather,
                "Traffic_Level": traffic,
                "Time_of_Day": time_of_day,
                "Vehicle_Type": vehicle,
            }
            # Build a one-row DataFrame matching exact training column names and order
            input_df = pd.DataFrame([row], columns=feature_columns)

            est_time = float(reg_pipeline.predict(input_df)[0])
            pred_class = int(clf_pipeline.predict(input_df)[0])
            delay_prob = (
                float(clf_pipeline.predict_proba(input_df)[0][1])
                if hasattr(clf_pipeline, "predict_proba")
                else None
            )

            st.session_state["prediction_result"] = {
                "estimated_minutes": est_time,
                "predicted_class": pred_class,
                "delay_probability": delay_prob,
                "inputs": row,
            }

    # -----------------------------------------------------------------------
    # Display Validation Errors (if any)
    # -----------------------------------------------------------------------
    if st.session_state["validation_errors"]:
        st.error(
            "**Invalid input detected.** Previous predictions have been cleared. "
            "Please fix the field(s) below and click **Predict** again:\n\n"
            + "\n".join(f"- {msg}" for msg in st.session_state["validation_errors"])
        )

    # -----------------------------------------------------------------------
    # Display Predictions (only when last submission was valid)
    # -----------------------------------------------------------------------
    result = st.session_state["prediction_result"]
    if result is not None:
        est_min = result["estimated_minutes"]
        pred_class = result["predicted_class"]
        delay_prob = result["delay_probability"]
        readable_decision = class_labels[pred_class]

        st.subheader("Prediction Results")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric(
                label=f"Estimated Delivery Time ({reg_model_name})",
                value=f"{est_min:.2f} {target_unit}",
                delta=f"{est_min - cutoff:+.2f} min vs {cutoff:g}-min SLA",
                delta_color="inverse",
            )
            st.caption(f"Unrounded model output: `{est_min:.6f} {target_unit}`")

        with m_col2:
            st.metric(
                label=f"SLA Alert Decision ({clf_model_name})",
                value=readable_decision,
                delta=(
                    f"Delay probability: {delay_prob * 100:.1f}%"
                    if delay_prob is not None
                    else None
                ),
                delta_color="off",
            )

        if pred_class == 1:
            st.error(
                f"🚨 **{readable_decision}** — The **{clf_model_name}** classifier flags "
                f"this order as likely to reach or exceed **{cutoff:g} {target_unit}**. "
                "Consider assigning a priority courier or warning the customer."
            )
        else:
            st.success(
                f"✅ **{readable_decision}** — The **{clf_model_name}** classifier expects "
                f"this order to arrive under the **{cutoff:g}-{target_unit[:-1]}** SLA cutoff."
            )

        # Disagreement check between regression estimate and classifier alert
        reg_suggests_delay = est_min >= cutoff
        clf_suggests_delay = pred_class == 1
        if reg_suggests_delay != clf_suggests_delay:
            st.warning(
                "**Note — Models Disagree on the 45-Minute Cutoff:** "
                f"**{reg_model_name}** estimates **{est_min:.2f} {target_unit}** "
                f"({'at/above' if reg_suggests_delay else 'below'} {cutoff:g} min), "
                f"while **{clf_model_name}** predicts **{readable_decision}**. "
                "Both results are kept visible because the two models learned different "
                "objectives: Linear Regression minimizes average absolute error in minutes "
                "across all orders, whereas Random Forest optimizes binary threshold "
                "classification using nonlinear splits. **Before acting**, check current "
                "kitchen queue length, real-time traffic spikes, and whether a nearby "
                "experienced courier is available."
            )

        with st.expander("Model Information & Practical Limitation", expanded=True):
            test_mae = test_metrics.get("regression_mae")
            test_recall = test_metrics.get("recall")
            mae_text = f"{test_mae:.2f} {target_unit}" if test_mae is not None else "N/A"
            recall_text = f"{test_recall * 100:.1f}%" if test_recall is not None else "N/A"
            st.markdown(
                f"""
                - **Regression Model:** `{reg_model_name}` (Test MAE: **{mae_text}**)
                - **Classification Model:** `{clf_model_name}` (Test Recall: **{recall_text}**, primary metric)
                - **Practical Limitation:** Both pipelines were trained on 1,000 historical
                  orders from `Food_Delivery_Times.csv` within 0.5–20 km and 5–30 min prep
                  times. They do not observe live road closures, sudden restaurant backlogs,
                  or stacked multi-order routes, and predictions within ±{mae_text} of the
                  {cutoff:g}-minute cutoff carry higher uncertainty and should be verified by
                  the dispatcher before acting.
                """
            )


if __name__ == "__main__":
    main()
