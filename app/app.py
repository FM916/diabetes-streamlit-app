
"""Streamlit interface for an educational diabetes classification prototype."""

from pathlib import Path
import json
import gzip
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "diabetes_model.joblib.gz"
META_PATH = ROOT / "models" / "model_metadata.json"
METRICS_PATH = ROOT / "models" / "test_metrics.json"

st.set_page_config(
    page_title="Diabetes Classification Prototype",
    page_icon="🩺",
    layout="wide"
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None

    with gzip.open(MODEL_PATH, "rb") as f:
        model = joblib.load(f)

    metadata = json.loads(
        META_PATH.read_text(encoding="utf-8")
    )

    return model, metadata


st.title("Diabetes Status Classification Prototype")

st.caption(
    "An educational machine-learning demonstration "
    "based on the supplied project dataset."
)

st.warning(
    "This application is for educational demonstration only. "
    "It is not a medical device, diagnosis, screening recommendation, "
    "or substitute for a qualified health professional. "
    "Do not use its output to make healthcare decisions."
)

try:
    model, metadata = load_artifacts()
except Exception as e:
    st.error(f"Unable to load the model: {e}")
    st.stop()

if model is None:
    st.error(
        "The trained model or metadata file is missing. "
        "Please check the models folder in the GitHub repository."
    )
    st.stop()

st.markdown(
    "This prototype classifies **recorded diabetes status** "
    "(`diagnosed_diabetes`) using the supplied dataset features. "
    "It is not designed to predict future diabetes onset."
)

# Verify that the application and model use the same features.
required_features = metadata.get("features", [])

if not required_features:
    st.error("The model metadata does not contain a feature list.")
    st.stop()

defaults = {
    "age": (45, 18, 100, 1),
    "alcohol_consumption_per_week": (0.0, 0.0, 50.0, 1.0),
    "physical_activity_minutes_per_week": (150, 0, 2000, 10),
    "diet_score": (5.0, 0.0, 10.0, 0.1),
    "sleep_hours_per_day": (7.0, 0.0, 24.0, 0.1),
    "screen_time_hours_per_day": (5.0, 0.0, 24.0, 0.1),
    "family_history_diabetes": (0, 0, 1, 1),
    "hypertension_history": (0, 0, 1, 1),
    "cardiovascular_history": (0, 0, 1, 1),
    "bmi": (25.0, 10.0, 70.0, 0.1),
    "waist_to_hip_ratio": (0.9, 0.4, 2.0, 0.01),
    "systolic_bp": (120, 60, 250, 1),
    "diastolic_bp": (80, 30, 150, 1),
    "heart_rate": (75, 30, 220, 1),
    "glucose_fasting": (100.0, 30.0, 500.0, 0.1),
    "glucose_postprandial": (140.0, 30.0, 700.0, 0.1),
    "hba1c": (5.7, 2.0, 25.0, 0.1),
}

labels = {
    "age": "Age (years)",
    "alcohol_consumption_per_week": "Alcohol consumption per week (dataset units)",
    "physical_activity_minutes_per_week": "Physical activity (minutes/week)",
    "diet_score": "Diet score",
    "sleep_hours_per_day": "Sleep (hours/day)",
    "screen_time_hours_per_day": "Screen time (hours/day)",
    "family_history_diabetes": "Family history of diabetes",
    "hypertension_history": "History of hypertension",
    "cardiovascular_history": "History of cardiovascular disease",
    "bmi": "BMI",
    "waist_to_hip_ratio": "Waist-to-hip ratio",
    "systolic_bp": "Systolic blood pressure",
    "diastolic_bp": "Diastolic blood pressure",
    "heart_rate": "Heart rate (beats/minute)",
    "glucose_fasting": "Fasting glucose (dataset units)",
    "glucose_postprandial": "Post-meal glucose (dataset units)",
    "hba1c": "HbA1c (dataset units)",
}

st.subheader("Enter record information")

with st.form("prediction_form"):

    left, right = st.columns(2)
    values = {}

    numeric_features = metadata.get("numeric_features", [])

    for idx, feature in enumerate(numeric_features):

        if feature in ("pulse_pressure", "activity_to_screen_ratio"):
            continue

        if feature not in defaults:
            st.error(f"Input configuration missing for: {feature}")
            st.stop()

        default, minimum, maximum, step = defaults[feature]
        col = left if idx % 2 == 0 else right

        with col:

            if feature in (
                "family_history_diabetes",
                "hypertension_history",
                "cardiovascular_history"
            ):
                values[feature] = st.selectbox(
                    labels[feature],
                    [0, 1],
                    format_func=lambda x: "No" if x == 0 else "Yes"
                )

            else:
                values[feature] = st.number_input(
                    labels.get(feature, feature),
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(default),
                    step=float(step)
                )

    with left:
        values["smoking_status"] = st.selectbox(
            "Smoking status",
            ["never", "former", "current"]
        )

    submitted = st.form_submit_button(
        "Classify record",
        type="primary"
    )


if submitted:

    if values["systolic_bp"] < values["diastolic_bp"]:
        st.error(
            "Please check the blood-pressure values: "
            "systolic pressure should not be lower than diastolic pressure."
        )

    elif values["screen_time_hours_per_day"] <= 0:
        st.error(
            "Screen time must be greater than zero "
            "to calculate the engineered activity-to-screen ratio."
        )

    else:

        # Engineered features must follow the training definitions.
        values["pulse_pressure"] = (
            values["systolic_bp"] - values["diastolic_bp"]
        )

        values["activity_to_screen_ratio"] = (
            values["physical_activity_minutes_per_week"]
            / (
                values["screen_time_hours_per_day"] * 7 * 60
            )
        )

        missing = [
            feature for feature in required_features
            if feature not in values
        ]

        if missing:
            st.error(f"Missing model inputs: {missing}")
            st.stop()

        row = pd.DataFrame(
            [{feature: values[feature] for feature in required_features}]
        )

        try:
            prediction = int(model.predict(row)[0])

            probabilities = model.predict_proba(row)[0]
            class_labels = list(model.classes_)
            class_1_index = class_labels.index(1)

            probability = float(probabilities[class_1_index])

            st.subheader("Model output")

            if prediction == 1:
                st.error(
                    "Predicted class: recorded diabetes (class 1)"
                )
            else:
                st.success(
                    "Predicted class: no recorded diabetes (class 0)"
                )

            st.metric(
                "Model score for class 1",
                f"{probability:.1%}"
            )

            st.caption(
                "This is the model's estimated probability for class 1 "
                "on this record. It is not an individual's clinical "
                "probability or diagnosis."
            )

        except Exception as e:
            st.error(f"Prediction could not be generated: {e}")


with st.expander("About the model and evaluation"):

    st.write(
        f"Selected model: **{metadata.get('model', 'Not specified')}**"
    )

    st.write(
        "Scikit-learn training version: "
        f"`{metadata.get('sklearn_version', 'Not recorded')}`"
    )

    if METRICS_PATH.exists():

        metrics = json.loads(
            METRICS_PATH.read_text(encoding="utf-8")
        )

        st.write("Held-out test-set metrics:")
        st.json({
            k: v for k, v in metrics.items()
            if k not in (
                "classification_report",
                "confusion_matrix_labels_0_1"
            )
        })

    st.write(
        "Model performance depends on the dataset, its "
        "representativeness, and the quality of input values. "
        "This prototype has not been clinically validated."
    )
