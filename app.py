
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model file paths
RF_PATH = BASE_DIR / "models/random_forest.pkl"
XGB_PATH = BASE_DIR / "models/xgboost.pkl"

# Load trained models
@st.cache_resource
def load_models():

    if not RF_PATH.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {models/random_forest.pkl}"
        )

    if not XGB_PATH.exists():
        raise FileNotFoundError(
            f"XGBoost model not found: {models/xgboost.pkl}"
        )

    rf = joblib.load(models/random_forest.pkl)
    xgb = joblib.load(models/xgboost.pkl)

    return rf, xgb


# Application Title
st.title("⚙️ AI-Powered Predictive Maintenance")

st.caption(
    "Industrial Machine Failure Prediction System"
)

# Load models
try:

    try:
    rf_model, xgb_model = load_models()
    st.success("Models Loaded Successfully!")

except Exception as e:
    st.error("Model Loading Failed")
    st.write("Error Type:", type(e).__name__)
    st.write("Error Details:", str(e))
    st.exception(e)
    st.stop()

    st.success(
        "Machine Learning Models Loaded Successfully!"
    )


except Exception as e:
    st.error(f"Model loading error: {repr(e)}")
    st.write("Error Type:", type(e).__name__)
    st.exception(e)
    st.stop()



st.divider()

# Machine Sensor Input
st.subheader("🔧 Machine Sensor Input")

col1, col2, col3 = st.columns(3)

with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

with col2:

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=500,
        max_value=3000,
        value=1500
    )

with col3:

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=100
    )


st.divider()

# Prediction
if st.button(
    "🔍 Predict Machine Failure",
    type="primary"
):

    input_data = pd.DataFrame([{

        "Type": machine_type,

        "Air temperature [K]": air_temp,

        "Process temperature [K]": process_temp,

        "Rotational speed [rpm]": rotational_speed,

        "Torque [Nm]": torque,

        "Tool wear [min]": tool_wear

    }])

    # Random Forest Prediction
    rf_prediction = int(
        rf_model.predict(input_data)[0]
    )

    rf_probability = rf_model.predict_proba(
        input_data
    )[0][1]

    # XGBoost Prediction
    xgb_prediction = int(
        xgb_model.predict(input_data)[0]
    )

    xgb_probability = xgb_model.predict_proba(
        input_data
    )[0][1]

    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🌳 Random Forest")

        if rf_prediction == 1:

            st.error(
                "⚠️ Machine Failure Predicted"
            )

        else:

            st.success(
                "✅ Machine Healthy"
            )

        st.metric(
            "Failure Probability",
            f"{rf_probability * 100:.2f}%"
        )

    with col2:

        st.subheader("🚀 XGBoost")

        if xgb_prediction == 1:

            st.error(
                "⚠️ Machine Failure Predicted"
            )

        else:

            st.success(
                "✅ Machine Healthy"
            )

        st.metric(
            "Failure Probability",
            f"{xgb_probability * 100:.2f}%"
        )

    st.divider()

    # Input Summary
    st.subheader("Sensor Input Summary")

    st.dataframe(
        input_data,
        use_container_width=True
    )

    st.info(
        "Predictions are model estimates, "
        "not guaranteed failure warnings."
    )


st.divider()

# Project Information
st.subheader("📌 Project Information")

st.write("""
This application uses Machine Learning models
to predict possible industrial machine failures.

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- XGBoost
- Streamlit

### Models

1. Random Forest Classifier
2. XGBoost Classifier
""")

st.caption(
    "AI-Powered Predictive Maintenance System"
)
