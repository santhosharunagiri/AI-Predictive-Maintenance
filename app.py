
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# Load trained models
@st.cache_resource
def load_models():
    
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent

RF_PATH = BASE_DIR / "models" / "random_forest.pkl"
XGB_PATH = BASE_DIR / "models" / "xgboost.pkl"

@st.cache_resource
def load_models():
    rf = joblib.load(RF_PATH)
    xgb = joblib.load(XGB_PATH)
    return rf, xgb

  

st.title("⚙️ AI-Powered Predictive Maintenance")
st.caption("Industrial Machine Failure Prediction System")

try:
    rf_model, xgb_model = load_models()
    st.success("Machine Learning Models Loaded Successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

st.divider()

st.subheader("Machine Sensor Input")

col1, col2, col3 = st.columns(3)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        250.0, 350.0, 300.0
    )

with col2:
    process_temp = st.number_input(
        "Process Temperature (K)",
        250.0, 400.0, 310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        500, 3000, 1500
    )

with col3:
    torque = st.number_input(
        "Torque (Nm)",
        0.0, 100.0, 40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        0, 300, 100
    )

st.divider()

if st.button("Predict Machine Failure", type="primary"):

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    rf_prediction = int(rf_model.predict(input_data)[0])
    xgb_prediction = int(xgb_model.predict(input_data)[0])

    rf_probability = rf_model.predict_proba(
        input_data
    )[0][1]

    xgb_probability = xgb_model.predict_proba(
        input_data
    )[0][1]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Random Forest")
        if rf_prediction == 1:
            st.error("⚠️ Machine Failure Predicted")
        else:
            st.success("✅ Machine Healthy")

        st.metric(
            "Failure Probability",
            f"{rf_probability * 100:.2f}%"
        )

    with col2:
        st.subheader("XGBoost")
        if xgb_prediction == 1:
            st.error("⚠️ Machine Failure Predicted")
        else:
            st.success("✅ Machine Healthy")

        st.metric(
            "Failure Probability",
            f"{xgb_probability * 100:.2f}%"
        )

    st.info(
        "Predictions are model estimates, not guaranteed failure warnings."
    )

st.divider()
st.subheader("Project Information")

st.write("""
This application uses trained Machine Learning models
to predict possible industrial machine failures.

Models:
- Random Forest
- XGBoost
""")
