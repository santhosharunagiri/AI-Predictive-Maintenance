
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ AI-Powered Predictive Maintenance System")

st.write(
    "Monitor machine health and predict possible machine failures using AI."
)

st.subheader("Machine Sensor Monitoring")

col1, col2, col3 = st.columns(3)

with col1:
    temperature = st.number_input(
        "Temperature (°C)", 0.0, 150.0, 45.0
    )

with col2:
    vibration = st.number_input(
        "Vibration (mm/s)", 0.0, 50.0, 5.0
    )

with col3:
    operating_hours = st.number_input(
        "Operating Hours", 0, 100000, 500
    )

if st.button("Analyze Machine"):
    if temperature > 80 or vibration > 15:
        st.error("⚠️ Machine condition: Critical")
    elif temperature > 60 or vibration > 8:
        st.warning("⚠️ Machine condition: Warning")
    else:
        st.success("✅ Machine condition: Healthy")

    st.write("Temperature:", temperature, "°C")
    st.write("Vibration:", vibration, "mm/s")
    st.write("Operating Hours:", operating_hours)
