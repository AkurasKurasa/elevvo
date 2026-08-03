import json

import pandas as pd
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Predictive Maintenance", page_icon="🔧")
st.title("🔧 Predictive Maintenance")
st.caption("Upload a sensor reading (CSV or JSON) or fill the form to get a failure-type prediction from the served model.")

FIELDS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "product_type",
]


def call_api(payload: dict):
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error(f"Can't reach the API at {API_URL} — is the FastAPI server running?")
        return None

    if resp.status_code == 200:
        return resp.json()

    st.error(f"API rejected the input ({resp.status_code}):")
    st.json(resp.json())
    return None


def show_result(result: dict):
    st.success(f"Predicted: **{result['failure_type']}**  (confidence: {result['confidence']:.1%})")
    probs = pd.Series(result["probabilities"]).sort_values(ascending=False)
    st.bar_chart(probs)


tab_form, tab_upload = st.tabs(["Manual form", "Upload CSV / JSON"])

with tab_form:
    with st.form("manual_form"):
        col1, col2 = st.columns(2)
        with col1:
            air_temp = st.number_input("Air temperature [K]", value=298.1)
            process_temp = st.number_input("Process temperature [K]", value=308.6)
            rpm = st.number_input("Rotational speed [rpm]", value=1551.0)
        with col2:
            torque = st.number_input("Torque [Nm]", value=42.8)
            tool_wear = st.number_input("Tool wear [min]", value=0.0)
            product_type = st.selectbox("Product type", ["L", "M", "H"])
        submitted = st.form_submit_button("Predict")

    if submitted:
        payload = {
            "air_temperature_k": air_temp,
            "process_temperature_k": process_temp,
            "rotational_speed_rpm": rpm,
            "torque_nm": torque,
            "tool_wear_min": tool_wear,
            "product_type": product_type,
        }
        result = call_api(payload)
        if result:
            show_result(result)

with tab_upload:
    st.write("CSV must have columns matching:", FIELDS)
    uploaded = st.file_uploader("Upload a file", type=["csv", "json"])

    if uploaded is not None:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
            st.dataframe(df)
            if st.button("Predict all rows"):
                results = []
                for _, row in df.iterrows():
                    payload = {f: row[f] for f in FIELDS}
                    result = call_api(payload)
                    if result:
                        results.append({"failure_type": result["failure_type"], "confidence": result["confidence"]})
                if results:
                    st.dataframe(pd.DataFrame(results))
        else:  # json
            payload = json.load(uploaded)
            st.json(payload)
            if st.button("Predict"):
                result = call_api(payload)
                if result:
                    show_result(result)
