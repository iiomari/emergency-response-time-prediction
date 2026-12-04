"""
Emergency Response Time Predictor — Streamlit demo for the
Big Data (ISY 356) project. Loads the model exported by export_model.py.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"

st.set_page_config(page_title="Emergency Response Time Predictor",
                   page_icon="🚑", layout="centered")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    # Valid categories come from the fitted OneHotEncoder itself,
    # so the form always matches what the model saw in training.
    encoder = model.named_steps["preprocess"].named_transformers_["cat"]
    categories = {col: list(cats) for col, cats in zip(meta["cat_cols"], encoder.categories_)}
    return model, meta, categories


# ---------- Header ----------
st.title("🚑 Emergency Response Time Predictor")
st.write("Estimates the emergency response time (in minutes) for a traffic accident "
         "at the moment of dispatch, using a machine learning model.")

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model files not found. Run `python app/export_model.py` first.")
    st.stop()

model, meta, categories = load_model()
rng = meta["ranges"]

# ---------- Input form ----------
with st.form("incident"):
    st.subheader("Incident information")
    c1, c2 = st.columns(2)
    with c1:
        hour = st.number_input("Hour of day (0–23)", min_value=0, max_value=23, value=8, step=1)
        area = st.selectbox("Area type", categories["Area_Type"])
        road = st.selectbox("Road type", categories["Road_Type"])
        weather = st.selectbox("Weather", categories["Weather"], format_func=str.capitalize)
    with c2:
        priority = st.selectbox("Dispatch priority", categories["Dispatch_Priority"])
        congestion = st.slider("Congestion index",
                               min_value=float(rng["Congestion_Index"][0]),
                               max_value=float(rng["Congestion_Index"][1]),
                               value=float(round(meta["medians"]["Congestion_Index"], 1)),
                               step=0.1)
        vis_unknown = st.checkbox("Visibility unknown",
                                  help="If checked, the model fills it with the training median, "
                                       "exactly as during training.")
        visibility = st.number_input("Visibility (meters)",
                                     min_value=0.0,
                                     max_value=float(rng["Visibility_m"][1]),
                                     value=float(round(meta["medians"]["Visibility_m"], 1)),
                                     step=100.0, disabled=vis_unknown)
    submitted = st.form_submit_button("Predict Response Time", type="primary",
                                      use_container_width=True)

# ---------- Prediction ----------
if submitted:
    row = pd.DataFrame([{
        "Hour": int(hour),
        "Area_Type": area,
        "Road_Type": road,
        "Weather": weather,
        "Visibility_m": np.nan if vis_unknown else float(visibility),
        "Congestion_Index": float(congestion),
        "Dispatch_Priority": priority,
    }])[meta["features"]]  # same column order as training

    try:
        minutes = float(model.predict(row)[0])
    except Exception as e:  # keep the demo from crashing on unexpected input
        st.error(f"Could not make a prediction: {e}")
    else:
        minutes = max(minutes, 0.0)  # a linear model can, in theory, go below zero
        st.subheader("Predicted Emergency Response Time")
        st.metric(label="Estimated time", value=f"{minutes:.1f} minutes")
        mae = meta["test_mae"]
        st.caption(f"On the test set the model's average error (MAE) was {mae:.2f} minutes, "
                   f"so a realistic range is about {max(minutes - mae, 0):.1f}–{minutes + mae:.1f} minutes "
                   "(an average, not a guarantee).")

# ---------- Additional information ----------
st.divider()
with st.expander("How the prediction works", expanded=False):
    st.write("The prediction is generated using a machine learning model trained on "
             "emergency response and traffic-related data.")
    st.write(f"- Model: Linear Regression in a scikit-learn Pipeline "
             f"(median imputation + one-hot encoding), trained on {meta['train_rows']:,} accident records.")
    st.write(f"- Test MAE: {meta['test_mae']:.2f} min vs. {meta['baseline_test_mae']:.2f} min "
             "for a median baseline.")

st.warning("This application is an academic demonstration based on synthetic data. "
           "Predictions are experimental and must not be used for real-world emergency "
           "response decisions.")
