import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="GOOSE Attack Detector", layout="wide")

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------
MODEL_PATH = "models/random_forest_final.pkl"  # adjust if your folder layout differs

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model file not found at '{MODEL_PATH}'. "
             f"Current working directory: {os.getcwd()}. "
             f"Files here: {os.listdir()}")
    st.stop()

# ------------------------------------------------------------
# Exact feature columns expected by the model (must match X_train order)
# ------------------------------------------------------------
FEATURE_COLUMNS = [
    "frame.time_delta", "frame.len", "goose.timeAllowedtoLive", "goose.t",
    "goose.stNum", "goose.sqNum", "goose.numDatSetEntries",
    "st_dif", "sq_dif", "goose_compr_dif", "timestamp_dif", "frame_leght_dif",
    "eth.src_00:30:a7:29:1f:5a", "eth.src_00:50:c2:4f:9d:cd",
    "goose.appid_0x00001010", "goose.appid_0x00001011", "goose.appid_0x00001012",
    "goose.appid_0x00001013", "goose.appid_0x00001014", "goose.appid_0x00001015",
]

APPID_OPTIONS = [
    "0x00001010", "0x00001011", "0x00001012",
    "0x00001013", "0x00001014", "0x00001015",
]

ETH_SRC_OPTIONS = {
    "00:30:a7:29:1f:5a": "eth.src_00:30:a7:29:1f:5a",
    "00:50:c2:4f:9d:cd": "eth.src_00:50:c2:4f:9d:cd",
}


def build_feature_row(stnum, sqnum, t_val, frame_len, time_delta,
                       time_allowed, num_dataset_entries,
                       st_dif, sq_dif, compr_dif, timestamp_dif, frame_len_dif,
                       appid, eth_src):
    """Builds a single-row DataFrame with all 20 columns in the exact order
    the model expects. One-hot columns are filled based on the selected
    dropdown value; all other numeric fields come directly from user input."""

    row = {col: 0 for col in FEATURE_COLUMNS}

    row["frame.time_delta"] = time_delta
    row["frame.len"] = frame_len
    row["goose.timeAllowedtoLive"] = time_allowed
    row["goose.t"] = t_val
    row["goose.stNum"] = stnum
    row["goose.sqNum"] = sqnum
    row["goose.numDatSetEntries"] = num_dataset_entries
    row["st_dif"] = st_dif
    row["sq_dif"] = sq_dif
    row["goose_compr_dif"] = compr_dif
    row["timestamp_dif"] = timestamp_dif
    row["frame_leght_dif"] = frame_len_dif

    # one-hot: appid
    appid_col = f"goose.appid_{appid}"
    if appid_col in row:
        row[appid_col] = 1

    # one-hot: eth.src
    eth_col = ETH_SRC_OPTIONS.get(eth_src)
    if eth_col in row:
        row[eth_col] = 1

    return pd.DataFrame([row])[FEATURE_COLUMNS]


def classify_and_prioritize(model, X_row):
    prediction = model.predict(X_row)[0]
    probabilities = model.predict_proba(X_row)[0]
    confidence = float(np.max(probabilities) * 100)

    if confidence >= 85:
        priority = "High confidence - Act immediately"
    elif confidence >= 70:
        priority = "Medium confidence - Review recommended"
    else:
        priority = "Low confidence - Manual review required"

    return prediction, confidence, priority, probabilities


# ------------------------------------------------------------
# UI
# ------------------------------------------------------------
st.title("GOOSE Message Attack Classifier")
st.caption("IEC 61850 Substation Network Security - Proof of Concept")

tab1, tab2 = st.tabs(["Single Prediction", "Batch Upload"])

# ---------------- Tab 1: Single Prediction ----------------
with tab1:
    st.subheader("Enter GOOSE Message Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        stnum = st.number_input("goose.stNum", min_value=0, value=50)
        sqnum = st.number_input("goose.sqNum", min_value=0, value=10)
        t_val = st.number_input("goose.t", min_value=0.0, value=100000.0)
        frame_len = st.number_input("frame.len", min_value=0, value=150)

    with col2:
        time_delta = st.number_input("frame.time_delta", min_value=0.0, value=0.0001, format="%.6f")
        time_allowed = st.number_input("goose.timeAllowedtoLive", min_value=0, value=2000)
        num_dataset_entries = st.number_input("goose.numDatSetEntries", min_value=0, value=1)

    with col3:
        appid = st.selectbox("goose.appid", APPID_OPTIONS)
        eth_src = st.selectbox("eth.src", list(ETH_SRC_OPTIONS.keys()))

    with st.expander("Advanced: engineered difference features (optional)"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st_dif = st.number_input("st_dif", value=0.0)
        with c2:
            sq_dif = st.number_input("sq_dif", value=0.0)
        with c3:
            compr_dif = st.number_input("goose_compr_dif", value=0.0)
        with c4:
            timestamp_dif = st.number_input("timestamp_dif", value=0.0)
        frame_len_dif = st.number_input("frame_leght_dif", value=0.0)

    if st.button("Analyze Message", type="primary"):
        X_row = build_feature_row(
            stnum, sqnum, t_val, frame_len, time_delta,
            time_allowed, num_dataset_entries,
            st_dif, sq_dif, compr_dif, timestamp_dif, frame_len_dif,
            appid, eth_src
        )

        prediction, confidence, priority, probabilities = classify_and_prioritize(model, X_row)

        st.markdown("---")
        result_col1, result_col2 = st.columns([1, 1])

        with result_col1:
            if confidence >= 85:
                st.success(f"**{prediction}**")
            elif confidence >= 70:
                st.warning(f"**{prediction}**")
            else:
                st.error(f"**{prediction}**")

            st.metric("Confidence", f"{confidence:.1f}%")
            st.caption(priority)

        with result_col2:
            proba_df = pd.DataFrame({
                "attack_type": model.classes_,
                "probability": probabilities * 100
            }).sort_values("probability", ascending=False)
            st.bar_chart(proba_df.set_index("attack_type"))

# ---------------- Tab 2: Batch Upload ----------------
with tab2:
    st.subheader("Upload Traffic Log (CSV)")
    st.caption(f"CSV must contain these {len(FEATURE_COLUMNS)} columns: " + ", ".join(FEATURE_COLUMNS))

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)

        missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            X_batch = batch_df[FEATURE_COLUMNS]
            predictions = model.predict(X_batch)
            probabilities = model.predict_proba(X_batch)

            batch_df["predicted_attack_type"] = predictions
            batch_df["confidence"] = np.max(probabilities, axis=1) * 100

            st.dataframe(batch_df[["predicted_attack_type", "confidence"]])

            st.subheader("Detected Attack Type Distribution")
            st.bar_chart(batch_df["predicted_attack_type"].value_counts())

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download results as CSV", csv_out, "predictions.csv", "text/csv")