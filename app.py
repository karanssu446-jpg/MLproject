"""Streamlit interface for the Spam Email Detection System."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from text_preprocessing import clean_text  # Ensures the saved pipeline can import its preprocessor.

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "emails.csv"
PIPELINE_PATH = ROOT / "models" / "spam_pipeline.joblib"
RESULTS_PATH = ROOT / "models" / "evaluation_results.json"

st.set_page_config(page_title="Spam Email Detection", page_icon="📧", layout="wide")
st.title("📧 Spam Email Detection System")
st.write("A beginner-friendly machine learning project that classifies an email as Spam or Ham.")

data = pd.read_csv(DATA_PATH)
data = data.dropna(subset=["text", "spam"]).drop_duplicates(subset=["text", "spam"]).copy()
data["spam"] = data["spam"].astype(int)
st.header("Dataset overview")
st.write(f"The cleaned dataset contains **{len(data):,} emails** and two columns: text and spam (0 = Ham, 1 = Spam).")

data["message_length"] = data["text"].astype(str).str.len()
data["word_count"] = data["text"].astype(str).str.split().str.len()
left, right = st.columns(2)
with left:
    st.subheader("Ham and Spam counts")
    st.bar_chart(data["spam"].value_counts().sort_index().rename(index={0: "Ham", 1: "Spam"}))
with right:
    st.subheader("Message length by class")
    st.bar_chart(data.groupby("spam")["message_length"].mean().rename(index={0: "Ham", 1: "Spam"}))

st.header("Model evaluation")
if RESULTS_PATH.exists():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    st.write(f"Selected model: **{results['best_model']}** (highest test F1-score)")
    metric_rows = []
    for name, values in results["results"].items():
        metric_rows.append({"Model": name, **{m: values[m] for m in ["accuracy", "precision", "recall", "f1_score"]}})
    st.dataframe(pd.DataFrame(metric_rows).set_index("Model").style.format("{:.3f}"))
else:
    st.info("Run python train.py to train the models and create evaluation results.")

st.header("Try an email")
email = st.text_area("Paste email content", height=180, placeholder="Type or paste an email here...")
if st.button("Predict", type="primary"):
    if not email.strip():
        st.warning("Enter some email text first.")
    elif not PIPELINE_PATH.exists():
        st.error("The model is not trained yet. Run python train.py and refresh this page.")
    else:
        pipeline = joblib.load(PIPELINE_PATH)
        prediction = int(pipeline.predict([email])[0])
        if prediction == 1:
            st.error("🚨 This email is predicted to be SPAM.")
        else:
            st.success("✅ This email is predicted to be HAM.")
