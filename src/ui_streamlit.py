import streamlit as st
import joblib
import re

MODEL_PATH = "models/spam_model_lr.pkl"


def clean_text(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"http\S+|www\.\S+", " URL ", s)
    s = re.sub(r"\d+", " NUM ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="Offline Spam Classifier", layout="centered")
    st.title("📩 Offline Email/SMS Spam Classifier")
    st.caption("TF-IDF + Logistic Regression / Naive Bayes (no API, runs locally)")

    model = load_model()

    text = st.text_area("Paste SMS/Email text:", height=180)

    col1, col2 = st.columns(2)
    with col1:
        model_name = st.selectbox("Model", ["Logistic Regression", "Naive Bayes"])
    with col2:
        show_probs = st.checkbox("Show confidence", value=True)

    if st.button("Classify"):
        if not text.strip():
            st.warning("Please enter some text.")
            return

        path = "models/spam_model_lr.pkl" if model_name == "Logistic Regression" else "models/spam_model_nb.pkl"
        model = joblib.load(path)

        cleaned = clean_text(text)
        pred = model.predict([cleaned])[0]

        st.subheader(f"Result: {'🚫 SPAM' if pred=='spam' else '✅ HAM'}")

        if show_probs and hasattr(model, "predict_proba"):
            prob = float(model.predict_proba([cleaned])[0].max())
            st.write(f"Confidence: **{prob:.3f}**")

        st.divider()
        st.write("Cleaned text preview:")
        st.code(cleaned)


if __name__ == "__main__":
    main()
