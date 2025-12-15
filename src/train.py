import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression


DATA_PATH = "data/spam.csv"
MODEL_DIR = "models"


def clean_text(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"http\S+|www\.\S+", " URL ", s)
    s = re.sub(r"\d+", " NUM ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")

    df.columns = [c.strip().lower() for c in df.columns]

    # Common formats: v1(label), v2(text) OR label/message
    if "v1" in df.columns and "v2" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "text"})
    elif "label" in df.columns and "message" in df.columns:
        df = df.rename(columns={"message": "text"})
    elif "label" not in df.columns or "text" not in df.columns:
        # Try best effort: first column label, second column text
        df = df.iloc[:, :2].copy()
        df.columns = ["label", "text"]

    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["text"] = df["text"].astype(str).apply(clean_text)

    # Keep only ham/spam
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
    return df


def build_model(model_type="nb"):
    if model_type == "lr":
        clf = LogisticRegression(max_iter=2000)
    else:
        clf = MultinomialNB()

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("clf", clf)
    ])
    return pipe


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_dataset(DATA_PATH)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train both and compare (you can keep one later)
    for model_type in ["nb", "lr"]:
        print(f"\n=== Training: {model_type.upper()} ===")
        model = build_model(model_type=model_type)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, preds))

        print("\nClassification Report:")
        print(classification_report(y_test, preds, digits=4))

        # Save model
        joblib.dump(model, f"{MODEL_DIR}/spam_model_{model_type}.pkl")
        print(f"\nSaved: {MODEL_DIR}/spam_model_{model_type}.pkl")


if __name__ == "__main__":
    main()
