import joblib
import sys
import re

MODEL_PATH = "models/spam_model_lr.pkl"  # or spam_model_nb.pkl


def clean_text(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"http\S+|www\.\S+", " URL ", s)
    s = re.sub(r"\d+", " NUM ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "Congratulations! You won 10,000 cash. Click link now"')
        return

    text = " ".join(sys.argv[1:])
    text = clean_text(text)

    model = joblib.load(MODEL_PATH)

    pred = model.predict([text])[0]
    prob = model.predict_proba([text])[0].max()

    print(f"Prediction: {pred.upper()} | Confidence: {prob:.3f}")


if __name__ == "__main__":
    main()
