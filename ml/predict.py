"""
Shared prediction logic (used by the CLI below AND by the Flask API).

Returns label REAL / FAKE, or UNCERTAIN when the model isn't confident enough
or the text is too short to judge. UNCERTAIN is deliberate: this model reads
WRITING STYLE, it cannot verify facts, so admitting doubt is more honest than
forcing a 51% guess.

Usage:
    python ml/predict.py "Paste a headline or article here ..."
"""

import os
import sys

import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
UNCERTAIN_BELOW = 0.70   # confidence under this -> UNCERTAIN
MIN_WORDS = 25           # shorter than this -> warn (headlines are unreliable)


def load_artifacts():
    mp, vp = os.path.join(MODELS_DIR, "model.joblib"), os.path.join(MODELS_DIR, "vectorizer.joblib")
    if not (os.path.exists(mp) and os.path.exists(vp)):
        raise FileNotFoundError("No trained model found. Run `python ml/train_model.py` first.")
    return joblib.load(mp), joblib.load(vp)


def classify(text: str, model, vectorizer) -> dict:
    vec = vectorizer.transform([clean_text(text)])
    proba = model.predict_proba(vec)[0]
    probs = {c: round(float(p), 4) for c, p in zip(model.classes_, proba)}
    top = max(probs, key=probs.get)
    conf = probs[top]
    n_words = len(text.split())
    warnings = []
    if n_words < MIN_WORDS:
        warnings.append(f"Only {n_words} words - paste the full article for a more reliable result.")
    label = top if conf >= UNCERTAIN_BELOW else "UNCERTAIN"
    if label == "UNCERTAIN":
        warnings.append("Model is not confident; treat this as 'cannot tell'. Check trusted sources.")
    warnings.append("Style-based prediction only - it does not verify facts.")
    return {"label": label, "leaning": top, "confidence": conf,
            "probabilities": probs, "warnings": warnings}


def predict(text: str) -> dict:
    model, vectorizer = load_artifacts()
    return classify(text, model, vectorizer)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python ml/predict.py "some news text here"')
        sys.exit(1)
    r = predict(" ".join(sys.argv[1:]))
    print(f"Prediction: {r['label']}  (leaning {r['leaning']}, confidence {r['confidence']:.1%})")
    print(f"Probabilities: {r['probabilities']}")
    for w in r["warnings"]:
        print(" -", w)
