"""
Train the fake-news classifier on one or MORE datasets and report HONEST metrics.

Why this differs from the first version
---------------------------------------
A single random train/test split on one dataset gives ~98% but that mostly
measures "can the model recognise this dataset's sources". So this script
reports three numbers:

  1. in-distribution accuracy  (random held-out split, all sources mixed)
  2. per-source accuracy       (how it does on each dataset separately)
  3. leave-one-source-out      (train WITHOUT a dataset, test on it) <- the
                                number closest to real-world behaviour
  4. modern-news check         (optional) false-alarm rate on current REAL
                                articles fetched by scripts/fetch_latest_news.py

The shipped model is then refit on ALL the data.

Usage:
    python ml/train_model.py                       # uses every CSV in data/ (except sample_data.csv)
    python ml/train_model.py --data data/a.csv data/b.csv
    python ml/train_model.py --include-latest      # also TRAIN on data/latest_real.csv
"""

import argparse
import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
LATEST_CSV = os.path.join(DATA_DIR, "latest_real.csv")
MAX_CHARS = 4000  # long articles: the first ~4k chars carry the style signal


def normalise_label(v) -> str:
    s = str(v).strip().upper()
    if s in {"REAL", "TRUE", "1", "RELIABLE"}:
        return "REAL"
    if s in {"FAKE", "FALSE", "0", "UNRELIABLE"}:
        return "FAKE"
    return ""


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "label" not in df.columns:
        raise ValueError(f"{path}: needs a 'label' column (REAL/FAKE).")
    title = df["title"].fillna("") if "title" in df.columns else ""
    body = df["text"].fillna("") if "text" in df.columns else ""
    out = pd.DataFrame({
        "text": (title + ". " + body) if "title" in df.columns and "text" in df.columns
        else (title if "title" in df.columns else body),
        "label": df["label"].map(normalise_label),
        "source": os.path.splitext(os.path.basename(path))[0],
    })
    out = out[(out["label"] != "") & (out["text"].str.len() > 20)]
    return out


def make_vectorizer(max_features):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5,
                           sublinear_tf=True, max_features=max_features)


def make_model():
    return LogisticRegression(max_iter=3000, C=20.0, class_weight="balanced")


def source_weights(sources: pd.Series) -> np.ndarray:
    """Down-weight huge datasets so a small, different one still matters."""
    counts = sources.value_counts()
    w = sources.map(lambda s: (counts.max() / counts[s]) ** 0.5)
    return w.to_numpy(dtype=float)


def fit_eval(train, test, max_features):
    vec = make_vectorizer(max_features)
    Xtr = vec.fit_transform(train["clean"])
    model = make_model()
    model.fit(Xtr, train["label"], sample_weight=source_weights(train["source"]))
    pred = model.predict(vec.transform(test["clean"]))
    return vec, model, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", help="CSV files (default: all in data/ except sample/latest)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--max-features", type=int, default=60000)
    ap.add_argument("--include-latest", action="store_true",
                    help="also train on data/latest_real.csv (see README warning about era bias)")
    args = ap.parse_args()

    paths = args.data or sorted(
        p for p in glob.glob(os.path.join(DATA_DIR, "*.csv"))
        if os.path.basename(p) not in {"sample_data.csv", "latest_real.csv"}
    )
    if not paths:
        sys.exit("No CSVs found in data/. Run: python scripts/get_datasets.py")
    frames = [load_data(p) for p in paths]
    latest = None
    if os.path.exists(LATEST_CSV):
        latest = load_data(LATEST_CSV)
        if args.include_latest:
            frames.append(latest)
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].str.slice(0, MAX_CHARS)
    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Loaded {before} rows ({before - len(df)} duplicates dropped) from: "
          f"{', '.join(df['source'].unique())}")
    print(df.groupby(["source", "label"]).size().unstack(fill_value=0), "\n")

    print("Cleaning text...")
    df["clean"] = df["text"].map(clean_text)

    # 1) in-distribution split, stratified by source AND label
    strat = df["source"] + "_" + df["label"]
    train, test = train_test_split(df, test_size=args.test_size, random_state=42, stratify=strat)
    _, _, pred = fit_eval(train, test, args.max_features)
    labels = ["FAKE", "REAL"]
    y = test["label"].to_numpy()
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="weighted", zero_division=0),
        "recall": recall_score(y, pred, average="weighted", zero_division=0),
        "f1": f1_score(y, pred, average="weighted", zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "n_train": len(train), "n_test": len(test),
        "datasets": sorted(df["source"].unique().tolist()),
    }
    print(f"[1] In-distribution accuracy: {metrics['accuracy']:.4f}  (optimistic - same sources as training)")

    # 2) per-source
    per_source = {}
    for s in sorted(test["source"].unique()):
        m = (test["source"] == s).to_numpy()
        per_source[s] = round(float(accuracy_score(y[m], pred[m])), 4)
        print(f"[2]   {s}: {per_source[s]:.4f}")
    metrics["per_source_accuracy"] = per_source

    # 3) leave-one-source-out
    loso = {}
    srcs = sorted(df["source"].unique())
    if len(srcs) >= 2:
        for s in srcs:
            tr, te = df[df["source"] != s], df[df["source"] == s]
            if te["label"].nunique() < 2 or tr["label"].nunique() < 2:
                continue
            _, _, p = fit_eval(tr, te, args.max_features)
            loso[s] = round(float(accuracy_score(te["label"], p)), 4)
            print(f"[3] Trained WITHOUT {s}, tested on it: {loso[s]:.4f}  <- real-world-like")
    metrics["leave_one_source_out_accuracy"] = loso

    # final model on everything
    print("\nFitting final model on all data...")
    vec = make_vectorizer(args.max_features)
    X = vec.fit_transform(df["clean"])
    model = make_model()
    model.fit(X, df["label"], sample_weight=source_weights(df["source"]))

    # 4) modern real-news sanity check (only meaningful if NOT trained on it)
    if latest is not None and not args.include_latest and len(latest):
        lp = model.predict(vec.transform(latest["text"].str.slice(0, MAX_CHARS).map(clean_text)))
        rate = float(np.mean(lp == "REAL"))
        metrics["latest_real_news_recall"] = round(rate, 4)
        metrics["latest_real_news_n"] = int(len(latest))
        print(f"[4] Current real news ({len(latest)} articles) classified REAL: {rate:.1%}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "model.joblib"), compress=3)
    joblib.dump(vec, os.path.join(MODELS_DIR, "vectorizer.joblib"), compress=3)
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model + vectorizer + metrics to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
