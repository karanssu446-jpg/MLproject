"""Train and compare beginner-friendly spam classification models."""
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from text_preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def main():
    data = pd.read_csv(ROOT / "emails.csv")
    data = data.dropna(subset=["text", "spam"]).drop_duplicates(subset=["text", "spam"]).copy()
    data["text"] = data["text"].astype(str)
    data["spam"] = data["spam"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["spam"], test_size=0.20, random_state=42, stratify=data["spam"]
    )

    # The vectorizer is inside each pipeline, so IDF values learn from training data only.
    models = {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, max_features=5000)),
            ("model", MultinomialNB()),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, max_features=5000)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }
    results = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, pred, zero_division=0)),
            "train_accuracy": float(pipeline.score(X_train, y_train)),
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, target_names=["Ham", "Spam"], zero_division=0, output_dict=True),
        }

    best_name = max(results, key=lambda name: results[name]["f1_score"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(models[best_name], MODEL_DIR / "spam_pipeline.joblib")
    joblib.dump(models[best_name].named_steps["tfidf"], MODEL_DIR / "tfidf_vectorizer.joblib")
    summary = {
        "best_model": best_name,
        "dataset_rows_after_cleaning": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "results": results,
    }
    (MODEL_DIR / "evaluation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
