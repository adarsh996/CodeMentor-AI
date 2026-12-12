"""Train the CodeMentor AI defect classifier from data.xlsx.

Run: python train_model.py
Outputs: bug_classifier.joblib and model_metrics.json
"""
import ast
import json
import re
import textwrap
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data.xlsx"
MODEL_PATH = ROOT / "bug_classifier.joblib"
METRICS_PATH = ROOT / "model_metrics.json"


def clean_code(code):
    code = re.sub(r"(?m)^\s*# Sample ID: \d+\s*$", "", str(code))
    return textwrap.dedent(code).strip()


def label_pair(buggy, fixed):
    """Create transparent weak labels from the actual buggy -> fixed code changes."""
    if buggy == fixed:
        return "No Change / No Bug"
    if re.search(r"\blist\s*=", buggy) and re.search(r"\blst\s*=", fixed):
        return "Built-in Name Shadowing"
    if re.search(r"(?m)^\s*print\s+(?!\()", buggy) and re.search(r"(?m)^\s*print\s*\(", fixed):
        return "Print Syntax Error"
    if re.search(r"\bif\s+\w+\s*=\s*[^=]", buggy) and re.search(r"\bif\s+\w+\s*==", fixed):
        return "Assignment Used Instead of Comparison"
    buggy_headers = [x.strip() for x in buggy.splitlines()
                     if re.match(r"^(def|if|elif|else|for|while)\b", x.strip())]
    fixed_headers = [x.strip() for x in fixed.splitlines()
                     if re.match(r"^(def|if|elif|else|for|while)\b", x.strip())]
    if any(not x.endswith(":") for x in buggy_headers) and any(x.endswith(":") for x in fixed_headers):
        return "Missing Colon"
    if re.search(r"(?m)^(?:for|if|while|def)\b.*:\n[^\s\n]", buggy) and re.search(
            r"(?m)^(?:for|if|while|def)\b.*:\n\s+", fixed):
        return "Indentation Error"
    try:
        ast.parse(buggy)
    except IndentationError:
        return "Indentation Error"
    except SyntaxError:
        return "Other Syntax Error"
    return "Other Code Defect"


def model_input(code):
    try:
        ast.parse(code)
        tag = "AST_VALID"
    except IndentationError as exc:
        tag = f"AST_INDENT_ERROR {exc.msg}"
    except SyntaxError as exc:
        tag = f"AST_SYNTAX_ERROR {exc.msg}"
    return f"{tag}\n{code}"


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                  lowercase=False, sublinear_tf=True)),
        ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
    ])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find {DATA_PATH}")
    data = pd.read_excel(DATA_PATH)
    missing = {"buggy_code", "fixed_code"} - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    data["buggy_clean"] = data["buggy_code"].map(clean_code)
    data["fixed_clean"] = data["fixed_code"].map(clean_code)
    pairs = data.drop_duplicates(["buggy_clean", "fixed_clean"]).reset_index(drop=True)
    pairs["label"] = [label_pair(b, f) for b, f in
                      zip(pairs["buggy_clean"], pairs["fixed_clean"])]

    X = pairs["buggy_clean"].map(model_input).tolist()
    y = pairs["label"].tolist()

    # Group-level leave-one-pattern-out evaluation prevents duplicate-row leakage.
    predictions = []
    for train_idx, test_idx in LeaveOneOut().split(X):
        train_labels = [y[i] for i in train_idx]
        if len(set(train_labels)) < 2:
            predictions.append(train_labels[0])
            continue
        fold_model = make_pipeline()
        fold_model.fit([X[i] for i in train_idx], train_labels)
        predictions.append(str(fold_model.predict([X[test_idx[0]]])[0]))

    score = accuracy_score(y, predictions) if y else 0.0
    final_model = make_pipeline()
    final_model.fit(X, y)
    joblib.dump(final_model, MODEL_PATH)

    metrics = {
        "source_rows": int(len(data)),
        "distinct_buggy_patterns": int(pairs["buggy_clean"].nunique()),
        "distinct_bug_fix_pairs": int(len(pairs)),
        "unchanged_pairs": int((pairs["buggy_clean"] == pairs["fixed_clean"]).sum()),
        "labels": {str(k): int(v) for k, v in pairs["label"].value_counts().items()},
        "evaluation": {
            "method": "Leave-one-distinct-pair-out validation",
            "accuracy": round(float(score), 4),
            "evaluated_patterns": int(len(pairs)),
            "warning": (
                "Only a small number of distinct code patterns are present. "
                "This score is highly unstable and does not establish reliable "
                "performance on unseen real-world bugs."
            ),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pairs[["buggy_clean", "fixed_clean", "label"]].to_csv(
        ROOT / "labelled_training_data.csv", index=False)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
