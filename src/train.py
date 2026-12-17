"""Run from the project folder with python -m src.train."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data import ROOT, load_data, preprocessor
from src.explain import explain

SEED = 42
REPORTS = ROOT / "reports"


def split_data():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def measure(y, probability, threshold):
    prediction = probability >= threshold
    return {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction),
        "f1": f1_score(y, prediction),
        "roc_auc": roc_auc_score(y, probability),
    }


def train():
    REPORTS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = split_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = [
        ("Logistic Regression", LogisticRegression(max_iter=1500),
         {"model__C": [0.1, 1], "model__class_weight": [None, "balanced"]}),
        ("Decision Tree", DecisionTreeClassifier(min_samples_leaf=20, random_state=SEED),
         {"model__max_depth": [3, 6], "model__class_weight": [None, "balanced"]}),
        ("Random Forest", RandomForestClassifier(n_estimators=100, min_samples_leaf=6,
                                                  n_jobs=1, random_state=SEED),
         {"model__max_depth": [6, 12], "model__class_weight": [None, "balanced"]}),
        ("XGBoost", XGBClassifier(n_estimators=110, learning_rate=0.05, n_jobs=1,
                                   tree_method="hist", random_state=SEED),
         {"model__max_depth": [2, 4], "model__min_child_weight": [1, 5]}),
    ]
    fitted, rows = {}, []
    for name, estimator, grid in candidates:
        pipeline = Pipeline([("prep", preprocessor(name == "Logistic Regression")),
                             ("model", estimator)])
        search = GridSearchCV(pipeline, grid, cv=folds, scoring="roc_auc", error_score="raise")
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        rows.append({"model": name, "cv_roc_auc": search.best_score_,
                     "settings": json.dumps(search.best_params_)})
        print(name, round(search.best_score_, 4), flush=True)

    winner = max(rows, key=lambda row: row["cv_roc_auc"])["model"]
    model = fitted[winner]
    # Each training customer's threshold-selection score comes from a fold that excluded them.
    oof = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    precision, recall, cutoffs = precision_recall_curve(y_train, oof)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    threshold = float(cutoffs[np.argmax(f1[:-1])])

    # Only now open the test set. Use 0.50 for the common model comparison.
    for row in rows:
        probability = fitted[row["model"]].predict_proba(X_test)[:, 1]
        row.update(measure(y_test, probability, 0.5))
    pd.DataFrame(rows).to_csv(REPORTS / "comparison.csv", index=False)
    scores = model.predict_proba(X_test)[:, 1]
    predictions = scores >= threshold
    p, r, thresholds = precision_recall_curve(y_test, scores)
    pd.DataFrame({"recall": r, "precision": p, "threshold": np.r_[thresholds, np.nan]}).to_csv(
        REPORTS / "precision_recall.csv", index=False)
    details = {
        "winner": winner, "threshold": threshold, "train_rows": len(X_train),
        "test_rows": len(X_test), "test_churners": int(y_test.sum()),
        "metrics": measure(y_test, scores, threshold),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "test_risk_counts": {"Lower": int((~predictions).sum()), "Higher": int(predictions.sum())},
    }
    background = X_train.sample(100, random_state=SEED)
    # A fixed sample keeps global explanations quick to regenerate.
    sample = X_test.sample(200, random_state=SEED)
    effects, _, unit = explain(model, background, sample)
    effects.abs().mean().sort_values(ascending=False).rename(
        "mean_absolute_shap").rename_axis("feature").to_csv(REPORTS / "global_shap.csv")
    details["shap_unit"] = unit
    (REPORTS / "results.json").write_text(json.dumps(details, indent=2))
    joblib.dump({"model": model, "threshold": threshold, "background": background},
                ROOT / "models/churn.joblib", compress=3)
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    train()
