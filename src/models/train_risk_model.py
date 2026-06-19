from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "vacancy_rate",
    "wale",
    "rent_reversion_pct",
    "cap_rate",
    "sqft",
    "value_per_sqft",
    "occupancy_rate",
    "annual_rent_upside",
]


def train_risk_model(df: pd.DataFrame) -> dict:
    # Heavy ML dependencies are imported lazily so importing this module cannot
    # start training work or slow the agent/test startup path.
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURE_COLUMNS]
    y = df["high_lease_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", ColumnTransformer([("num", StandardScaler(), FEATURE_COLUMNS)])),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1": round(f1_score(y_test, predictions, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
    }

    coefficients = pipeline.named_steps["model"].coef_[0]
    feature_importance = pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "coefficient": coefficients}
    ).sort_values("coefficient", ascending=False)

    Path("models").mkdir(exist_ok=True)
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(pipeline, "models/lease_risk_logreg.joblib")
    with open("artifacts/model_metrics.json", "w", encoding="utf-8") as file_obj:
        json.dump(metrics, file_obj, indent=2)
    feature_importance.to_csv("artifacts/feature_importance.csv", index=False)

    return {
        "metrics": metrics,
        "feature_importance": feature_importance.to_dict("records"),
    }


if __name__ == "__main__":
    dataset = pd.read_csv("data/processed/portfolio_features.csv")
    result = train_risk_model(dataset)
    print(json.dumps(result["metrics"], indent=2))
