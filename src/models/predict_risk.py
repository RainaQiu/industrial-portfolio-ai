from __future__ import annotations

import joblib
import pandas as pd

from src.models.train_risk_model import FEATURE_COLUMNS


def predict_risk(df: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load("models/lease_risk_logreg.joblib")
    scored = df.copy()
    probabilities = model.predict_proba(scored[FEATURE_COLUMNS])[:, 1]
    scored["predicted_risk_probability"] = probabilities.round(4)
    scored["predicted_risk_label"] = (probabilities >= 0.5).astype(int)
    return scored
