# Industrial Portfolio AI Agent MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a demo-ready industrial real estate analytics MVP that generates a 1,000-row semi-synthetic portfolio dataset, engineers business features, trains a lease-risk model, exposes grounded analytics tools to an AI agent, and ships a simple web page for upload-and-ask demos.

**Architecture:** Use a Python-first backend with clear module boundaries: data generation, feature engineering, model training, analytics tools, and agent orchestration. Put the demo entrypoint in Streamlit so the user can upload an Excel file, ask a natural-language question, trigger tool-backed calculations, and receive grounded answers with supporting numbers.

**Tech Stack:** Python 3.11, pandas, numpy, openpyxl, scikit-learn, joblib, pydantic, Streamlit, pytest, OpenAI Responses API or function-calling compatible client, python-dotenv.

---

## File Structure

- `requirements.txt`
- `README.md`
- `data/raw/.gitkeep`
- `data/processed/.gitkeep`
- `models/.gitkeep`
- `artifacts/.gitkeep`
- `src/config/market_config.py`
- `src/data/generate_portfolio.py`
- `src/features/engineer_features.py`
- `src/models/train_risk_model.py`
- `src/models/predict_risk.py`
- `src/analytics/portfolio_tools.py`
- `src/agent/schemas.py`
- `src/agent/agent_runner.py`
- `src/app/streamlit_app.py`
- `tests/test_data_generation.py`
- `tests/test_feature_engineering.py`
- `tests/test_model_training.py`
- `tests/test_portfolio_tools.py`
- `tests/test_agent_runner.py`

## End-to-End Flow

1. Generate `data/raw/industrial_portfolio_1000.xlsx`.
2. Read the raw Excel and create `data/processed/portfolio_features.csv`.
3. Train a logistic regression lease-risk model and save artifacts under `models/` and `artifacts/`.
4. Load the processed dataset and trained model into analytics tools.
5. Use an agent runner to translate natural-language questions into tool calls and structured context.
6. Render the experience in Streamlit with file upload, question input, grounded answer, and a supporting metrics panel.

---

### Task 1: Bootstrap The MVP Workspace

**Files:**
- Create: `requirements.txt`
- Create: `README.md`
- Create: `data/raw/.gitkeep`
- Create: `data/processed/.gitkeep`
- Create: `models/.gitkeep`
- Create: `artifacts/.gitkeep`

- [ ] **Step 1: Create the dependency manifest**

```txt
pandas==2.3.0
numpy==2.0.2
openpyxl==3.1.5
scikit-learn==1.7.0
joblib==1.5.1
pydantic==2.11.7
streamlit==1.46.0
pytest==8.4.1
python-dotenv==1.1.1
openai==1.93.0
```

- [ ] **Step 2: Write the project README with the MVP runbook**

```md
# Industrial Portfolio AI Agent MVP

## What this project does

- Generates a semi-synthetic industrial real estate portfolio with about 1,000 assets
- Engineers real-estate metrics such as rent reversion and implied asset value
- Trains a lease-risk baseline model
- Exposes analytics tools to an AI agent
- Provides a Streamlit page for Excel upload and natural-language Q&A

## Quickstart
1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `pytest -q`
5. `python -m src.data.generate_portfolio`
6. `python -m src.features.engineer_features`
7. `python -m src.models.train_risk_model`
8. `streamlit run src/app/streamlit_app.py`
```

- [ ] **Step 3: Create placeholder artifact directories**

```text
data/raw/.gitkeep
data/processed/.gitkeep
models/.gitkeep
artifacts/.gitkeep
```

- [ ] **Step 4: Verify the workspace shape**

Run: `Get-ChildItem -Recurse`

Expected: `src`, `tests`, `data`, `models`, and `artifacts` paths exist or are ready to be created in later tasks.

- [ ] **Step 5: Commit the bootstrap**

```bash
git add requirements.txt README.md data models artifacts
git commit -m "chore: bootstrap industrial portfolio ai mvp structure"
```

---

### Task 2: Build The Market Config And Semi-Synthetic Data Generator

**Files:**
- Create: `src/config/market_config.py`
- Create: `src/data/generate_portfolio.py`
- Test: `tests/test_data_generation.py`

- [ ] **Step 1: Write the failing data-generation tests**

```python
from pathlib import Path

import pandas as pd

from src.data.generate_portfolio import generate_portfolio, save_portfolio_excel


def test_generate_portfolio_returns_expected_shape():
    df = generate_portfolio(n_rows=1000, seed=42)
    assert len(df) == 1000
    required = {
        "asset_id",
        "name",
        "submarket",
        "sqft",
        "noi",
        "cap_rate",
        "vacancy_rate",
        "wale",
        "rent_psf",
        "market_rent_psf",
        "year_built",
        "building_class",
        "clear_height_ft",
        "dock_doors",
        "distance_to_port_miles",
        "tenant_count",
        "region",
    }
    assert required.issubset(df.columns)


def test_generate_portfolio_business_constraints():
    df = generate_portfolio(n_rows=1000, seed=42)
    assert df["asset_id"].is_unique
    assert df["vacancy_rate"].between(0, 1).all()
    assert (df["cap_rate"] > 0).all()
    assert (df["sqft"] > 0).all()
    ratio = (df["market_rent_psf"] >= df["rent_psf"]).mean()
    assert ratio >= 0.75


def test_save_portfolio_excel_round_trip(tmp_path: Path):
    df = generate_portfolio(n_rows=50, seed=7)
    target = tmp_path / "portfolio.xlsx"
    save_portfolio_excel(df, target)
    loaded = pd.read_excel(target)
    assert len(loaded) == 50
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_data_generation.py -v`

Expected: FAIL with `ModuleNotFoundError` or missing functions from `src.data.generate_portfolio`.

- [ ] **Step 3: Create the market parameter config**

```python
MARKET_CONFIG = {
    "South Bay": {
        "market_rent_range": (20.0, 24.0),
        "cap_rate_range": (0.048, 0.058),
        "vacancy_beta": (2.5, 18.0),
        "distance_to_port_range": (2, 18),
        "region": "Los Angeles",
    },
    "Inland Empire": {
        "market_rent_range": (17.0, 21.0),
        "cap_rate_range": (0.045, 0.055),
        "vacancy_beta": (2.0, 16.0),
        "distance_to_port_range": (35, 75),
        "region": "Inland Empire",
    },
    "Los Angeles": {
        "market_rent_range": (22.0, 27.0),
        "cap_rate_range": (0.042, 0.052),
        "vacancy_beta": (1.6, 20.0),
        "distance_to_port_range": (4, 22),
        "region": "Los Angeles",
    },
    "Orange County": {
        "market_rent_range": (19.0, 23.0),
        "cap_rate_range": (0.044, 0.054),
        "vacancy_beta": (1.8, 22.0),
        "distance_to_port_range": (12, 38),
        "region": "Orange County",
    },
    "San Gabriel Valley": {
        "market_rent_range": (18.0, 22.5),
        "cap_rate_range": (0.046, 0.057),
        "vacancy_beta": (2.2, 18.0),
        "distance_to_port_range": (8, 30),
        "region": "Los Angeles",
    },
}
```

- [ ] **Step 4: Implement the generator and Excel export**

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config.market_config import MARKET_CONFIG


def _bounded(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def generate_portfolio(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    submarkets = list(MARKET_CONFIG.keys())
    classes = ["A", "B", "C"]
    class_weights = [0.35, 0.5, 0.15]
    rows = []

    for idx in range(1, n_rows + 1):
        submarket = str(rng.choice(submarkets))
        cfg = MARKET_CONFIG[submarket]
        sqft = int(rng.lognormal(mean=12.0, sigma=0.55))
        sqft = int(np.clip(sqft, 50000, 1000000))
        market_rent = float(rng.uniform(*cfg["market_rent_range"]))
        rent_discount = float(rng.uniform(0.80, 1.03))
        rent_psf = round(market_rent * rent_discount, 2)
        market_rent_psf = round(market_rent, 2)

        base_vacancy = float(rng.beta(*cfg["vacancy_beta"]))
        wale = round(float(np.clip(rng.normal(4.0 - base_vacancy * 6, 1.8), 0.4, 9.5)), 2)
        vacancy_rate = round(_bounded(base_vacancy + max(0.0, 2.0 - wale) * 0.02, 0.0, 0.35), 4)
        occupancy = 1.0 - vacancy_rate

        building_class = str(rng.choice(classes, p=class_weights))
        clear_height_ft = int(np.clip(rng.normal(32 if building_class == "A" else 28, 4), 18, 42))
        dock_doors = int(np.clip(sqft / 12000 + rng.normal(0, 4), 4, 120))
        distance_to_port = round(float(rng.uniform(*cfg["distance_to_port_range"])), 1)
        tenant_count = int(np.clip(rng.poisson(2 if sqft < 250000 else 3) + 1, 1, 10))
        year_built = int(np.clip(rng.normal(2004 if building_class == "A" else 1994, 9), 1970, 2024))

        gross_rent = sqft * rent_psf * occupancy
        margin = 0.63 + rng.normal(0, 0.04)
        noi = round(gross_rent * np.clip(margin, 0.45, 0.78), 0)
        cap_rate = round(float(rng.uniform(*cfg["cap_rate_range"])), 4)

        rows.append(
            {
                "asset_id": f"IND-{idx:04d}",
                "name": f"{submarket} Industrial Asset {idx:04d}",
                "submarket": submarket,
                "sqft": sqft,
                "noi": noi,
                "cap_rate": cap_rate,
                "vacancy_rate": vacancy_rate,
                "wale": wale,
                "rent_psf": rent_psf,
                "market_rent_psf": market_rent_psf,
                "year_built": year_built,
                "building_class": building_class,
                "clear_height_ft": clear_height_ft,
                "dock_doors": dock_doors,
                "distance_to_port_miles": distance_to_port,
                "tenant_count": tenant_count,
                "region": cfg["region"],
            }
        )

    return pd.DataFrame(rows)


def save_portfolio_excel(df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)
    return output_path


if __name__ == "__main__":
    df = generate_portfolio()
    save_portfolio_excel(df, "data/raw/industrial_portfolio_1000.xlsx")
    print("Saved 1000-row portfolio to data/raw/industrial_portfolio_1000.xlsx")
```

- [ ] **Step 5: Run tests and generate the raw Excel**

Run: `pytest tests/test_data_generation.py -v`

Expected: PASS

Run: `python -m src.data.generate_portfolio`

Expected: `Saved 1000-row portfolio to data/raw/industrial_portfolio_1000.xlsx`

- [ ] **Step 6: Commit the generator**

```bash
git add src/config/market_config.py src/data/generate_portfolio.py tests/test_data_generation.py
git commit -m "feat: generate semi-synthetic industrial portfolio data"
```

---

### Task 3: Add Feature Engineering And Processed Dataset Export

**Files:**
- Create: `src/features/engineer_features.py`
- Test: `tests/test_feature_engineering.py`

- [ ] **Step 1: Write the failing feature-engineering tests**

```python
import pandas as pd

from src.features.engineer_features import add_engineered_features


def test_add_engineered_features_calculates_key_fields():
    df = pd.DataFrame(
        [
            {
                "asset_id": "IND-0001",
                "sqft": 100000,
                "noi": 2000000,
                "cap_rate": 0.05,
                "vacancy_rate": 0.10,
                "wale": 1.5,
                "rent_psf": 15.0,
                "market_rent_psf": 18.0,
            }
        ]
    )
    result = add_engineered_features(df)
    assert round(result.loc[0, "rent_reversion_pct"], 4) == 0.2
    assert result.loc[0, "implied_asset_value"] == 40000000
    assert result.loc[0, "occupancy_rate"] == 0.9
    assert result.loc[0, "annual_rent_upside"] == 300000
    assert result.loc[0, "risk_flag"] == 1


def test_add_engineered_features_adds_model_columns():
    df = pd.DataFrame(
        [
            {
                "asset_id": "IND-0002",
                "sqft": 150000,
                "noi": 2500000,
                "cap_rate": 0.055,
                "vacancy_rate": 0.02,
                "wale": 6.0,
                "rent_psf": 19.0,
                "market_rent_psf": 20.0,
            }
        ]
    )
    result = add_engineered_features(df)
    expected = {
        "value_per_sqft",
        "lease_risk_score_rule",
        "high_lease_risk",
    }
    assert expected.issubset(result.columns)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_feature_engineering.py -v`

Expected: FAIL with missing `src.features.engineer_features`.

- [ ] **Step 3: Implement feature engineering logic**

```python
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _min_max_inverse(series: pd.Series) -> pd.Series:
    spread = series.max() - series.min()
    if spread == 0:
        return pd.Series(0.0, index=series.index)
    normalized = (series - series.min()) / spread
    return 1.0 - normalized


def _min_max(series: pd.Series) -> pd.Series:
    spread = series.max() - series.min()
    if spread == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.min()) / spread


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["rent_reversion_pct"] = (
        (enriched["market_rent_psf"] - enriched["rent_psf"]) / enriched["rent_psf"]
    )
    enriched["implied_asset_value"] = (enriched["noi"] / enriched["cap_rate"]).round(0)
    enriched["occupancy_rate"] = 1.0 - enriched["vacancy_rate"]
    enriched["annual_market_rent"] = enriched["market_rent_psf"] * enriched["sqft"]
    enriched["annual_in_place_rent"] = enriched["rent_psf"] * enriched["sqft"]
    enriched["annual_rent_upside"] = (
        (enriched["market_rent_psf"] - enriched["rent_psf"]) * enriched["sqft"]
    ).round(0)
    enriched["value_per_sqft"] = (enriched["implied_asset_value"] / enriched["sqft"]).round(2)

    inverse_wale = _min_max_inverse(enriched["wale"])
    norm_vacancy = _min_max(enriched["vacancy_rate"])
    enriched["lease_risk_score_rule"] = (0.6 * inverse_wale + 0.4 * norm_vacancy).round(4)
    enriched["risk_flag"] = (
        (enriched["wale"] < 2.0) & (enriched["vacancy_rate"] > 0.10)
    ).astype(int)
    enriched["high_lease_risk"] = enriched["risk_flag"]
    return enriched


def run_feature_pipeline(
    input_path: str | Path = "data/raw/industrial_portfolio_1000.xlsx",
    output_path: str | Path = "data/processed/portfolio_features.csv",
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    df = pd.read_excel(input_path)
    enriched = add_engineered_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved = run_feature_pipeline()
    print(f"Saved engineered dataset to {saved}")
```

- [ ] **Step 4: Run tests and produce the processed file**

Run: `pytest tests/test_feature_engineering.py -v`

Expected: PASS

Run: `python -m src.features.engineer_features`

Expected: `Saved engineered dataset to data/processed/portfolio_features.csv`

- [ ] **Step 5: Commit the feature pipeline**

```bash
git add src/features/engineer_features.py tests/test_feature_engineering.py
git commit -m "feat: add portfolio feature engineering pipeline"
```

---

### Task 4: Train And Persist The Lease-Risk Model

**Files:**
- Create: `src/models/train_risk_model.py`
- Create: `src/models/predict_risk.py`
- Test: `tests/test_model_training.py`

- [ ] **Step 1: Write the failing model tests**

```python
from src.data.generate_portfolio import generate_portfolio
from src.features.engineer_features import add_engineered_features
from src.models.predict_risk import predict_risk
from src.models.train_risk_model import train_risk_model


def test_train_risk_model_produces_metrics_and_coefficients():
    df = add_engineered_features(generate_portfolio(n_rows=300, seed=42))
    artifacts = train_risk_model(df)
    assert "metrics" in artifacts
    assert "feature_importance" in artifacts
    assert artifacts["metrics"]["roc_auc"] >= 0.70


def test_predict_risk_adds_probability_columns():
    df = add_engineered_features(generate_portfolio(n_rows=200, seed=7))
    train_risk_model(df)
    scored = predict_risk(df.head(10))
    assert "predicted_risk_probability" in scored.columns
    assert "predicted_risk_label" in scored.columns
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_model_training.py -v`

Expected: FAIL with missing model modules.

- [ ] **Step 3: Implement model training**

```python
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    X = df[FEATURE_COLUMNS]
    y = df["high_lease_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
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
    with open("artifacts/model_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    feature_importance.to_csv("artifacts/feature_importance.csv", index=False)

    return {"metrics": metrics, "feature_importance": feature_importance.to_dict("records")}


if __name__ == "__main__":
    dataset = pd.read_csv("data/processed/portfolio_features.csv")
    result = train_risk_model(dataset)
    print(json.dumps(result["metrics"], indent=2))
```

- [ ] **Step 4: Implement model scoring**

```python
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
```

- [ ] **Step 5: Run the tests and train the model**

Run: `pytest tests/test_model_training.py -v`

Expected: PASS

Run: `python -m src.models.train_risk_model`

Expected: JSON metrics printed and files created at `models/lease_risk_logreg.joblib`, `artifacts/model_metrics.json`, and `artifacts/feature_importance.csv`

- [ ] **Step 6: Commit the model baseline**

```bash
git add src/models/train_risk_model.py src/models/predict_risk.py tests/test_model_training.py
git commit -m "feat: train and persist lease risk baseline model"
```

---

### Task 5: Build The Analytics Tool Layer The Agent Will Call

**Files:**
- Create: `src/analytics/portfolio_tools.py`
- Test: `tests/test_portfolio_tools.py`

- [ ] **Step 1: Write the failing analytics-tool tests**

```python
from src.analytics.portfolio_tools import (
    compare_assets,
    compute_implied_value,
    rank_lease_risk,
    rank_rent_reversion,
    summarize_submarket,
)
from src.data.generate_portfolio import generate_portfolio
from src.features.engineer_features import add_engineered_features
from src.models.train_risk_model import train_risk_model


def _portfolio_df():
    df = add_engineered_features(generate_portfolio(n_rows=250, seed=42))
    train_risk_model(df)
    return df


def test_rank_lease_risk_returns_top_records():
    df = _portfolio_df()
    result = rank_lease_risk(df, top_k=5)
    assert result["tool_name"] == "rank_lease_risk"
    assert len(result["rows"]) == 5


def test_summarize_submarket_returns_grounding_numbers():
    df = _portfolio_df()
    result = summarize_submarket(df, "South Bay")
    assert result["metrics"]["asset_count"] >= 1
    assert "avg_vacancy_rate" in result["metrics"]


def test_compute_implied_value_returns_single_asset_metric():
    df = _portfolio_df()
    result = compute_implied_value(df, df.iloc[0]["asset_id"])
    assert result["tool_name"] == "compute_implied_value"
    assert "implied_asset_value" in result["metrics"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_portfolio_tools.py -v`

Expected: FAIL with missing analytics module.

- [ ] **Step 3: Implement the tool layer**

```python
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.models.predict_risk import predict_risk


def load_portfolio_dataset(file_path: str | Path) -> pd.DataFrame:
    file_path = Path(file_path)
    if file_path.suffix.lower() == ".xlsx":
        return pd.read_excel(file_path)
    return pd.read_csv(file_path)


def rank_lease_risk(df: pd.DataFrame, top_k: int = 5) -> dict:
    scored = predict_risk(df)
    rows = (
        scored.sort_values("predicted_risk_probability", ascending=False)
        .head(top_k)[["asset_id", "name", "submarket", "wale", "vacancy_rate", "predicted_risk_probability"]]
        .to_dict("records")
    )
    return {"tool_name": "rank_lease_risk", "inputs": {"top_k": top_k}, "summary": "Top lease-risk assets", "rows": rows, "metrics": {}, "warnings": []}


def rank_rent_reversion(df: pd.DataFrame, by: str = "pct", top_k: int = 5) -> dict:
    column = "rent_reversion_pct" if by == "pct" else "annual_rent_upside"
    rows = (
        df.sort_values(column, ascending=False)
        .head(top_k)[["asset_id", "name", "submarket", "rent_reversion_pct", "annual_rent_upside"]]
        .to_dict("records")
    )
    return {"tool_name": "rank_rent_reversion", "inputs": {"by": by, "top_k": top_k}, "summary": "Largest rent reversion opportunities", "rows": rows, "metrics": {}, "warnings": []}


def summarize_submarket(df: pd.DataFrame, submarket: str) -> dict:
    subset = df[df["submarket"].str.lower() == submarket.lower()]
    if subset.empty:
        return {"tool_name": "summarize_submarket", "inputs": {"submarket": submarket}, "summary": "No matching submarket", "rows": [], "metrics": {}, "warnings": [f"Submarket '{submarket}' not found"]}
    metrics = {
        "asset_count": int(len(subset)),
        "total_sqft": int(subset["sqft"].sum()),
        "total_noi": float(subset["noi"].sum()),
        "avg_vacancy_rate": round(float(subset["vacancy_rate"].mean()), 4),
        "avg_wale": round(float(subset["wale"].mean()), 2),
    }
    return {"tool_name": "summarize_submarket", "inputs": {"submarket": submarket}, "summary": f"Summary for {submarket}", "rows": subset.head(5)[["asset_id", "name", "sqft", "noi"]].to_dict("records"), "metrics": metrics, "warnings": []}


def compute_implied_value(df: pd.DataFrame, asset_id: str) -> dict:
    subset = df[df["asset_id"] == asset_id]
    if subset.empty:
        return {"tool_name": "compute_implied_value", "inputs": {"asset_id": asset_id}, "summary": "Asset not found", "rows": [], "metrics": {}, "warnings": [f"Asset '{asset_id}' not found"]}
    row = subset.iloc[0]
    return {"tool_name": "compute_implied_value", "inputs": {"asset_id": asset_id}, "summary": f"Implied value for {asset_id}", "rows": [row[["asset_id", "name", "submarket"]].to_dict()], "metrics": {"implied_asset_value": float(row["implied_asset_value"]), "noi": float(row["noi"]), "cap_rate": float(row["cap_rate"])}, "warnings": []}


def compare_assets(df: pd.DataFrame, asset_ids: list[str]) -> dict:
    subset = df[df["asset_id"].isin(asset_ids)]
    return {"tool_name": "compare_assets", "inputs": {"asset_ids": asset_ids}, "summary": "Asset comparison", "rows": subset[["asset_id", "name", "submarket", "sqft", "noi", "rent_reversion_pct", "lease_risk_score_rule"]].to_dict("records"), "metrics": {"asset_count": int(len(subset))}, "warnings": [] if len(subset) == len(asset_ids) else ["Some requested assets were not found"]}
```

- [ ] **Step 4: Run the analytics-tool tests**

Run: `pytest tests/test_portfolio_tools.py -v`

Expected: PASS

- [ ] **Step 5: Commit the tool layer**

```bash
git add src/analytics/portfolio_tools.py tests/test_portfolio_tools.py
git commit -m "feat: add grounded portfolio analytics tools"
```

---

### Task 6: Add The Agent Schema And Tool-Orchestrating Runner

**Files:**
- Create: `src/agent/schemas.py`
- Create: `src/agent/agent_runner.py`
- Test: `tests/test_agent_runner.py`

- [ ] **Step 1: Write the failing agent tests**

```python
from src.agent.agent_runner import route_demo_query


def test_route_demo_query_detects_lease_risk():
    route = route_demo_query("Which assets have the most near-term lease risk?")
    assert route["tool_name"] == "rank_lease_risk"


def test_route_demo_query_detects_submarket_summary():
    route = route_demo_query("Summarize the South Bay submarket.")
    assert route["tool_name"] == "summarize_submarket"
    assert route["arguments"]["submarket"] == "South Bay"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_agent_runner.py -v`

Expected: FAIL with missing agent module.

- [ ] **Step 3: Add the response schemas**

```python
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    tool_name: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    summary: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class AgentAnswer(BaseModel):
    question: str
    intent: str
    data_scope: str
    computed_metrics: dict[str, Any] = Field(default_factory=dict)
    model_output: dict[str, Any] = Field(default_factory=dict)
    explanations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    final_answer: str
```

- [ ] **Step 4: Implement the agent runner with a deterministic router first**

```python
from __future__ import annotations

import json
import os

from openai import OpenAI

from src.agent.schemas import AgentAnswer, ToolResult
from src.analytics.portfolio_tools import (
    compare_assets,
    compute_implied_value,
    load_portfolio_dataset,
    rank_lease_risk,
    rank_rent_reversion,
    summarize_submarket,
)


def route_demo_query(question: str) -> dict:
    lowered = question.lower()
    if "lease risk" in lowered:
        return {"tool_name": "rank_lease_risk", "arguments": {"top_k": 5}, "intent": "rank_lease_risk"}
    if "rent reversion" in lowered:
        return {"tool_name": "rank_rent_reversion", "arguments": {"by": "pct", "top_k": 5}, "intent": "rank_rent_reversion"}
    if "implied value" in lowered:
        asset_id = question.strip().split()[-1].replace("?", "").upper()
        return {"tool_name": "compute_implied_value", "arguments": {"asset_id": asset_id}, "intent": "compute_implied_value"}
    if "summarize" in lowered and "south bay" in lowered:
        return {"tool_name": "summarize_submarket", "arguments": {"submarket": "South Bay"}, "intent": "summarize_submarket"}
    return {"tool_name": "rank_lease_risk", "arguments": {"top_k": 5}, "intent": "fallback"}


def _dispatch_tool(df, route: dict) -> ToolResult:
    tool_name = route["tool_name"]
    args = route["arguments"]
    if tool_name == "rank_lease_risk":
        return ToolResult(**rank_lease_risk(df, **args))
    if tool_name == "rank_rent_reversion":
        return ToolResult(**rank_rent_reversion(df, **args))
    if tool_name == "compute_implied_value":
        return ToolResult(**compute_implied_value(df, **args))
    if tool_name == "summarize_submarket":
        return ToolResult(**summarize_submarket(df, **args))
    if tool_name == "compare_assets":
        return ToolResult(**compare_assets(df, **args))
    raise ValueError(f"Unsupported tool: {tool_name}")


def _build_context(question: str, route: dict, result: ToolResult) -> dict:
    return {
        "question": question,
        "intent": route["intent"],
        "data_scope": "uploaded portfolio",
        "computed_metrics": result.metrics,
        "model_output": {"rows": result.rows},
        "explanations": [result.summary],
        "warnings": result.warnings,
    }


def _render_answer_with_llm(context: dict) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "OpenAI API key not configured. Returning structured analytics only. "
            f"Intent: {context['intent']}. Metrics: {json.dumps(context['computed_metrics'])}"
        )
    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "system",
                "content": "You are a real-estate analytics assistant. Answer with a conclusion, supporting numbers, calculation framing, and any warnings.",
            },
            {"role": "user", "content": json.dumps(context)},
        ],
    )
    return response.output_text


def run_agent(question: str, file_path: str) -> AgentAnswer:
    df = load_portfolio_dataset(file_path)
    route = route_demo_query(question)
    result = _dispatch_tool(df, route)
    context = _build_context(question, route, result)
    final_answer = _render_answer_with_llm(context)
    return AgentAnswer(**context, final_answer=final_answer)
```

- [ ] **Step 5: Run the agent tests**

Run: `pytest tests/test_agent_runner.py -v`

Expected: PASS

- [ ] **Step 6: Commit the agent runner**

```bash
git add src/agent/schemas.py src/agent/agent_runner.py tests/test_agent_runner.py
git commit -m "feat: add tool-backed industrial portfolio agent runner"
```

---

### Task 7: Build The Demo UI Entry Page In Streamlit

**Files:**
- Create: `src/app/streamlit_app.py`

- [ ] **Step 1: Create the Streamlit page shell**

```python
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st

from src.agent.agent_runner import run_agent
from src.features.engineer_features import add_engineered_features

st.set_page_config(page_title="Industrial Portfolio AI Agent", page_icon="🏭", layout="wide")

st.title("Industrial Portfolio AI Agent MVP")
st.caption("Upload an industrial portfolio Excel file, run real calculations, and ask grounded questions.")

uploaded_file = st.file_uploader("Upload portfolio Excel", type=["xlsx", "csv"])
default_questions = [
    "Which assets have the most near-term lease risk?",
    "Where is our biggest rent reversion upside?",
    "Summarize the South Bay submarket.",
    "What is the implied value of IND-0003?",
]
question = st.selectbox("Choose a sample question", default_questions)
custom_question = st.text_input("Or enter your own question", value=question)

if uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix or ".xlsx"
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    if suffix.lower() == ".xlsx":
        raw_df = pd.read_excel(temp_path)
    else:
        raw_df = pd.read_csv(temp_path)

    enriched_df = add_engineered_features(raw_df)
    processed_path = "data/processed/uploaded_portfolio_features.csv"
    enriched_df.to_csv(processed_path, index=False)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Preview")
        st.dataframe(enriched_df.head(15), use_container_width=True)
    with col2:
        st.subheader("Portfolio Snapshot")
        st.metric("Assets", len(enriched_df))
        st.metric("Total NOI", f"${enriched_df['noi'].sum():,.0f}")
        st.metric("Avg Vacancy", f"{enriched_df['vacancy_rate'].mean():.1%}")

    if st.button("Run Agent", type="primary"):
        answer = run_agent(custom_question, processed_path)
        st.subheader("Agent Answer")
        st.write(answer.final_answer)
        st.subheader("Structured Context")
        st.json(answer.model_dump())
else:
    st.info("Upload a portfolio file to begin the demo.")
```

- [ ] **Step 2: Launch the app and verify the UI**

Run: `streamlit run src/app/streamlit_app.py`

Expected: A local page opens with file upload, sample question selector, custom question input, preview table, KPI cards, and an agent answer section.

- [ ] **Step 3: Commit the demo entrypoint**

```bash
git add src/app/streamlit_app.py
git commit -m "feat: add streamlit demo page for portfolio agent"
```

---

### Task 8: Add End-To-End Verification And Demo Readiness Checks

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a demo verification checklist to the README**

```md
## Demo Verification

Run the following in order:
1. `pytest -q`
2. `python -m src.data.generate_portfolio`
3. `python -m src.features.engineer_features`
4. `python -m src.models.train_risk_model`
5. `streamlit run src/app/streamlit_app.py`

### Demo acceptance criteria

- The generated raw Excel has 1,000 rows
- The processed dataset contains engineered fields including `rent_reversion_pct` and `implied_asset_value`
- The model training step writes metrics and coefficients to `artifacts/`
- The Streamlit page accepts an uploaded file and returns a grounded answer
- Every answer includes a conclusion, supporting numbers, and any relevant warnings
```

- [ ] **Step 2: Run the full test suite**

Run: `pytest -q`

Expected: all tests pass

- [ ] **Step 3: Run the full pipeline manually**

Run: `python -m src.data.generate_portfolio`

Expected: raw Excel file saved

Run: `python -m src.features.engineer_features`

Expected: processed CSV saved

Run: `python -m src.models.train_risk_model`

Expected: model and metrics artifacts saved

Run: `streamlit run src/app/streamlit_app.py`

Expected: demo page renders and can answer at least the four target questions

- [ ] **Step 4: Commit the final MVP wiring**

```bash
git add README.md
git commit -m "docs: add mvp verification and demo checklist"
```

---

## Delivery Notes

- This MVP intentionally uses a rule-derived pseudo-label (`high_lease_risk`) so the model can be explained in an interview and replaced later with real labels.
- The agent should never calculate metrics directly from raw prompt text. It should call analytics tools and pass structured results into the LLM.
- Streamlit is the recommended demo UI because it minimizes frontend overhead while still giving you a clean upload-and-ask workflow.
- If time remains after the MVP is working, add `compare_assets()` routing and a chart panel for top rent-reversion opportunities.

## Scope Guardrails

- Do not build a multi-user auth system.
- Do not build a production database in the MVP.
- Do not overfit the model stack before the baseline is measured.
- Do not let the page call the LLM before engineered features and tool outputs are prepared.

## Execution Order

1. Task 1: Bootstrap
2. Task 2: Data generation
3. Task 3: Feature engineering
4. Task 4: Model training
5. Task 5: Analytics tools
6. Task 6: Agent runner
7. Task 7: Streamlit page
8. Task 8: End-to-end verification
