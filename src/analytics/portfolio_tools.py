from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.features.engineer_features import add_engineered_features


CORE_RESULT_KEYS = ("tool_name", "inputs", "summary", "rows", "metrics", "warnings")


def load_portfolio(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        path = Path(data)
        df = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)

    if {"rent_reversion_pct", "implied_asset_value", "lease_risk_score_rule"}.issubset(df.columns):
        return df
    return add_engineered_features(df)


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _records(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    available = [column for column in columns if column in df.columns]
    records = df[available].to_dict("records")
    return [{key: _json_value(value) for key, value in row.items()} for row in records]


def _result(
    tool_name: str,
    inputs: dict[str, Any],
    summary: str,
    rows: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "tool_name": tool_name,
        "inputs": inputs,
        "summary": summary,
        "rows": rows or [],
        "metrics": metrics or {},
        "warnings": warnings or [],
    }


def rank_lease_risk(data: pd.DataFrame | str | Path, top_k: int = 5) -> dict[str, Any]:
    df = load_portfolio(data)
    scored = df.copy()
    if "lease_risk_score_rule" not in scored.columns:
        scored = add_engineered_features(scored)
    top_k = max(1, int(top_k))

    rows = _records(
        scored.sort_values(
            ["lease_risk_score_rule", "vacancy_rate"],
            ascending=[False, False],
        ).head(top_k),
        [
            "asset_id",
            "name",
            "submarket",
            "wale",
            "vacancy_rate",
            "lease_risk_score_rule",
            "risk_flag",
        ],
    )
    return _result(
        "rank_lease_risk",
        {"top_k": top_k},
        f"Top {len(rows)} assets ranked by deterministic lease risk score.",
        rows,
        {"returned_count": len(rows)},
    )


def rank_rent_reversion(
    data: pd.DataFrame | str | Path,
    top_k: int = 5,
    by: str = "annual_rent_upside",
) -> dict[str, Any]:
    df = load_portfolio(data)
    top_k = max(1, int(top_k))
    sort_column = "rent_reversion_pct" if by in {"pct", "percent", "percentage"} else "annual_rent_upside"
    rows = _records(
        df.sort_values(sort_column, ascending=False).head(top_k),
        [
            "asset_id",
            "name",
            "submarket",
            "rent_psf",
            "market_rent_psf",
            "rent_reversion_pct",
            "annual_rent_upside",
        ],
    )
    return _result(
        "rank_rent_reversion",
        {"top_k": top_k, "by": sort_column},
        f"Top {len(rows)} rent reversion opportunities ranked by {sort_column}.",
        rows,
        {"returned_count": len(rows)},
    )


def summarize_submarket(data: pd.DataFrame | str | Path, submarket: str) -> dict[str, Any]:
    df = load_portfolio(data)
    subset = df[df["submarket"].astype(str).str.lower() == submarket.lower()]
    if subset.empty:
        return _result(
            "summarize_submarket",
            {"submarket": submarket},
            f"No assets found for submarket '{submarket}'.",
            warnings=[f"Submarket '{submarket}' was not found."],
        )

    metrics = {
        "submarket": submarket,
        "asset_count": int(len(subset)),
        "total_sqft": int(subset["sqft"].sum()),
        "total_noi": round(float(subset["noi"].sum()), 2),
        "avg_vacancy_rate": round(float(subset["vacancy_rate"].mean()), 4),
        "avg_wale": round(float(subset["wale"].mean()), 2),
        "avg_rent_reversion_pct": round(float(subset["rent_reversion_pct"].mean()), 4),
        "total_implied_asset_value": round(float(subset["implied_asset_value"].sum()), 2),
    }
    return _result(
        "summarize_submarket",
        {"submarket": submarket},
        f"{submarket} contains {metrics['asset_count']} assets in the loaded portfolio.",
        _records(subset.head(5), ["asset_id", "name", "sqft", "noi", "vacancy_rate", "wale"]),
        metrics,
    )


def get_implied_value(data: pd.DataFrame | str | Path, asset_id: str) -> dict[str, Any]:
    df = load_portfolio(data)
    asset_id = asset_id.upper()
    subset = df[df["asset_id"].astype(str).str.upper() == asset_id]
    if subset.empty:
        return _result(
            "get_implied_value",
            {"asset_id": asset_id},
            f"Asset '{asset_id}' was not found.",
            warnings=[f"Asset '{asset_id}' was not found."],
        )

    row = subset.iloc[0]
    metrics = {
        "asset_id": asset_id,
        "noi": round(float(row["noi"]), 2),
        "cap_rate": round(float(row["cap_rate"]), 4),
        "implied_asset_value": round(float(row["implied_asset_value"]), 2),
        "value_per_sqft": round(float(row["value_per_sqft"]), 2),
    }
    return _result(
        "get_implied_value",
        {"asset_id": asset_id},
        f"{asset_id} implied value equals NOI divided by cap rate.",
        _records(subset, ["asset_id", "name", "submarket", "sqft"]),
        metrics,
    )


def compare_assets(data: pd.DataFrame | str | Path, asset_ids: list[str]) -> dict[str, Any]:
    df = load_portfolio(data)
    normalized = [asset_id.upper() for asset_id in asset_ids if str(asset_id).strip()]
    if not normalized:
        return _result(
            "compare_assets",
            {"asset_ids": []},
            "No asset IDs were provided for comparison.",
            metrics={"asset_count": 0, "missing_count": 0},
            warnings=["Provide at least one asset ID such as IND-0001."],
        )
    subset = df[df["asset_id"].astype(str).str.upper().isin(normalized)]
    found = set(subset["asset_id"].astype(str).str.upper())
    missing = [asset_id for asset_id in normalized if asset_id not in found]
    rows = _records(
        subset,
        [
            "asset_id",
            "name",
            "submarket",
            "sqft",
            "noi",
            "cap_rate",
            "implied_asset_value",
            "rent_reversion_pct",
            "lease_risk_score_rule",
        ],
    )
    return _result(
        "compare_assets",
        {"asset_ids": normalized},
        f"Compared {len(rows)} requested assets.",
        rows,
        {"asset_count": len(rows), "missing_count": len(missing)},
        [f"Missing assets: {', '.join(missing)}"] if missing else [],
    )
