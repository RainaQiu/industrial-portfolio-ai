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
        (enriched["wale"] < 2.0) & (enriched["vacancy_rate"] >= 0.10)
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
    saved_path = run_feature_pipeline()
    print(f"Saved engineered dataset to {saved_path}")
