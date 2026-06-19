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
