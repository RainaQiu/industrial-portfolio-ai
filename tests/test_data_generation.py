from pathlib import Path

import pandas as pd

from src.data.generate_portfolio import generate_portfolio, save_portfolio_excel


def test_generate_portfolio_returns_expected_shape():
    df = generate_portfolio(n_rows=20, seed=42)
    assert len(df) == 20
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
    df = generate_portfolio(n_rows=25, seed=42)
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
