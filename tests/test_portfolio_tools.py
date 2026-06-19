from __future__ import annotations

from src.analytics.portfolio_tools import (
    compare_assets,
    get_implied_value,
    rank_lease_risk,
    rank_rent_reversion,
    summarize_submarket,
)


def test_portfolio_tools_return_structured_json(sample_portfolio):
    risk = rank_lease_risk(sample_portfolio, top_k=3)
    reversion = rank_rent_reversion(sample_portfolio, top_k=2)
    submarket = summarize_submarket(sample_portfolio, "South Bay")
    value = get_implied_value(sample_portfolio, "IND-0001")
    comparison = compare_assets(sample_portfolio, ["IND-0001", "IND-0002"])

    assert risk["tool_name"] == "rank_lease_risk"
    assert len(risk["rows"]) == 3
    assert reversion["tool_name"] == "rank_rent_reversion"
    assert submarket["metrics"]["asset_count"] >= 1
    assert value["metrics"]["asset_id"] == "IND-0001"
    assert comparison["metrics"]["asset_count"] == 2


def test_compare_assets_returns_warning_for_empty_request(sample_portfolio):
    comparison = compare_assets(sample_portfolio, [])

    assert comparison["tool_name"] == "compare_assets"
    assert comparison["rows"] == []
    assert comparison["warnings"]
