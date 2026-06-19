from __future__ import annotations

from src.agent.agent_runner import run_agent, route_query


def test_route_query_detects_target_tools():
    assert route_query("Which assets have the most near-term lease risk?")["tool_name"] == "rank_lease_risk"
    assert route_query("Where is our biggest rent reversion upside?")["tool_name"] == "rank_rent_reversion"
    assert route_query("Summarize the South Bay submarket.")["tool_name"] == "summarize_submarket"
    assert route_query("What is the implied value of IND-0001?")["tool_name"] == "get_implied_value"
    assert route_query("Compare IND-0001 and IND-0002")["tool_name"] == "compare_assets"


def test_run_agent_returns_grounded_json_answer(sample_portfolio):
    answer = run_agent("What is the implied value of IND-0001?", sample_portfolio)

    assert answer["intent"] == "valuation"
    assert answer["tool_result"]["tool_name"] == "get_implied_value"
    assert answer["tool_result"]["metrics"]["implied_asset_value"] > 0
    assert "IND-0001" in answer["answer"]


def test_compare_route_handles_missing_ids_without_training(sample_portfolio):
    answer = run_agent("Compare the two best assets", sample_portfolio)

    assert answer["intent"] == "asset_comparison"
    assert answer["tool_result"]["tool_name"] == "compare_assets"
    assert answer["tool_result"]["warnings"]
