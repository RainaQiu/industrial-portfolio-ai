from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.analytics.portfolio_tools import (
    compare_assets,
    get_implied_value,
    load_portfolio,
    rank_lease_risk,
    rank_rent_reversion,
    summarize_submarket,
)


SUBMARKETS = [
    "South Bay",
    "Inland Empire",
    "Los Angeles",
    "Orange County",
    "San Gabriel Valley",
]


def _extract_asset_ids(question: str) -> list[str]:
    seen: set[str] = set()
    asset_ids: list[str] = []
    for match in re.findall(r"\bIND-\d{4}\b", question, flags=re.IGNORECASE):
        asset_id = match.upper()
        if asset_id not in seen:
            seen.add(asset_id)
            asset_ids.append(asset_id)
    return asset_ids


def _extract_submarket(question: str) -> str:
    lowered = question.lower()
    for submarket in SUBMARKETS:
        if submarket.lower() in lowered:
            return submarket
    return "South Bay"


def route_query(question: str) -> dict[str, Any]:
    lowered = question.lower()
    asset_ids = _extract_asset_ids(question)

    if any(term in lowered for term in ["compare", "versus", " vs ", " vs. ", "against"]):
        return {
            "intent": "asset_comparison",
            "tool_name": "compare_assets",
            "arguments": {"asset_ids": asset_ids[:2]},
        }
    if any(term in lowered for term in ["implied value", "valuation", "value of", "worth"]):
        return {
            "intent": "valuation",
            "tool_name": "get_implied_value",
            "arguments": {"asset_id": asset_ids[0] if asset_ids else "IND-0001"},
        }
    if "rent reversion" in lowered or "upside" in lowered or "mark to market" in lowered:
        return {
            "intent": "rent_reversion",
            "tool_name": "rank_rent_reversion",
            "arguments": {"top_k": 5, "by": "annual_rent_upside"},
        }
    if "submarket" in lowered or "summarize" in lowered or "summary" in lowered:
        return {
            "intent": "submarket_summary",
            "tool_name": "summarize_submarket",
            "arguments": {"submarket": _extract_submarket(question)},
        }
    return {
        "intent": "lease_risk",
        "tool_name": "rank_lease_risk",
        "arguments": {"top_k": 5},
    }


def _dispatch(data: pd.DataFrame | str | Path, route: dict[str, Any]) -> dict[str, Any]:
    tool_name = route["tool_name"]
    arguments = route["arguments"]
    if tool_name == "rank_lease_risk":
        return rank_lease_risk(data, **arguments)
    if tool_name == "rank_rent_reversion":
        return rank_rent_reversion(data, **arguments)
    if tool_name == "summarize_submarket":
        return summarize_submarket(data, **arguments)
    if tool_name == "get_implied_value":
        return get_implied_value(data, **arguments)
    if tool_name == "compare_assets":
        return compare_assets(data, **arguments)
    raise ValueError(f"Unsupported tool: {tool_name}")


def _format_money(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):,.0f}"


def _render_grounded_answer(question: str, route: dict[str, Any], tool_result: dict[str, Any]) -> str:
    metrics = tool_result.get("metrics", {})
    rows = tool_result.get("rows", [])
    warnings = tool_result.get("warnings", [])
    if warnings and not rows and not metrics.get("asset_count"):
        return f"Unable to complete the request: {warnings[0]}"
    if tool_result["tool_name"] == "get_implied_value" and metrics:
        return (
            f"For {metrics['asset_id']}, implied value is "
            f"{_format_money(metrics['implied_asset_value'])}, based on NOI of "
            f"{_format_money(metrics['noi'])} divided by a {metrics['cap_rate']:.2%} cap rate."
        )
    if tool_result["tool_name"] == "summarize_submarket" and metrics:
        return (
            f"{metrics['submarket']} has {metrics['asset_count']} assets, "
            f"{metrics['total_sqft']:,} sqft, avg vacancy of {metrics['avg_vacancy_rate']:.1%}, "
            f"avg WALE of {metrics['avg_wale']:.2f}, and total implied value of "
            f"{_format_money(metrics['total_implied_asset_value'])}."
        )
    if rows:
        top = rows[0]
        label = top.get("asset_id", "top asset")
        if tool_result["tool_name"] == "rank_rent_reversion":
            return (
                f"The largest rent reversion opportunity is {label} with "
                f"{top.get('rent_reversion_pct', 0):.1%} reversion and "
                f"{_format_money(top.get('annual_rent_upside'))} annual upside."
            )
        if tool_result["tool_name"] == "compare_assets":
            return f"Compared {metrics['asset_count']} assets. Results are in the structured rows."
        return (
            f"The highest lease-risk asset is {label} with risk score "
            f"{top.get('lease_risk_score_rule', 0):.4f}, WALE {top.get('wale')}, "
            f"and vacancy {top.get('vacancy_rate', 0):.1%}."
        )
    return f"No grounded result found for: {question}"


def run_agent(question: str, data: pd.DataFrame | str | Path = "data/processed/portfolio_features.csv") -> dict[str, Any]:
    portfolio = load_portfolio(data)
    route = route_query(question)
    tool_result = _dispatch(portfolio, route)
    return {
        "question": question,
        "intent": route["intent"],
        "route": route,
        "tool_result": tool_result,
        "answer": _render_grounded_answer(question, route, tool_result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the industrial portfolio MVP agent.")
    parser.add_argument("question", help="Natural-language portfolio question.")
    parser.add_argument(
        "--data",
        default="data/processed/portfolio_features.csv",
        help="CSV or XLSX portfolio file. Defaults to processed sample data.",
    )
    args = parser.parse_args()
    print(json.dumps(run_agent(args.question, args.data), indent=2))


if __name__ == "__main__":
    main()
