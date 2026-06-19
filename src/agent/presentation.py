from __future__ import annotations

from typing import Any


def safe_markdown(text: str) -> str:
    return text.replace("$", "\\$")


def format_lease_term(years: float | int | None) -> str:
    if years is None:
        return "n/a"
    value = float(years)
    if value < 1:
        months = max(1, round(value * 12))
        return f"{months} month{'s' if months != 1 else ''}"
    return f"{value:.1f} years"


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def _money(value: Any, decimals: int = 0) -> str:
    return "n/a" if value is None else f"${float(value):,.{decimals}f}"


def _integer(value: Any) -> str:
    return "n/a" if value is None else f"{int(value):,}"


def _attention_level(row: dict[str, Any]) -> str:
    score = float(row.get("lease_risk_score_rule") or 0)
    if row.get("risk_flag") == 1 or score >= 0.75:
        return "Immediate"
    if score >= 0.5:
        return "Watch"
    return "Monitor"


def format_result_rows(tool_name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for row in rows:
        common = {
            "Asset": row.get("asset_id", "n/a"),
            "Property": row.get("name", "n/a"),
            "Market": row.get("submarket", "n/a"),
        }
        if tool_name == "rank_lease_risk":
            formatted.append(
                {
                    **common,
                    "Lease term remaining": format_lease_term(row.get("wale")),
                    "Vacant space": _percent(row.get("vacancy_rate")),
                    "Attention level": _attention_level(row),
                }
            )
        elif tool_name == "rank_rent_reversion":
            formatted.append(
                {
                    **common,
                    "Current rent / sqft": _money(row.get("rent_psf"), 2),
                    "Market rent / sqft": _money(row.get("market_rent_psf"), 2),
                    "Rent upside": _percent(row.get("rent_reversion_pct")),
                    "Annual income opportunity": _money(row.get("annual_rent_upside")),
                }
            )
        elif tool_name == "summarize_submarket":
            formatted.append(
                {
                    **common,
                    "Building size": _integer(row.get("sqft")),
                    "Annual NOI": _money(row.get("noi")),
                    "Vacant space": _percent(row.get("vacancy_rate")),
                    "Lease term remaining": format_lease_term(row.get("wale")),
                }
            )
        elif tool_name == "get_implied_value":
            formatted.append({**common, "Building size": _integer(row.get("sqft"))})
        elif tool_name == "compare_assets":
            formatted.append(
                {
                    **common,
                    "Building size": _integer(row.get("sqft")),
                    "Annual NOI": _money(row.get("noi")),
                    "Cap rate": _percent(row.get("cap_rate")),
                    "Estimated value": _money(row.get("implied_asset_value")),
                    "Rent upside": _percent(row.get("rent_reversion_pct")),
                    "Lease attention": _attention_level(row),
                }
            )
        else:
            formatted.append(common)
    return formatted

