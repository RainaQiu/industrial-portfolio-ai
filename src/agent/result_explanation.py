from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

from src.agent.presentation import format_lease_term


LLMGenerator = Callable[[str, dict[str, Any]], Optional[dict[str, Any]]]
REQUIRED_LLM_FIELDS = ("headline", "why_it_matters", "recommended_action")
DEEPSEEK_MAX_TOKENS = 4096


class ExplanationUnavailable(RuntimeError):
    pass


def _money(value: Any) -> str:
    return f"${float(value):,.0f}"


def _grounded_fact(intent: str, result: dict[str, Any]) -> str:
    rows = result.get("rows", [])
    metrics = result.get("metrics", {})

    if intent == "lease_risk" and rows:
        top = rows[0]
        return (
            f"{top['asset_id']} has about {format_lease_term(top.get('wale'))} remaining on its leases, "
            f"and {float(top.get('vacancy_rate', 0)):.0%} of its space is vacant."
        )
    if intent == "rent_reversion" and rows:
        top = rows[0]
        return (
            f"{top['asset_id']} is {float(top.get('rent_reversion_pct', 0)):.1%} below market rent, "
            f"representing about {_money(top.get('annual_rent_upside', 0))} in potential annual income."
        )
    if intent == "submarket_summary" and metrics:
        return (
            f"The portfolio contains {metrics['asset_count']} assets in {metrics['submarket']} with "
            f"{metrics['avg_vacancy_rate']:.1%} average vacancy and {metrics['avg_wale']:.1f} years of lease term remaining."
        )
    if intent == "valuation" and metrics:
        return (
            f"The estimated value of {metrics['asset_id']} is {_money(metrics['implied_asset_value'])}, based on "
            f"{_money(metrics['noi'])} of annual NOI and a {metrics['cap_rate']:.2%} cap rate."
        )
    if intent == "asset_comparison" and rows:
        return f"The analysis compared {len(rows)} requested assets across income, value, rent upside, and lease risk."
    return result.get("summary", "The requested portfolio analysis is complete.")


def generate_with_deepseek(
    question: str,
    result: dict[str, Any],
    api_key: str | None = None,
) -> dict[str, Any] | None:
    key = api_key or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
        response = client.chat.completions.create(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You explain industrial real-estate analytics to a non-technical business user. "
                        "Return JSON with headline, why_it_matters, and recommended_action. "
                        "Use plain English. Do not include digits, percentages, currency, asset IDs, "
                        "scores, abbreviations, or facts not present in the supplied tool result."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({"question": question, "tool_result": result}),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=DEEPSEEK_MAX_TOKENS,
        )
        return json.loads(response.choices[0].message.content or "{}")
    except Exception:
        return None


def _sanitize_llm_explanation(candidate: Any) -> dict[str, str] | None:
    if not isinstance(candidate, dict):
        return None
    cleaned: dict[str, str] = {}
    for field in REQUIRED_LLM_FIELDS:
        value = candidate.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            return None
        if re.search(r"\d", value):
            return None
        cleaned[field] = value.strip()
    return cleaned


def explain_tool_result(
    question: str,
    intent: str,
    result: dict[str, Any],
    llm_generator: LLMGenerator | None = None,
) -> dict[str, str]:
    generator = llm_generator or generate_with_deepseek
    try:
        candidate = _sanitize_llm_explanation(generator(question, result))
    except Exception:
        candidate = None
    if not candidate:
        raise ExplanationUnavailable("DeepSeek did not return a valid business explanation.")
    return {
        **candidate,
        "fact": _grounded_fact(intent, result),
        "source": "deepseek",
    }


def explanation_to_markdown(explanation: dict[str, str]) -> str:
    return (
        f"**{explanation['headline']}**\n\n"
        f"{explanation['fact']}\n\n"
        f"**Why this matters:** {explanation['why_it_matters']}\n\n"
        f"**Suggested next step:** {explanation['recommended_action']}"
    )
