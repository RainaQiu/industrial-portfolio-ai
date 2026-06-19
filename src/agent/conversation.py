from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

from src.agent.agent_runner import SUBMARKETS
from src.agent.llm_fallback import parse_with_openai
from src.agent.result_explanation import (
    ExplanationUnavailable,
    LLMGenerator,
    explain_tool_result,
    explanation_to_markdown,
)
from src.analytics.portfolio_tools import (
    compare_assets,
    get_implied_value,
    rank_lease_risk,
    rank_rent_reversion,
    summarize_submarket,
)


LLMParser = Callable[[str], Optional[dict[str, Any]]]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "rank_lease_risk": rank_lease_risk,
    "rank_rent_reversion": rank_rent_reversion,
    "summarize_submarket": summarize_submarket,
    "get_implied_value": get_implied_value,
    "compare_assets": compare_assets,
}

INTENT_TO_TOOL = {
    "lease_risk": "rank_lease_risk",
    "rent_reversion": "rank_rent_reversion",
    "submarket_summary": "summarize_submarket",
    "valuation": "get_implied_value",
    "asset_comparison": "compare_assets",
}


def _extract_asset_ids(message: str) -> list[str]:
    return list(dict.fromkeys(match.upper() for match in re.findall(r"\bIND-\d{4}\b", message, re.I)))


def _extract_submarket(message: str) -> str | None:
    lowered = message.lower()
    return next((name for name in SUBMARKETS if name.lower() in lowered), None)


def _extract_top_k(message: str) -> int | None:
    match = re.search(r"\btop\s+(\d{1,2})\b", message, re.I)
    return max(1, min(int(match.group(1)), 25)) if match else None


def _detect_intent(message: str) -> str | None:
    lowered = message.lower()
    if any(term in lowered for term in ["compare", "versus", " vs ", " vs. ", "against"]):
        return "asset_comparison"
    if any(term in lowered for term in ["implied value", "valuation", "value of", "worth"]):
        return "valuation"
    if any(term in lowered for term in ["rent reversion", "upside", "mark to market"]):
        return "rent_reversion"
    if any(term in lowered for term in ["submarket", "market summary", "summarize"]):
        return "submarket_summary"
    if any(term in lowered for term in ["lease risk", "lease expiry", "lease expiration", "highest risk"]):
        return "lease_risk"
    return None


def _arguments_for(intent: str, message: str) -> dict[str, Any]:
    asset_ids = _extract_asset_ids(message)
    if intent == "valuation":
        return {"asset_id": asset_ids[0]} if asset_ids else {}
    if intent == "asset_comparison":
        return {"asset_ids": asset_ids}
    if intent == "submarket_summary":
        submarket = _extract_submarket(message)
        return {"submarket": submarket} if submarket else {}
    if intent == "rent_reversion":
        return {"top_k": _extract_top_k(message) or 5, "by": "annual_rent_upside"}
    return {"top_k": _extract_top_k(message) or 5}


def _merge_arguments(intent: str, current: dict[str, Any], message: str) -> dict[str, Any]:
    merged = dict(current)
    incoming = _arguments_for(intent, message)
    if intent == "asset_comparison":
        merged["asset_ids"] = list(
            dict.fromkeys([*merged.get("asset_ids", []), *incoming.get("asset_ids", [])])
        )
    else:
        merged.update(incoming)
    return merged


def _missing_fields(intent: str, arguments: dict[str, Any]) -> list[str]:
    if intent == "valuation" and not arguments.get("asset_id"):
        return ["asset_id"]
    if intent == "asset_comparison" and len(arguments.get("asset_ids", [])) < 2:
        return ["asset_ids"]
    if intent == "submarket_summary" and not arguments.get("submarket"):
        return ["submarket"]
    return []


def _sanitize_llm_route(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    intent = value.get("intent")
    tool_name = value.get("tool_name")
    if intent not in INTENT_TO_TOOL or INTENT_TO_TOOL[intent] != tool_name:
        return None
    arguments = value.get("arguments") if isinstance(value.get("arguments"), dict) else {}
    return {
        "intent": intent,
        "tool_name": tool_name,
        "arguments": arguments,
        "missing_fields": _missing_fields(intent, arguments),
        "confidence": max(0.0, min(float(value.get("confidence", 0.5)), 1.0)),
    }


def parse_message(
    message: str,
    pending: dict[str, Any] | None = None,
    llm_parser: LLMParser | None = None,
) -> dict[str, Any]:
    if pending and pending.get("intent") in INTENT_TO_TOOL:
        intent = pending["intent"]
        arguments = _merge_arguments(intent, pending.get("arguments", {}), message)
        return {
            "intent": intent,
            "tool_name": INTENT_TO_TOOL[intent],
            "arguments": arguments,
            "missing_fields": _missing_fields(intent, arguments),
            "confidence": 1.0,
        }

    intent = _detect_intent(message)
    if intent:
        arguments = _arguments_for(intent, message)
        rule_route = {
            "intent": intent,
            "tool_name": INTENT_TO_TOOL[intent],
            "arguments": arguments,
            "missing_fields": _missing_fields(intent, arguments),
            "confidence": 0.95,
        }
        if rule_route["missing_fields"]:
            parser = llm_parser or parse_with_openai
            try:
                llm_route = _sanitize_llm_route(parser(message))
            except Exception:
                llm_route = None
            if llm_route and llm_route["intent"] == intent and not llm_route["missing_fields"]:
                return llm_route
        return rule_route

    parser = llm_parser or parse_with_openai
    try:
        llm_route = parser(message)
    except Exception:
        llm_route = None
    return _sanitize_llm_route(llm_route) or {
        "intent": None,
        "tool_name": None,
        "arguments": {},
        "missing_fields": ["intent"],
        "confidence": 0.0,
    }


def _clarification(parse: dict[str, Any]) -> str:
    missing = parse["missing_fields"]
    if "asset_id" in missing:
        return "Which asset ID should I value? For example: IND-0001."
    if "asset_ids" in missing:
        return "Which two asset IDs should I compare? For example: IND-0001 and IND-0002."
    if "submarket" in missing:
        return "Which submarket should I summarize? For example: South Bay or Inland Empire."
    return (
        "I can help with lease risk, rent reversion, submarket summaries, "
        "asset valuation, or asset comparison. Which analysis do you need?"
    )


def process_message(
    message: str,
    data: pd.DataFrame | str | Path = "data/processed/portfolio_features.csv",
    pending: dict[str, Any] | None = None,
    llm_parser: LLMParser | None = None,
    llm_explainer: LLMGenerator | None = None,
) -> dict[str, Any]:
    parsed = parse_message(message, pending=pending, llm_parser=llm_parser)
    if parsed["missing_fields"]:
        return {
            "status": "needs_clarification",
            "question": message,
            "parse": parsed,
            "pending": {
                "intent": parsed["intent"],
                "tool_name": parsed["tool_name"],
                "arguments": parsed["arguments"],
                "missing_fields": parsed["missing_fields"],
            },
            "answer": _clarification(parsed),
        }

    tool = TOOL_REGISTRY[parsed["tool_name"]]
    tool_result = tool(data, **parsed["arguments"])
    try:
        explanation = explain_tool_result(
            message,
            parsed["intent"],
            tool_result,
            llm_generator=llm_explainer,
        )
    except ExplanationUnavailable:
        return {
            "status": "ai_unavailable",
            "question": message,
            "parse": parsed,
            "tool_result": tool_result,
            "answer": "The AI explanation service is temporarily unavailable. Please try again shortly.",
        }
    return {
        "status": "complete",
        "question": message,
        "parse": parsed,
        "tool_result": tool_result,
        "explanation": explanation,
        "answer": explanation_to_markdown(explanation),
    }
