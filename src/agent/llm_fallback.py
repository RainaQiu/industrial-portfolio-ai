from __future__ import annotations

import json
import os
from typing import Any


ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": [
                "lease_risk",
                "rent_reversion",
                "submarket_summary",
                "valuation",
                "asset_comparison",
            ],
        },
        "tool_name": {
            "type": "string",
            "enum": [
                "rank_lease_risk",
                "rank_rent_reversion",
                "summarize_submarket",
                "get_implied_value",
                "compare_assets",
            ],
        },
        "arguments": {"type": "object", "additionalProperties": True},
        "missing_fields": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["intent", "tool_name", "arguments", "missing_fields", "confidence"],
    "additionalProperties": False,
}


def parse_with_openai(message: str, api_key: str | None = None) -> dict[str, Any] | None:
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        response = client.responses.create(
            model=os.getenv("OPENAI_ROUTER_MODEL", "gpt-4.1-mini"),
            input=[
                {
                    "role": "system",
                    "content": (
                        "Classify an industrial real-estate portfolio question. "
                        "Only select a tool and extract arguments. Never calculate, "
                        "estimate, or answer the user's question."
                    ),
                },
                {"role": "user", "content": message},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "portfolio_route",
                    "schema": ROUTE_SCHEMA,
                    "strict": True,
                }
            },
        )
        return json.loads(response.output_text)
    except Exception:
        return None

