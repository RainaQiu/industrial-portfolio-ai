from __future__ import annotations

import pytest

from src.agent.result_explanation import (
    DEEPSEEK_MAX_TOKENS,
    ExplanationUnavailable,
    explain_tool_result,
)


LEASE_RESULT = {
    "tool_name": "rank_lease_risk",
    "inputs": {"top_k": 5},
    "summary": "Top 5 assets ranked by deterministic lease risk score.",
    "rows": [
        {
            "asset_id": "IND-0205",
            "name": "South Bay Industrial Asset 0205",
            "submarket": "South Bay",
            "wale": 0.4,
            "vacancy_rate": 0.35,
            "lease_risk_score_rule": 1.0,
            "risk_flag": 1,
        }
    ],
    "metrics": {"returned_count": 5},
    "warnings": [],
}


def test_deepseek_token_budget_leaves_room_for_reasoning_and_json():
    assert DEEPSEEK_MAX_TOKENS >= 4096


def test_missing_llm_explanation_is_not_replaced_with_a_template():
    with pytest.raises(ExplanationUnavailable):
        explain_tool_result(
            "Which assets have the highest lease risk?",
            "lease_risk",
            LEASE_RESULT,
            llm_generator=lambda _question, _result: None,
        )


def test_llm_can_improve_language_without_replacing_grounded_facts():
    def fake_generator(_question, _result):
        return {
            "headline": "Immediate leasing attention needed",
            "why_it_matters": "Short lease coverage and vacant space can weaken near-term income.",
            "recommended_action": "Review upcoming expirations and the leasing plan first.",
        }

    explanation = explain_tool_result(
        "Which assets have the highest lease risk?",
        "lease_risk",
        LEASE_RESULT,
        llm_generator=fake_generator,
    )

    assert explanation["source"] == "deepseek"
    assert explanation["headline"] == "Immediate leasing attention needed"
    assert "IND-0205" in explanation["fact"]


def test_llm_output_with_new_numbers_is_rejected():
    with pytest.raises(ExplanationUnavailable):
        explain_tool_result(
            "Which assets have the highest lease risk?",
            "lease_risk",
            LEASE_RESULT,
            llm_generator=lambda _question, _result: {
                "headline": "Risk increased by 99 percent",
                "why_it_matters": "Income may weaken.",
                "recommended_action": "Review the leasing plan.",
            },
        )
