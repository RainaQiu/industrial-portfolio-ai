from __future__ import annotations

import json

from src.agent.conversation import process_message


def _business_explainer(_question, _result):
    return {
        "headline": "Portfolio attention required",
        "why_it_matters": "The result may affect near-term property income.",
        "recommended_action": "Review the supporting asset assumptions with the portfolio team.",
    }


def test_valuation_request_asks_for_missing_asset_id(sample_portfolio):
    response = process_message("What is the implied value?", sample_portfolio)

    assert response["status"] == "needs_clarification"
    assert response["parse"]["intent"] == "valuation"
    assert response["parse"]["missing_fields"] == ["asset_id"]
    assert "asset ID" in response["answer"]
    assert "tool_result" not in response


def test_follow_up_completes_pending_valuation(sample_portfolio):
    first = process_message("What is the implied value?", sample_portfolio)
    second = process_message(
        "IND-0001",
        sample_portfolio,
        pending=first["pending"],
        llm_explainer=_business_explainer,
    )

    assert second["status"] == "complete"
    assert second["parse"]["tool_name"] == "get_implied_value"
    assert second["tool_result"]["metrics"]["asset_id"] == "IND-0001"
    assert "$" in second["answer"]


def test_comparison_collects_two_asset_ids_across_turns(sample_portfolio):
    first = process_message("Compare IND-0001", sample_portfolio)
    second = process_message(
        "with IND-0002",
        sample_portfolio,
        pending=first["pending"],
        llm_explainer=_business_explainer,
    )

    assert first["parse"]["missing_fields"] == ["asset_ids"]
    assert second["status"] == "complete"
    assert second["tool_result"]["metrics"]["asset_count"] == 2


def test_unknown_request_degrades_to_clarification_without_llm(sample_portfolio, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = process_message("Help me understand my portfolio", sample_portfolio)

    assert response["status"] == "needs_clarification"
    assert response["parse"]["intent"] is None
    assert "lease risk" in response["answer"]


def test_malformed_llm_output_degrades_to_clarification(sample_portfolio):
    response = process_message(
        "Tell me something useful",
        sample_portfolio,
        llm_parser=lambda _message: {"tool_name": "delete_everything"},
    )

    assert response["status"] == "needs_clarification"
    assert "lease risk" in response["answer"]


def test_llm_fallback_can_select_a_tool_but_not_supply_an_answer(sample_portfolio):
    def fake_llm_parser(_message: str):
        return {
            "intent": "valuation",
            "tool_name": "get_implied_value",
            "arguments": {"asset_id": "IND-0002"},
            "missing_fields": [],
            "confidence": 0.72,
            "answer": "Invented value: $1",
        }

    response = process_message(
        "How much is the second property worth?",
        sample_portfolio,
        llm_parser=fake_llm_parser,
        llm_explainer=_business_explainer,
    )

    assert response["status"] == "complete"
    assert response["tool_result"]["metrics"]["asset_id"] == "IND-0002"
    assert response["answer"] != "Invented value: $1"
    json.dumps(response)


def test_all_rule_based_intents_return_json_serializable_results(sample_portfolio):
    questions = [
        "Show the top 3 lease risks",
        "Where is our biggest rent reversion upside?",
        "Summarize the South Bay submarket",
        "What is the implied value of IND-0001?",
        "Compare IND-0001 and IND-0002",
    ]

    responses = [
        process_message(question, sample_portfolio, llm_explainer=_business_explainer)
        for question in questions
    ]

    assert all(response["status"] == "complete" for response in responses)
    assert responses[0]["parse"]["arguments"]["top_k"] == 3
    for response in responses:
        json.dumps(response)


def test_completed_answer_explains_business_impact(sample_portfolio):
    response = process_message(
        "Which assets have the highest lease risk?",
        sample_portfolio,
        llm_explainer=_business_explainer,
    )

    assert response["status"] == "complete"
    assert "Why this matters" in response["answer"]
    assert "Suggested next step" in response["answer"]
    assert "risk score" not in response["answer"].lower()


def test_completed_analysis_reports_when_ai_service_is_unavailable(sample_portfolio):
    response = process_message(
        "Which assets have the highest lease risk?",
        sample_portfolio,
        llm_explainer=lambda _question, _result: None,
    )

    assert response["status"] == "ai_unavailable"
    assert response["tool_result"]["tool_name"] == "rank_lease_risk"
    assert "AI explanation service is temporarily unavailable" in response["answer"]
