from src.agent.presentation import format_result_rows, safe_markdown


def test_safe_markdown_preserves_currency_as_plain_text():
    text = "Implied value is $22,331,878 based on NOI of $1,212,621."

    assert safe_markdown(text) == (
        "Implied value is \\$22,331,878 based on NOI of \\$1,212,621."
    )


def test_lease_risk_rows_use_business_labels_and_formats():
    rows = format_result_rows(
        "rank_lease_risk",
        [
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
    )

    assert rows == [
        {
            "Asset": "IND-0205",
            "Property": "South Bay Industrial Asset 0205",
            "Market": "South Bay",
            "Lease term remaining": "5 months",
            "Vacant space": "35.0%",
            "Attention level": "Immediate",
        }
    ]
