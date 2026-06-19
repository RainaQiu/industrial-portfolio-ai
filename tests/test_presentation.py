from src.agent.presentation import safe_markdown


def test_safe_markdown_preserves_currency_as_plain_text():
    text = "Implied value is $22,331,878 based on NOI of $1,212,621."

    assert safe_markdown(text) == (
        "Implied value is \\$22,331,878 based on NOI of \\$1,212,621."
    )
