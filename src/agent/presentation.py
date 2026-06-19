from __future__ import annotations


def safe_markdown(text: str) -> str:
    return text.replace("$", "\\$")

