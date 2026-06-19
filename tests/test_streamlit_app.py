from __future__ import annotations

import ast
from pathlib import Path


def test_streamlit_entrypoint_is_safe_and_wires_required_controls():
    app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")

    ast.parse(source)
    assert "src.models" not in source
    assert "train_risk_model" not in source
    assert "process_message" in source
    assert "st.chat_input" in source
    assert "st.dataframe" in source
    assert "New conversation" in source
    assert "Portfolio snapshot" in source
    assert "Which assets have the highest lease risk?" in source
    assert "Show the top 5 rent reversion opportunities." in source
    assert "Summarize the South Bay submarket." in source
    assert "What is the implied value of IND-0001?" in source
    assert "Compare IND-0001 and IND-0002." in source
    assert "Ask a question, e.g. value IND-0001" in source
    assert "DEEPSEEK_API_KEY" in source
    assert "format_result_rows" in source
    assert "Technical details" in source
    assert "Structured result" not in source
    assert 'width="stretch"' not in source
    assert "use_container_width=True" in source

    secrets_example = app_path.parent / ".streamlit" / "secrets.toml.example"
    assert secrets_example.exists()
    assert 'DEEPSEEK_API_KEY = "paste-your-key-here"' in secrets_example.read_text(encoding="utf-8")
