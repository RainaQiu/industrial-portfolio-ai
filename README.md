# Industrial Portfolio AI Agent MVP

## What this project does

- Generates a semi-synthetic industrial real estate portfolio with about 1,000 assets
- Engineers real-estate metrics such as rent reversion and implied asset value
- Exposes analytics tools to an AI agent
- Routes natural-language questions to deterministic portfolio analytics tools
- Returns structured JSON with grounded numerical answers

## Quickstart

1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `streamlit run streamlit_app.py`

Open the local URL printed by Streamlit and ask a portfolio question in the chat. The CLI remains available with `python -m src.agent "What is the implied value of IND-0001?"`.

Training is optional and never runs during import, tests, or normal agent execution.
