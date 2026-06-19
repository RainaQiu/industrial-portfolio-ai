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

The default requirements contain only web runtime dependencies. Use `requirements-dev.txt` for tests or `requirements-training.txt` for the optional training utilities.

## DeepSeek configuration

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace the placeholder key. The real secrets file is ignored by Git and must never be committed.

For Streamlit Community Cloud, open the deployed app's **Settings > Secrets** and paste:

```toml
DEEPSEEK_API_KEY = "your-real-key"
DEEPSEEK_MODEL = "deepseek-v4-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
```

Training is optional and never runs during import, tests, or normal agent execution.
