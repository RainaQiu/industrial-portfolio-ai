from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.agent.conversation import process_message
from src.agent.presentation import format_result_rows, safe_markdown
from src.analytics.portfolio_tools import load_portfolio


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "portfolio_features.csv"

SUGGESTED_QUERIES = [
    ("Lease risk", "Which assets have the highest lease risk?", ":material/warning:"),
    ("Rent upside", "Show the top 5 rent reversion opportunities.", ":material/trending_up:"),
    ("Submarket", "Summarize the South Bay submarket.", ":material/location_on:"),
    ("Asset value", "What is the implied value of IND-0001?", ":material/payments:"),
    ("Comparison", "Compare IND-0001 and IND-0002.", ":material/compare_arrows:"),
]

METRIC_LABELS = {
    "asset_id": "Asset",
    "asset_count": "Assets",
    "returned_count": "Assets reviewed",
    "missing_count": "Missing",
    "submarket": "Submarket",
    "total_sqft": "Total sqft",
    "total_noi": "Total NOI",
    "avg_vacancy_rate": "Avg vacancy",
    "avg_wale": "Average lease term",
    "avg_rent_reversion_pct": "Average rent upside",
    "total_implied_asset_value": "Portfolio value",
    "noi": "NOI",
    "cap_rate": "Cap rate",
    "implied_asset_value": "Implied value",
    "value_per_sqft": "Value / sqft",
}


st.set_page_config(
    page_title="Industrial Portfolio AI",
    page_icon=":material/domain:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17221c;
        --muted: #68756d;
        --line: #d9e1dc;
        --green: #1d6644;
        --green-dark: #154b34;
        --green-soft: #eaf4ee;
        --surface: #f3f6f4;
        --white: #ffffff;
    }
    .stApp { background: var(--surface); color: var(--ink); }
    .block-container { max-width: 1380px; padding-top: 2.2rem; padding-bottom: 2.5rem; }
    h1, h2, h3, p, button, input, textarea { letter-spacing: 0 !important; }
    h1 { color: var(--ink); font-size: 2.25rem !important; line-height: 1.1 !important; margin-bottom: 0.25rem !important; }
    h2, h3 { color: var(--ink); font-weight: 650 !important; }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stHorizontalBlock"] { align-items: flex-start; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--white);
        border-color: var(--line) !important;
        border-radius: 8px !important;
        box-shadow: 0 8px 24px rgba(23, 34, 28, 0.045);
    }
    .product-subtitle { color: var(--muted); font-size: 1rem; line-height: 1.5; margin: 0.15rem 0 0; }
    .snapshot-rail {
        display: grid;
        grid-template-columns: 1.25fr repeat(3, minmax(120px, 1fr));
        align-items: center;
        margin: 1.6rem 0 1.5rem;
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(23, 34, 28, 0.04);
    }
    .snapshot-title { padding: 1rem 1.2rem; color: var(--green-dark); font-weight: 650; border-left: 4px solid var(--green); }
    .snapshot-item { padding: 0.8rem 1.1rem; border-left: 1px solid var(--line); }
    .snapshot-value { color: var(--ink); font-size: 1.05rem; font-weight: 680; }
    .snapshot-label { color: var(--muted); font-size: 0.75rem; margin-top: 0.1rem; }
    .section-copy { color: var(--muted); font-size: 0.9rem; margin: -0.35rem 0 1rem; }
    .starter-copy { color: var(--ink); font-size: 1rem; font-weight: 620; margin: 0.25rem 0 0.15rem; }
    .starter-note { color: var(--muted); font-size: 0.86rem; margin-bottom: 0.85rem; }
    .empty-result {
        min-height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        padding: 2rem 1.25rem;
        color: var(--muted);
        border: 1px dashed #cbd6cf;
        border-radius: 6px;
        background: #fafcfb;
    }
    .empty-result-mark {
        width: 42px;
        height: 42px;
        display: grid;
        place-items: center;
        margin-bottom: 0.8rem;
        color: var(--green);
        background: var(--green-soft);
        border-radius: 50%;
        font-size: 1.05rem;
        font-weight: 700;
    }
    .empty-result strong { color: var(--ink); margin-bottom: 0.3rem; }
    [data-testid="stChatMessage"] {
        border: 1px solid var(--line);
        border-radius: 6px;
        background: #ffffff;
        padding: 0.45rem 0.6rem;
        box-shadow: 0 2px 8px rgba(23, 34, 28, 0.025);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: #f7f9f8;
    }
    [data-testid="stMetric"] {
        border-left: 3px solid var(--green);
        padding: 0.75rem 0.85rem;
        background: #f7faf8;
        border-radius: 4px;
    }
    [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.35rem; }
    .stButton > button {
        border-radius: 5px;
        border-color: var(--line);
        color: var(--ink);
        min-height: 2.8rem;
        justify-content: flex-start;
        padding-left: 0.9rem;
        background: #ffffff;
        font-weight: 520;
    }
    .stButton > button:hover {
        border-color: var(--green);
        color: var(--green);
        background: var(--green-soft);
    }
    [data-testid="stChatInput"] { border: 1px solid #aebdb4; border-radius: 6px; box-shadow: 0 3px 12px rgba(23, 34, 28, 0.05); }
    [data-testid="stChatInput"]:focus-within { border-color: var(--green); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 4px; }
    [data-testid="stAlert"] { border-radius: 5px; }
    .ai-source { color: var(--green); font-size: 0.78rem; font-weight: 650; margin-bottom: 0.8rem; }
    @media (max-width: 800px) {
        .block-container { padding: 1.2rem 1rem 1.5rem; }
        h1 { font-size: 1.65rem !important; }
        [data-testid="stHorizontalBlock"] { gap: 0.65rem; }
        .snapshot-rail { grid-template-columns: 1fr 1fr; }
        .snapshot-title { grid-column: 1 / -1; }
        .snapshot-item { border-top: 1px solid var(--line); }
        .snapshot-item:nth-child(2) { border-left: 0; }
        .snapshot-item:last-child { grid-column: 1 / -1; border-left: 0; }
        [data-testid="stVerticalBlockBorderWrapper"] { box-shadow: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _portfolio(path: str) -> pd.DataFrame:
    return load_portfolio(path)


def _configure_deepseek() -> None:
    try:
        key = st.secrets["DEEPSEEK_API_KEY"]
    except Exception:
        key = None
    if key:
        os.environ["DEEPSEEK_API_KEY"] = str(key)
        for setting in ("DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL"):
            try:
                value = st.secrets.get(setting)
            except Exception:
                value = None
            if value:
                os.environ[setting] = str(value)


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending", None)
    st.session_state.setdefault("latest_result", None)


def _clear_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending = None
    st.session_state.latest_result = None


def _submit(message: str, portfolio: pd.DataFrame) -> None:
    st.session_state.messages.append({"role": "user", "content": message})
    try:
        response = process_message(
            message,
            portfolio,
            pending=st.session_state.pending,
        )
    except Exception as exc:
        response = {
            "status": "error",
            "answer": f"The analysis could not be completed: {exc}",
        }

    st.session_state.messages.append(
        {"role": "assistant", "content": response["answer"], "payload": response}
    )
    if response["status"] == "needs_clarification":
        st.session_state.pending = response["pending"]
    elif response["status"] == "complete":
        st.session_state.pending = None
        st.session_state.latest_result = response
    elif response["status"] == "ai_unavailable":
        st.session_state.pending = None


def _metric_value(key: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if key in {"total_noi", "total_implied_asset_value", "noi", "implied_asset_value"}:
        return f"${float(value):,.0f}"
    if key == "value_per_sqft":
        return f"${float(value):,.2f}"
    if key in {"avg_vacancy_rate", "avg_rent_reversion_pct", "cap_rate"}:
        return f"{float(value):.1%}"
    if key == "avg_wale":
        return f"{float(value):.1f} years"
    if key == "total_sqft":
        return f"{int(value):,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def _render_result(response: dict[str, Any] | None) -> None:
    st.subheader("Latest result")
    if not response:
        st.markdown(
            """
            <div class="empty-result">
                <div class="empty-result-mark">AI</div>
                <strong>Your analysis will appear here</strong>
                <span>Run a suggested question or ask your own portfolio question.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    result = response["tool_result"]
    explanation = response["explanation"]
    st.markdown(f"#### {safe_markdown(explanation['headline'])}")
    st.markdown('<p class="ai-source">Explained by DeepSeek</p>', unsafe_allow_html=True)
    st.markdown(safe_markdown(explanation["fact"]))
    st.markdown("**Why this matters**")
    st.markdown(safe_markdown(explanation["why_it_matters"]))
    st.markdown("**Suggested next step**")
    st.markdown(safe_markdown(explanation["recommended_action"]))
    st.divider()
    metrics = result.get("metrics", {})
    if metrics:
        metric_items = list(metrics.items())
        for start in range(0, len(metric_items), 2):
            columns = st.columns(2)
            for column, (key, value) in zip(columns, metric_items[start : start + 2]):
                column.metric(METRIC_LABELS.get(key, key.replace("_", " ").title()), _metric_value(key, value))

    for warning in result.get("warnings", []):
        st.warning(warning)

    rows = result.get("rows", [])
    if rows:
        st.dataframe(
            pd.DataFrame(format_result_rows(result["tool_name"], rows)),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Technical details"):
        st.code(json.dumps(result, indent=2), language="json")


_configure_deepseek()
_init_state()

try:
    portfolio = _portfolio(str(DATA_PATH))
except Exception as exc:
    portfolio = pd.DataFrame()
    st.error(f"Portfolio unavailable: {exc}")

header_main, header_action = st.columns([5, 1])
with header_main:
    st.title("Industrial Portfolio AI")
    st.markdown(
        '<p class="product-subtitle">Decision support for industrial real estate portfolios, grounded in current asset data.</p>',
        unsafe_allow_html=True,
    )
with header_action:
    st.button(
        "New conversation",
        icon=":material/refresh:",
        use_container_width=True,
        on_click=_clear_conversation,
        disabled=not st.session_state.messages,
    )

if portfolio.empty:
    snapshot_html = """
    <div class="snapshot-rail">
        <div class="snapshot-title">Portfolio snapshot</div>
        <div class="snapshot-item"><div class="snapshot-value">Unavailable</div><div class="snapshot-label">Data status</div></div>
    </div>
    """
else:
    snapshot_html = f"""
    <div class="snapshot-rail">
        <div class="snapshot-title">Portfolio snapshot</div>
        <div class="snapshot-item"><div class="snapshot-value">{len(portfolio):,}</div><div class="snapshot-label">Assets</div></div>
        <div class="snapshot-item"><div class="snapshot-value">{portfolio['submarket'].nunique()}</div><div class="snapshot-label">Submarkets</div></div>
        <div class="snapshot-item"><div class="snapshot-value">Data ready</div><div class="snapshot-label">{DATA_PATH.name}</div></div>
    </div>
    """
st.markdown(snapshot_html, unsafe_allow_html=True)

chat_column, result_column = st.columns([1.55, 1], gap="large")
with chat_column:
    with st.container(border=True):
        st.subheader("Portfolio conversation")
        st.markdown(
            '<p class="section-copy">Ask about lease risk, rent upside, valuation, submarkets, or asset comparisons.</p>',
            unsafe_allow_html=True,
        )

        if not st.session_state.messages:
            st.markdown('<p class="starter-copy">Start with a portfolio question</p>', unsafe_allow_html=True)
            st.markdown('<p class="starter-note">Choose an example below or write your own.</p>', unsafe_allow_html=True)
            suggestion_columns = st.columns(2)
            for index, (label, query, icon) in enumerate(SUGGESTED_QUERIES):
                column = suggestion_columns[index % 2]
                if column.button(
                    query,
                    key=f"suggestion_{index}",
                    icon=icon,
                    use_container_width=True,
                    help=label,
                    disabled=portfolio.empty,
                ):
                    _submit(query, portfolio)
                    st.rerun()

        for item in st.session_state.messages:
            with st.chat_message(item["role"]):
                st.markdown(safe_markdown(item["content"]))

        prompt = st.chat_input(
            "Ask a question, e.g. value IND-0001",
            disabled=portfolio.empty,
        )
        if prompt:
            _submit(prompt, portfolio)
            st.rerun()

with result_column:
    with st.container(border=True):
        _render_result(st.session_state.latest_result)
