from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def sample_portfolio():
    from src.data.generate_portfolio import generate_portfolio
    from src.features.engineer_features import add_engineered_features

    return add_engineered_features(generate_portfolio(n_rows=30, seed=42))
