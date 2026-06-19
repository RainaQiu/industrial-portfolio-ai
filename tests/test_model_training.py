from __future__ import annotations


import importlib
from pathlib import Path


def test_training_module_import_is_safe():
    metrics_path = Path("artifacts/model_metrics.json")
    before = metrics_path.stat().st_mtime_ns if metrics_path.exists() else None

    module = importlib.import_module("src.models.train_risk_model")

    after = metrics_path.stat().st_mtime_ns if metrics_path.exists() else None
    assert hasattr(module, "train_risk_model")
    assert before == after
