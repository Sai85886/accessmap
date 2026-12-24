"""Unit tests for the optional library visits regression extension."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.models.visits_regression import (
    FEATURE_COLS,
    FORBIDDEN_LEAKAGE_COLS,
    evaluate_grouped_cv,
)

PROCESSED_AE = Path(__file__).resolve().parent.parent / "data" / "processed" / "ma_library_systems.parquet"


def test_no_leakage_columns_in_features() -> None:
    feature_upper = {c.upper() for c in FEATURE_COLS}
    assert feature_upper.isdisjoint(FORBIDDEN_LEAKAGE_COLS)
    assert "VISITS" not in feature_upper


@pytest.mark.skipif(
    not PROCESSED_AE.exists(),
    reason="Processed MA library systems parquet not yet generated.",
)
def test_grouped_cv_models_beat_baseline() -> None:
    df = pd.read_parquet(PROCESSED_AE)
    assert df["fscs_key"].is_unique
    assert (df["visits"] > 0).all()
    assert set(df["region"].unique()) == {"Western MA", "Rest of MA"}

    metrics_df, regional_df, _ = evaluate_grouped_cv(df, n_splits=5, random_state=42)
    by_model = metrics_df.set_index("model")["cv_mae"]

    assert by_model["Ridge Regression (log-log)"] < by_model["Baseline (Mean)"]
    assert by_model["Random Forest (log-target)"] < by_model["Baseline (Mean)"]
    assert set(regional_df["region"].unique()) == {"Western MA", "Rest of MA"}
