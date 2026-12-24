"""Unit tests for the OSRM road-network vs straight-line distance validation module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.geo.road_validation import summarize_road_comparison

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "reports" / "road_distance_sample.csv"


def test_summarize_road_comparison_synthetic() -> None:
    df = pd.DataFrame(
        {
            "geoid": ["T1", "T2", "T3", "T4"],
            "county_name": ["Berkshire", "Berkshire", "Franklin", "Franklin"],
            "straight_line_km": [2.0, 4.5, 3.0, 6.0],
            "road_distance_km": [2.6, 5.8, 3.9, 8.1],
            "drive_time_min": [4.0, 9.0, 6.0, 12.0],
            "detour_ratio": [1.30, 1.289, 1.30, 1.35],
        }
    )
    summary = summarize_road_comparison(df, threshold_km=5.0)
    assert summary["n_routed"] == 4
    assert summary["straight_covered_count"] == 3
    assert summary["road_covered_count"] == 2
    assert summary["overestimated_by_straight_line"] == 1
    assert summary["median_detour_ratio"] == pytest.approx(1.30, abs=0.01)


@pytest.mark.skipif(
    not SAMPLE_CSV.exists(),
    reason="Road distance sample CSV not yet generated.",
)
def test_saved_road_sample_contract() -> None:
    df = pd.read_csv(SAMPLE_CSV, dtype={"geoid": str})
    assert len(df) >= 32
    assert df["geoid"].is_unique
    assert set(df["county_name"].unique()) == {
        "Berkshire",
        "Franklin",
        "Hampden",
        "Hampshire",
    }
    assert (df["road_distance_km"] > 0).all()
    assert (df["drive_time_min"] > 0).all()
    summary = summarize_road_comparison(df, threshold_km=5.0)
    assert 1.0 <= summary["median_detour_ratio"] <= 2.5
