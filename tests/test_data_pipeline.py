"""Data pipeline acceptance tests: unique IDs, valid coordinates, no cartesian joins, explicit missingness."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


@pytest.mark.skipif(
    not (PROCESSED_DIR / "tracts.parquet").exists(),
    reason="Processed datasets not yet generated; run data pipeline first.",
)
def test_tracts_data_contract() -> None:
    tracts = gpd.read_parquet(PROCESSED_DIR / "tracts.parquet")
    assert len(tracts) > 150, "Expected ~198 Western MA census tracts"
    assert tracts["geoid"].is_unique, "Tract GEOIDs must be unique (no cartesian join)"
    assert tracts["geoid"].str.len().eq(11).all(), "Normalized GEOIDs must be 11-char strings"
    assert tracts["population"].ge(0).all(), "Population must be non-negative"
    assert set(tracts["county_name"].unique()) == {
        "Berkshire",
        "Franklin",
        "Hampden",
        "Hampshire",
    }
    for flag_col in [
        "missing_poverty",
        "missing_zero_vehicle",
        "missing_no_internet",
        "any_missing_indicator",
    ]:
        assert flag_col in tracts.columns
        assert tracts[flag_col].dtype == bool


@pytest.mark.skipif(
    not (PROCESSED_DIR / "outlets.parquet").exists(),
    reason="Processed datasets not yet generated; run data pipeline first.",
)
def test_outlets_data_contract() -> None:
    outlets = gpd.read_parquet(PROCESSED_DIR / "outlets.parquet")
    assert len(outlets) > 50, "Expected >50 active Western MA library outlets"
    assert outlets["site_id"].is_unique, "Outlet site_ids must be unique"
    assert outlets["latitude"].between(41.2, 42.9).all(), "Outlet latitudes must be within MA bounds"
    assert outlets["longitude"].between(-73.6, -69.9).all(), "Outlet longitudes must be within MA bounds"
    assert "is_physical_outlet" in outlets.columns
    assert outlets["is_physical_outlet"].sum() > 50


@pytest.mark.skipif(
    not (PROCESSED_DIR / "data_audit.json").exists(),
    reason="Data audit JSON not yet generated.",
)
def test_data_audit_join_coverage() -> None:
    with (PROCESSED_DIR / "data_audit.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)
    assert audit["tracts"]["tiger_tracts_count"] == audit["tracts"]["joined_tracts_count"]
    assert audit["tracts"]["acs_join_coverage_pct"] == 100.0
