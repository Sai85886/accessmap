"""Clean, join, and validate raw Census TIGER, ACS 5-year, and IMLS PLS datasets.

Outputs (saved to data/processed/):
- tracts.parquet: Western MA census tracts with geometry, demographics, MOEs, and missingness flags
- outlets.parquet: Western MA library outlets with geocoding quality and cleaned service hours
- candidates.parquet: Hypothetical candidate mobile/outreach stop locations (clearly labeled)
- data_audit.json: Reproducible data quality and join coverage summary
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path

# US Census ACS sentinel missing-value codes (e.g., -666666666, -999999999, -555555555)
CENSUS_MISSING_THRESHOLD = -100_000_000

# IMLS PLS closed status codes (03 = permanently closed, 23 = temporarily closed)
IMLS_CLOSED_STATSTRU = {3, 23}


def _clean_census_numeric(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    return num.where(num > CENSUS_MISSING_THRESHOLD, np.nan)


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    valid = denominator.notna() & (denominator > 0) & numerator.notna() & (numerator >= 0)
    rate = pd.Series(np.nan, index=numerator.index, dtype="float64")
    rate.loc[valid] = (numerator.loc[valid] / denominator.loc[valid]).clip(0.0, 1.0)
    return rate


def load_and_clean_tracts(cfg: dict[str, Any]) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    county_map: dict[str, str] = cfg["counties"]
    county_fips_set = set(county_map.keys())
    crs_proj = cfg["project"]["crs_projected"]
    crs_geo = cfg["project"]["crs_geographic"]
    ds = cfg["data_sources"]

    # 1. Load TIGER/Line MA tracts
    shp_candidates = list((raw_dir / "tiger_tracts").glob("*.shp"))
    if not shp_candidates:
        raise FileNotFoundError(f"No tract shapefile found in {raw_dir / 'tiger_tracts'}")
    tiger = gpd.read_file(shp_candidates[0])

    required_tiger = {"GEOID", "STATEFP", "COUNTYFP", "NAME", "ALAND", "geometry"}
    missing_tiger = required_tiger - set(tiger.columns)
    if missing_tiger:
        raise ValueError(f"TIGER schema changed; missing columns: {missing_tiger}")

    tiger["geoid"] = tiger["GEOID"].astype(str).str.strip().str.zfill(11)
    tiger["county_fips"] = (
        tiger["STATEFP"].astype(str).str.zfill(2)
        + tiger["COUNTYFP"].astype(str).str.zfill(3)
    )
    wma = tiger[tiger["county_fips"].isin(county_fips_set)].copy()
    wma["county_name"] = wma["county_fips"].map(county_map)
    wma = wma.drop_duplicates(subset=["geoid"]).reset_index(drop=True)

    # Validate geometries and compute representative points in projected CRS
    wma = wma.to_crs(crs_proj)
    wma["geometry"] = wma["geometry"].make_valid()
    wma["area_km2"] = wma.geometry.area / 1_000_000.0
    rep_pts_proj = wma.geometry.representative_point()
    wma["rep_x"] = rep_pts_proj.x
    wma["rep_y"] = rep_pts_proj.y

    rep_pts_geo = gpd.GeoSeries(rep_pts_proj, crs=crs_proj).to_crs(crs_geo)
    wma["rep_lon"] = rep_pts_geo.x
    wma["rep_lat"] = rep_pts_geo.y

    # Keep polygon geometry in WGS84 for GeoParquet/Folium interoperability
    wma = wma.to_crs(crs_geo)

    # 2. Load and merge ACS 5-year tables
    acs_dfs: list[pd.DataFrame] = []
    for table_id, spec in ds["acs_tables"].items():
        csv_path = raw_dir / f"acs_{ds['acs_year']}_{table_id}_western_ma.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw ACS file: {csv_path}")
        df = pd.read_csv(csv_path, dtype={"GEO_ID": str})
        df["geoid"] = df["GEO_ID"].str.replace("1400000US", "", regex=False).str.strip().str.zfill(11)
        for col in spec["columns"]:
            df[col] = _clean_census_numeric(df[col])
        df = df[["geoid", *spec["columns"]]].drop_duplicates(subset=["geoid"])
        acs_dfs.append(df)

    acs = acs_dfs[0]
    for nxt in acs_dfs[1:]:
        acs = acs.merge(nxt, on="geoid", how="outer", validate="one_to_one")

    # 3. Join TIGER and ACS (left join from TIGER to track join coverage explicitly)
    tracts = wma[
        [
            "geoid",
            "county_fips",
            "county_name",
            "NAME",
            "NAMELSAD",
            "area_km2",
            "rep_x",
            "rep_y",
            "rep_lon",
            "rep_lat",
            "geometry",
        ]
    ].merge(acs, on="geoid", how="left", validate="one_to_one")

    tracts = tracts.rename(
        columns={
            "NAME": "tract_code",
            "NAMELSAD": "tract_name",
            "B01003_E001": "population",
            "B01003_M001": "population_moe",
            "B17001_E001": "poverty_universe",
            "B17001_E002": "poverty_count",
            "B17001_M002": "poverty_moe",
            "B08201_E001": "households_total",
            "B08201_E002": "zero_vehicle_households",
            "B08201_M002": "zero_vehicle_moe",
            "B28002_E001": "internet_households_total",
            "B28002_E013": "no_internet_households",
            "B28002_M013": "no_internet_moe",
        }
    )

    tracts["population"] = tracts["population"].fillna(0.0).clip(lower=0.0)
    tracts["poverty_rate"] = _safe_rate(tracts["poverty_count"], tracts["poverty_universe"])
    tracts["zero_vehicle_rate"] = _safe_rate(
        tracts["zero_vehicle_households"], tracts["households_total"]
    )
    tracts["no_internet_rate"] = _safe_rate(
        tracts["no_internet_households"], tracts["internet_households_total"]
    )

    # Explicit missingness flags
    tracts["missing_poverty"] = tracts["poverty_rate"].isna()
    tracts["missing_zero_vehicle"] = tracts["zero_vehicle_rate"].isna()
    tracts["missing_no_internet"] = tracts["no_internet_rate"].isna()
    tracts["any_missing_indicator"] = (
        tracts["missing_poverty"]
        | tracts["missing_zero_vehicle"]
        | tracts["missing_no_internet"]
    )
    tracts["year"] = int(ds["acs_year"])
    tracts["source"] = f"US Census TIGER/Line {ds['tiger_year']} + ACS 5-Year {ds['acs_year']}"

    audit = {
        "tiger_tracts_count": int(len(wma)),
        "acs_tracts_count": int(len(acs)),
        "joined_tracts_count": int(len(tracts)),
        "acs_join_coverage_pct": round(100.0 * tracts["population"].notna().mean(), 2),
        "zero_population_tracts": int((tracts["population"] == 0).sum()),
        "total_population": int(tracts["population"].sum()),
        "missing_poverty_tracts": int(tracts["missing_poverty"].sum()),
        "missing_zero_vehicle_tracts": int(tracts["missing_zero_vehicle"].sum()),
        "missing_no_internet_tracts": int(tracts["missing_no_internet"].sum()),
        "population_by_county": {
            k: int(v)
            for k, v in tracts.groupby("county_name")["population"].sum().to_dict().items()
        },
    }
    return tracts, audit


def load_and_clean_outlets(cfg: dict[str, Any]) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    county_names_upper = {name.upper() for name in cfg["counties"].values()}
    county_name_title = {name.upper(): name for name in cfg["counties"].values()}
    crs_proj = cfg["project"]["crs_projected"]
    crs_geo = cfg["project"]["crs_geographic"]
    ds = cfg["data_sources"]

    outlet_files = [
        p for p in (raw_dir / "imls_pls").rglob("*.csv") if "outlet" in p.name.lower()
    ]
    if not outlet_files:
        raise FileNotFoundError(f"No IMLS outlet CSV found in {raw_dir / 'imls_pls'}")

    raw_outlets = pd.read_csv(outlet_files[0], encoding="latin1", low_memory=False)
    required_cols = {
        "STABR",
        "FSCSKEY",
        "FSCS_SEQ",
        "LIBNAME",
        "ADDRESS",
        "CITY",
        "ZIP",
        "CNTY",
        "C_OUT_TY",
        "HOURS",
        "WKS_OPEN",
        "SQ_FEET",
        "STATSTRU",
        "LATITUDE",
        "LONGITUD",
    }
    missing_cols = required_cols - set(raw_outlets.columns)
    if missing_cols:
        raise ValueError(f"IMLS PLS outlet schema changed; missing columns: {missing_cols}")

    ma = raw_outlets[raw_outlets["STABR"].astype(str).str.strip() == cfg["project"]["state_abbr"]].copy()
    ma["cnty_upper"] = ma["CNTY"].astype(str).str.strip().str.upper()
    wma = ma[ma["cnty_upper"].isin(county_names_upper)].copy()

    # Build deterministic unique site_id and deduplicate
    wma["site_id"] = (
        wma["FSCSKEY"].astype(str).str.strip()
        + "_"
        + pd.to_numeric(wma["FSCS_SEQ"], errors="coerce").fillna(0).astype(int).astype(str).str.zfill(3)
    )
    raw_count = len(wma)
    wma = wma.drop_duplicates(subset=["site_id"]).reset_index(drop=True)

    # Filter out permanently/temporarily closed outlets
    wma["statstru"] = pd.to_numeric(wma["STATSTRU"], errors="coerce").fillna(0).astype(int)
    wma["is_closed"] = wma["statstru"].isin(IMLS_CLOSED_STATSTRU)
    active = wma[~wma["is_closed"]].copy()

    # Distinguish fixed physical library outlets (Central CE, Branch BR) from bookmobiles (BS)
    active["outlet_type"] = active["C_OUT_TY"].astype(str).str.strip().str.upper()
    active["is_physical_outlet"] = active["outlet_type"].isin({"CE", "BR"})

    # Clean IMLS missing-value codes (negative numbers indicate missing/not applicable)
    for raw_col, clean_col in [
        ("HOURS", "annual_hours"),
        ("WKS_OPEN", "weeks_open"),
        ("SQ_FEET", "sq_feet"),
    ]:
        val = pd.to_numeric(active[raw_col], errors="coerce")
        active[clean_col] = val.where(val >= 0, np.nan)

    active["weekly_hours_est"] = np.where(
        active["annual_hours"].notna() & active["weeks_open"].notna() & (active["weeks_open"] > 0),
        active["annual_hours"] / active["weeks_open"],
        np.nan,
    )

    # Validate coordinates (Massachusetts bounding box: lat 41.2..42.9, lon -73.6..-69.9)
    active["latitude"] = pd.to_numeric(active["LATITUDE"], errors="coerce")
    active["longitude"] = pd.to_numeric(active["LONGITUD"], errors="coerce")
    active["valid_coords"] = (
        active["latitude"].between(41.2, 42.9) & active["longitude"].between(-73.6, -69.9)
    )

    # Preserve geocoding quality metadata
    active["geoscore"] = pd.to_numeric(active.get("GEOSCORE"), errors="coerce")
    active["geomtype"] = active.get("GEOMTYPE", pd.Series(dtype=str)).astype(str)
    active["geostatus"] = active.get("GEOSTATUS", pd.Series(dtype=str)).astype(str)

    valid_outlets = active[active["valid_coords"]].copy()
    gdf = gpd.GeoDataFrame(
        {
            "site_id": valid_outlets["site_id"],
            "fscs_key": valid_outlets["FSCSKEY"].astype(str).str.strip(),
            "lib_name": valid_outlets["LIBNAME"].astype(str).str.strip(),
            "address": valid_outlets["ADDRESS"].astype(str).str.strip(),
            "city": valid_outlets["CITY"].astype(str).str.strip(),
            "zip_code": valid_outlets["ZIP"].astype(str).str.strip().str.zfill(5),
            "county_name": valid_outlets["cnty_upper"].map(county_name_title),
            "outlet_type": valid_outlets["outlet_type"],
            "is_physical_outlet": valid_outlets["is_physical_outlet"],
            "annual_hours": valid_outlets["annual_hours"],
            "weeks_open": valid_outlets["weeks_open"],
            "weekly_hours_est": valid_outlets["weekly_hours_est"],
            "sq_feet": valid_outlets["sq_feet"],
            "missing_hours": valid_outlets["annual_hours"].isna(),
            "latitude": valid_outlets["latitude"],
            "longitude": valid_outlets["longitude"],
            "geoscore": valid_outlets["geoscore"],
            "geomtype": valid_outlets["geomtype"],
            "geostatus": valid_outlets["geostatus"],
            "status": "active",
            "observed_year": ds["imls_pls_year"],
            "source": f"IMLS Public Libraries Survey ({ds['imls_pls_year']})",
        },
        geometry=gpd.points_from_xy(valid_outlets["longitude"], valid_outlets["latitude"]),
        crs=crs_geo,
    )

    proj_pts = gdf.to_crs(crs_proj).geometry
    gdf["proj_x"] = proj_pts.x
    gdf["proj_y"] = proj_pts.y

    audit = {
        "raw_wma_outlets": int(raw_count),
        "deduplicated_outlets": int(len(wma)),
        "closed_outlets_excluded": int(wma["is_closed"].sum()),
        "invalid_coord_outlets_excluded": int((~active["valid_coords"]).sum()),
        "valid_active_outlets": int(len(gdf)),
        "physical_fixed_outlets": int(gdf["is_physical_outlet"].sum()),
        "non_physical_outlets_bs": int((~gdf["is_physical_outlet"]).sum()),
        "missing_hours_outlets": int(gdf["missing_hours"].sum()),
        "median_geoscore": float(gdf["geoscore"].median()) if gdf["geoscore"].notna().any() else None,
        "physical_outlets_by_county": {
            k: int(v)
            for k, v in gdf[gdf["is_physical_outlet"]]
            .groupby("county_name")["site_id"]
            .count()
            .to_dict()
            .items()
        },
    }
    return gdf.reset_index(drop=True), audit


def build_candidate_stops(tracts: gpd.GeoDataFrame, cfg: dict[str, Any]) -> gpd.GeoDataFrame:
    """Build clearly labeled hypothetical candidate mobile/outreach stops at populated tract hubs."""
    crs_geo = cfg["project"]["crs_geographic"]
    default_cost = float(cfg["defaults"]["cost_per_stop_usd"])
    populated = tracts[tracts["population"] > 0].copy().reset_index(drop=True)

    candidates = gpd.GeoDataFrame(
        {
            "candidate_id": "CAND_" + populated["geoid"],
            "geoid": populated["geoid"],
            "label": populated["tract_name"] + " (" + populated["county_name"] + ")",
            "county_fips": populated["county_fips"],
            "county_name": populated["county_name"],
            "candidate_type": "hypothetical_tract_hub",
            "is_hypothetical": True,
            "cost_usd": default_cost,
            "latitude": populated["rep_lat"],
            "longitude": populated["rep_lon"],
            "proj_x": populated["rep_x"],
            "proj_y": populated["rep_y"],
        },
        geometry=gpd.points_from_xy(populated["rep_lon"], populated["rep_lat"]),
        crs=crs_geo,
    )
    return candidates


def run_cleaning(config_path: str | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    tracts, tract_audit = load_and_clean_tracts(cfg)
    outlets, outlet_audit = load_and_clean_outlets(cfg)
    candidates = build_candidate_stops(tracts, cfg)

    tracts.to_parquet(processed_dir / "tracts.parquet", index=False)
    outlets.to_parquet(processed_dir / "outlets.parquet", index=False)
    candidates.to_parquet(processed_dir / "candidates.parquet", index=False)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "crs_projected": cfg["project"]["crs_projected"],
        "tracts": tract_audit,
        "outlets": outlet_audit,
        "candidates": {
            "count": int(len(candidates)),
            "note": "Hypothetical candidate stops located at populated tract representative points; suitability requires local validation.",
        },
    }
    audit_path = processed_dir / "data_audit.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(
        f"Cleaned {len(tracts)} tracts (pop={tract_audit['total_population']:,}), "
        f"{outlet_audit['physical_fixed_outlets']} physical library outlets, "
        f"and {len(candidates)} hypothetical candidate stops."
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and validate AccessMap datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    args = parser.parse_args()
    run_cleaning(config_path=args.config)


if __name__ == "__main__":
    main()
