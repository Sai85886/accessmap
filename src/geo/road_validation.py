"""Empirical straight-line vs road-network distance validation on a stratified Western MA sample.

Uses the public OpenStreetMap OSRM driving router (router.project-osrm.org) to compare
projected Euclidean distance (EPSG:26986) against actual road-network driving distance
and estimated travel time to each sampled tract's nearest physical library outlet.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from src.config import load_config, resolve_path
from src.geo.distance import compute_nearest_outlet

OSRM_BASE_URL = "https://router.project-osrm.org/route/v1/driving"
USER_AGENT = "AccessMap-DS4CG/1.0 (+https://github.com/Sai85886/accessmap)"


def select_stratified_sample(
    tracts_with_nearest: pd.DataFrame,
    per_county: int = 10,
) -> pd.DataFrame:
    """Deterministically sample tracts across all 4 counties spanning nearest-distance quantiles."""
    samples: list[pd.DataFrame] = []
    for _, grp in tracts_with_nearest.groupby("county_name", sort=True):
        grp_sorted = grp.sort_values("nearest_outlet_km").reset_index(drop=True)
        n = min(per_county, len(grp_sorted))
        idx = np.linspace(0, len(grp_sorted) - 1, n, dtype=int)
        samples.append(grp_sorted.iloc[np.unique(idx)])
    return pd.concat(samples, ignore_index=True)


def query_osrm_driving(
    orig_lon: float,
    orig_lat: float,
    dest_lon: float,
    dest_lat: float,
    timeout_sec: float = 15.0,
) -> tuple[float, float]:
    """Query OSRM public driving route and return (distance_km, duration_min)."""
    url = f"{OSRM_BASE_URL}/{orig_lon:.6f},{orig_lat:.6f};{dest_lon:.6f},{dest_lat:.6f}"
    resp = requests.get(
        url,
        params={"overview": "false"},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout_sec,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise RuntimeError(f"OSRM routing error: {payload.get('code')}")
    route = payload["routes"][0]
    return float(route["distance"]) / 1000.0, float(route["duration"]) / 60.0


def summarize_road_comparison(sample_df: pd.DataFrame, threshold_km: float = 5.0) -> dict[str, Any]:
    """Compute overall and per-county detour statistics and threshold agreement."""
    valid = sample_df[sample_df["road_distance_km"].notna() & (sample_df["straight_line_km"] > 0.05)].copy()
    ratios = valid["detour_ratio"]

    straight_cov = valid["straight_line_km"] <= threshold_km
    road_cov = valid["road_distance_km"] <= threshold_km
    overestimated = int((straight_cov & (~road_cov)).sum())

    by_county = (
        valid.groupby("county_name", sort=True)
        .agg(
            n_tracts=("geoid", "count"),
            median_straight_km=("straight_line_km", "median"),
            median_road_km=("road_distance_km", "median"),
            median_detour_ratio=("detour_ratio", "median"),
            median_drive_min=("drive_time_min", "median"),
        )
        .round(2)
        .reset_index()
    )

    return {
        "n_routed": int(len(valid)),
        "median_detour_ratio": round(float(ratios.median()), 3),
        "mean_detour_ratio": round(float(ratios.mean()), 3),
        "p90_detour_ratio": round(float(ratios.quantile(0.90)), 3),
        "median_drive_min": round(float(valid["drive_time_min"].median()), 2),
        "p90_drive_min": round(float(valid["drive_time_min"].quantile(0.90)), 2),
        "threshold_km": threshold_km,
        "straight_covered_count": int(straight_cov.sum()),
        "road_covered_count": int(road_cov.sum()),
        "overestimated_by_straight_line": overestimated,
        "by_county": by_county,
    }


def _plot_road_comparison(sample_df: pd.DataFrame, summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: straight-line vs road distance scatter
    ax = axes[0]
    for county, grp in sample_df.groupby("county_name", sort=True):
        ax.scatter(grp["straight_line_km"], grp["road_distance_km"], label=county, s=42, alpha=0.85)
    max_x = float(sample_df["straight_line_km"].max()) * 1.05
    xs = np.linspace(0, max_x, 50)
    ax.plot(xs, xs, "k--", linewidth=1.0, label="1.0x (Straight-line)")
    med_r = summary["median_detour_ratio"]
    ax.plot(xs, xs * med_r, color="#dc2626", linewidth=1.4, label=f"{med_r:.2f}x (Empirical median)")
    ax.set_xlabel("Straight-Line Distance, EPSG:26986 (km)")
    ax.set_ylabel("OSRM Road-Network Driving Distance (km)")
    ax.set_title("Straight-Line vs Road Distance (Stratified Sample)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Right: median detour ratio by county
    ax2 = axes[1]
    c_df = summary["by_county"]
    bars = ax2.bar(c_df["county_name"], c_df["median_detour_ratio"], color="#2563eb")
    ax2.axhline(1.25, color="#f97316", linestyle="--", linewidth=1.2, label="1.25x proxy used in sensitivity")
    ax2.set_ylabel("Median Detour Ratio (Road / Straight-Line)")
    ax2.set_title("Empirical Road Detour Factor by County")
    ax2.set_ylim(1.0, max(1.65, float(c_df["median_detour_ratio"].max()) + 0.15))
    for bar, val in zip(bars, c_df["median_detour_ratio"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}x", ha="center", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_road_validation(
    config_path: str | None = None,
    per_county: int = 10,
    sleep_sec: float = 0.25,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    tracts = gpd.read_parquet(processed_dir / "tracts.parquet")
    outlets = gpd.read_parquet(processed_dir / "outlets.parquet")
    threshold_km = float(cfg["defaults"]["coverage_threshold_km"])

    tracts_near = compute_nearest_outlet(tracts, outlets, detour_factor=1.0)
    outlet_coords = outlets.set_index("site_id")[["latitude", "longitude"]]
    sampled = select_stratified_sample(tracts_near, per_county=per_county)

    rows: list[dict[str, Any]] = []
    queried_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for _, row in sampled.iterrows():
        dest = outlet_coords.loc[row["nearest_outlet_id"]]
        road_km, drive_min = query_osrm_driving(
            float(row["rep_lon"]),
            float(row["rep_lat"]),
            float(dest["longitude"]),
            float(dest["latitude"]),
        )
        straight_km = float(row["nearest_outlet_km"])
        rows.append(
            {
                "geoid": row["geoid"],
                "tract_name": row["tract_name"],
                "county_name": row["county_name"],
                "population": float(row["population"]),
                "nearest_outlet_id": row["nearest_outlet_id"],
                "nearest_outlet_name": row["nearest_outlet_name"],
                "straight_line_km": round(straight_km, 3),
                "road_distance_km": round(road_km, 3),
                "drive_time_min": round(drive_min, 2),
                "detour_ratio": round(road_km / straight_km, 3) if straight_km > 0 else np.nan,
                "routing_mode": "driving",
                "routing_source": "OSRM / OpenStreetMap",
                "queried_at_utc": queried_at,
            }
        )
        time.sleep(sleep_sec)

    sample_df = pd.DataFrame(rows)
    sample_csv = reports_dir / "road_distance_sample.csv"
    sample_df.to_csv(sample_csv, index=False)

    summary = summarize_road_comparison(sample_df, threshold_km=threshold_km)
    _plot_road_comparison(sample_df, summary, reports_dir / "road_distance_comparison.png")

    md = [
        "# Road-Network vs Straight-Line Distance Validation (Western MA Sample)",
        "",
        f"*Queried: {queried_at} | Router: Public OSRM (`router.project-osrm.org`) over OpenStreetMap | Mode: Car driving*",
        "",
        "## 1. Summary Findings",
        f"- **Stratified sample**: {summary['n_routed']} census tracts ({per_county} per county across Berkshire, Franklin, Hampden, and Hampshire spanning distance quantiles).",
        f"- **Empirical road detour ratio**: Median **{summary['median_detour_ratio']:.3f}×**, Mean **{summary['mean_detour_ratio']:.3f}×**, 90th percentile **{summary['p90_detour_ratio']:.3f}×**.",
        f"- **Estimated driving time to nearest library**: Median **{summary['median_drive_min']:.1f} min** (90th percentile **{summary['p90_drive_min']:.1f} min**).",
        f"- **Threshold sensitivity ({threshold_km:.1f} km)**: {summary['straight_covered_count']}/{summary['n_routed']} sampled tracts are within {threshold_km:.1f} km straight-line vs {summary['road_covered_count']}/{summary['n_routed']} by road distance ({summary['overestimated_by_straight_line']} tract(s) appear covered straight-line but exceed {threshold_km:.1f} km on actual roads).",
        "",
        "## 2. County-Level Empirical Detour Summary",
        "",
        summary["by_county"].to_markdown(index=False),
        "",
        "![Straight-Line vs Road Distance](road_distance_comparison.png)",
        "",
        "## 3. Routing Assumptions & Limitations",
        "- Estimates reflect free-flow passenger-car driving distances on the public OpenStreetMap road graph and do not account for public transit routes, walking safety, traffic congestion, or winter road conditions.",
        f"- Straight-line distances (`EPSG:26986`) systematically understate travel distance in hilly/rural Western MA: the empirical median detour ({summary['median_detour_ratio']:.2f}×) shows that even the `1.25×` sensitivity proxy in the AccessMap dashboard is conservative.",
        "",
    ]
    report_path = reports_dir / "road_distance_validation.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote road validation sample ({len(sample_df)} tracts) and report to {reports_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate straight-line vs OSRM road distance on Western MA sample.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--per-county", type=int, default=10, help="Number of tracts sampled per county.")
    args = parser.parse_args()
    run_road_validation(config_path=args.config, per_county=args.per_county)


if __name__ == "__main__":
    main()
