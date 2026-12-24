"""Interactive Streamlit decision-support prototype for AccessMap (Western Massachusetts)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config, resolve_path
from src.geo.distance import build_coverage_matrix, compute_nearest_outlet
from src.models.access_score import compute_access_scores, normalize_weights
from src.optimize.baselines import (
    select_existing_only,
    select_need_greedy,
    select_population_greedy,
    select_random_seeded,
)
from src.optimize.max_coverage import OptimizationResult, solve_max_coverage

st.set_page_config(
    page_title="AccessMap — Western MA Library Outreach Planner",
    page_icon="📚",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_processed_data():
    cfg = load_config()
    pdir = resolve_path(cfg["paths"]["processed_dir"])
    required = [
        pdir / "tracts.parquet",
        pdir / "outlets.parquet",
        pdir / "candidates.parquet",
        pdir / "data_audit.json",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return cfg, None, None, None, None, missing

    tracts = gpd.read_parquet(pdir / "tracts.parquet")
    outlets = gpd.read_parquet(pdir / "outlets.parquet")
    candidates = gpd.read_parquet(pdir / "candidates.parquet")
    with (pdir / "data_audit.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)
    return cfg, tracts, outlets, candidates, audit, []


def build_map(
    tracts_view: gpd.GeoDataFrame,
    outlets_view: gpd.GeoDataFrame,
    selected_cands: gpd.GeoDataFrame,
    newly_cov_geoids: set[str],
    threshold_km: float,
    color_mode: str,
) -> folium.Map:
    center_lat = float(tracts_view["rep_lat"].mean())
    center_lon = float(tracts_view["rep_lon"].mean())
    m = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles="OpenStreetMap")

    tracts_map = tracts_view.copy()
    tracts_map["coverage_status"] = tracts_map.apply(
        lambda r: (
            "Covered (Existing Library)"
            if r["is_covered_existing"]
            else (
                "Newly Covered (Selected Outreach)"
                if r["geoid"] in newly_cov_geoids
                else "Underserved (Outside Threshold)"
            )
        ),
        axis=1,
    )
    tracts_map["poverty_pct"] = (tracts_map["poverty_rate"] * 100).round(1)
    tracts_map["zero_veh_pct"] = (tracts_map["zero_vehicle_rate"] * 100).round(1)
    tracts_map["no_net_pct"] = (tracts_map["no_internet_rate"] * 100).round(1)
    tracts_map["nearest_km_r"] = tracts_map["nearest_outlet_km"].round(2)
    tracts_map["need_score_r"] = tracts_map["access_need_score"].round(3)

    status_colors = {
        "Covered (Existing Library)": "#cbd5e1",
        "Newly Covered (Selected Outreach)": "#22c55e",
        "Underserved (Outside Threshold)": "#ef4444",
    }

    def style_fn(feature):
        props = feature["properties"]
        if color_mode == "Coverage Status":
            fill = status_colors.get(props["coverage_status"], "#e2e8f0")
            opacity = 0.55 if props["coverage_status"] != "Covered (Existing Library)" else 0.25
        else:
            score = float(props.get("need_score_r") or 0.0)
            if score >= 0.65:
                fill = "#b91c1c"
            elif score >= 0.45:
                fill = "#f97316"
            elif score >= 0.25:
                fill = "#facc15"
            else:
                fill = "#93c5fd"
            opacity = 0.55
        return {
            "fillColor": fill,
            "color": "#475569",
            "weight": 0.7,
            "fillOpacity": opacity,
        }

    geojson_cols = [
        "geoid",
        "tract_name",
        "county_name",
        "population",
        "nearest_km_r",
        "poverty_pct",
        "zero_veh_pct",
        "no_net_pct",
        "need_score_r",
        "coverage_status",
        "any_missing_indicator",
        "geometry",
    ]
    folium.GeoJson(
        tracts_map[geojson_cols].__geo_interface__,
        name="Census Tracts",
        style_function=style_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "tract_name",
                "county_name",
                "population",
                "coverage_status",
                "nearest_km_r",
                "need_score_r",
                "poverty_pct",
                "zero_veh_pct",
                "no_net_pct",
            ],
            aliases=[
                "Tract:",
                "County:",
                "Population:",
                "Status:",
                "Nearest Library (km):",
                "Access Need Score:",
                "Poverty (%):",
                "Zero-Vehicle (%):",
                "No Internet (%):",
            ],
            localize=True,
        ),
    ).add_to(m)

    # Existing physical library outlets
    outlet_group = folium.FeatureGroup(name="Existing Physical Library Outlets")
    phys_outlets = outlets_view[outlets_view["is_physical_outlet"]]
    for _, row in phys_outlets.iterrows():
        hrs = f"{row['annual_hours']:,.0f} hrs/yr" if pd.notna(row["annual_hours"]) else "Hours missing"
        gscore = f"{row['geoscore']:.0f}" if pd.notna(row["geoscore"]) else "N/A"
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4.5,
            color="#1d4ed8",
            fill=True,
            fill_color="#3b82f6",
            fill_opacity=0.85,
            popup=folium.Popup(
                f"<b>{row['lib_name']}</b><br>{row['city']} ({row['county_name']})<br>"
                f"Type: {row['outlet_type']} | {hrs}<br>Geocode score: {gscore}",
                max_width=260,
            ),
        ).add_to(outlet_group)
    outlet_group.add_to(m)

    # Selected hypothetical outreach stops + coverage radius
    if not selected_cands.empty:
        stop_group = folium.FeatureGroup(name="Selected Outreach Stops (Hypothetical)")
        for rank, (_, row) in enumerate(selected_cands.iterrows(), start=1):
            folium.Circle(
                location=[row["latitude"], row["longitude"]],
                radius=threshold_km * 1000.0,
                color="#15803d",
                weight=1.5,
                dash_array="5,5",
                fill=True,
                fill_color="#22c55e",
                fill_opacity=0.10,
            ).add_to(stop_group)
            folium.Marker(
                location=[row["latitude"], row["longitude"]],
                icon=folium.Icon(color="red", icon="star"),
                popup=folium.Popup(
                    f"<b>Stop #{rank}: {row['label']}</b><br>"
                    f"ID: {row['candidate_id']}<br>"
                    f"Type: Hypothetical tract hub<br>"
                    f"Illustrative cost: ${row['cost_usd']:,.0f}",
                    max_width=260,
                ),
            ).add_to(stop_group)
        stop_group.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def main() -> None:
    cfg, tracts, outlets, candidates, audit, missing = load_processed_data()

    st.title("📚 AccessMap — Western MA Library Outreach")
    st.caption(
        "Evidence-driven geospatial access measurement and constrained Maximum Coverage optimization "
        "(IMLS PLS FY2023 + US Census ACS 5-Year 2023 + TIGER/Line 2023)."
    )

    if missing:
        st.error(
            f"Processed data artifacts not found ({', '.join(missing)}). "
            "Run the reproducible pipeline first:\n\n"
            "`python -m scripts.run_pipeline`"
        )
        return

    defaults = cfg["defaults"]
    all_counties = sorted(tracts["county_name"].unique().tolist())

    # Sidebar scenario controls
    st.sidebar.header("Scenario Controls")
    selected_counties = st.sidebar.multiselect(
        "Counties",
        options=all_counties,
        default=all_counties,
    )
    if not selected_counties:
        st.warning("Select at least one county in the sidebar to run a scenario.")
        return

    threshold_km = st.sidebar.slider(
        "Coverage Travel Threshold (km)",
        min_value=1.5,
        max_value=15.0,
        value=float(defaults["coverage_threshold_km"]),
        step=0.5,
        help="Tracts whose representative point is within this distance of a library or outreach stop are counted as covered.",
    )
    st.sidebar.caption(f"≈ {threshold_km * 0.621371:.1f} miles")

    distance_mode = st.sidebar.radio(
        "Distance Proxy",
        options=["Straight-line (1.0x)", "Road-detour proxy (1.25x)"],
        index=0,
    )
    detour_factor = 1.0 if "1.0x" in distance_mode else 1.25

    max_stops_k = st.sidebar.slider(
        "Max New Outreach Stops (K)",
        min_value=1,
        max_value=15,
        value=int(defaults["max_stops_k"]),
        step=1,
    )
    cost_per_stop = float(defaults["cost_per_stop_usd"])
    budget_usd = st.sidebar.slider(
        "Outreach Scenario Budget (USD, hypothetical)",
        min_value=25_000,
        max_value=500_000,
        value=int(defaults["budget_usd"]),
        step=25_000,
        format="$%d",
    )
    enforce_equity = st.sidebar.checkbox(
        "Enforce County Equity (>=1 stop per selected county)",
        value=False,
    )
    min_per_county = 1 if enforce_equity else 0

    st.sidebar.subheader("Transparent Access Need Weights")
    w_dist = st.sidebar.slider("Distance to nearest library", 0.0, 1.0, float(defaults["weights"]["distance"]), 0.05)
    w_veh = st.sidebar.slider("Zero-vehicle households", 0.0, 1.0, float(defaults["weights"]["zero_vehicle"]), 0.05)
    w_pov = st.sidebar.slider("Poverty rate", 0.0, 1.0, float(defaults["weights"]["poverty"]), 0.05)
    w_net = st.sidebar.slider("No-internet households", 0.0, 1.0, float(defaults["weights"]["no_internet"]), 0.05)

    if (w_dist + w_veh + w_pov + w_net) <= 0:
        st.sidebar.error("At least one need weight must be > 0.")
        return
    norm_w = normalize_weights(
        {"distance": w_dist, "zero_vehicle": w_veh, "poverty": w_pov, "no_internet": w_net}
    )
    st.sidebar.caption(
        f"Normalized: Dist {norm_w['distance']:.2f} | Veh {norm_w['zero_vehicle']:.2f} | "
        f"Pov {norm_w['poverty']:.2f} | Net {norm_w['no_internet']:.2f}"
    )

    color_mode = st.sidebar.radio(
        "Map Shading",
        options=["Coverage Status", "Access Need Score"],
        index=0,
    )

    # Filter geography (compute nearest outlet against ALL Western MA physical outlets so border tracts aren't distorted!)
    tracts_all_dist = compute_nearest_outlet(tracts, outlets, detour_factor=detour_factor)
    tracts_sub = tracts_all_dist[tracts_all_dist["county_name"].isin(selected_counties)].copy().reset_index(drop=True)
    tracts_scored = compute_access_scores(tracts_sub, weights=norm_w, threshold_km=threshold_km)
    outlets_sub = outlets[outlets["county_name"].isin(selected_counties)].copy().reset_index(drop=True)
    cands_sub = candidates[candidates["county_name"].isin(selected_counties)].copy().reset_index(drop=True)

    A = build_coverage_matrix(tracts_scored, cands_sub, threshold_km=threshold_km, detour_factor=detour_factor)

    # Run baselines + CP-SAT optimization under identical scenario constraints
    res_existing = select_existing_only(tracts_scored, cands_sub, A)
    res_random = select_random_seeded(tracts_scored, cands_sub, A, max_stops_k, budget_usd, seed=int(defaults["random_seed"]))
    res_pop_greedy = select_population_greedy(tracts_scored, cands_sub, A, max_stops_k, budget_usd)
    res_need_greedy = select_need_greedy(tracts_scored, cands_sub, A, max_stops_k, budget_usd)
    res_opt = solve_max_coverage(
        tracts_scored,
        cands_sub,
        A,
        max_stops_k=max_stops_k,
        budget_usd=budget_usd,
        min_stops_per_county=min_per_county,
        use_weighted_population=True,
        strategy_name="Optimized (CP-SAT)",
    )

    # Infeasibility notice
    if res_opt.status == "INFEASIBLE":
        st.error(f"**Infeasible Scenario:** {res_opt.infeasibility_reason}")

    # KPI Row (3 crisp columns so numbers never truncate on laptop viewports)
    c1, c2, c3 = st.columns(3)
    c1.metric("Existing Coverage", f"{res_existing.existing_coverage_pct:.1f}%", f"{res_existing.existing_covered_pop:,.0f} residents", delta_color="off")
    delta_pct = res_opt.total_coverage_pct - res_existing.existing_coverage_pct
    c2.metric("Optimized Coverage", f"{res_opt.total_coverage_pct:.1f}%", f"+{delta_pct:.1f} pp")
    c3.metric("Newly Covered Pop.", f"{res_opt.newly_covered_pop:,.0f}", f"{res_opt.newly_covered_tracts} tracts", delta_color="off")
    st.caption(
        f"**Uncovered Remaining:** {res_opt.uncovered_pop_remaining:,.0f} residents  |  "
        f"**Hypothetical Spend:** ${res_opt.total_cost_usd:,.0f}  |  "
        f"**Solver:** `{res_opt.status}` ({res_opt.runtime_sec * 1000:.1f} ms)"
    )

    # Map + Selected Stops
    selected_cands = cands_sub.iloc[res_opt.selected_indices].copy() if res_opt.selected_indices else cands_sub.iloc[0:0].copy()
    if res_opt.selected_indices:
        newly_mask = (~tracts_scored["is_covered_existing"].to_numpy()) & A[:, res_opt.selected_indices].any(axis=1)
        newly_cov_geoids = set(tracts_scored.loc[newly_mask, "geoid"].tolist())
    else:
        newly_cov_geoids = set()

    st.subheader("Interactive Access & Outreach Map")
    fmap = build_map(
        tracts_scored,
        outlets_sub,
        selected_cands,
        newly_cov_geoids,
        threshold_km=threshold_km,
        color_mode=color_mode,
    )
    st_folium(fmap, width=None, height=520, returned_objects=[])

    # Strategy Comparison Table
    st.subheader("Equal-Budget Placement Strategy Comparison")
    comp_rows = []
    for r in [res_existing, res_random, res_pop_greedy, res_need_greedy, res_opt]:
        comp_rows.append(
            {
                "Strategy": r.strategy,
                "Status": r.status,
                "Stops": r.num_stops,
                "Cost (USD)": r.total_cost_usd,
                "Total Coverage (%)": r.total_coverage_pct,
                "Newly Covered Pop.": round(r.newly_covered_pop, 0),
                "Newly Covered Weighted Pop.": round(r.newly_covered_weighted_pop, 1),
                "Uncovered Remaining": round(r.uncovered_pop_remaining, 0),
                "Runtime (s)": r.runtime_sec,
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # County Equity Breakdown + Selected Stops side-by-side
    col_left, col_right = st.columns([1.1, 1.0])
    with col_left:
        st.subheader("County-Level Coverage Equity")
        eq_df = pd.DataFrame(res_opt.county_summary)
        if not eq_df.empty:
            plot_eq = eq_df.melt(
                id_vars=["county_name"],
                value_vars=["existing_cov_pct", "final_cov_pct"],
                var_name="Scenario",
                value_name="Coverage (%)",
            )
            plot_eq["Scenario"] = plot_eq["Scenario"].map(
                {"existing_cov_pct": "Existing Outlets", "final_cov_pct": "With Optimized Outreach"}
            )
            fig = px.bar(
                plot_eq,
                x="county_name",
                y="Coverage (%)",
                color="Scenario",
                barmode="group",
                range_y=[0, 105],
                labels={"county_name": "County"},
            )
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Selected Outreach Stops (Hypothetical)")
        if selected_cands.empty:
            st.info("No outreach stops selected under the current scenario constraints.")
        else:
            export_stops = selected_cands[
                ["candidate_id", "label", "county_name", "candidate_type", "cost_usd", "latitude", "longitude"]
            ].copy()
            st.dataframe(export_stops, use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Selected Stops CSV",
                data=export_stops.to_csv(index=False).encode("utf-8"),
                file_name="accessmap_selected_stops.csv",
                mime="text/csv",
            )
            dl2.download_button(
                "Download Strategy Summary CSV",
                data=comp_df.to_csv(index=False).encode("utf-8"),
                file_name="accessmap_scenario_summary.csv",
                mime="text/csv",
            )

    # Assumptions, Data Quality & Ethical Limitations
    with st.expander("Assumptions, Data Quality & Ethical Limitations", expanded=False):
        st.markdown(
            f"""
            - **Data provenance**: US Census TIGER/Line 2023 + ACS 5-Year 2023 ({audit['tracts']['joined_tracts_count']} tracts, {audit['tracts']['acs_join_coverage_pct']}% join coverage) and IMLS Public Libraries Survey FY2023 ({audit['outlets']['physical_fixed_outlets']} active physical outlets; median geocode score: {audit['outlets']['median_geoscore']}).
            - **Missingness**: {audit['tracts']['missing_poverty_tracts']} tract(s) missing poverty rate, {audit['tracts']['missing_zero_vehicle_tracts']} missing zero-vehicle rate, {audit['tracts']['missing_no_internet_tracts']} missing internet rate; {audit['outlets']['missing_hours_outlets']} outlet(s) missing reported annual hours.
            - **Hypothetical stops & costs**: Candidate outreach stops are placed at populated tract representative points with an illustrative ${cost_per_stop:,.0f}/stop cost. Real site suitability, parking, and budgets require local stakeholder review.
            - **Ethical boundary**: Access scores use aggregate neighborhood indicators only—never individual profiles. Simulated coverage improvements represent proposed planning scenarios, not validated community impact.
            """
        )


if __name__ == "__main__":
    main()
