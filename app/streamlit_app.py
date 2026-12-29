"""Streamlit Executive BI & Geospatial Dashboard — Hong Kong Transit & Weather Resilience Index."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from hk_resilience.config import DEFAULT_GEOJSON_PATH, DEFAULT_PROJECT_ROOT, load_topology
from hk_resilience.ml.simulator import (
    SCENARIO_PRESETS,
    simulate_citywide_scenario,
    simulate_hub_dispatch_matrix,
    simulate_hub_to_district,
)

st.set_page_config(
    page_title="HK Transit & Weather Resilience Index",
    page_icon="🇭🇰",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = DEFAULT_PROJECT_ROOT / "data" / "warehouse" / "hk_resilience.duckdb"
MODELS_DIR = DEFAULT_PROJECT_ROOT / "models"


@st.cache_resource
def get_topology() -> Any:
    return load_topology()


@st.cache_data
def get_geojson() -> dict[str, Any]:
    return json.loads(DEFAULT_GEOJSON_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def get_trained_model() -> Any | None:
    model_file = MODELS_DIR / "recovery_model.pkl"
    if not model_file.exists():
        return None
    with model_file.open("rb") as handle:
        return pickle.load(handle)["model"]


@st.cache_data(ttl=300)
def query_duckdb(sql: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        return conn.execute(sql).df()
    finally:
        conn.close()


def _load_json_artifact(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_overview_tab(topology: Any, geojson: dict[str, Any], data_mode_filter: str) -> None:
    st.subheader("Hong Kong 18-District Resilience Heatmap & Corridor Telemetry")

    where_clause = "" if data_mode_filter == "All (Live + Bootstrap)" else f"WHERE data_source = '{data_mode_filter.lower()}'"
    latest_district_df = query_duckdb(
        f"""
        WITH ranked AS (
            SELECT *, MAX(time_bucket_15m) OVER () AS latest_ts
            FROM gold_district_resilience_15m
            {where_clause}
        )
        SELECT * FROM ranked WHERE time_bucket_15m = latest_ts
        ORDER BY district_resilience_index ASC
        """
    )

    if latest_district_df.empty:
        st.info(
            "DuckDB warehouse not populated yet. Showing live simulation preview — run "
            "`hk-resilience bootstrap && hk-resilience transform` to load historical & live snapshots."
        )
        _, sim_districts = simulate_citywide_scenario(topology, scenario_code="WRAINA", hour_hkt=18)
        latest_district_df = pd.DataFrame([d.to_dict() for d in sim_districts]).rename(
            columns={
                "resilience_index": "district_resilience_index",
                "bus_bunching_rate": "avg_bus_bunching_rate",
            }
        )
        latest_district_df["rainfall_mm_hr"] = 38.0
        latest_district_df["rainstorm_code"] = "WRAINA"
        latest_district_df["congested_links"] = (latest_district_df["avg_disruption_ratio"] >= 0.25).astype(int)
        latest_district_df["data_source"] = "preview"

    # Executive KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    city_idx = float(latest_district_df["district_resilience_index"].mean())
    avg_dr = float(latest_district_df["avg_disruption_ratio"].mean()) * 100.0
    max_rain = float(latest_district_df["rainfall_mm_hr"].max())
    avg_bunch = float(latest_district_df["avg_bus_bunching_rate"].mean()) * 100.0
    congested = int(latest_district_df["congested_links"].sum())

    c1.metric("Citywide Resilience Index", f"{city_idx:.1f} / 100", delta=f"{city_idx - 85.0:+.1f} vs normal")
    c2.metric("Mean Disruption Ratio", f"{avg_dr:+.1f}%", delta_color="inverse")
    c3.metric("Peak District Rainfall", f"{max_rain:.1f} mm/hr")
    c4.metric("Transit Bunching Rate", f"{avg_bunch:.1f}%")
    c5.metric("Congested Road Links", f"{congested} / {len(topology.corridors)}")

    map_col, detail_col = st.columns([1.45, 1.0])
    with map_col:
        metric_choice = st.radio(
            "Map Metric",
            ["District Resilience Index (0-100)", "Disruption Ratio (%)", "Rainfall (mm/hr)"],
            horizontal=True,
        )
        plot_df = latest_district_df.copy()
        plot_df["disruption_pct"] = (plot_df["avg_disruption_ratio"] * 100.0).round(1)

        if metric_choice.startswith("District Resilience"):
            color_col, color_scale, rng_c = "district_resilience_index", "RdYlGn", [35, 100]
        elif metric_choice.startswith("Disruption"):
            color_col, color_scale, rng_c = "disruption_pct", "YlOrRd", [0, 80]
        else:
            color_col, color_scale, rng_c = "rainfall_mm_hr", "Blues", [0, 80]

        fig = px.choropleth_mapbox(
            plot_df,
            geojson=geojson,
            locations="district_code",
            featureidkey="properties.district_code",
            color=color_col,
            color_continuous_scale=color_scale,
            range_color=rng_c,
            mapbox_style="carto-darkmatter",
            zoom=9.6,
            center={"lat": 22.34, "lon": 114.14},
            opacity=0.78,
            hover_name="district_name_en",
            hover_data={
                "district_code": True,
                "district_name_tc": True,
                "district_resilience_index": ":.1f",
                "disruption_pct": ":.1f",
                "rainfall_mm_hr": ":.1f",
                "top_bottleneck_corridor": True,
            },
        )
        fig.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=470)
        st.plotly_chart(fig, use_container_width=True)

    with detail_col:
        st.markdown("**Most Disrupted Districts (Latest Snapshot)**")
        display_cols = [
            "district_name_en",
            "district_resilience_index",
            "avg_disruption_ratio",
            "rainfall_mm_hr",
            "top_bottleneck_corridor",
        ]
        st.dataframe(
            latest_district_df[display_cols].rename(
                columns={
                    "district_name_en": "District",
                    "district_resilience_index": "Resilience",
                    "avg_disruption_ratio": "Disruption",
                    "rainfall_mm_hr": "Rain (mm/h)",
                    "top_bottleneck_corridor": "Top Bottleneck",
                }
            ),
            use_container_width=True,
            height=450,
            hide_index=True,
        )

    # Diurnal Baseline vs Storm Disruption Curve
    diurnal_df = query_duckdb(
        """
        SELECT
            hour_of_day,
            corridor_group,
            ROUND(AVG(CASE WHEN weather_severity_tier = 0 THEN disruption_ratio END) * 100, 1) AS dry_disruption_pct,
            ROUND(AVG(CASE WHEN weather_severity_tier >= 2 THEN disruption_ratio END) * 100, 1) AS storm_disruption_pct
        FROM gold_corridor_resilience_15m
        WHERE corridor_group IN (
            'Cross-Harbour Tunnel', 'Eastern Harbour Crossing', 'Western Harbour Crossing',
            'Tolo Highway', 'Kwun Tong Bypass', 'Tuen Mun Road'
        )
        GROUP BY hour_of_day, corridor_group
        ORDER BY hour_of_day
        """
    )
    if not diurnal_df.empty:
        st.markdown("**Diurnal Disruption Profile: Clear Baseline vs. Rainstorm Warnings (Amber/Red/Black)**")
        selected_group = st.selectbox(
            "Inspect Strategic Corridor",
            sorted(diurnal_df["corridor_group"].unique().tolist()),
        )
        sub = diurnal_df[diurnal_df["corridor_group"] == selected_group]
        line_fig = go.Figure()
        line_fig.add_trace(
            go.Scatter(
                x=sub["hour_of_day"],
                y=sub["dry_disruption_pct"],
                mode="lines+markers",
                name="Clear / Dry Baseline (%)",
                line={"color": "#22c55e", "width": 2.5},
            )
        )
        line_fig.add_trace(
            go.Scatter(
                x=sub["hour_of_day"],
                y=sub["storm_disruption_pct"],
                mode="lines+markers",
                name="Rainstorm Warning Active (%)",
                line={"color": "#ef4444", "width": 3},
                fill="tonexty",
                fillcolor="rgba(239, 68, 68, 0.14)",
            )
        )
        line_fig.update_layout(
            xaxis_title="Hour of Day (HKT)",
            yaxis_title="Disruption Ratio vs Historical Median (%)",
            height=300,
            margin={"r": 10, "t": 15, "l": 10, "b": 10},
        )
        st.plotly_chart(line_fig, use_container_width=True)


def render_transit_tab() -> None:
    st.subheader("KMB / LWB & Citybus Headway Regularity & Bunching Monitor")
    bus_df = query_duckdb(
        """
        SELECT
            b.operator,
            b.route,
            r.description,
            b.corridor_link_id,
            ROUND(AVG(b.scheduled_headway_min), 1) AS sched_hw_min,
            ROUND(AVG(b.avg_headway_min), 1) AS actual_hw_min,
            ROUND(AVG(b.headway_excess_min), 1) AS excess_min,
            ROUND(AVG(b.bunching_rate) * 100, 1) AS bunching_pct,
            ROUND(AVG(b.service_gap_rate) * 100, 1) AS gap_pct,
            ROUND(AVG(b.gps_tracked_ratio) * 100, 1) AS gps_pct
        FROM silver_bus_headways_15m b
        INNER JOIN dim_bus_routes r ON b.operator = r.operator AND b.route = r.route
        GROUP BY b.operator, b.route, r.description, b.corridor_link_id
        ORDER BY bunching_pct DESC
        """
    )
    if bus_df.empty:
        st.info("Run `hk-resilience bootstrap && hk-resilience transform` to populate bus headway analytics.")
        return

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        fig = px.bar(
            bus_df,
            x="route",
            y="bunching_pct",
            color="operator",
            hover_data=["description", "sched_hw_min", "actual_hw_min", "gap_pct"],
            title="Route Bunching Rate (%) Across Watched Cross-Harbour & Trunk Routes",
            labels={"route": "Bus Route", "bunching_pct": "Bunching Rate (%)"},
        )
        fig.update_layout(height=390)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(bus_df, use_container_width=True, height=390, hide_index=True)


def render_ml_shap_tab() -> None:
    st.subheader("Bottleneck Recovery Time ML Benchmark & TreeSHAP Cascading Spillovers")
    bench = _load_json_artifact(MODELS_DIR / "benchmark_metrics.json")
    shap_data = _load_json_artifact(MODELS_DIR / "shap_summary.json")

    if not bench or not shap_data:
        st.info("Run `hk-resilience train` after building the DuckDB warehouse to populate LightGBM/XGBoost benchmarks and TreeSHAP explanations.")
        return

    st.markdown(f"**Winning Model:** `{bench['winner_model']}` (Train events: `{bench['train_rows']:,}` | Holdout events: `{bench['holdout_rows']:,}`)")
    st.dataframe(pd.DataFrame(bench["benchmarks"]), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        glob_df = pd.DataFrame(shap_data["global_importance"][:12])
        fig_imp = px.bar(
            glob_df.iloc[::-1],
            x="mean_abs_shap_min",
            y="label",
            orientation="h",
            color="direction_corr",
            color_continuous_scale="RdBu_r",
            title="Global TreeSHAP Drivers of Bottleneck Recovery Time (Minutes)",
            labels={"mean_abs_shap_min": "Mean |SHAP| (min)", "label": "Feature"},
        )
        fig_imp.update_layout(height=420, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        st.plotly_chart(fig_imp, use_container_width=True)

    with right:
        spill_df = pd.DataFrame(shap_data.get("spillover_edges", []))
        if not spill_df.empty:
            spill_df["edge_label"] = spill_df["primary_upstream_driver"] + " -> " + spill_df["link_id"]
            fig_sp = px.bar(
                spill_df.head(10).iloc[::-1],
                x="avg_upstream_shap_min",
                y="edge_label",
                orientation="h",
                color="avg_recovery_min",
                color_continuous_scale="OrRd",
                title="Top Cascading Corridor Spillovers (SHAP Added Recovery Mins)",
                labels={"avg_upstream_shap_min": "Upstream SHAP Impact (+min)", "edge_label": "Upstream -> Downstream"},
            )
            fig_sp.update_layout(height=420, margin={"l": 10, "r": 10, "t": 40, "b": 10})
            st.plotly_chart(fig_sp, use_container_width=True)

    waterfalls = shap_data.get("waterfalls", [])
    if waterfalls:
        st.markdown("**Local Bottleneck SHAP Waterfall Inspector**")
        labels = [f"{w['link_id']} — {w['corridor_name']} ({w['rainstorm_code']}, {w['rainfall_mm_hr']} mm/h)" for w in waterfalls]
        pick = st.selectbox("Select Bottleneck Episode", range(len(waterfalls)), format_func=lambda i: labels[i])
        wf = waterfalls[pick]
        wf_df = pd.DataFrame(wf["top_drivers"])
        fig_wf = px.bar(
            wf_df.iloc[::-1],
            x="shap_min",
            y="label",
            orientation="h",
            color=wf_df.iloc[::-1]["shap_min"] >= 0,
            color_discrete_map={True: "#ef4444", False: "#22c55e"},
            title=f"Base: {wf['base_value_min']} min -> Predicted: {wf['predicted_recovery_min']} min (Actual: {wf['actual_recovery_min']} min)",
            labels={"shap_min": "SHAP Contribution (minutes)", "label": "Driver"},
        )
        fig_wf.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_wf, use_container_width=True)


def render_simulator_tab(topology: Any, geojson: dict[str, Any]) -> None:
    st.subheader("Dual 'What-If' Logistics Routing Simulator")
    st.caption(
        "Simulate HKO rainstorm/typhoon signals and upstream highway incidents to calculate district ETA buffers, "
        "primary vs. alternate tunnel routing, predicted recovery time, and delivery SLA breach probability."
    )

    trained_model = get_trained_model()
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns(5)

    scenario_code = ctrl1.selectbox(
        "Weather Scenario",
        list(SCENARIO_PRESETS.keys()),
        index=2,
        format_func=lambda k: SCENARIO_PRESETS[k].label,
    )
    preset = SCENARIO_PRESETS[scenario_code]
    rainfall = ctrl2.slider("Rainfall Intensity (mm/hr)", 0, 110, int(preset.default_rainfall_mm_hr), step=2)
    hour_hkt = ctrl3.slider("Dispatch Hour (HKT)", 7, 22, 17)
    is_weekend = ctrl4.toggle("Weekend Service", value=False)
    incident_options = ["None"] + [c.link_id for c in topology.corridors]
    incident_pick = ctrl5.selectbox("Upstream Incident Corridor", incident_options)
    incident_id = None if incident_pick == "None" else incident_pick

    st.info(f"**Operational Advisory ({preset.code}):** {preset.advisory}")

    # Part A: Citywide 18-District Stress Test
    sim_corridors, sim_districts = simulate_citywide_scenario(
        topology=topology,
        scenario_code=scenario_code,
        rainfall_mm_hr=float(rainfall),
        hour_hkt=hour_hkt,
        is_weekend=is_weekend,
        incident_corridor_id=incident_id,
        trained_model=trained_model,
    )
    dist_df = pd.DataFrame([d.to_dict() for d in sim_districts]).sort_values("eta_buffer_pct", ascending=False)
    corr_df = pd.DataFrame([c.to_dict() for c in sim_corridors]).sort_values("disruption_ratio", ascending=False)

    left_sim, right_sim = st.columns([1.35, 1.0])
    with left_sim:
        fig_sim_map = px.choropleth_mapbox(
            dist_df,
            geojson=geojson,
            locations="district_code",
            featureidkey="properties.district_code",
            color="eta_buffer_pct",
            color_continuous_scale="YlOrRd",
            range_color=[0, 120],
            mapbox_style="carto-darkmatter",
            zoom=9.5,
            center={"lat": 22.34, "lon": 114.14},
            opacity=0.80,
            hover_name="district_name_en",
            hover_data={
                "eta_buffer_pct": ":.1f",
                "predicted_recovery_min": ":.1f",
                "resilience_index": ":.1f",
                "top_bottleneck_corridor": True,
            },
            title="Citywide 18-District Predicted Delivery ETA Buffer (%)",
        )
        fig_sim_map.update_layout(margin={"r": 0, "t": 35, "l": 0, "b": 0}, height=410)
        st.plotly_chart(fig_sim_map, use_container_width=True)

    with right_sim:
        st.markdown("**Top 10 Impacted Corridors & Recovery Forecast**")
        st.dataframe(
            corr_df.head(10)[
                ["corridor_name", "simulated_speed_kmh", "disruption_ratio", "predicted_recovery_min"]
            ].rename(
                columns={
                    "corridor_name": "Corridor",
                    "simulated_speed_kmh": "Sim Speed (km/h)",
                    "disruption_ratio": "Disruption",
                    "predicted_recovery_min": "Recovery (min)",
                }
            ),
            use_container_width=True,
            height=390,
            hide_index=True,
        )

    st.divider()
    st.markdown("### Hub-to-District Delivery & SLA Dispatch Simulator")
    h1, h2, h3 = st.columns([1.4, 1.2, 0.8])
    hub_ids = [h.hub_id for h in topology.logistics_hubs]
    hub_labels = {h.hub_id: h.name for h in topology.logistics_hubs}
    selected_hub = h1.selectbox("Origin Logistics Hub", hub_ids, format_func=lambda k: hub_labels[k])
    dist_codes = [d.code for d in topology.districts]
    dist_labels = {d.code: f"{d.name_en} ({d.name_tc})" for d in topology.districts}
    selected_dest = h2.selectbox("Target Delivery District", dist_codes, index=0, format_func=lambda k: dist_labels[k])
    default_sla = topology.hub_by_id()[selected_hub].default_sla_min
    sla_window = h3.number_input("SLA Window (min)", min_value=25, max_value=180, value=default_sla, step=5)

    od_result = simulate_hub_to_district(
        topology=topology,
        hub_id=selected_hub,
        dest_district_code=selected_dest,
        scenario_code=scenario_code,
        rainfall_mm_hr=float(rainfall),
        hour_hkt=hour_hkt,
        is_weekend=is_weekend,
        sla_window_min=int(sla_window),
        incident_corridor_id=incident_id,
        trained_model=trained_model,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Baseline ETA", f"{od_result.baseline_eta_min:.1f} min")
    m2.metric(
        "Weather-Adjusted ETA",
        f"{od_result.simulated_eta_min:.1f} min",
        delta=f"+{od_result.recommended_buffer_min:.1f} min buffer",
        delta_color="inverse",
    )
    m3.metric("Predicted Recovery", f"{od_result.predicted_recovery_min:.0f} min")
    m4.metric("SLA Breach Risk", f"{od_result.sla_breach_probability * 100:.0f}%", delta=od_result.sla_risk_band)
    m5.metric(
        "Routing Guidance",
        "Reroute" if od_result.alternate_savings_min >= 3.5 else "Hold Primary",
        delta=f"Saves {od_result.alternate_savings_min:.1f} min" if od_result.alternate_savings_min > 0 else "Optimal",
    )

    attr_col, matrix_col = st.columns([1.0, 1.5])
    with attr_col:
        attr_df = pd.DataFrame(
            [{"Driver": k, "Minutes": v} for k, v in od_result.driver_attribution.items()]
        )
        fig_attr = px.bar(
            attr_df,
            x="Minutes",
            y="Driver",
            orientation="h",
            title=f"Delay Attribution (Top Bottleneck: {od_result.top_bottleneck_link})",
            color="Minutes",
            color_continuous_scale="OrRd",
        )
        fig_attr.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_attr, use_container_width=True)

    with matrix_col:
        matrix = simulate_hub_dispatch_matrix(
            topology=topology,
            hub_id=selected_hub,
            scenario_code=scenario_code,
            rainfall_mm_hr=float(rainfall),
            hour_hkt=hour_hkt,
            is_weekend=is_weekend,
            sla_window_min=int(sla_window),
            incident_corridor_id=incident_id,
            trained_model=trained_model,
        )
        mat_df = pd.DataFrame(
            [
                {
                    "District": r.dest_district_name,
                    "Region": r.dest_region,
                    "Base ETA": r.baseline_eta_min,
                    "Sim ETA": r.simulated_eta_min,
                    "Buffer (+m)": r.recommended_buffer_min,
                    "Recovery (m)": r.predicted_recovery_min,
                    "SLA Risk": r.sla_risk_band,
                    "Route Advice": r.recommended_route_label,
                }
                for r in matrix
            ]
        ).sort_values("Buffer (+m)", ascending=False)
        st.markdown(f"**Full 18-District Dispatch Schedule from {hub_labels[selected_hub]}**")
        st.dataframe(mat_df, use_container_width=True, height=280, hide_index=True)
        st.download_button(
            "Download 18-District Dispatch Buffer CSV",
            data=mat_df.to_csv(index=False).encode("utf-8"),
            file_name=f"hk_dispatch_buffers_{selected_hub}_{scenario_code}_{hour_hkt:02d}h.csv",
            mime="text/csv",
        )


def main() -> None:
    topology = get_topology()
    geojson = get_geojson()

    st.sidebar.title("HK Resilience Control")
    st.sidebar.caption("DATA.GOV.HK · Transport Dept · KMB/CTB · HKO")
    data_mode = st.sidebar.selectbox(
        "Warehouse Data Filter",
        ["All (Live + Bootstrap)", "Live", "Bootstrap"],
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Pipeline Commands**\n"
        "- `hk-resilience ingest --source all`\n"
        "- `hk-resilience transform`\n"
        "- `hk-resilience train`\n"
        "- `hk-resilience export-pbi`"
    )

    st.title("Hong Kong Transit & Weather Resilience Index")
    st.caption(
        "Real-time geospatial pipeline, DuckDB SQL analytics, LightGBM/XGBoost + TreeSHAP recovery modeling, "
        "and urban logistics scenario simulation."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "18-District Heatmap",
            "Public Transit Headways",
            "ML Recovery & SHAP Spillovers",
            "What-If Logistics Simulator",
        ]
    )
    with tab1:
        render_overview_tab(topology, geojson, data_mode)
    with tab2:
        render_transit_tab()
    with tab3:
        render_ml_shap_tab()
    with tab4:
        render_simulator_tab(topology, geojson)


if __name__ == "__main__":
    main()
