"""Dual 'What-If' Logistics Routing Simulator (Citywide 18-District Heatmap + Hub-to-District O-D).

Engineered for Hong Kong delivery & freight operations (Lalamove, Keeta, SF Express, air cargo):
- Simulates HKO weather scenarios (Clear, Heavy Rain, Amber/Red/Black Rainstorm, T3, T8)
- Propagates upstream corridor incidents through the directed HK road spillover graph
- Evaluates Primary vs Alternate Cross-Harbour/Tunnel routes, ETA buffer (+mins / +%),
  predicted recovery time (using trained LightGBM/XGBoost model when available or calibrated
  structural fallback), and SLA breach risk across all 18 districts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from hk_resilience.config import CorridorConfig, LogisticsHubConfig, NetworkTopology


@dataclass(frozen=True)
class WeatherScenarioPreset:
    code: str
    label: str
    default_rainfall_mm_hr: float
    weather_severity_tier: int
    tc_multiplier: float
    advisory: str


SCENARIO_PRESETS: dict[str, WeatherScenarioPreset] = {
    "CLEAR": WeatherScenarioPreset(
        code="CLEAR",
        label="Clear / Dry",
        default_rainfall_mm_hr=0.0,
        weather_severity_tier=0,
        tc_multiplier=0.0,
        advisory="Normal dispatch cadence; standard peak buffers apply.",
    ),
    "HEAVY_RAIN": WeatherScenarioPreset(
        code="HEAVY_RAIN",
        label="Heavy Showers (15-29 mm/hr)",
        default_rainfall_mm_hr=22.0,
        weather_severity_tier=1,
        tc_multiplier=0.0,
        advisory="Monitor NT expressways & bus bunching on tunnel approaches.",
    ),
    "WRAINA": WeatherScenarioPreset(
        code="WRAINA",
        label="Amber Rainstorm Warning (WRAINA)",
        default_rainfall_mm_hr=40.0,
        weather_severity_tier=2,
        tc_multiplier=0.0,
        advisory="Apply 15-30% cross-harbour ETA buffer; pre-stage riders near CBD.",
    ),
    "WRAINR": WeatherScenarioPreset(
        code="WRAINR",
        label="Red Rainstorm Warning (WRAINR)",
        default_rainfall_mm_hr=62.0,
        weather_severity_tier=3,
        tc_multiplier=0.0,
        advisory="Reroute around Tolo Hwy / CHT; notify enterprise clients of +20-40 min SLA cushion.",
    ),
    "WRAINB": WeatherScenarioPreset(
        code="WRAINB",
        label="Black Rainstorm Warning (WRAINB)",
        default_rainfall_mm_hr=88.0,
        weather_severity_tier=4,
        tc_multiplier=0.0,
        advisory="High flood/gridlock risk; pause two-wheeler dispatch & protect critical cold-chain only.",
    ),
    "TC3": WeatherScenarioPreset(
        code="TC3",
        label="Typhoon Signal No. 3 (TC3)",
        default_rainfall_mm_hr=36.0,
        weather_severity_tier=3,
        tc_multiplier=0.26,
        advisory="High wind restrictions on Tsing Ma / Stonecutters Bridge; shift cargo to sheltered routes.",
    ),
    "TC8": WeatherScenarioPreset(
        code="TC8",
        label="Typhoon Signal No. 8 (TC8)",
        default_rainfall_mm_hr=68.0,
        weather_severity_tier=5,
        tc_multiplier=0.62,
        advisory="Severe gale & public transit suspension; halt standard delivery SLAs immediately.",
    ),
}


@dataclass(frozen=True)
class SimulatedCorridorState:
    link_id: str
    corridor_name: str
    corridor_group: str
    district_code: str
    region: str
    baseline_speed_kmh: float
    simulated_speed_kmh: float
    disruption_ratio: float
    upstream_spillover_contrib: float
    predicted_recovery_min: float
    resilience_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulatedDistrictState:
    district_code: str
    district_name_en: str
    district_name_tc: str
    region: str
    lat: float
    lon: float
    avg_disruption_ratio: float
    eta_buffer_pct: float
    predicted_recovery_min: float
    bus_bunching_rate: float
    resilience_index: float
    top_bottleneck_corridor: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HubDeliverySimulation:
    hub_id: str
    hub_name: str
    dest_district_code: str
    dest_district_name: str
    dest_region: str
    scenario_code: str
    hour_hkt: int
    baseline_eta_min: float
    simulated_eta_min: float
    recommended_buffer_min: float
    recommended_buffer_pct: float
    alternate_eta_min: float | None
    alternate_savings_min: float
    recommended_route_label: str
    primary_corridors: tuple[str, ...]
    top_bottleneck_link: str
    top_bottleneck_name: str
    predicted_recovery_min: float
    sla_window_min: int
    sla_breach_probability: float
    sla_risk_band: str
    driver_attribution: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def _diurnal_baseline_drag(corridor: CorridorConfig, hour_hkt: int, is_weekend: bool) -> float:
    h = float(hour_hkt) + 0.5
    if is_weekend:
        return 0.08 + 0.16 * math.exp(-0.5 * ((h - 14.5) / 2.6) ** 2)
    am = math.exp(-0.5 * ((h - 8.6) / 1.05) ** 2) * (1.18 if corridor.direction in {"SB", "WB"} else 0.88)
    pm = math.exp(-0.5 * ((h - 18.25) / 1.25) ** 2) * (1.20 if corridor.direction in {"NB", "EB"} else 0.94)
    tunnel = 1.15 if corridor.is_cross_harbour or corridor.road_type == "TUNNEL" else 1.0
    return (0.06 + 0.30 * am + 0.34 * pm) * tunnel


def simulate_citywide_scenario(
    topology: NetworkTopology,
    scenario_code: str = "WRAINA",
    rainfall_mm_hr: float | None = None,
    hour_hkt: int = 17,
    is_weekend: bool = False,
    incident_corridor_id: str | None = None,
    trained_model: Any | None = None,
) -> tuple[list[SimulatedCorridorState], list[SimulatedDistrictState]]:
    """Run citywide stress test across all 36 corridors & 18 districts with 2-hop graph spillover."""
    preset = SCENARIO_PRESETS.get(scenario_code.upper(), SCENARIO_PRESETS["WRAINA"])
    rain = preset.default_rainfall_mm_hr if rainfall_mm_hr is None else max(0.0, float(rainfall_mm_hr))
    is_peak = (not is_weekend) and ((7 <= hour_hkt <= 9) or (17 <= hour_hkt <= 19))

    # Pass 1: Direct weather + incident disruption shock per corridor
    direct_shock: dict[str, float] = {}
    base_drag: dict[str, float] = {}
    for c in topology.corridors:
        b_drag = _diurnal_baseline_drag(c, hour_hkt, is_weekend)
        base_drag[c.link_id] = b_drag
        rain_term = (0.0065 * rain + 0.000044 * (rain ** 2)) * c.rain_sensitivity
        bridge_wind = 0.22 if (preset.tc_multiplier > 0 and c.link_id in {"NORTH_LANTAU_EB", "NORTH_LANTAU_WB"}) else 0.0
        peak_amp = 1.18 if is_peak else 0.92
        inc_term = 0.48 if (incident_corridor_id and c.link_id == incident_corridor_id) else 0.0
        direct_shock[c.link_id] = (rain_term + preset.tc_multiplier + bridge_wind) * peak_amp + inc_term

    # Pass 2: Two-hop directed spillover propagation along HK corridor graph
    spillover_1: dict[str, float] = {c.link_id: 0.0 for c in topology.corridors}
    for edge in topology.corridor_edges:
        spillover_1[edge.downstream] = min(
            0.55,
            spillover_1.get(edge.downstream, 0.0) + edge.weight * 0.32 * direct_shock.get(edge.upstream, 0.0),
        )
    spillover_2: dict[str, float] = dict(spillover_1)
    for edge in topology.corridor_edges:
        spillover_2[edge.downstream] = min(
            0.70,
            spillover_2.get(edge.downstream, 0.0) + edge.weight * 0.16 * spillover_1.get(edge.upstream, 0.0),
        )

    corridor_states: list[SimulatedCorridorState] = []
    by_district: dict[str, list[SimulatedCorridorState]] = {d.code: [] for d in topology.districts}

    for c in topology.corridors:
        b_drag = base_drag[c.link_id]
        base_speed = c.free_flow_kmh / (1.0 + b_drag)
        total_excess = direct_shock[c.link_id] + spillover_2[c.link_id]
        sim_speed = max(6.5, base_speed / (1.0 + total_excess))
        disruption_ratio = round((base_speed / sim_speed) - 1.0, 4)

        # Predicted bottleneck recovery minutes (LightGBM/XGBoost if provided, else calibrated physics formula)
        if trained_model is not None and disruption_ratio >= 0.12:
            try:
                import pandas as pd

                from hk_resilience.ml.features import (
                    FEATURE_COLUMNS,
                    REGION_ENCODING,
                    ROAD_TYPE_ENCODING,
                )

                h_rad = 2.0 * math.pi * (hour_hkt + 0.5) / 24.0
                row = {
                    "disruption_ratio": disruption_ratio,
                    "speed_drop_pct": max(0.0, (base_speed - sim_speed) / max(base_speed, 1.0)),
                    "own_disruption_lag_15m": disruption_ratio * 0.85,
                    "own_disruption_lag_30m": disruption_ratio * 0.65,
                    "own_disruption_lag_45m": disruption_ratio * 0.45,
                    "disruption_velocity_15m": disruption_ratio * 0.15,
                    "upstream_disruption_lag_15m": spillover_2[c.link_id],
                    "upstream_disruption_lag_30m": spillover_1[c.link_id] * 0.8,
                    "upstream_max_disruption_lag_15m": spillover_2[c.link_id] * 1.15,
                    "upstream_speed_drop_pct": min(0.75, spillover_2[c.link_id] * 0.5),
                    "citywide_avg_disruption_ratio": min(1.5, rain * 0.008 + preset.tc_multiplier),
                    "rainfall_mm_hr": rain,
                    "rainfall_1h_avg_mm_hr": rain * 0.9,
                    "citywide_max_rainfall_mm_hr": rain * 1.1,
                    "weather_severity_tier": float(preset.weather_severity_tier),
                    "thunderstorm_flag": 1.0 if rain >= 15.0 else 0.0,
                    "corridor_bus_bunching_rate": min(0.85, 0.05 + 0.35 * disruption_ratio),
                    "corridor_bus_headway_excess_min": min(20.0, 6.0 * disruption_ratio),
                    "hour_sin": math.sin(h_rad),
                    "hour_cos": math.cos(h_rad),
                    "is_weekend_int": 1.0 if is_weekend else 0.0,
                    "is_peak_hour_int": 1.0 if is_peak else 0.0,
                    "is_cross_harbour_int": 1.0 if c.is_cross_harbour else 0.0,
                    "length_km": c.length_km,
                    "free_flow_kmh": c.free_flow_kmh,
                    "rain_sensitivity": c.rain_sensitivity,
                    "region_code": float(REGION_ENCODING.get(c.region, 0)),
                    "road_type_code": float(ROAD_TYPE_ENCODING.get(c.road_type, 0)),
                }
                pred_val = float(trained_model.predict(pd.DataFrame([row])[list(FEATURE_COLUMNS)])[0])
                recovery_min = round(max(15.0, min(210.0, pred_val)), 1)
            except Exception:
                recovery_min = _structural_recovery_minutes(
                    disruption_ratio, rain, spillover_2[c.link_id], preset.weather_severity_tier, is_peak, c.is_cross_harbour
                )
        else:
            recovery_min = _structural_recovery_minutes(
                disruption_ratio, rain, spillover_2[c.link_id], preset.weather_severity_tier, is_peak, c.is_cross_harbour
            )

        resilience_score = round(
            max(0.0, min(100.0, 100.0 - disruption_ratio * 58.0 - preset.weather_severity_tier * 4.5)),
            1,
        )
        state = SimulatedCorridorState(
            link_id=c.link_id,
            corridor_name=c.name,
            corridor_group=c.corridor_group,
            district_code=c.district_code,
            region=c.region,
            baseline_speed_kmh=round(base_speed, 1),
            simulated_speed_kmh=round(sim_speed, 1),
            disruption_ratio=disruption_ratio,
            upstream_spillover_contrib=round(spillover_2[c.link_id], 4),
            predicted_recovery_min=recovery_min,
            resilience_score=resilience_score,
        )
        corridor_states.append(state)
        by_district[c.district_code].append(state)

    district_states: list[SimulatedDistrictState] = []
    for d in topology.districts:
        links = by_district[d.code]
        avg_dr = sum(x.disruption_ratio for x in links) / max(len(links), 1)
        max_link = max(links, key=lambda x: x.disruption_ratio)
        avg_rec = sum(x.predicted_recovery_min for x in links) / max(len(links), 1)
        bunching = round(min(0.85, 0.05 + 0.36 * avg_dr + 0.002 * rain), 3)
        res_idx = round(
            max(0.0, min(100.0, 100.0 - avg_dr * 62.0 - bunching * 18.0 - preset.weather_severity_tier * 3.8)),
            1,
        )
        district_states.append(
            SimulatedDistrictState(
                district_code=d.code,
                district_name_en=d.name_en,
                district_name_tc=d.name_tc,
                region=d.region,
                lat=d.lat,
                lon=d.lon,
                avg_disruption_ratio=round(avg_dr, 4),
                eta_buffer_pct=round(max(0.0, avg_dr * 115.0), 1),
                predicted_recovery_min=round(avg_rec, 1),
                bus_bunching_rate=bunching,
                resilience_index=res_idx,
                top_bottleneck_corridor=max_link.corridor_name,
            )
        )
    return corridor_states, district_states


def _structural_recovery_minutes(
    disruption_ratio: float,
    rainfall_mm_hr: float,
    upstream_spillover: float,
    weather_tier: int,
    is_peak: bool,
    is_cross_harbour: bool,
) -> float:
    if disruption_ratio < 0.08:
        return 0.0
    base = 12.0 + 48.0 * disruption_ratio + 0.42 * rainfall_mm_hr + 42.0 * upstream_spillover
    base += 6.0 * weather_tier + (10.0 if is_peak else 0.0) + (8.0 if is_cross_harbour else 0.0)
    return round(max(15.0, min(210.0, base)), 1)


def simulate_hub_to_district(
    topology: NetworkTopology,
    hub_id: str,
    dest_district_code: str,
    scenario_code: str = "WRAINA",
    rainfall_mm_hr: float | None = None,
    hour_hkt: int = 17,
    is_weekend: bool = False,
    sla_window_min: int | None = None,
    incident_corridor_id: str | None = None,
    trained_model: Any | None = None,
) -> HubDeliverySimulation:
    """Simulate delivery ETA, recommended buffer, alternate tunnel routing, and SLA breach risk."""
    hub_map = topology.hub_by_id()
    dist_map = topology.district_by_code()
    if hub_id not in hub_map:
        raise ValueError(f"Unknown hub_id: {hub_id}. Expected one of {sorted(hub_map)}")
    if dest_district_code not in dist_map:
        raise ValueError(f"Unknown dest_district_code: {dest_district_code}")

    hub: LogisticsHubConfig = hub_map[hub_id]
    dest = dist_map[dest_district_code]
    corridor_states, _ = simulate_citywide_scenario(
        topology=topology,
        scenario_code=scenario_code,
        rainfall_mm_hr=rainfall_mm_hr,
        hour_hkt=hour_hkt,
        is_weekend=is_weekend,
        incident_corridor_id=incident_corridor_id,
        trained_model=trained_model,
    )
    c_lookup = {s.link_id: s for s in corridor_states}

    # Estimate realistic road distance & baseline urban logistics travel time (incl. 7 min load/unload)
    straight_km = _haversine_km(hub.lat, hub.lon, dest.lat, dest.lon)
    road_km = max(3.2, straight_km * 1.38)
    crosses_harbour = (hub.district_code in {"CW", "WC", "EA", "SO"}) != (dest.region == "HKI")

    primary_chain = hub.corridors_by_region.get(dest.region, ("CHT_SB",))
    alt_key = f"{dest.region}_ALT"
    alt_chain = hub.corridors_by_region.get(alt_key)

    primary_states = [c_lookup[cid] for cid in primary_chain if cid in c_lookup]
    avg_base_speed = sum(s.baseline_speed_kmh for s in primary_states) / max(len(primary_states), 1)
    avg_sim_speed = sum(s.simulated_speed_kmh for s in primary_states) / max(len(primary_states), 1)

    urban_overhead_min = 8.0 + (4.0 if crosses_harbour else 0.0)
    baseline_eta = urban_overhead_min + (road_km / max(avg_base_speed * 0.72, 12.0)) * 60.0
    sim_eta = urban_overhead_min + (road_km / max(avg_sim_speed * 0.72, 7.0)) * 60.0

    # Safe P85 dispatch buffer (adds 15% safety cushion on top of expected delay)
    expected_delay = max(0.0, sim_eta - baseline_eta)
    rec_buffer_min = round(expected_delay * 1.15, 1)
    rec_buffer_pct = round((rec_buffer_min / max(baseline_eta, 1.0)) * 100.0, 1)

    alt_eta: float | None = None
    alt_savings = 0.0
    route_label = "Primary Corridor"
    if alt_chain:
        alt_states = [c_lookup[cid] for cid in alt_chain if cid in c_lookup]
        if alt_states:
            alt_sim_speed = sum(s.simulated_speed_kmh for s in alt_states) / len(alt_states)
            alt_eta = round(urban_overhead_min + (road_km * 1.07 / max(alt_sim_speed * 0.72, 7.0)) * 60.0, 1)
            alt_savings = round(sim_eta - alt_eta, 1)
            if alt_savings >= 3.5:
                route_label = f"Reroute via Alternate ({alt_chain[-2] if len(alt_chain) >= 2 else alt_chain[0]})"

    bottleneck = max(primary_states, key=lambda s: s.disruption_ratio)
    sla = sla_window_min or hub.default_sla_min
    effective_eta = min(sim_eta, alt_eta) if (alt_eta is not None and alt_savings >= 3.5) else sim_eta

    # Logistic SLA breach probability centered around SLA threshold
    z_score = (effective_eta - sla) / max(6.5, sla * 0.12)
    breach_prob = round(1.0 / (1.0 + math.exp(-z_score)), 3)
    if breach_prob >= 0.75:
        risk_band = "CRITICAL"
    elif breach_prob >= 0.45:
        risk_band = "HIGH"
    elif breach_prob >= 0.20:
        risk_band = "MODERATE"
    else:
        risk_band = "LOW"

    # Driver attribution breakdown (minutes added by Weather vs Upstream Spillover vs Peak Demand)
    preset = SCENARIO_PRESETS.get(scenario_code.upper(), SCENARIO_PRESETS["WRAINA"])
    rain = preset.default_rainfall_mm_hr if rainfall_mm_hr is None else max(0.0, float(rainfall_mm_hr))
    spill_share = min(0.45, bottleneck.upstream_spillover_contrib / max(bottleneck.disruption_ratio, 0.05))
    rain_share = min(0.70, (1.0 - spill_share) * (0.78 if rain > 5.0 or preset.tc_multiplier > 0 else 0.15))
    peak_share = max(0.0, 1.0 - spill_share - rain_share)
    attribution = {
        "Weather & Surface Wetness (+min)": round(expected_delay * rain_share, 1),
        "Upstream Corridor Spillover (+min)": round(expected_delay * spill_share, 1),
        "Peak Demand & Tunnel Queuing (+min)": round(expected_delay * peak_share, 1),
    }

    return HubDeliverySimulation(
        hub_id=hub.hub_id,
        hub_name=hub.name,
        dest_district_code=dest.code,
        dest_district_name=dest.name_en,
        dest_region=dest.region,
        scenario_code=preset.code,
        hour_hkt=hour_hkt,
        baseline_eta_min=round(baseline_eta, 1),
        simulated_eta_min=round(sim_eta, 1),
        recommended_buffer_min=rec_buffer_min,
        recommended_buffer_pct=rec_buffer_pct,
        alternate_eta_min=alt_eta,
        alternate_savings_min=max(0.0, alt_savings),
        recommended_route_label=route_label,
        primary_corridors=primary_chain,
        top_bottleneck_link=bottleneck.link_id,
        top_bottleneck_name=bottleneck.corridor_name,
        predicted_recovery_min=bottleneck.predicted_recovery_min,
        sla_window_min=sla,
        sla_breach_probability=breach_prob,
        sla_risk_band=risk_band,
        driver_attribution=attribution,
    )


def simulate_hub_dispatch_matrix(
    topology: NetworkTopology,
    hub_id: str,
    scenario_code: str = "WRAINA",
    rainfall_mm_hr: float | None = None,
    hour_hkt: int = 17,
    is_weekend: bool = False,
    sla_window_min: int | None = None,
    incident_corridor_id: str | None = None,
    trained_model: Any | None = None,
) -> list[HubDeliverySimulation]:
    """Simulate delivery ETAs & SLA breach risks from one hub to all 18 Hong Kong districts."""
    return [
        simulate_hub_to_district(
            topology=topology,
            hub_id=hub_id,
            dest_district_code=d.code,
            scenario_code=scenario_code,
            rainfall_mm_hr=rainfall_mm_hr,
            hour_hkt=hour_hkt,
            is_weekend=is_weekend,
            sla_window_min=sla_window_min,
            incident_corridor_id=incident_corridor_id,
            trained_model=trained_model,
        )
        for d in topology.districts
    ]
