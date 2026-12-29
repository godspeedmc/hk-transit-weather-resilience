"""Calibrated 21-day Hong Kong traffic, bus headway, and HKO weather bootstrap generator.

Produces transparently labeled `data_source='bootstrap'` snapshots spanning 15-minute
peak-hour intervals (07:00-22:00 HKT) with authentic Hong Kong diurnal peaks, rainstorm/T3
episodes, and directed upstream-to-downstream corridor spillover propagation so SQL
window baselines, LightGBM/XGBoost recovery models, TreeSHAP spillover analysis, and
the Streamlit dashboard work end-to-end immediately while live cron data accumulates.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from hk_resilience.config import CorridorConfig, NetworkTopology
from hk_resilience.ingest.bus_eta import BusHeadwaySnapshotRecord
from hk_resilience.ingest.hko_weather import (
    DistrictWeatherRecord,
    WeatherWarningState,
    compute_weather_severity_tier,
)
from hk_resilience.ingest.td_traffic import TrafficSnapshotRecord

HKT = timezone(timedelta(hours=8))


@dataclass
class BootstrapBundle:
    traffic_records: list[TrafficSnapshotRecord]
    bus_records: list[BusHeadwaySnapshotRecord]
    weather_records: list[DistrictWeatherRecord]
    warning_records: list[WeatherWarningState]


def _diurnal_congestion_factor(corridor: CorridorConfig, hour_float: float, is_weekend: bool) -> float:
    """Realistic HK bimodal AM/PM weekday peaks vs weekend midday shopping peaks."""
    if is_weekend:
        midday = math.exp(-0.5 * ((hour_float - 14.5) / 2.6) ** 2)
        evening = math.exp(-0.5 * ((hour_float - 19.0) / 1.8) ** 2)
        base = 0.08 + 0.19 * midday + 0.14 * evening
    else:
        am_peak = math.exp(-0.5 * ((hour_float - 8.6) / 1.05) ** 2)
        pm_peak = math.exp(-0.5 * ((hour_float - 18.25) / 1.25) ** 2)
        lunch = math.exp(-0.5 * ((hour_float - 13.0) / 1.5) ** 2)
        # Inbound/SB links hit harder in AM; outbound/NB/EB hit harder in PM
        am_bias = 1.20 if corridor.direction in {"SB", "WB"} else 0.88
        pm_bias = 1.22 if corridor.direction in {"NB", "EB"} else 0.96
        tunnel_premium = 1.18 if corridor.is_cross_harbour or corridor.road_type == "TUNNEL" else 1.0
        base = (0.06 + 0.34 * am_peak * am_bias + 0.38 * pm_peak * pm_bias + 0.08 * lunch) * tunnel_premium
    return max(0.02, min(base, 0.72))


def _scheduled_weather_episode(day_idx: int, hour_float: float) -> tuple[float, str, str, bool]:
    """Deterministic HK summer/monsoon weather episodes across a 21-day window.

    Returns (citywide_rain_mm_hr, rainstorm_code, tc_signal_code, thunderstorm_active).
    """
    # Day 3 afternoon: Amber Rainstorm (16:00-19:30)
    if day_idx == 3 and 15.5 <= hour_float <= 20.0:
        intensity = 42.0 * math.exp(-0.5 * ((hour_float - 17.75) / 1.1) ** 2)
        code = "WRAINA" if intensity >= 28.0 else "NONE"
        return intensity, code, "NONE", True

    # Day 7 morning rush: Red Rainstorm (07:30-11:00)
    if day_idx == 7 and 7.0 <= hour_float <= 11.5:
        intensity = 62.0 * math.exp(-0.5 * ((hour_float - 8.75) / 1.15) ** 2)
        code = "WRAINR" if intensity >= 46.0 else ("WRAINA" if intensity >= 26.0 else "NONE")
        return intensity, code, "NONE", True

    # Day 11 evening: Tropical Cyclone Signal No. 3 + squally showers
    if day_idx == 11 and 13.0 <= hour_float <= 22.0:
        intensity = 28.0 + 18.0 * math.exp(-0.5 * ((hour_float - 18.0) / 2.0) ** 2)
        code = "WRAINA" if intensity >= 34.0 else "NONE"
        return intensity, code, "TC3", True

    # Day 15 evening peak: Black Rainstorm (16:30-20:30)
    if day_idx == 15 and 16.0 <= hour_float <= 21.0:
        intensity = 84.0 * math.exp(-0.5 * ((hour_float - 18.0) / 1.0) ** 2)
        if intensity >= 66.0:
            code = "WRAINB"
        elif intensity >= 46.0:
            code = "WRAINR"
        elif intensity >= 26.0:
            code = "WRAINA"
        else:
            code = "NONE"
        return intensity, code, "NONE", True

    # Day 18 midday: Second Amber Rainstorm
    if day_idx == 18 and 11.5 <= hour_float <= 15.5:
        intensity = 38.0 * math.exp(-0.5 * ((hour_float - 13.5) / 1.0) ** 2)
        code = "WRAINA" if intensity >= 26.0 else "NONE"
        return intensity, code, "NONE", True

    # Occasional passing showers on days 1, 5, 9, 13, 19
    if day_idx in {1, 5, 9, 13, 19} and 13.5 <= hour_float <= 17.5:
        intensity = 16.0 * math.exp(-0.5 * ((hour_float - 15.25) / 1.1) ** 2)
        return intensity, "NONE", "NONE", intensity >= 10.0

    return 0.0, "NONE", "NONE", False


def generate_bootstrap_dataset(
    topology: NetworkTopology,
    days: int = 21,
    end_date_hkt: datetime | None = None,
    seed: int = 42,
) -> BootstrapBundle:
    """Generate a calibrated multi-week historical dataset with spatiotemporal spillover."""
    rng = random.Random(seed)
    end_ref = (end_date_hkt or datetime(2026, 12, 28, 22, 0, tzinfo=HKT)).astimezone(HKT)
    start_day = (end_ref - timedelta(days=days - 1)).replace(
        hour=topology.peak_start_hour, minute=0, second=0, microsecond=0
    )

    traffic_records: list[TrafficSnapshotRecord] = []
    bus_records: list[BusHeadwaySnapshotRecord] = []
    weather_records: list[DistrictWeatherRecord] = []
    warning_records: list[WeatherWarningState] = []

    # Track autoregressive congestion state per link for realistic bottleneck persistence & spillovers
    prev_disruption: dict[str, float] = {c.link_id: 0.0 for c in topology.corridors}
    prev2_disruption: dict[str, float] = {c.link_id: 0.0 for c in topology.corridors}
    active_incident_countdown: dict[str, int] = {c.link_id: 0 for c in topology.corridors}

    upstream_map = {c.link_id: topology.upstream_edges_for(c.link_id) for c in topology.corridors}
    corridor_lookup = topology.corridor_by_id()

    slots_per_day = ((topology.peak_end_hour - topology.peak_start_hour) * 60) // topology.snapshot_interval_minutes + 1

    for day_idx in range(days):
        day_base = start_day + timedelta(days=day_idx)
        is_weekend = day_base.weekday() >= 5

        # Reset overnight residual queues at 07:00
        for link_id in prev_disruption:
            prev_disruption[link_id] = 0.0
            prev2_disruption[link_id] = 0.0
            active_incident_countdown[link_id] = 0

        for slot_idx in range(slots_per_day):
            ts = day_base + timedelta(minutes=slot_idx * topology.snapshot_interval_minutes)
            ts_iso = ts.isoformat()
            hour_float = ts.hour + ts.minute / 60.0

            base_rain, rain_code, tc_code, thunder = _scheduled_weather_episode(day_idx, hour_float)

            # 1) District weather + warning state
            active_codes = [c for c in (rain_code, tc_code, "WTS" if thunder else "NONE") if c != "NONE"]
            city_tier = compute_weather_severity_tier(base_rain, rain_code, tc_code)
            if thunder and city_tier == 0:
                city_tier = 1

            warning_records.append(
                WeatherWarningState(
                    snapshot_ts_hkt=ts_iso,
                    rainstorm_code=rain_code,
                    tc_signal_code=tc_code,
                    thunderstorm_active=thunder,
                    landslip_active=rain_code in {"WRAINR", "WRAINB"},
                    nt_flooding_active=rain_code == "WRAINB",
                    weather_severity_tier=city_tier,
                    active_warning_codes=",".join(active_codes) if active_codes else "NONE",
                    data_source="bootstrap",
                )
            )

            district_rain: dict[str, float] = {}
            for d in topology.districts:
                # Slight spatial rain cell variation (higher in NT East / HK Island hills)
                geo_mult = 1.12 if d.code in {"TP", "ST", "SK", "CW", "SO", "TW"} else 0.94
                local_rain = max(0.0, base_rain * geo_mult * rng.uniform(0.82, 1.18)) if base_rain > 0 else 0.0
                district_rain[d.code] = round(local_rain, 2)
                temp_c = round(27.5 - 0.04 * local_rain + 2.2 * math.sin((hour_float - 9.0) * math.pi / 12.0), 1)
                hum_pct = round(min(99.0, 74.0 + 0.35 * local_rain + rng.uniform(-2.0, 2.0)), 1)
                d_tier = compute_weather_severity_tier(local_rain, rain_code, tc_code)
                if thunder and d_tier == 0:
                    d_tier = 1
                weather_records.append(
                    DistrictWeatherRecord(
                        snapshot_ts_hkt=ts_iso,
                        district_code=d.code,
                        district_name_en=d.name_en,
                        rainfall_mm_hr=district_rain[d.code],
                        rainfall_min_mm_hr=round(district_rain[d.code] * 0.78, 2),
                        temperature_c=temp_c,
                        humidity_pct=hum_pct,
                        rainstorm_code=rain_code,
                        tc_signal_code=tc_code,
                        thunderstorm_active=thunder,
                        weather_severity_tier=d_tier,
                        data_source="bootstrap",
                    )
                )

            # 2) Strategic road links with autoregressive persistence + upstream spillover
            current_disruption: dict[str, float] = {}
            for corridor in topology.corridors:
                local_rain = district_rain[corridor.district_code]
                base_cong = _diurnal_congestion_factor(corridor, hour_float, is_weekend)

                # Weather shock (non-linear above 30 mm/hr & under TC3)
                rain_shock = (
                    (0.0068 * local_rain + 0.000042 * (local_rain ** 2))
                    * corridor.rain_sensitivity
                )
                tc_shock = 0.24 if tc_code == "TC3" else (0.55 if tc_code.startswith("TC8") else 0.0)

                # Upstream spillover from t-15m and t-30m
                spillover = 0.0
                for edge in upstream_map[corridor.link_id]:
                    up_lag1 = prev_disruption.get(edge.upstream, 0.0)
                    up_lag2 = prev2_disruption.get(edge.upstream, 0.0)
                    spillover += edge.weight * (0.30 * up_lag1 + 0.16 * up_lag2)
                spillover = min(spillover, 0.65)

                # Occasional realistic traffic incidents (stalled truck / minor collision in key corridors)
                if active_incident_countdown[corridor.link_id] > 0:
                    active_incident_countdown[corridor.link_id] -= 1
                else:
                    incident_prob = 0.0045 if corridor.link_id in {
                        "TOLO_ST_SB", "TOLO_TP_SB", "TUEN_MUN_RD_EB", "CHT_SB", "EHC_SB", "KWUN_TONG_BYP_EB", "LION_ROCK_SB"
                    } else 0.0018
                    if local_rain >= 20.0:
                        incident_prob *= 2.1
                    if rng.random() < incident_prob:
                        active_incident_countdown[corridor.link_id] = rng.randint(3, 6)

                incident_shock = 0.36 if active_incident_countdown[corridor.link_id] > 0 else 0.0

                # Queue inertia: heavy congestion persists and decays smoothly over 2-6 intervals
                inertia = 0.44 * prev_disruption[corridor.link_id]
                noise = rng.gauss(0.0, 0.032)

                # Total slowdown relative to free-flow
                total_drag = max(
                    0.0,
                    min(
                        1.85,
                        base_cong * 0.55 + rain_shock + tc_shock + spillover + incident_shock + inertia + noise,
                    ),
                )
                # Excess disruption above normal diurnal congestion (for spillover tracking)
                excess_disruption = max(0.0, total_drag - base_cong * 0.85)
                current_disruption[corridor.link_id] = excess_disruption

                speed_kmh = max(7.0, min(corridor.free_flow_kmh, corridor.free_flow_kmh / (1.0 + total_drag)))
                travel_time_sec = round((corridor.length_km / speed_kmh) * 3600.0, 2)
                speed_ratio = speed_kmh / corridor.free_flow_kmh
                sat = "GOOD" if speed_ratio >= 0.72 else ("AVERAGE" if speed_ratio >= 0.45 else "BAD")

                traffic_records.append(
                    TrafficSnapshotRecord(
                        snapshot_ts_hkt=ts_iso,
                        link_id=corridor.link_id,
                        raw_segment_id=corridor.td_segment_ids[0] if corridor.td_segment_ids else corridor.link_id,
                        district_code=corridor.district_code,
                        region=corridor.region,
                        road_type=corridor.road_type,
                        speed_kmh=round(speed_kmh, 2),
                        travel_time_sec=travel_time_sec,
                        saturation_level=sat,
                        is_valid=True,
                        source_feed="calibrated_bootstrap",
                        data_source="bootstrap",
                    )
                )

            # Shift lag buffers
            prev2_disruption = dict(prev_disruption)
            prev_disruption = dict(current_disruption)

            # 3) Coupled bus headway & bunching records across watched KMB/LWB & CTB routes
            for route_cfg in topology.bus_watchlist:
                corridor = corridor_lookup[route_cfg.corridor_link_id]
                corr_excess = current_disruption.get(route_cfg.corridor_link_id, 0.0)
                local_rain = district_rain[route_cfg.district_code]
                is_peak = (7 <= ts.hour <= 10) or (17 <= ts.hour <= 20)
                sched_hw = (
                    route_cfg.scheduled_peak_headway_min
                    if is_peak
                    else route_cfg.scheduled_offpeak_headway_min
                )

                stress = min(1.8, corr_excess * 1.15 + local_rain * 0.008)
                avg_hw = sched_hw * (1.0 + 0.35 * stress + rng.uniform(-0.05, 0.08))
                med_hw = avg_hw * rng.uniform(0.90, 0.99)
                std_hw = sched_hw * (0.14 + 0.38 * stress)
                max_hw = avg_hw + 1.8 * std_hw
                bunching_rate = max(0.0, min(0.85, 0.04 + 0.34 * stress + rng.uniform(-0.02, 0.03)))
                gap_rate = max(0.0, min(0.80, 0.03 + 0.28 * stress + rng.uniform(-0.02, 0.03)))

                for direction in ("O", "I"):
                    dir_factor = 1.05 if direction == "O" else 0.96
                    dir_avg = round(max(2.0, avg_hw * dir_factor), 2)
                    bus_records.append(
                        BusHeadwaySnapshotRecord(
                            snapshot_ts_hkt=ts_iso,
                            operator=route_cfg.operator,
                            route=route_cfg.route,
                            direction=direction,
                            corridor_link_id=corridor.link_id,
                            district_code=route_cfg.district_code,
                            stops_observed=24 if route_cfg.operator == "KMB" else max(3, len(route_cfg.screenline_stops)),
                            gps_tracked_ratio=round(rng.uniform(0.82, 0.98), 4),
                            avg_headway_min=dir_avg,
                            median_headway_min=round(max(1.8, med_hw * dir_factor), 2),
                            max_headway_min=round(max(dir_avg, max_hw * dir_factor), 2),
                            headway_std_min=round(max(0.4, std_hw * dir_factor), 2),
                            scheduled_headway_min=round(sched_hw, 2),
                            headway_excess_min=round(max(0.0, dir_avg - sched_hw), 2),
                            bunching_rate=round(bunching_rate, 4),
                            service_gap_rate=round(gap_rate, 4),
                            data_source="bootstrap",
                        )
                    )

    return BootstrapBundle(
        traffic_records=traffic_records,
        bus_records=bus_records,
        weather_records=weather_records,
        warning_records=warning_records,
    )
