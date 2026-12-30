"""Export compact live telemetry JSON for the static GitHub Pages dashboard (`docs/data/latest.json`)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

from hk_resilience.config import DEFAULT_PROJECT_ROOT

HKT = timezone(timedelta(hours=8))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(val: str | None, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _to_int(val: str | None, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def _to_bool(val: str | None) -> bool:
    return (val or "").strip().lower() in {"true", "1", "y", "yes"}


def _count_csv_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _select_latest_partition(raw_root: Path) -> tuple[Path | None, str]:
    live_parts = sorted(p for p in raw_root.glob("dt=*") if p.is_dir())
    if live_parts:
        latest = live_parts[-1]
        return latest, latest.name.removeprefix("dt=")
    bootstrap_dir = raw_root / "bootstrap"
    if bootstrap_dir.is_dir():
        return bootstrap_dir, "bootstrap"
    return None, "none"


def export_pages_snapshot(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    output_path: Path | None = None,
) -> Path:
    """Build `docs/data/latest.json` from the latest raw snapshot and 18-district GeoJSON."""
    raw_root = project_root / "data" / "raw"
    geo_path = project_root / "data" / "geo" / "hk_18_districts.geojson"
    target_path = output_path or (project_root / "docs" / "data" / "latest.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else {"features": []}
    part_dir, partition_date = _select_latest_partition(raw_root)

    traffic_rows = _read_csv_rows(part_dir / "traffic_snapshots.csv") if part_dir else []
    bus_rows = _read_csv_rows(part_dir / "bus_headways.csv") if part_dir else []
    weather_rows = _read_csv_rows(part_dir / "weather_districts.csv") if part_dir else []
    warning_rows = _read_csv_rows(part_dir / "weather_warnings.csv") if part_dir else []
    incident_rows = _read_csv_rows(part_dir / "traffic_incidents.csv") if part_dir else []

    # Filter traffic to latest snapshot timestamp in partition
    latest_traffic_ts = max((r.get("snapshot_ts_hkt", "") for r in traffic_rows), default="")
    latest_traffic = [r for r in traffic_rows if r.get("snapshot_ts_hkt", "") == latest_traffic_ts]
    valid_traffic = [r for r in latest_traffic if _to_bool(r.get("is_valid"))]

    speeds = sorted(_to_float(r.get("speed_kmh")) for r in valid_traffic if _to_float(r.get("speed_kmh")) > 0)
    good_count = sum(1 for r in valid_traffic if r.get("saturation_level", "").upper() == "GOOD")
    avg_count = sum(1 for r in valid_traffic if r.get("saturation_level", "").upper() == "AVERAGE")
    bad_count = sum(1 for r in valid_traffic if r.get("saturation_level", "").upper() == "BAD")
    valid_count = len(valid_traffic)
    congestion_rate_pct = round((bad_count / valid_count) * 100.0, 1) if valid_count else 0.0

    p10_speed = round(speeds[int(0.10 * (len(speeds) - 1))], 1) if speeds else 0.0
    avg_speed = round(mean(speeds), 1) if speeds else 0.0
    med_speed = round(median(speeds), 1) if speeds else 0.0

    speed_buckets = [
        {"label": "<15", "count": sum(1 for s in speeds if s < 15)},
        {"label": "15-30", "count": sum(1 for s in speeds if 15 <= s < 30)},
        {"label": "30-45", "count": sum(1 for s in speeds if 30 <= s < 45)},
        {"label": "45-60", "count": sum(1 for s in speeds if 45 <= s < 60)},
        {"label": "60-75", "count": sum(1 for s in speeds if 60 <= s < 75)},
        {"label": "75+", "count": sum(1 for s in speeds if s >= 75)},
    ]

    slowest_segments = [
        {
            "link_id": r.get("link_id", ""),
            "raw_segment_id": r.get("raw_segment_id", ""),
            "speed_kmh": round(_to_float(r.get("speed_kmh")), 1),
            "travel_time_sec": round(_to_float(r.get("travel_time_sec")), 1),
            "saturation_level": r.get("saturation_level", ""),
            "road_type": r.get("road_type", ""),
            "region": r.get("region", ""),
        }
        for r in sorted(valid_traffic, key=lambda x: _to_float(x.get("speed_kmh"), 999.0))[:12]
    ]

    # Deduplicate bus routes to latest timestamp per (operator, route, direction)
    latest_bus_map: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in bus_rows:
        key = (r.get("operator", ""), r.get("route", ""), r.get("direction", ""))
        prev = latest_bus_map.get(key)
        if prev is None or r.get("snapshot_ts_hkt", "") >= prev.get("snapshot_ts_hkt", ""):
            latest_bus_map[key] = r

    bus_routes_out: list[dict[str, Any]] = []
    bus_by_district: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in latest_bus_map.values():
        entry = {
            "operator": r.get("operator", ""),
            "route": r.get("route", ""),
            "direction": r.get("direction", ""),
            "corridor_link_id": r.get("corridor_link_id", ""),
            "district_code": r.get("district_code", ""),
            "stops_observed": _to_int(r.get("stops_observed")),
            "gps_tracked_pct": round(_to_float(r.get("gps_tracked_ratio")) * 100.0, 1),
            "avg_headway_min": round(_to_float(r.get("avg_headway_min")), 1),
            "scheduled_headway_min": round(_to_float(r.get("scheduled_headway_min")), 1),
            "headway_excess_min": round(_to_float(r.get("headway_excess_min")), 1),
            "bunching_pct": round(_to_float(r.get("bunching_rate")) * 100.0, 1),
            "service_gap_pct": round(_to_float(r.get("service_gap_rate")) * 100.0, 1),
            "snapshot_ts_hkt": r.get("snapshot_ts_hkt", ""),
        }
        bus_routes_out.append(entry)
        bus_by_district[entry["district_code"]].append(entry)

    bus_routes_out.sort(
        key=lambda x: (x["headway_excess_min"], x["bunching_pct"], x["avg_headway_min"]),
        reverse=True,
    )

    # Latest weather per district
    latest_weather_map: dict[str, dict[str, str]] = {}
    for r in weather_rows:
        code = r.get("district_code", "")
        prev = latest_weather_map.get(code)
        if prev is None or r.get("snapshot_ts_hkt", "") >= prev.get("snapshot_ts_hkt", ""):
            latest_weather_map[code] = r

    latest_warning = (
        max(warning_rows, key=lambda r: r.get("snapshot_ts_hkt", ""))
        if warning_rows
        else {}
    )

    # Build all 18 district summaries aligned to GeoJSON features
    districts_out: list[dict[str, Any]] = []
    for feat in geo.get("features", []):
        props = feat.get("properties", {})
        code = str(props.get("district_code", ""))
        w = latest_weather_map.get(code, {})
        d_buses = bus_by_district.get(code, [])

        rainfall = round(_to_float(w.get("rainfall_mm_hr")), 1)
        temp_c = round(_to_float(w.get("temperature_c"), 22.0), 1)
        humidity = round(_to_float(w.get("humidity_pct"), 75.0), 1)
        sev_tier = _to_int(w.get("weather_severity_tier"))

        avg_d_bunch = round(mean(b["bunching_pct"] for b in d_buses), 1) if d_buses else 0.0
        avg_d_excess = round(mean(b["headway_excess_min"] for b in d_buses), 1) if d_buses else 0.0
        avg_d_hw = round(mean(b["avg_headway_min"] for b in d_buses), 1) if d_buses else 0.0

        # Composite live resilience score (0-100)
        traffic_penalty = congestion_rate_pct * 0.45
        rain_penalty = min(30.0, rainfall * 0.45)
        severity_penalty = sev_tier * 5.0
        bus_penalty = min(20.0, avg_d_bunch * 0.30 + avg_d_excess * 0.70)
        resilience_idx = round(
            max(10.0, min(100.0, 100.0 - traffic_penalty - rain_penalty - severity_penalty - bus_penalty)),
            1,
        )

        districts_out.append(
            {
                "district_code": code,
                "district_name_en": str(props.get("district_name_en", code)),
                "district_name_tc": str(props.get("district_name_tc", code)),
                "region": str(props.get("region", "")),
                "rainfall_mm_hr": rainfall,
                "temperature_c": temp_c,
                "humidity_pct": humidity,
                "weather_severity_tier": sev_tier,
                "bus_routes_count": len(d_buses),
                "avg_bus_headway_min": avg_d_hw,
                "avg_headway_excess_min": avg_d_excess,
                "avg_bunching_pct": avg_d_bunch,
                "resilience_index": resilience_idx,
            }
        )

    districts_out.sort(key=lambda d: d["resilience_index"])

    # Deduplicate incidents by msg_id
    latest_inc_map: dict[str, dict[str, str]] = {}
    for r in incident_rows:
        mid = r.get("msg_id", "")
        if not mid:
            continue
        prev = latest_inc_map.get(mid)
        if prev is None or r.get("snapshot_ts_hkt", "") >= prev.get("snapshot_ts_hkt", ""):
            latest_inc_map[mid] = r

    incidents_out = [
        {
            "msg_id": r.get("msg_id", ""),
            "status": r.get("status", ""),
            "message": " ".join((r.get("message_en") or "").split()),
            "reference_date": r.get("reference_date", ""),
            "snapshot_ts_hkt": r.get("snapshot_ts_hkt", ""),
        }
        for r in sorted(
            latest_inc_map.values(),
            key=lambda x: (x.get("snapshot_ts_hkt", ""), x.get("reference_date", "")),
            reverse=True,
        )[:25]
    ]

    # Historical partition index
    history_partitions = [
        {
            "date": p.name.removeprefix("dt="),
            "traffic_rows": _count_csv_data_rows(p / "traffic_snapshots.csv"),
            "bus_rows": _count_csv_data_rows(p / "bus_headways.csv"),
            "weather_rows": _count_csv_data_rows(p / "weather_districts.csv"),
            "incident_rows": _count_csv_data_rows(p / "traffic_incidents.csv"),
        }
        for p in sorted(raw_root.glob("dt=*"))
        if p.is_dir()
    ]

    latest_ts_candidates = [
        latest_traffic_ts,
        latest_warning.get("snapshot_ts_hkt", ""),
        max((b["snapshot_ts_hkt"] for b in bus_routes_out), default=""),
    ]
    latest_snapshot_hkt = max((ts for ts in latest_ts_candidates if ts), default=datetime.now(HKT).isoformat())

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_snapshot_hkt": latest_snapshot_hkt,
        "partition_date": partition_date,
        "summary": {
            "citywide_resilience_index": round(mean(d["resilience_index"] for d in districts_out), 1)
            if districts_out
            else 0.0,
            "total_traffic_segments": len(latest_traffic),
            "valid_traffic_segments": valid_count,
            "good_segments": good_count,
            "average_segments": avg_count,
            "bad_segments": bad_count,
            "avg_speed_kmh": avg_speed,
            "median_speed_kmh": med_speed,
            "p10_speed_kmh": p10_speed,
            "congestion_rate_pct": congestion_rate_pct,
            "bus_routes_observed": len(bus_routes_out),
            "avg_bus_headway_min": round(mean(b["avg_headway_min"] for b in bus_routes_out), 1)
            if bus_routes_out
            else 0.0,
            "avg_bus_bunching_pct": round(mean(b["bunching_pct"] for b in bus_routes_out), 1)
            if bus_routes_out
            else 0.0,
            "avg_bus_excess_min": round(mean(b["headway_excess_min"] for b in bus_routes_out), 1)
            if bus_routes_out
            else 0.0,
            "max_rainfall_mm_hr": round(max((d["rainfall_mm_hr"] for d in districts_out), default=0.0), 1),
            "avg_temperature_c": round(mean(d["temperature_c"] for d in districts_out), 1)
            if districts_out
            else 0.0,
            "avg_humidity_pct": round(mean(d["humidity_pct"] for d in districts_out), 1)
            if districts_out
            else 0.0,
            "rainstorm_code": latest_warning.get("rainstorm_code", "NONE"),
            "tc_signal_code": latest_warning.get("tc_signal_code", "NONE"),
            "active_warning_codes": latest_warning.get("active_warning_codes", "NONE"),
            "weather_severity_tier": _to_int(latest_warning.get("weather_severity_tier")),
            "active_incidents_count": len(latest_inc_map),
        },
        "districts": districts_out,
        "speed_buckets": speed_buckets,
        "slowest_segments": slowest_segments,
        "bus_routes": bus_routes_out,
        "incidents": incidents_out,
        "history_partitions": history_partitions,
        "geojson": geo,
    }

    target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target_path
