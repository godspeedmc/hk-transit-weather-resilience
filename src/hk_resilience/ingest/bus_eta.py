"""KMB/LWB & Citybus (CTB v2) real-time ETA ingestion and headway/bunching analytics."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from hk_resilience.config import BusRouteConfig, NetworkTopology
from hk_resilience.ingest.http_client import PoliteHttpClient

HKT = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class BusHeadwaySnapshotRecord:
    snapshot_ts_hkt: str
    operator: str
    route: str
    direction: str
    corridor_link_id: str
    district_code: str
    stops_observed: int
    gps_tracked_ratio: float
    avg_headway_min: float
    median_headway_min: float
    max_headway_min: float
    headway_std_min: float
    scheduled_headway_min: float
    headway_excess_min: float
    bunching_rate: float
    service_gap_rate: float
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_iso_hkt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=HKT)
        return dt.astimezone(HKT)
    except ValueError:
        return None


def _scheduled_headway_for_hour(route_cfg: BusRouteConfig, hour_hkt: int) -> float:
    is_peak = (7 <= hour_hkt <= 10) or (17 <= hour_hkt <= 20)
    return route_cfg.scheduled_peak_headway_min if is_peak else route_cfg.scheduled_offpeak_headway_min


def aggregate_eta_rows_to_headways(
    rows: list[dict[str, Any]],
    route_cfg: BusRouteConfig,
    captured_at: datetime | None = None,
) -> list[BusHeadwaySnapshotRecord]:
    """Convert raw KMB/CTB ETA rows into directional headway, bunching, and service-gap metrics.

    Handles real-world HK API edge cases:
    - `eta: null` entries (no upcoming bus / out of service)
    - ETAs slightly in the past (>2 min stale are filtered)
    - Distinguishes live GPS buses (`rmk_en == ""`) from `"Scheduled Bus"` estimates
    """
    ref_time = (captured_at or datetime.now(HKT)).astimezone(HKT)
    by_dir_stop: dict[tuple[str, str], list[tuple[int, datetime, bool]]] = defaultdict(list)

    for row in rows:
        eta_dt = _parse_iso_hkt(row.get("eta"))
        if eta_dt is None:
            continue
        # Ignore stale ETAs > 3 minutes in the past
        if (eta_dt - ref_time).total_seconds() < -180:
            continue
        direction = str(row.get("dir") or row.get("bound") or "O").upper()
        stop_key = str(row.get("stop") or row.get("seq") or "0")
        eta_seq = int(row.get("eta_seq") or 1)
        rmk = str(row.get("rmk_en") or "").strip().lower()
        is_gps = "scheduled" not in rmk
        by_dir_stop[(direction, stop_key)].append((eta_seq, eta_dt, is_gps))

    by_dir_headways: dict[str, list[float]] = defaultdict(list)
    by_dir_gps: dict[str, list[bool]] = defaultdict(list)
    by_dir_stops: dict[str, set[str]] = defaultdict(set)

    for (direction, stop_key), entries in by_dir_stop.items():
        entries.sort(key=lambda item: (item[1], item[0]))
        by_dir_stops[direction].add(stop_key)
        for _, _, is_gps in entries:
            by_dir_gps[direction].append(is_gps)
        for idx in range(len(entries) - 1):
            gap_min = (entries[idx + 1][1] - entries[idx][1]).total_seconds() / 60.0
            if 0.0 <= gap_min <= 90.0:
                by_dir_headways[direction].append(gap_min)

    sched_hw = _scheduled_headway_for_hour(route_cfg, ref_time.hour)
    bunching_threshold = min(2.0, sched_hw * 0.35)
    gap_threshold = sched_hw * 1.75

    results: list[BusHeadwaySnapshotRecord] = []
    for direction, headways in sorted(by_dir_headways.items()):
        if not headways:
            continue
        avg_hw = statistics.fmean(headways)
        med_hw = statistics.median(headways)
        max_hw = max(headways)
        std_hw = statistics.pstdev(headways) if len(headways) > 1 else 0.0
        gps_flags = by_dir_gps[direction]
        gps_ratio = sum(1 for g in gps_flags if g) / max(len(gps_flags), 1)
        bunching_rate = sum(1 for h in headways if h <= bunching_threshold) / len(headways)
        gap_rate = sum(1 for h in headways if h >= gap_threshold) / len(headways)

        results.append(
            BusHeadwaySnapshotRecord(
                snapshot_ts_hkt=ref_time.isoformat(),
                operator=route_cfg.operator,
                route=route_cfg.route,
                direction=direction,
                corridor_link_id=route_cfg.corridor_link_id,
                district_code=route_cfg.district_code,
                stops_observed=len(by_dir_stops[direction]),
                gps_tracked_ratio=round(gps_ratio, 4),
                avg_headway_min=round(avg_hw, 2),
                median_headway_min=round(med_hw, 2),
                max_headway_min=round(max_hw, 2),
                headway_std_min=round(std_hw, 2),
                scheduled_headway_min=round(sched_hw, 2),
                headway_excess_min=round(max(0.0, avg_hw - sched_hw), 2),
                bunching_rate=round(bunching_rate, 4),
                service_gap_rate=round(gap_rate, 4),
                data_source="live",
            )
        )
    return results


def parse_kmb_route_eta_json(
    json_text: str,
    route_cfg: BusRouteConfig,
    captured_at: datetime | None = None,
) -> list[BusHeadwaySnapshotRecord]:
    """Parse KMB/LWB `/v1/transport/kmb/route-eta/{route}/{service_type}` JSON payload."""
    payload = json.loads(json_text)
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    gen_ts = _parse_iso_hkt(payload.get("generated_timestamp")) if isinstance(payload, dict) else None
    return aggregate_eta_rows_to_headways(rows, route_cfg, captured_at or gen_ts)


def parse_ctb_stop_etas_json(
    json_payloads: list[str],
    route_cfg: BusRouteConfig,
    captured_at: datetime | None = None,
) -> list[BusHeadwaySnapshotRecord]:
    """Parse one or more Citybus v2 `/eta/CTB/{stop_id}/{route}` JSON payloads."""
    combined_rows: list[dict[str, Any]] = []
    gen_ts: datetime | None = None
    for text in json_payloads:
        payload = json.loads(text)
        if not isinstance(payload, dict):
            continue
        if gen_ts is None:
            gen_ts = _parse_iso_hkt(payload.get("generated_timestamp"))
        data = payload.get("data", [])
        if isinstance(data, list):
            combined_rows.extend(data)
    return aggregate_eta_rows_to_headways(combined_rows, route_cfg, captured_at or gen_ts)


def fetch_bus_etas(
    topology: NetworkTopology,
    client: PoliteHttpClient,
    captured_at: datetime | None = None,
) -> list[BusHeadwaySnapshotRecord]:
    """Fetch live ETAs across the curated KMB/LWB and Citybus watchlist."""
    ts = captured_at or datetime.now(HKT)
    kmb_tpl = topology.api_endpoints["kmb_route_eta_template"]
    ctb_tpl = topology.api_endpoints["ctb_stop_eta_template"]

    records: list[BusHeadwaySnapshotRecord] = []
    for route_cfg in topology.bus_watchlist:
        if route_cfg.operator == "KMB":
            url = kmb_tpl.format(route=route_cfg.route, service_type=route_cfg.service_type)
            try:
                resp = client.get(url)
                records.extend(parse_kmb_route_eta_json(resp.text, route_cfg, ts))
            except Exception:
                continue
        elif route_cfg.operator == "CTB":
            stop_payloads: list[str] = []
            for stop_id in route_cfg.screenline_stops:
                url = ctb_tpl.format(stop_id=stop_id, route=route_cfg.route)
                try:
                    resp = client.get(url)
                    stop_payloads.append(resp.text)
                except Exception:
                    continue
            if stop_payloads:
                records.extend(parse_ctb_stop_etas_json(stop_payloads, route_cfg, ts))
    return records
