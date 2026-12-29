"""Transport Department (TD) real-time traffic speed & special traffic news parsers."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from hk_resilience.config import CorridorConfig, NetworkTopology
from hk_resilience.ingest.http_client import PoliteHttpClient

HKT = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class TrafficSnapshotRecord:
    snapshot_ts_hkt: str
    link_id: str
    raw_segment_id: str
    district_code: str
    region: str
    road_type: str
    speed_kmh: float
    travel_time_sec: float
    saturation_level: str
    is_valid: bool
    source_feed: str
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrafficIncidentRecord:
    snapshot_ts_hkt: str
    msg_id: str
    status: str
    message_en: str
    reference_date: str
    data_source: str = "live"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_child_text(elem: ET.Element, *names: str) -> str:
    targets = {n.lower() for n in names}
    for child in elem:
        if _strip_ns(child.tag).lower() in targets and child.text:
            return child.text.strip()
    return ""


def _normalize_hkt_iso(raw_ts: str | None, fallback: datetime | None = None) -> str:
    if raw_ts:
        cleaned = raw_ts.strip().replace("Z", "+00:00")
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
        ):
            try:
                dt = datetime.strptime(cleaned, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=HKT)
                return dt.astimezone(HKT).isoformat()
            except ValueError:
                continue
        try:
            dt = datetime.fromisoformat(cleaned)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=HKT)
            return dt.astimezone(HKT).isoformat()
        except ValueError:
            pass
    ref = fallback or datetime.now(HKT)
    return ref.astimezone(HKT).isoformat()


def _infer_saturation(speed_kmh: float, corridor: CorridorConfig | None) -> str:
    free_flow = corridor.free_flow_kmh if corridor else 65.0
    ratio = speed_kmh / max(free_flow, 1.0)
    if ratio >= 0.72:
        return "GOOD"
    if ratio >= 0.45:
        return "AVERAGE"
    return "BAD"


def _compute_travel_time_sec(speed_kmh: float, corridor: CorridorConfig | None) -> float:
    length_km = corridor.length_km if corridor else 2.5
    safe_speed = max(speed_kmh, 3.0)
    return round((length_km / safe_speed) * 3600.0, 2)


def parse_irn_avg_speed_xml(
    xml_text: str,
    topology: NetworkTopology,
    captured_at: datetime | None = None,
) -> list[TrafficSnapshotRecord]:
    """Parse TD 2nd-Gen Processed Road Network Segment Speeds XML (irnAvgSpeed-all.xml)."""
    root = ET.fromstring(xml_text)
    date_str = _find_child_text(root, "date")
    time_str = _find_child_text(root, "time")
    raw_ts = f"{date_str} {time_str}".strip() if date_str and time_str else ""
    snapshot_ts = _normalize_hkt_iso(raw_ts, captured_at)

    seg_lookup = topology.corridor_by_td_segment()
    records: list[TrafficSnapshotRecord] = []

    for elem in root.iter():
        if _strip_ns(elem.tag).lower() != "segment":
            continue
        seg_id = _find_child_text(elem, "segment_id", "link_id")
        speed_txt = _find_child_text(elem, "speed", "traffic_speed")
        valid_txt = _find_child_text(elem, "valid") or "Y"
        if not seg_id or not speed_txt:
            continue
        try:
            speed_val = float(speed_txt)
        except ValueError:
            continue
        is_valid = valid_txt.upper() in {"Y", "TRUE", "1", "VALID"}
        if speed_val <= 0 or speed_val > 140:
            is_valid = False

        corridor = seg_lookup.get(seg_id)
        link_id = corridor.link_id if corridor else f"TD_SEG_{seg_id}"
        district_code = corridor.district_code if corridor else "UNK"
        region = corridor.region if corridor else "HK"
        road_type = corridor.road_type if corridor else "MAJOR_ROAD"

        records.append(
            TrafficSnapshotRecord(
                snapshot_ts_hkt=snapshot_ts,
                link_id=link_id,
                raw_segment_id=seg_id,
                district_code=district_code,
                region=region,
                road_type=road_type,
                speed_kmh=round(speed_val, 2),
                travel_time_sec=_compute_travel_time_sec(speed_val, corridor),
                saturation_level=_infer_saturation(speed_val, corridor),
                is_valid=is_valid,
                source_feed="td_irn_avg_speed_xml",
                data_source="live",
            )
        )
    return records


def parse_speedmap_xml(
    xml_text: str,
    topology: NetworkTopology,
    captured_at: datetime | None = None,
) -> list[TrafficSnapshotRecord]:
    """Parse classic TD Traffic Speed Map XML (speedmap.xml / jtis_speedmap)."""
    root = ET.fromstring(xml_text)
    seg_lookup = topology.corridor_by_td_segment()
    records: list[TrafficSnapshotRecord] = []

    for elem in root.iter():
        if _strip_ns(elem.tag).lower() != "jtis_speedmap":
            continue
        raw_link = _find_child_text(elem, "LINK_ID")
        speed_txt = _find_child_text(elem, "TRAFFIC_SPEED")
        if not raw_link or not speed_txt:
            continue
        try:
            speed_val = float(speed_txt)
        except ValueError:
            continue
        region_raw = _find_child_text(elem, "REGION") or "HK"
        road_type_raw = _find_child_text(elem, "ROAD_TYPE") or "MAJOR_ROAD"
        sat_raw = _find_child_text(elem, "ROAD_SATURATION_LEVEL")
        cap_date = _find_child_text(elem, "CAPTURE_DATE")
        snapshot_ts = _normalize_hkt_iso(cap_date, captured_at)

        corridor = seg_lookup.get(raw_link)
        sat_normalized = sat_raw.replace("TRAFFIC ", "").strip().upper() if sat_raw else ""
        if sat_normalized not in {"GOOD", "AVERAGE", "BAD"}:
            sat_normalized = _infer_saturation(speed_val, corridor)

        records.append(
            TrafficSnapshotRecord(
                snapshot_ts_hkt=snapshot_ts,
                link_id=corridor.link_id if corridor else f"TD_LINK_{raw_link}",
                raw_segment_id=raw_link,
                district_code=corridor.district_code if corridor else "UNK",
                region=corridor.region if corridor else region_raw.upper(),
                road_type=corridor.road_type if corridor else road_type_raw.upper(),
                speed_kmh=round(speed_val, 2),
                travel_time_sec=_compute_travel_time_sec(speed_val, corridor),
                saturation_level=sat_normalized,
                is_valid=0 < speed_val <= 140,
                source_feed="td_speedmap_xml",
                data_source="live",
            )
        )
    return records


def parse_city_dashboard_speed_json(
    json_text: str,
    topology: NetworkTopology,
    captured_at: datetime | None = None,
) -> list[TrafficSnapshotRecord]:
    """Parse DATA.GOV.HK City Dashboard Traffic Speed JSON (supplementary feed)."""
    payload = json.loads(json_text)
    items = payload if isinstance(payload, list) else payload.get("data", [])
    seg_lookup = topology.corridor_by_td_segment()
    snapshot_ts = _normalize_hkt_iso(None, captured_at)
    records: list[TrafficSnapshotRecord] = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("link_id") or item.get("id") or item.get("district") or f"DASH_{idx}")
        speed_raw = item.get("speed") or item.get("avg_speed") or item.get("traffic_speed")
        if speed_raw is None:
            continue
        try:
            speed_val = float(speed_raw)
        except (TypeError, ValueError):
            continue
        corridor = seg_lookup.get(raw_id)
        records.append(
            TrafficSnapshotRecord(
                snapshot_ts_hkt=_normalize_hkt_iso(item.get("capture_date") or item.get("timestamp"), captured_at)
                if (item.get("capture_date") or item.get("timestamp"))
                else snapshot_ts,
                link_id=corridor.link_id if corridor else f"TD_DASH_{raw_id}",
                raw_segment_id=raw_id,
                district_code=corridor.district_code if corridor else "UNK",
                region=corridor.region if corridor else str(item.get("region", "HK")).upper(),
                road_type=corridor.road_type if corridor else "MAJOR_ROAD",
                speed_kmh=round(speed_val, 2),
                travel_time_sec=_compute_travel_time_sec(speed_val, corridor),
                saturation_level=_infer_saturation(speed_val, corridor),
                is_valid=0 < speed_val <= 140,
                source_feed="td_city_dashboard_json",
                data_source="live",
            )
        )
    return records


def parse_special_traffic_news_xml(
    xml_text: str,
    captured_at: datetime | None = None,
) -> list[TrafficIncidentRecord]:
    """Parse TD Special Traffic News XML for active incidents/road closures."""
    root = ET.fromstring(xml_text)
    snapshot_ts = _normalize_hkt_iso(None, captured_at)
    incidents: list[TrafficIncidentRecord] = []

    for elem in root.iter():
        if _strip_ns(elem.tag).lower() != "message":
            continue
        msg_id = _find_child_text(elem, "msgID", "id")
        status = _find_child_text(elem, "CurrentStatus", "status") or "ACTIVE"
        msg_en = _find_child_text(elem, "EngText", "ChinText", "text")
        ref_date = _find_child_text(elem, "ReferenceDate", "date") or snapshot_ts
        if not msg_en and not msg_id:
            continue
        incidents.append(
            TrafficIncidentRecord(
                snapshot_ts_hkt=snapshot_ts,
                msg_id=msg_id or f"INC_{len(incidents) + 1}",
                status=status,
                message_en=msg_en,
                reference_date=ref_date,
                data_source="live",
            )
        )
    return incidents


def fetch_td_traffic(
    topology: NetworkTopology,
    client: PoliteHttpClient,
    captured_at: datetime | None = None,
) -> tuple[list[TrafficSnapshotRecord], list[TrafficIncidentRecord]]:
    """Fetch live TD road speeds (with XML -> SpeedMap -> JSON fallback) and special traffic news."""
    ts = captured_at or datetime.now(HKT)
    speed_records: list[TrafficSnapshotRecord] = []

    irn_url = topology.api_endpoints.get("td_irn_avg_speed_xml")
    if irn_url:
        try:
            resp = client.get(irn_url)
            speed_records = parse_irn_avg_speed_xml(resp.text, topology, ts)
        except Exception:
            speed_records = []

    if not speed_records and topology.api_endpoints.get("td_speedmap_xml"):
        try:
            resp = client.get(topology.api_endpoints["td_speedmap_xml"])
            speed_records = parse_speedmap_xml(resp.text, topology, ts)
        except Exception:
            speed_records = []

    if not speed_records and topology.api_endpoints.get("td_city_dashboard_json"):
        resp = client.get(topology.api_endpoints["td_city_dashboard_json"])
        speed_records = parse_city_dashboard_speed_json(resp.text, topology, ts)

    incidents: list[TrafficIncidentRecord] = []
    news_url = topology.api_endpoints.get("td_special_traffic_news_xml")
    if news_url:
        try:
            news_resp = client.get(news_url)
            incidents = parse_special_traffic_news_xml(news_resp.text, ts)
        except Exception:
            incidents = []

    return speed_records, incidents
