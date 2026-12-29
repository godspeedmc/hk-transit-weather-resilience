"""Unit tests for Transport Department, KMB/LWB, Citybus v2, and HKO open data parsers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from hk_resilience.config import load_topology
from hk_resilience.ingest.bus_eta import parse_ctb_stop_etas_json, parse_kmb_route_eta_json
from hk_resilience.ingest.hko_weather import parse_hko_rhrread_json, parse_hko_warnsum_json
from hk_resilience.ingest.td_traffic import (
    parse_irn_avg_speed_xml,
    parse_special_traffic_news_xml,
    parse_speedmap_xml,
)

FIXTURES = Path(__file__).parent / "fixtures"
HKT = timezone(timedelta(hours=8))


def test_parse_td_irn_avg_speed_xml() -> None:
    topo = load_topology()
    xml_text = (FIXTURES / "td_irn_avg_speed.xml").read_text(encoding="utf-8")
    records = parse_irn_avg_speed_xml(xml_text, topo)

    assert len(records) == 4
    by_link = {r.link_id: r for r in records}
    assert "CHT_SB" in by_link
    assert by_link["CHT_SB"].district_code == "KC"
    assert by_link["CHT_SB"].saturation_level == "BAD"
    assert by_link["CHT_SB"].is_valid is True
    assert by_link["CHT_SB"].snapshot_ts_hkt.endswith("+08:00")

    assert by_link["WHC_SB"].saturation_level == "GOOD"
    assert by_link["TD_SEG_99999"].is_valid is False


def test_parse_td_speedmap_xml_and_special_news() -> None:
    topo = load_topology()
    xml_text = (FIXTURES / "td_speedmap.xml").read_text(encoding="utf-8")
    records = parse_speedmap_xml(xml_text, topo)
    assert len(records) == 2
    assert records[0].link_id == "CHT_SB"
    assert records[0].saturation_level == "BAD"
    assert records[1].link_id == "EHC_SB"
    assert records[1].saturation_level == "AVERAGE"

    news_xml = (FIXTURES / "td_special_news.xml").read_text(encoding="utf-8")
    incidents = parse_special_traffic_news_xml(news_xml)
    assert len(incidents) == 1
    assert incidents[0].msg_id == "STN2026081401"
    assert "Tolo Highway" in incidents[0].message_en


def test_parse_kmb_route_eta_bunching_and_null_handling() -> None:
    topo = load_topology()
    route_101 = next(b for b in topo.bus_watchlist if b.route == "101" and b.operator == "KMB")
    payload = (FIXTURES / "kmb_route_eta_101.json").read_text(encoding="utf-8")
    ref_time = datetime(2026, 8, 14, 18, 15, tzinfo=HKT)

    records = parse_kmb_route_eta_json(payload, route_101, captured_at=ref_time)
    by_dir = {r.direction: r for r in records}
    assert set(by_dir.keys()) == {"O", "I"}

    # Outbound has headways of 1.5 min (bunched!) and 12.5 min (service gap >= 6.0 * 1.75)
    out = by_dir["O"]
    assert out.bunching_rate == 0.5
    assert out.service_gap_rate == 0.5
    assert 0.6 < out.gps_tracked_ratio < 0.7  # 2 GPS + 1 Scheduled Bus

    # Inbound has a single 8.0 min headway (no bunching)
    inb = by_dir["I"]
    assert inb.avg_headway_min == 8.0
    assert inb.bunching_rate == 0.0
    assert inb.gps_tracked_ratio == 1.0


def test_parse_ctb_stop_etas_json() -> None:
    topo = load_topology()
    route_930 = next(b for b in topo.bus_watchlist if b.route == "930" and b.operator == "CTB")
    payload = (FIXTURES / "ctb_eta_930.json").read_text(encoding="utf-8")
    ref_time = datetime(2026, 8, 14, 18, 15, tzinfo=HKT)

    records = parse_ctb_stop_etas_json([payload], route_930, captured_at=ref_time)
    assert len(records) == 1
    rec = records[0]
    assert rec.operator == "CTB"
    assert rec.avg_headway_min == 9.5
    assert rec.bunching_rate == 0.0


def test_parse_hko_warnsum_and_rhrread_18_districts() -> None:
    topo = load_topology()
    warn_json = (FIXTURES / "hko_warnsum_amber.json").read_text(encoding="utf-8")
    rhr_json = (FIXTURES / "hko_rhrread.json").read_text(encoding="utf-8")

    warn = parse_hko_warnsum_json(warn_json)
    assert warn.rainstorm_code == "WRAINA"
    assert warn.thunderstorm_active is True
    assert warn.weather_severity_tier == 2

    districts = parse_hko_rhrread_json(rhr_json, topo, warning_state=warn)
    assert len(districts) == 18
    by_code = {d.district_code: d for d in districts}
    assert by_code["ST"].rainfall_mm_hr == 47.0
    assert by_code["TP"].rainfall_mm_hr == 52.0
    assert by_code["TP"].weather_severity_tier == 3  # >= 50 mm/hr local rainfall escalates tier
    assert by_code["CW"].rainfall_mm_hr == 38.0
    assert by_code["SK"].rainfall_mm_hr == 0.0
    assert by_code["SK"].rainstorm_code == "WRAINA"
