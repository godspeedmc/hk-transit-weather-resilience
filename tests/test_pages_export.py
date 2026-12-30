"""Tests for the static GitHub Pages telemetry JSON exporter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from hk_resilience.config import DEFAULT_PROJECT_ROOT
from hk_resilience.warehouse.pages_export import export_pages_snapshot


def test_export_pages_snapshot_from_live_partition(tmp_path: Path) -> None:
    geo_dst = tmp_path / "data" / "geo" / "hk_18_districts.geojson"
    geo_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DEFAULT_PROJECT_ROOT / "data" / "geo" / "hk_18_districts.geojson", geo_dst)

    part = tmp_path / "data" / "raw" / "dt=2026-12-30"
    part.mkdir(parents=True, exist_ok=True)

    (part / "traffic_snapshots.csv").write_text(
        "snapshot_ts_hkt,link_id,raw_segment_id,district_code,region,road_type,speed_kmh,"
        "travel_time_sec,saturation_level,is_valid,source_feed,data_source\n"
        "2026-12-30T11:21:00+08:00,TD_SEG_1,1,CW,HKI,MAJOR_ROAD,55.0,160.0,GOOD,True,td,live\n"
        "2026-12-30T11:21:00+08:00,TD_SEG_2,2,KC,KLN,MAJOR_ROAD,18.0,450.0,BAD,True,td,live\n",
        encoding="utf-8",
    )
    (part / "bus_headways.csv").write_text(
        "snapshot_ts_hkt,operator,route,direction,corridor_link_id,district_code,stops_observed,"
        "gps_tracked_ratio,avg_headway_min,median_headway_min,max_headway_min,headway_std_min,"
        "scheduled_headway_min,headway_excess_min,bunching_rate,service_gap_rate,data_source\n"
        "2026-12-30T11:27:00+08:00,KMB,101,I,CHT_SB,KC,25,0.9,16.0,15.5,20.0,2.1,10.0,6.0,0.2,0.5,live\n",
        encoding="utf-8",
    )
    (part / "weather_districts.csv").write_text(
        "snapshot_ts_hkt,district_code,district_name_en,rainfall_mm_hr,rainfall_min_mm_hr,"
        "temperature_c,humidity_pct,rainstorm_code,tc_signal_code,thunderstorm_active,"
        "weather_severity_tier,data_source\n"
        "2026-12-30T11:02:00+08:00,CW,Central and Western,2.5,0.0,20.0,82.0,NONE,NONE,False,0,live\n",
        encoding="utf-8",
    )
    (part / "weather_warnings.csv").write_text(
        "snapshot_ts_hkt,rainstorm_code,tc_signal_code,thunderstorm_active,landslip_active,"
        "nt_flooding_active,weather_severity_tier,active_warning_codes,data_source\n"
        "2026-12-30T11:27:00+08:00,NONE,NONE,False,False,False,0,NONE,live\n",
        encoding="utf-8",
    )
    (part / "traffic_incidents.csv").write_text(
        "snapshot_ts_hkt,msg_id,status,message_en,reference_date,data_source\n"
        "2026-12-30T11:27:00+08:00,9001,2,Lane closure on Tolo Highway,2026/12/30 11:20,live\n",
        encoding="utf-8",
    )

    out_path = export_pages_snapshot(project_root=tmp_path)
    assert out_path == tmp_path / "docs" / "data" / "latest.json"
    payload = json.loads(out_path.read_text(encoding="utf-8"))

    assert payload["partition_date"] == "2026-12-30"
    assert payload["summary"]["valid_traffic_segments"] == 2
    assert payload["summary"]["bad_segments"] == 1
    assert payload["summary"]["bus_routes_observed"] == 1
    assert payload["summary"]["active_incidents_count"] == 1
    assert len(payload["districts"]) == 18
    assert len(payload["geojson"]["features"]) == 18
