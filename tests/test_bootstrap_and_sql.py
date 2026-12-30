"""Tests for network topology integrity, bootstrap generation, SQL contracts, and DuckDB warehouse."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from hk_resilience.config import DEFAULT_GEOJSON_PATH, DEFAULT_PROJECT_ROOT, load_topology
from hk_resilience.ingest.bootstrap import generate_bootstrap_dataset
from hk_resilience.ingest.runner import run_bootstrap_ingestion
from hk_resilience.warehouse.analytics_fallback import (
    compute_disruption_ratio,
    compute_recovery_events_python,
)
from hk_resilience.warehouse.duckdb_runner import (
    _load_raw_csvs,
    build_warehouse,
    export_powerbi_star_schema,
)

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


def test_topology_and_geojson_integrity() -> None:
    topo = load_topology()
    assert len(topo.districts) == 18
    assert len(topo.corridors) == 36
    assert len(topo.bus_watchlist) == 18
    assert len(topo.logistics_hubs) == 6

    district_codes = {d.code for d in topo.districts}
    corridor_ids = {c.link_id for c in topo.corridors}

    # Every district has at least one monitored strategic road link
    covered_districts = {c.district_code for c in topo.corridors}
    assert covered_districts == district_codes

    # Every spillover edge references valid corridors
    for edge in topo.corridor_edges:
        assert edge.upstream in corridor_ids
        assert edge.downstream in corridor_ids
        assert 0.0 < edge.weight <= 1.0

    # GeoJSON contains all 18 district codes with closed polygon rings
    geo = json.loads(DEFAULT_GEOJSON_PATH.read_text(encoding="utf-8"))
    geo_codes = {f["properties"]["district_code"] for f in geo["features"]}
    assert geo_codes == district_codes
    for feat in geo["features"]:
        ring = feat["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1], f"Unclosed polygon for {feat['id']}"


def test_bootstrap_generation_and_recovery_events_parity() -> None:
    topo = load_topology()
    bundle = generate_bootstrap_dataset(topo, days=8, seed=42)

    # 8 days * 61 slots/day (07:00..22:00 every 15m) = 488 timestamps
    assert len(bundle.warning_records) == 8 * 61
    assert len(bundle.weather_records) == 8 * 61 * 18
    assert len(bundle.traffic_records) == 8 * 61 * len(topo.corridors)
    assert all(r.data_source == "bootstrap" for r in bundle.traffic_records[:50])

    # Confirm embedded rainstorm episodes appear in 8-day window (Day 3 Amber, Day 7 Red)
    rain_codes = {w.rainstorm_code for w in bundle.warning_records}
    assert "WRAINA" in rain_codes
    assert "WRAINR" in rain_codes

    # Verify Disruption Ratio math
    assert compute_disruption_ratio(150.0, 100.0) == 0.5
    assert compute_disruption_ratio(100.0, 100.0) == 0.0

    # Verify recovery event detection produces valid non-empty events
    events = compute_recovery_events_python(bundle.traffic_records)
    assert len(events) > 100
    assert all(15.0 <= e.recovery_time_min <= 240.0 for e in events)
    uncensored = [e for e in events if not e.is_censored]
    assert len(uncensored) > 50


def test_sql_layer_files_exist_and_contain_required_constructs() -> None:
    sql_dir = DEFAULT_PROJECT_ROOT / "sql"
    bronze = (sql_dir / "bronze" / "01_schema.sql").read_text(encoding="utf-8")
    silver = (sql_dir / "silver" / "02_silver_clean.sql").read_text(encoding="utf-8")
    gold_res = (sql_dir / "gold" / "03_gold_baselines_resilience.sql").read_text(encoding="utf-8")
    gold_rec = (sql_dir / "gold" / "04_gold_recovery_events.sql").read_text(encoding="utf-8")
    pbi = (sql_dir / "powerbi" / "05_pbi_star_schema.sql").read_text(encoding="utf-8")

    assert "bronze_traffic_snapshots" in bronze
    assert "time_bucket(INTERVAL '15 minutes'" in silver
    assert "MEDIAN(travel_time_sec)" in gold_res
    assert "LAG(disruption_ratio" in gold_res
    assert "upstream_disruption_lag_15m" in gold_res
    assert "LEAD(disruption_ratio, 2)" in gold_rec
    assert "target_recovery_time_min" in gold_rec
    assert "pbi_fact_traffic_resilience" in pbi


def test_load_raw_csvs_disables_hive_partitioning(tmp_path: Path) -> None:
    live_dir = tmp_path / "dt=2026-12-29"
    live_dir.mkdir(parents=True)
    csv_path = live_dir / "traffic_snapshots.csv"
    csv_path.write_text("snapshot_ts_hkt,link_id\n", encoding="utf-8")

    executed: list[tuple[str, list[Any] | None]] = []

    class _FakeConn:
        def execute(self, sql: str, params: list[Any] | None = None) -> None:
            executed.append((sql, params))

    _load_raw_csvs(_FakeConn(), tmp_path)

    inserts = [(sql, params) for sql, params in executed if sql.startswith("INSERT INTO")]
    assert len(inserts) == 1
    sql, params = inserts[0]
    assert "INSERT INTO bronze_traffic_snapshots BY NAME" in sql
    assert "hive_partitioning=false" in sql
    assert params == [str(csv_path)]


@pytest.mark.requires_duckdb
@pytest.mark.skipif(not HAS_DUCKDB, reason="duckdb not installed in offline sandbox")
def test_duckdb_warehouse_end_to_end(tmp_path: Path) -> None:
    # Copy SQL & config paths into temp project root
    for sub in ("config", "sql"):
        dst = tmp_path / sub
        dst.mkdir(parents=True, exist_ok=True)
        for src_file in (DEFAULT_PROJECT_ROOT / sub).rglob("*"):
            if src_file.is_file():
                rel = src_file.relative_to(DEFAULT_PROJECT_ROOT)
                target = tmp_path / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src_file.read_bytes())

    run_bootstrap_ingestion(days=8, project_root=tmp_path, seed=7)

    # Simulate a live Hive-named partition (dt=YYYY-MM-DD) alongside bootstrap
    live_part = tmp_path / "data" / "raw" / "dt=2026-12-29"
    live_part.mkdir(parents=True, exist_ok=True)
    for csv_file in (tmp_path / "data" / "raw" / "bootstrap").glob("*.csv"):
        shutil.copy2(csv_file, live_part / csv_file.name)

    summary = build_warehouse(project_root=tmp_path)
    assert summary.traffic_silver_rows > 10000
    assert summary.recovery_event_rows > 50
    assert len(summary.dq_checks_passed) == 4

    exported = export_powerbi_star_schema(project_root=tmp_path)
    assert len(exported) == 18  # 9 views * (parquet + csv)
