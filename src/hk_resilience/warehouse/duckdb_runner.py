"""DuckDB Bronze -> Silver -> Gold -> Power BI star-schema orchestrator & DQ assertions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hk_resilience.config import DEFAULT_PROJECT_ROOT, NetworkTopology, load_topology

try:
    import duckdb
except ImportError:  # pragma: no cover
    duckdb = None  # type: ignore[assignment]


PBI_EXPORT_TABLES = (
    "pbi_dim_date_time",
    "pbi_dim_district",
    "pbi_dim_corridor",
    "pbi_dim_bus_route",
    "pbi_dim_weather_signal",
    "pbi_fact_traffic_resilience",
    "pbi_fact_bus_headway_health",
    "pbi_fact_weather_observations",
    "pbi_fact_recovery_events",
)


@dataclass
class WarehouseBuildSummary:
    db_path: str
    traffic_silver_rows: int
    corridor_gold_rows: int
    district_gold_rows: int
    recovery_event_rows: int
    dq_checks_passed: list[str]


def _require_duckdb() -> Any:
    if duckdb is None:
        raise RuntimeError(
            "duckdb is not installed in this Python environment. "
            "Run `pip install -e .` to execute the DuckDB warehouse pipeline."
        )
    return duckdb


def _populate_dimensions(conn: Any, topology: NetworkTopology) -> None:
    conn.execute("DELETE FROM dim_districts")
    conn.executemany(
        "INSERT INTO dim_districts VALUES (?, ?, ?, ?, ?, ?)",
        [(d.code, d.name_en, d.name_tc, d.region, d.lat, d.lon) for d in topology.districts],
    )

    conn.execute("DELETE FROM dim_corridors")
    conn.executemany(
        "INSERT INTO dim_corridors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                c.link_id,
                c.corridor_group,
                c.name,
                c.district_code,
                c.region,
                c.road_type,
                c.direction,
                c.length_km,
                c.free_flow_kmh,
                c.rain_sensitivity,
                c.is_cross_harbour,
            )
            for c in topology.corridors
        ],
    )

    conn.execute("DELETE FROM dim_corridor_edges")
    conn.executemany(
        "INSERT INTO dim_corridor_edges VALUES (?, ?, ?)",
        [(e.upstream, e.downstream, e.weight) for e in topology.corridor_edges],
    )

    conn.execute("DELETE FROM dim_bus_routes")
    conn.executemany(
        "INSERT INTO dim_bus_routes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                b.operator,
                b.route,
                b.service_type,
                b.corridor_link_id,
                b.district_code,
                b.description,
                b.scheduled_peak_headway_min,
                b.scheduled_offpeak_headway_min,
            )
            for b in topology.bus_watchlist
        ],
    )


def _load_raw_csvs(conn: Any, raw_root: Path) -> None:
    table_file_map = {
        "bronze_traffic_snapshots": "traffic_snapshots.csv",
        "bronze_bus_eta_snapshots": "bus_headways.csv",
        "bronze_weather_district_snapshots": "weather_districts.csv",
        "bronze_weather_warnings": "weather_warnings.csv",
        "bronze_traffic_incidents": "traffic_incidents.csv",
    }
    for table_name, filename in table_file_map.items():
        conn.execute(f"DELETE FROM {table_name}")
        csv_paths = sorted(raw_root.glob(f"*/{filename}"))
        for csv_path in csv_paths:
            conn.execute(
                f"INSERT INTO {table_name} BY NAME "
                "SELECT * FROM read_csv_auto(?, header=true, hive_partitioning=false)",
                [str(csv_path)],
            )


def _run_dq_assertions(conn: Any) -> list[str]:
    checks = [
        (
            "all_18_districts_present",
            "SELECT COUNT(DISTINCT district_code) FROM gold_district_resilience_15m",
            lambda v: v == 18,
        ),
        (
            "no_null_disruption_ratio",
            "SELECT COUNT(*) FROM gold_corridor_resilience_15m WHERE disruption_ratio IS NULL",
            lambda v: v == 0,
        ),
        (
            "resilience_score_bounds_0_100",
            "SELECT COUNT(*) FROM gold_district_resilience_15m WHERE district_resilience_index < 0 OR district_resilience_index > 100",
            lambda v: v == 0,
        ),
        (
            "recovery_target_positive",
            "SELECT COUNT(*) FROM gold_ml_recovery_features WHERE target_recovery_time_min < 15 OR target_recovery_time_min > 240",
            lambda v: v == 0,
        ),
    ]
    passed: list[str] = []
    for name, query, predicate in checks:
        val = conn.execute(query).fetchone()[0]
        if not predicate(val):
            raise AssertionError(f"DuckDB DQ check failed: {name} (got {val})")
        passed.append(name)
    return passed


def build_warehouse(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    db_path: Path | None = None,
    topology: NetworkTopology | None = None,
) -> WarehouseBuildSummary:
    """Build or refresh the DuckDB Bronze -> Silver -> Gold -> Power BI warehouse."""
    ddb = _require_duckdb()
    topo = topology or load_topology(project_root / "config" / "network_topology.yaml")
    target_db = db_path or (project_root / "data" / "warehouse" / "hk_resilience.duckdb")
    target_db.parent.mkdir(parents=True, exist_ok=True)

    sql_files = [
        project_root / "sql" / "bronze" / "01_schema.sql",
        project_root / "sql" / "silver" / "02_silver_clean.sql",
        project_root / "sql" / "gold" / "03_gold_baselines_resilience.sql",
        project_root / "sql" / "gold" / "04_gold_recovery_events.sql",
        project_root / "sql" / "powerbi" / "05_pbi_star_schema.sql",
    ]

    conn = ddb.connect(str(target_db))
    try:
        conn.execute(sql_files[0].read_text(encoding="utf-8"))
        _populate_dimensions(conn, topo)
        _load_raw_csvs(conn, project_root / "data" / "raw")

        for sql_file in sql_files[1:]:
            conn.execute(sql_file.read_text(encoding="utf-8"))

        dq_passed = _run_dq_assertions(conn)
        traffic_rows = int(conn.execute("SELECT COUNT(*) FROM silver_traffic_15m").fetchone()[0])
        corridor_rows = int(conn.execute("SELECT COUNT(*) FROM gold_corridor_resilience_15m").fetchone()[0])
        district_rows = int(conn.execute("SELECT COUNT(*) FROM gold_district_resilience_15m").fetchone()[0])
        recovery_rows = int(conn.execute("SELECT COUNT(*) FROM gold_ml_recovery_features").fetchone()[0])
    finally:
        conn.close()

    return WarehouseBuildSummary(
        db_path=str(target_db),
        traffic_silver_rows=traffic_rows,
        corridor_gold_rows=corridor_rows,
        district_gold_rows=district_rows,
        recovery_event_rows=recovery_rows,
        dq_checks_passed=dq_passed,
    )


def export_powerbi_star_schema(
    project_root: Path = DEFAULT_PROJECT_ROOT,
    db_path: Path | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Export all Power BI Star Schema views to Parquet and CSV files."""
    ddb = _require_duckdb()
    target_db = db_path or (project_root / "data" / "warehouse" / "hk_resilience.duckdb")
    out_dir = output_dir or (project_root / "data" / "powerbi")
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    conn = ddb.connect(str(target_db), read_only=True)
    try:
        for view_name in PBI_EXPORT_TABLES:
            pq_path = out_dir / f"{view_name}.parquet"
            csv_path = out_dir / f"{view_name}.csv"
            conn.execute(f"COPY (SELECT * FROM {view_name}) TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
            conn.execute(f"COPY (SELECT * FROM {view_name}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')")
            written.extend([pq_path, csv_path])
    finally:
        conn.close()
    return written
