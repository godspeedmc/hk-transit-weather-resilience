"""Ingestion orchestrator writing partitioned raw snapshots and loading Bronze tables."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hk_resilience.config import DEFAULT_PROJECT_ROOT, NetworkTopology, load_topology
from hk_resilience.ingest.bootstrap import generate_bootstrap_dataset
from hk_resilience.ingest.bus_eta import BusHeadwaySnapshotRecord, fetch_bus_etas
from hk_resilience.ingest.hko_weather import (
    DistrictWeatherRecord,
    WeatherWarningState,
    fetch_hko_weather,
)
from hk_resilience.ingest.http_client import PoliteHttpClient
from hk_resilience.ingest.td_traffic import (
    TrafficIncidentRecord,
    TrafficSnapshotRecord,
    fetch_td_traffic,
)

HKT = timezone(timedelta(hours=8))


@dataclass
class IngestSummary:
    mode: str
    snapshot_ts_hkt: str
    traffic_rows: int
    bus_rows: int
    weather_rows: int
    warning_rows: int
    incident_rows: int
    raw_dir: str


def _write_csv_records(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(records)


def _persist_raw_snapshot(
    raw_root: Path,
    partition_tag: str,
    traffic: list[TrafficSnapshotRecord],
    bus: list[BusHeadwaySnapshotRecord],
    weather: list[DistrictWeatherRecord],
    warnings: list[WeatherWarningState],
    incidents: list[TrafficIncidentRecord],
) -> Path:
    part_dir = raw_root / partition_tag
    part_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_records(part_dir / "traffic_snapshots.csv", [r.to_dict() for r in traffic])
    _write_csv_records(part_dir / "bus_headways.csv", [r.to_dict() for r in bus])
    _write_csv_records(part_dir / "weather_districts.csv", [r.to_dict() for r in weather])
    _write_csv_records(part_dir / "weather_warnings.csv", [r.to_dict() for r in warnings])
    if incidents:
        _write_csv_records(part_dir / "traffic_incidents.csv", [r.to_dict() for r in incidents])
    return part_dir


def run_bootstrap_ingestion(
    days: int = 21,
    project_root: Path = DEFAULT_PROJECT_ROOT,
    topology: NetworkTopology | None = None,
    seed: int = 42,
) -> IngestSummary:
    """Generate and persist the calibrated historical bootstrap dataset."""
    topo = topology or load_topology(project_root / "config" / "network_topology.yaml")
    bundle = generate_bootstrap_dataset(topo, days=days, seed=seed)

    raw_root = project_root / "data" / "raw"
    part_dir = raw_root / "bootstrap"
    # Overwrite bootstrap partition cleanly so re-runs are idempotent
    if part_dir.exists():
        for csv_file in part_dir.glob("*.csv"):
            csv_file.unlink()

    _persist_raw_snapshot(
        raw_root=raw_root,
        partition_tag="bootstrap",
        traffic=bundle.traffic_records,
        bus=bundle.bus_records,
        weather=bundle.weather_records,
        warnings=bundle.warning_records,
        incidents=[],
    )

    latest_ts = bundle.traffic_records[-1].snapshot_ts_hkt if bundle.traffic_records else datetime.now(HKT).isoformat()
    summary = IngestSummary(
        mode="bootstrap",
        snapshot_ts_hkt=latest_ts,
        traffic_rows=len(bundle.traffic_records),
        bus_rows=len(bundle.bus_records),
        weather_rows=len(bundle.weather_records),
        warning_rows=len(bundle.warning_records),
        incident_rows=0,
        raw_dir=str(part_dir),
    )
    (part_dir / "_manifest.json").write_text(json.dumps(summary.__dict__, indent=2), encoding="utf-8")
    return summary


def run_live_ingestion(
    source: str = "all",
    project_root: Path = DEFAULT_PROJECT_ROOT,
    topology: NetworkTopology | None = None,
) -> IngestSummary:
    """Poll live DATA.GOV.HK & HKO endpoints and append to daily HKT raw partition."""
    topo = topology or load_topology(project_root / "config" / "network_topology.yaml")
    now_hkt = datetime.now(HKT)
    partition_tag = f"dt={now_hkt.strftime('%Y-%m-%d')}"

    traffic: list[TrafficSnapshotRecord] = []
    incidents: list[TrafficIncidentRecord] = []
    bus: list[BusHeadwaySnapshotRecord] = []
    weather: list[DistrictWeatherRecord] = []
    warnings: list[WeatherWarningState] = []

    with PoliteHttpClient() as client:
        if source in {"all", "td"}:
            traffic, incidents = fetch_td_traffic(topo, client, now_hkt)
        if source in {"all", "bus", "kmb", "ctb"}:
            bus = fetch_bus_etas(topo, client, now_hkt)
        if source in {"all", "hko", "weather"}:
            weather, warn_state = fetch_hko_weather(topo, client, now_hkt)
            warnings = [warn_state]

    raw_root = project_root / "data" / "raw"
    part_dir = _persist_raw_snapshot(
        raw_root=raw_root,
        partition_tag=partition_tag,
        traffic=traffic,
        bus=bus,
        weather=weather,
        warnings=warnings,
        incidents=incidents,
    )

    return IngestSummary(
        mode=f"live:{source}",
        snapshot_ts_hkt=now_hkt.isoformat(),
        traffic_rows=len(traffic),
        bus_rows=len(bus),
        weather_rows=len(weather),
        warning_rows=len(warnings),
        incident_rows=len(incidents),
        raw_dir=str(part_dir),
    )
