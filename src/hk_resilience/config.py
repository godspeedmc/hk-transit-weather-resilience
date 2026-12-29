"""Typed configuration loader for Hong Kong geospatial network topology."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - fallback only in minimal Python envs
    yaml = None  # type: ignore[assignment]


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "config" / "network_topology.yaml"
DEFAULT_GEOJSON_PATH = DEFAULT_PROJECT_ROOT / "data" / "geo" / "hk_18_districts.geojson"


@dataclass(frozen=True)
class DistrictConfig:
    code: str
    name_en: str
    name_tc: str
    region: str
    lat: float
    lon: float
    hko_aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CorridorConfig:
    link_id: str
    td_segment_ids: tuple[str, ...]
    corridor_group: str
    name: str
    district_code: str
    region: str
    road_type: str
    direction: str
    length_km: float
    free_flow_kmh: float
    rain_sensitivity: float
    is_cross_harbour: bool


@dataclass(frozen=True)
class CorridorEdge:
    upstream: str
    downstream: str
    weight: float


@dataclass(frozen=True)
class BusRouteConfig:
    route: str
    operator: str
    service_type: str
    corridor_link_id: str
    district_code: str
    description: str
    scheduled_peak_headway_min: float
    scheduled_offpeak_headway_min: float
    screenline_stops: tuple[str, ...] = ()


@dataclass(frozen=True)
class LogisticsHubConfig:
    hub_id: str
    name: str
    district_code: str
    lat: float
    lon: float
    default_sla_min: int
    corridors_by_region: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class NetworkTopology:
    timezone: str
    snapshot_interval_minutes: int
    peak_start_hour: int
    peak_end_hour: int
    api_endpoints: dict[str, str]
    districts: tuple[DistrictConfig, ...]
    corridors: tuple[CorridorConfig, ...]
    corridor_edges: tuple[CorridorEdge, ...]
    bus_watchlist: tuple[BusRouteConfig, ...]
    logistics_hubs: tuple[LogisticsHubConfig, ...]

    def district_by_code(self) -> dict[str, DistrictConfig]:
        return {d.code: d for d in self.districts}

    def district_by_hko_place(self) -> dict[str, DistrictConfig]:
        mapping: dict[str, DistrictConfig] = {}
        for d in self.districts:
            mapping[d.name_en.lower()] = d
            for alias in d.hko_aliases:
                mapping[alias.lower()] = d
        return mapping

    def corridor_by_id(self) -> dict[str, CorridorConfig]:
        return {c.link_id: c for c in self.corridors}

    def corridor_by_td_segment(self) -> dict[str, CorridorConfig]:
        mapping: dict[str, CorridorConfig] = {}
        for c in self.corridors:
            mapping[c.link_id] = c
            for seg_id in c.td_segment_ids:
                mapping[str(seg_id)] = c
        return mapping

    def upstream_edges_for(self, link_id: str) -> list[CorridorEdge]:
        return [e for e in self.corridor_edges if e.downstream == link_id]

    def downstream_edges_for(self, link_id: str) -> list[CorridorEdge]:
        return [e for e in self.corridor_edges if e.upstream == link_id]

    def hub_by_id(self) -> dict[str, LogisticsHubConfig]:
        return {h.hub_id: h for h in self.logistics_hubs}


def _load_yaml_file(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        return loaded
    raise RuntimeError(
        "PyYAML is required to load network_topology.yaml. Install dependencies via `pip install -e .`."
    )


def load_topology(config_path: Path | None = None) -> NetworkTopology:
    """Load and validate the Hong Kong network topology configuration."""
    path = config_path or DEFAULT_CONFIG_PATH
    data = _load_yaml_file(path)

    districts = tuple(
        DistrictConfig(
            code=str(d["code"]),
            name_en=str(d["name_en"]),
            name_tc=str(d["name_tc"]),
            region=str(d["region"]),
            lat=float(d["lat"]),
            lon=float(d["lon"]),
            hko_aliases=tuple(str(a) for a in d.get("hko_aliases", [])),
        )
        for d in data["districts"]
    )
    corridors = tuple(
        CorridorConfig(
            link_id=str(c["link_id"]),
            td_segment_ids=tuple(str(s) for s in c.get("td_segment_ids", [])),
            corridor_group=str(c["corridor_group"]),
            name=str(c["name"]),
            district_code=str(c["district_code"]),
            region=str(c["region"]),
            road_type=str(c["road_type"]),
            direction=str(c["direction"]),
            length_km=float(c["length_km"]),
            free_flow_kmh=float(c["free_flow_kmh"]),
            rain_sensitivity=float(c["rain_sensitivity"]),
            is_cross_harbour=bool(c.get("is_cross_harbour", False)),
        )
        for c in data["corridors"]
    )
    edges = tuple(
        CorridorEdge(
            upstream=str(e["upstream"]),
            downstream=str(e["downstream"]),
            weight=float(e["weight"]),
        )
        for e in data["corridor_edges"]
    )
    bus_watchlist = tuple(
        BusRouteConfig(
            route=str(b["route"]),
            operator=str(b["operator"]).upper(),
            service_type=str(b.get("service_type", "1")),
            corridor_link_id=str(b["corridor_link_id"]),
            district_code=str(b["district_code"]),
            description=str(b["description"]),
            scheduled_peak_headway_min=float(b["scheduled_peak_headway_min"]),
            scheduled_offpeak_headway_min=float(b["scheduled_offpeak_headway_min"]),
            screenline_stops=tuple(str(s) for s in b.get("screenline_stops", [])),
        )
        for b in data["bus_watchlist"]
    )
    hubs = tuple(
        LogisticsHubConfig(
            hub_id=str(h["hub_id"]),
            name=str(h["name"]),
            district_code=str(h["district_code"]),
            lat=float(h["lat"]),
            lon=float(h["lon"]),
            default_sla_min=int(h["default_sla_min"]),
            corridors_by_region={
                str(region): tuple(str(link) for link in links)
                for region, links in h.get("corridors_by_region", {}).items()
            },
        )
        for h in data["logistics_hubs"]
    )

    peak_hours = data.get("peak_hours_hkt", {"start": 7, "end": 22})
    return NetworkTopology(
        timezone=str(data.get("timezone", "Asia/Hong_Kong")),
        snapshot_interval_minutes=int(data.get("snapshot_interval_minutes", 15)),
        peak_start_hour=int(peak_hours["start"]),
        peak_end_hour=int(peak_hours["end"]),
        api_endpoints={str(k): str(v) for k, v in data["api_endpoints"].items()},
        districts=districts,
        corridors=corridors,
        corridor_edges=edges,
        bus_watchlist=bus_watchlist,
        logistics_hubs=hubs,
    )
