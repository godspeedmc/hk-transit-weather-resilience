"""Unified CLI for the Hong Kong Transit & Weather Resilience Index pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import click

from hk_resilience.config import DEFAULT_PROJECT_ROOT, load_topology
from hk_resilience.ingest.runner import run_bootstrap_ingestion, run_live_ingestion
from hk_resilience.ml.explain import generate_shap_explanations
from hk_resilience.ml.simulator import SCENARIO_PRESETS, simulate_hub_to_district
from hk_resilience.ml.train import train_and_benchmark_models
from hk_resilience.warehouse.duckdb_runner import build_warehouse, export_powerbi_star_schema
from hk_resilience.warehouse.pages_export import export_pages_snapshot


@click.group()
def main() -> None:
    """Hong Kong Transit & Weather Resilience Index CLI."""


@main.command()
@click.option("--days", default=21, show_default=True, type=int, help="Number of historical days to seed.")
@click.option("--seed", default=42, show_default=True, type=int, help="Deterministic RNG seed.")
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def bootstrap(days: int, seed: int, root: Path) -> None:
    """Generate calibrated historical bootstrap snapshots (data_source='bootstrap')."""
    summary = run_bootstrap_ingestion(days=days, project_root=root, seed=seed)
    click.echo(json.dumps(summary.__dict__, indent=2))


@main.command()
@click.option(
    "--source",
    default="all",
    show_default=True,
    type=click.Choice(["all", "td", "bus", "kmb", "ctb", "hko"], case_sensitive=False),
    help="Live DATA.GOV.HK / HKO source(s) to poll.",
)
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def ingest(source: str, root: Path) -> None:
    """Poll live Hong Kong open data APIs and persist timestamped HKT snapshots."""
    summary = run_live_ingestion(source=source.lower(), project_root=root)
    click.echo(json.dumps(summary.__dict__, indent=2))


@main.command()
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def transform(root: Path) -> None:
    """Execute DuckDB Bronze -> Silver -> Gold SQL transformations and DQ checks."""
    summary = build_warehouse(project_root=root)
    click.echo(json.dumps(summary.__dict__, indent=2))


@main.command()
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def train(root: Path) -> None:
    """Benchmark LightGBM vs XGBoost recovery models and compute TreeSHAP spillover attributions."""
    metrics = train_and_benchmark_models(project_root=root)
    shap_summary = generate_shap_explanations(project_root=root)
    click.echo(
        json.dumps(
            {
                "winner_model": metrics["winner_model"],
                "benchmarks": metrics["benchmarks"],
                "top_shap_features": shap_summary["global_importance"][:5],
            },
            indent=2,
        )
    )


@main.command("export-pbi")
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def export_pbi(root: Path) -> None:
    """Export Power BI Star Schema tables as Parquet and CSV into data/powerbi/."""
    written = export_powerbi_star_schema(project_root=root)
    click.echo(json.dumps({"files_exported": len(written), "paths": [str(p) for p in written]}, indent=2))


@main.command("export-pages")
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def export_pages(root: Path) -> None:
    """Export live telemetry JSON snapshot for GitHub Pages (`docs/data/latest.json`)."""
    out_path = export_pages_snapshot(project_root=root)
    click.echo(json.dumps({"output_path": str(out_path)}, indent=2))


@main.command()
@click.option("--hub", default="kwai_tsing", show_default=True, help="Origin logistics hub ID.")
@click.option("--dest", default="CW", show_default=True, help="Destination HK district code (e.g. CW, KT, ST).")
@click.option(
    "--signal",
    default="WRAINA",
    show_default=True,
    type=click.Choice(list(SCENARIO_PRESETS.keys()), case_sensitive=False),
    help="HKO weather scenario preset.",
)
@click.option("--rainfall", default=None, type=float, help="Optional override rainfall (mm/hr).")
@click.option("--hour", default=17, show_default=True, type=int, help="Dispatch hour (7-22 HKT).")
@click.option("--incident", default=None, type=str, help="Optional incident corridor link_id (e.g. TOLO_ST_SB).")
@click.option("--root", default=str(DEFAULT_PROJECT_ROOT), type=click.Path(path_type=Path))
def simulate(
    hub: str,
    dest: str,
    signal: str,
    rainfall: float | None,
    hour: int,
    incident: str | None,
    root: Path,
) -> None:
    """Run a Hub-to-District What-If Logistics Routing simulation."""
    topo = load_topology(root / "config" / "network_topology.yaml")
    result = simulate_hub_to_district(
        topology=topo,
        hub_id=hub,
        dest_district_code=dest.upper(),
        scenario_code=signal.upper(),
        rainfall_mm_hr=rainfall,
        hour_hkt=hour,
        incident_corridor_id=incident,
    )
    click.echo(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
