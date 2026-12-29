"""Tests for Dual What-If Logistics Simulator, spillover propagation, and ML contracts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from hk_resilience.config import DEFAULT_PROJECT_ROOT, load_topology
from hk_resilience.ingest.runner import run_bootstrap_ingestion
from hk_resilience.ml.explain import generate_shap_explanations
from hk_resilience.ml.features import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    chronological_train_test_indices,
)
from hk_resilience.ml.simulator import (
    simulate_citywide_scenario,
    simulate_hub_dispatch_matrix,
    simulate_hub_to_district,
)
from hk_resilience.ml.train import compute_sla_underestimation_rate, train_and_benchmark_models
from hk_resilience.warehouse.duckdb_runner import build_warehouse

HAS_ML_STACK = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("duckdb", "numpy", "pandas", "lightgbm", "xgboost", "shap", "sklearn")
)


def test_simulator_weather_monotonicity_across_all_18_districts() -> None:
    topo = load_topology()
    _, clear_d = simulate_citywide_scenario(topo, scenario_code="CLEAR", hour_hkt=17)
    _, amber_d = simulate_citywide_scenario(topo, scenario_code="WRAINA", hour_hkt=17)
    _, red_d = simulate_citywide_scenario(topo, scenario_code="WRAINR", hour_hkt=17)
    _, black_d = simulate_citywide_scenario(topo, scenario_code="WRAINB", hour_hkt=17)

    assert len(clear_d) == 18
    clear_dr = sum(d.avg_disruption_ratio for d in clear_d) / 18
    amber_dr = sum(d.avg_disruption_ratio for d in amber_d) / 18
    red_dr = sum(d.avg_disruption_ratio for d in red_d) / 18
    black_dr = sum(d.avg_disruption_ratio for d in black_d) / 18

    assert clear_dr < amber_dr < red_dr < black_dr

    clear_res = sum(d.resilience_index for d in clear_d) / 18
    black_res = sum(d.resilience_index for d in black_d) / 18
    assert black_res < clear_res


def test_upstream_tolo_incident_propagates_to_lion_rock_and_cht() -> None:
    topo = load_topology()
    base_corrs, _ = simulate_citywide_scenario(topo, scenario_code="WRAINA", hour_hkt=18)
    inc_corrs, _ = simulate_citywide_scenario(
        topo, scenario_code="WRAINA", hour_hkt=18, incident_corridor_id="TOLO_ST_SB"
    )
    base_map = {c.link_id: c for c in base_corrs}
    inc_map = {c.link_id: c for c in inc_corrs}

    # Direct hit on Tolo Highway + cascading spillover to Lion Rock & Tate's Cairn
    assert inc_map["TOLO_ST_SB"].disruption_ratio > base_map["TOLO_ST_SB"].disruption_ratio + 0.3
    assert inc_map["LION_ROCK_SB"].upstream_spillover_contrib > base_map["LION_ROCK_SB"].upstream_spillover_contrib
    assert inc_map["TATES_CAIRN_SB"].upstream_spillover_contrib > base_map["TATES_CAIRN_SB"].upstream_spillover_contrib
    assert inc_map["PRINCESS_MARG_SB"].disruption_ratio > base_map["PRINCESS_MARG_SB"].disruption_ratio


def test_hub_to_district_simulator_and_dispatch_matrix() -> None:
    topo = load_topology()
    clear_od = simulate_hub_to_district(topo, "kwai_tsing", "CW", scenario_code="CLEAR", hour_hkt=17)
    red_od = simulate_hub_to_district(topo, "kwai_tsing", "CW", scenario_code="WRAINR", hour_hkt=17)

    assert red_od.simulated_eta_min > clear_od.simulated_eta_min
    assert red_od.recommended_buffer_min > clear_od.recommended_buffer_min
    assert red_od.sla_breach_probability > clear_od.sla_breach_probability
    assert sum(red_od.driver_attribution.values()) > 0.0

    matrix = simulate_hub_dispatch_matrix(topo, "shatin_fotan", scenario_code="WRAINA", hour_hkt=18)
    assert len(matrix) == 18
    assert {m.dest_district_code for m in matrix} == {d.code for d in topo.districts}


def test_ml_feature_contracts_and_sla_metric() -> None:
    assert set(FEATURE_COLUMNS) == set(FEATURE_LABELS.keys())
    train_n, test_n = chronological_train_test_indices(100, test_fraction=0.2)
    assert train_n == 80 and test_n == 20

    rate = compute_sla_underestimation_rate([60.0, 45.0, 30.0, 90.0], [40.0, 42.0, 35.0, 50.0], tolerance_min=15.0)
    assert rate == 0.5  # 60-40=20 > 15 and 90-50=40 > 15


@pytest.mark.requires_ml
@pytest.mark.skipif(not HAS_ML_STACK, reason="Full ML stack not installed in offline sandbox")
def test_ml_training_and_shap_end_to_end(tmp_path: Path) -> None:
    for sub in ("config", "sql"):
        for src_file in (DEFAULT_PROJECT_ROOT / sub).rglob("*"):
            if src_file.is_file():
                target = tmp_path / src_file.relative_to(DEFAULT_PROJECT_ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src_file.read_bytes())

    run_bootstrap_ingestion(days=21, project_root=tmp_path, seed=42)
    build_warehouse(project_root=tmp_path)
    metrics = train_and_benchmark_models(project_root=tmp_path)
    assert metrics["winner_model"] in {"lightgbm", "xgboost"}

    shap_out = generate_shap_explanations(project_root=tmp_path)
    assert len(shap_out["global_importance"]) == len(FEATURE_COLUMNS)
    assert len(shap_out["waterfalls"]) >= 1
