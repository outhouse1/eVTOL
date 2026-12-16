#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the Chapter 6.1 joint spatial/state-space scale extension.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import evtol_lbbd_solver as core
import run_method_benchmarks as bench
import run_paper_experiments as paper
import run_scalability_benchmarks as legacy_scale


ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTDIR = ROOT / "results" / "scale_extension"
DEFAULT_VALIDATION_MANIFEST = ROOT / "results" / "validation" / "validation_manifest.json"
SCHEMA_VERSION = "CHAPTER6_SECTION62_JOINT_SCALE_V2"
DEFAULT_METHODS: Tuple[str, ...] = ("M0", "A1", "A2", "A3")
CASE_SPECS: Dict[str, Dict[str, Any]] = {
    "M44": {
        "size_label": "medium",
        "corridor_length_m": 35_000.0,
        "grid_step_m": 250.0,
        "corridor_half_width_m": 2_000.0,
        "reference_station_count": 36,
        "n_bs": 44,
    },
    "L52": {
        "size_label": "large",
        "corridor_length_m": 45_000.0,
        "grid_step_m": 250.0,
        "corridor_half_width_m": 2_000.0,
        "reference_station_count": 36,
        "n_bs": 52,
    },
    "XL60": {
        "size_label": "extra_large",
        "corridor_length_m": 55_000.0,
        "grid_step_m": 250.0,
        "corridor_half_width_m": 2_000.0,
        "reference_station_count": 36,
        "n_bs": 60,
    },
    "XXL68": {
        "size_label": "double_extra_large",
        "corridor_length_m": 65_000.0,
        "grid_step_m": 250.0,
        "corridor_half_width_m": 2_000.0,
        "reference_station_count": 36,
        "n_bs": 68,
    },
}


def case_definition(case_id: str) -> Dict[str, Any]:
    spec = dict(CASE_SPECS[case_id])
    length_m = float(spec["corridor_length_m"])
    derivation = paper.derive_reference_budgets(
        paper.REFERENCE_SERVICE_PROFILE,
        length_m,
        float(paper.MAIN_SCENARIO["nominal_cruise_speed_mps"]),
    )
    budgets = derivation["derived_budgets"]
    return {
        "case_id": case_id,
        **spec,
        "cruise_altitude_m": 300.0,
        "mean_link_margin_deficit_db": float(
            budgets["mean_link_margin_deficit_db"]
        ),
        "association_state_transition_limit": float(
            budgets["association_state_transition_limit"]
        ),
        "total_outage_distance_limit_m": float(
            budgets["total_outage_distance_limit_m"]
        ),
        "maximum_continuous_outage_distance_limit_m": float(
            budgets["maximum_continuous_outage_distance_limit_m"]
        ),
        "budget_rule": "V11_common_reference_service_profile",
        "difficulty_mechanism": (
            "nested_H36_difficult_core_plus_well_served_spatial_tail"
        ),
    }


def _longest_centerline_blind_run(
    grid_nodes: Sequence[core.Node],
    covered_ids: set[str],
) -> set[int]:
    nodes_by_column: Dict[int, List[core.Node]] = {}
    for node in grid_nodes:
        nodes_by_column.setdefault(int(node.ix), []).append(node)
    blind = {
        ix
        for ix, column in nodes_by_column.items()
        if min(column, key=lambda node: abs(node.y_m)).id
        not in covered_ids
    }
    runs: List[List[int]] = []
    for ix in sorted(blind):
        if not runs or ix > runs[-1][-1] + 1:
            runs.append([ix])
        else:
            runs[-1].append(ix)
    if not runs:
        raise RuntimeError(
            "Reference-density layout has no centerline communication "
            "bottleneck; the scale instance would be trivial."
        )
    return set(max(runs, key=lambda run: (len(run), -run[0])))


def build_scaled_overlap_raw(
    cfg: core.Config,
    reference_station_count: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    reference_cfg = core.Config(
        **{**asdict(cfg), "n_bs": int(reference_station_count)}
    )
    builder = core.ScenarioBuilder(reference_cfg)
    raw = builder.build()
    nodes = raw["nodes"]
    grid_nodes = [
        node for node in nodes.values() if node.kind == "grid"
    ]
    stations = list(raw["base_stations"])
    covered_ids = {
        node.id
        for node in grid_nodes
        if any(raw["cover"][(node.id, station.id)] for station in stations)
    }
    protected_columns = _longest_centerline_blind_run(
        grid_nodes,
        covered_ids,
    )
    protected_uncovered = [
        node
        for node in grid_nodes
        if node.id not in covered_ids
        and int(node.ix) in protected_columns
        and abs(node.y_m) <= 2.0 * cfg.grid_step_m + 1e-9
    ]
    covered_nodes = [
        node for node in grid_nodes if node.id in covered_ids
    ]
    rng = random.Random(cfg.random_seed + 202_607)
    attempts = 0
    while len(stations) < cfg.n_bs and attempts < 600_000:
        attempts += 1
        candidate = core.BaseStation(
            id=f"BS{len(stations) + 1}",
            x_m=rng.uniform(0.0, cfg.corridor_length_m),
            y_m=rng.uniform(
                -cfg.lateral_bs_spread_m,
                cfg.lateral_bs_spread_m,
            ),
            z_m=rng.uniform(cfg.bs_height_min_m, cfg.bs_height_max_m),
        )
        if any(
            core.euclid_2d(
                candidate.x_m,
                candidate.y_m,
                existing.x_m,
                existing.y_m,
            )
            < cfg.bs_min_distance_m
            for existing in stations
        ):
            continue
        if any(
            legacy_scale.station_covers_node(node, candidate, cfg)
            for node in protected_uncovered
        ):
            continue
        if not any(
            legacy_scale.station_covers_node(node, candidate, cfg)
            for node in covered_nodes
        ):
            continue
        stations.append(candidate)
    if len(stations) != cfg.n_bs:
        raise RuntimeError(
            f"Unable to build {cfg.n_bs}-station nested layout: "
            f"{len(stations)} accepted after {attempts} attempts."
        )
    communication = core.ScenarioBuilder(cfg)._build_communication_map(
        nodes,
        stations,
    )
    metadata = {
        "reference_station_count": reference_station_count,
        "additional_overlap_station_count": (
            cfg.n_bs - reference_station_count
        ),
        "protected_centerline_column_start": min(protected_columns),
        "protected_centerline_column_end": max(protected_columns),
        "protected_centerline_length_m": (
            len(protected_columns) * cfg.grid_step_m
        ),
        "accepted_station_generation_attempts": attempts,
    }
    return (
        {
            "nodes": nodes,
            "base_stations": stations,
            "edges": raw["edges"],
            "flight_cost": raw["flight_cost"],
            **communication,
        },
        metadata,
    )


def build_case(
    case: Dict[str, Any],
    time_limit_sec: float,
) -> Tuple[core.Config, Dict[str, Any], Dict[str, Any]]:
    length_m = float(case["corridor_length_m"])
    cfg = paper.make_base_config(
        corridor_length_m=length_m,
        grid_step_m=float(case["grid_step_m"]),
        corridor_half_width_m=float(case["corridor_half_width_m"]),
        n_bs=int(case["n_bs"]),
        max_lbbd_iters=paper.ALGORITHM_ABLATION_MAX_ITERS,
        overall_time_limit_sec=time_limit_sec,
        **paper.service_level_overrides(case, length_m),
    )
    core_cfg = core.Config(
        **{
            **asdict(cfg),
            "corridor_length_m": 25_000.0,
            "n_bs": 36,
            "quality_exposure_budget": 25_000.0,
            "transition_budget": 16.0,
        }
    )
    core_raw = legacy_scale.build_overlap_controlled_raw(
        core_cfg,
        protection_mode="single_bottleneck",
    )
    builder = core.ScenarioBuilder(cfg)
    nodes = builder._build_nodes()
    edges, flight_cost = builder._build_edges_and_cost(nodes)
    stations = list(core_raw["base_stations"])
    tail_count = cfg.n_bs - len(stations)
    tail_length = length_m - 25_000.0
    for index in range(tail_count):
        fraction = (index + 0.5) / tail_count
        stations.append(
            core.BaseStation(
                id=f"BS{len(stations) + 1}",
                x_m=25_000.0 + fraction * tail_length,
                y_m=650.0 * math.sin(2.0 * math.pi * fraction),
                z_m=20.0,
            )
        )
    communication = builder._build_communication_map(nodes, stations)
    raw = {
        "nodes": nodes,
        "base_stations": stations,
        "edges": edges,
        "flight_cost": flight_cost,
        **communication,
    }
    layout = {
        "construction": "unchanged_H36_core_plus_deterministic_covered_tail",
        "core_length_m": 25_000.0,
        "core_station_count": 36,
        "tail_length_m": tail_length,
        "tail_station_count": tail_count,
        "tail_station_spacing_m": tail_length / tail_count,
    }
    return cfg, raw, layout


def size_metrics(
    scenario: core.IndexedScenario,
) -> Dict[str, Any]:
    return {
        "nodes": len(scenario.node_ids),
        "edges": len(scenario.edges),
        "node_state_pairs": sum(
            len(scenario.feasible_states(node_id))
            for node_id in scenario.node_ids
        ),
        "state_transition_arcs": sum(
            len(scenario.feasible_states(i))
            * len(scenario.feasible_states(j))
            for i, j in scenario.edges
        ),
    }


def run_cases(
    outdir: Path,
    validation_manifest: Path,
    case_ids: Sequence[str],
    methods: Sequence[str],
    time_limit_sec: float,
    resume: bool,
    build_only: bool,
) -> None:
    bench.require_validation_gate(validation_manifest)
    outdir.mkdir(parents=True, exist_ok=True)
    summary_rows = bench.read_csv(outdir / "summary.csv")
    history_rows = bench.read_csv(outdir / "history.csv")
    completed = {row.get("run_id") for row in summary_rows}
    manifest_path = outdir / "benchmark_manifest.json"
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "validation_gate": str(validation_manifest),
        "executed_cases": list(case_ids),
        "executed_methods": list(methods),
        "a1_policy": (
            "A1 is run on every selected case under the common 3,600 s limit."
        ),
        "time_limit_sec": time_limit_sec,
        "threads": 1,
        "parameter_profile": "V11_common_numerical_profile",
        "fixed_cruise_altitude_m": 300.0,
        "fixed_grid_step_m": 250.0,
        "fixed_corridor_half_width_m": 2_000.0,
        "width_gradient_experiment_enabled": False,
        "scale_classification_rule": (
            "Report measured nodes, edges, node-state pairs and state-"
            "transition arcs; labels are not based on BS count alone."
        ),
        "cases": {},
        "code_hashes": {
            name: bench.sha256(CODE_ROOT / name)
            for name in (
                "evtol_lbbd_solver.py",
                "run_paper_experiments.py",
                "state_expanded_milp_solver.py",
                "run_method_benchmarks.py",
                Path(__file__).name,
            )
        },
    }
    for case_id in case_ids:
        case = case_definition(case_id)
        cfg, raw, layout = build_case(case, time_limit_sec)
        scenario_hash = bench.raw_scenario_hash(raw)
        scenario = core.IndexedScenario(raw, cfg)
        manifest["cases"][case_id] = {
            "case": case,
            "base_config": asdict(cfg),
            "scenario_hash": scenario_hash,
            "layout_construction": layout,
            **size_metrics(scenario),
            "coverage_statistics": (
                scenario.communication_coverage_statistics()
            ),
        }
        core.write_json(manifest_path, manifest)
        if build_only:
            print(
                f"[BUILD] {case_id}: "
                f"{json.dumps(size_metrics(scenario), ensure_ascii=False)}"
            )
            continue
        for method in methods:
            run_id = f"{case_id}_{method}"
            payload_path = outdir / "runs" / f"{run_id}.json"
            if resume and run_id in completed and payload_path.is_file():
                print(f"[RESUME] {run_id}")
                continue
            print(f"[SECTION 6.1 SCALE] start {run_id}")
            try:
                row, run_history, payload = bench._solve_method(
                    method,
                    raw,
                    cfg,
                    time_limit_sec,
                    run_id,
                    case_id,
                    scenario_hash,
                )
                payload.update(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "case": case,
                        "layout_construction": layout,
                    }
                )
            except Exception as exc:
                row = {
                    "run_id": run_id,
                    "case_id": case_id,
                    "method": method,
                    "status": "error",
                    "certified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "scenario_hash": scenario_hash,
                }
                run_history = []
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "case": case,
                    "layout_construction": layout,
                    "error": row["error"],
                }
            bench.upsert(summary_rows, row)
            bench.replace_history(history_rows, run_id, run_history)
            core.write_json(payload_path, payload)
            bench.write_csv(outdir / "summary.csv", summary_rows)
            bench.write_csv(outdir / "history.csv", history_rows)
            print(
                f"[SECTION 6.1 SCALE] finish {run_id}: "
                f"{row.get('status')}; gap={row.get('final_relative_gap')}"
            )
    core.write_json(manifest_path, manifest)
    print(f"[SECTION 6.1 SCALE] results: {outdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=DEFAULT_VALIDATION_MANIFEST,
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(CASE_SPECS),
        help="Repeat to select cases; default is M44/L52/XL60.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=DEFAULT_METHODS,
        help="Repeat to select methods; default is M0/A1/A2/A3.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--time-limit-sec", type=float, default=3_600.0)
    args = parser.parse_args()
    run_cases(
        args.outdir.resolve(),
        args.validation_manifest.resolve(),
        list(args.case or CASE_SPECS),
        list(args.method or DEFAULT_METHODS),
        float(args.time_limit_sec),
        bool(args.resume),
        bool(args.build_only),
    )


if __name__ == "__main__":
    main()
