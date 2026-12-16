#!/usr/bin/env python3
# -*- coding: utf-8 -*-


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


ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTDIR = ROOT / "results" / "scalability"
DEFAULT_VALIDATION_MANIFEST = ROOT / "results" / "validation" / "validation_manifest.json"
SCHEMA_VERSION = "CHAPTER5_SCALABILITY_BENCHMARK_V2"
PRIMARY_CASE_IDS: Tuple[str, ...] = ("D16", "D24", "D32")
EXTENDED_CASE_IDS: Tuple[str, ...] = ("F32", "L32", "LF32")
DEFAULT_METHODS: Tuple[str, ...] = ("M0", "A1", "A2", "A3")
ALL_METHODS: Tuple[str, ...] = ("M0", "A1", "A2", "A3")

CASE_SPECS: Dict[str, Dict[str, Any]] = {
    "D16": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 16,
        "difficulty_mechanism": "reference_density",
    },
    "D24": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 24,
        "difficulty_mechanism": "critical_gap_frozen_nested_bs_overlap",
    },
    "D32": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 32,
        "difficulty_mechanism": "critical_gap_frozen_nested_high_bs_overlap",
    },
    "U18": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 18,
        "layout_mode": "uniform_nested",
        "difficulty_mechanism": "development_uniform_nested_density",
    },
    "U20": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 20,
        "layout_mode": "uniform_nested",
        "difficulty_mechanism": "development_uniform_nested_density",
    },
    "U22": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 22,
        "layout_mode": "uniform_nested",
        "difficulty_mechanism": "development_uniform_nested_density",
    },
    "U24": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 24,
        "layout_mode": "uniform_nested",
        "difficulty_mechanism": "development_uniform_nested_density",
    },
    "B24": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 24,
        "layout_mode": "single_bottleneck",
        "difficulty_mechanism": "longest_center_gap_protected_overlap",
    },
    "B32": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 32,
        "layout_mode": "single_bottleneck",
        "difficulty_mechanism": "longest_center_gap_protected_high_overlap",
    },
    "H28": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 28,
        "layout_mode": "single_bottleneck",
        "difficulty_mechanism": (
            "held_out_longest_center_gap_protected_overlap"
        ),
        "evaluation_role": "post_freeze_holdout",
    },
    "H36": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 36,
        "layout_mode": "single_bottleneck",
        "difficulty_mechanism": (
            "confirmatory_longest_center_gap_protected_overlap"
        ),
        "evaluation_role": "post_freeze_crossover_confirmation",
    },
    "H44": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 250.0,
        "n_bs": 44,
        "layout_mode": "single_bottleneck",
        "difficulty_mechanism": (
            "extended_longest_center_gap_protected_high_overlap"
        ),
        "evaluation_role": "fixed_geometry_state_density_extension",
    },
    "F32": {
        "corridor_length_m": 25_000.0,
        "grid_step_m": 150.0,
        "n_bs": 32,
        "difficulty_mechanism": "fine_grid_high_bs_overlap",
    },
    "L32": {
        "corridor_length_m": 42_000.0,
        "grid_step_m": 250.0,
        "n_bs": 32,
        "difficulty_mechanism": "long_corridor_high_bs_overlap",
    },
    "LF32": {
        "corridor_length_m": 42_000.0,
        "grid_step_m": 150.0,
        "n_bs": 32,
        "difficulty_mechanism": "long_fine_grid_high_bs_overlap",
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
        "corridor_half_width_m": 2_000.0,
        "dl_rx_threshold_dbm": float(
            paper.ALGORITHM_CASE["dl_rx_threshold_dbm"]
        ),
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
    }


def build_case(
    case: Dict[str, Any],
    time_limit_sec: float,
) -> Tuple[core.Config, Dict[str, Any]]:
    length_m = float(case["corridor_length_m"])
    cfg = paper.make_base_config(
        corridor_length_m=length_m,
        grid_step_m=float(case["grid_step_m"]),
        corridor_half_width_m=float(case["corridor_half_width_m"]),
        n_bs=int(case["n_bs"]),
        dl_rx_threshold_dbm=float(case["dl_rx_threshold_dbm"]),
        max_lbbd_iters=paper.ALGORITHM_ABLATION_MAX_ITERS,
        overall_time_limit_sec=time_limit_sec,
        **paper.service_level_overrides(case, length_m),
    )
    if (
        length_m == 25_000.0
        and int(case["n_bs"]) > 16
        and case.get("layout_mode") != "uniform_nested"
    ):
        return cfg, build_overlap_controlled_raw(
            cfg,
            protection_mode=str(
                case.get("layout_mode", "all_critical_gaps")
            ),
        )
    return cfg, core.ScenarioBuilder(cfg).build()


def station_covers_node(
    node: core.Node,
    station: core.BaseStation,
    cfg: core.Config,
) -> bool:
    distance = max(
        1.0,
        core.euclid_3d(
            node.x_m,
            node.y_m,
            node.z_m,
            station.x_m,
            station.y_m,
            station.z_m,
        ),
    )
    path_loss = (
        20.0 * math.log10(distance)
        + 20.0 * math.log10(cfg.fc_hz)
        - 147.55
    )
    calibration = cfg.resolved_air_to_ground_calibration_db()
    dl = (
        cfg.ptx_enb_dbm
        + cfg.genb_dbi
        - path_loss
        + cfg.guav_dbi
        + calibration
    )
    ul = (
        cfg.ptx_uav_dbm
        + cfg.guav_dbi
        - path_loss
        + cfg.genb_dbi
        + calibration
        - cfg.ul_additional_loss_db
    )
    ul_threshold = (
        cfg.ul_rx_threshold_dbm
        if cfg.ul_rx_threshold_dbm is not None
        else cfg.dl_rx_threshold_dbm
        - (cfg.ptx_enb_dbm - cfg.ptx_uav_dbm)
    )
    joint_margin = (
        min(dl - cfg.dl_rx_threshold_dbm, ul - ul_threshold)
        if cfg.require_bidirectional_link
        else dl - cfg.dl_rx_threshold_dbm
    )
    return joint_margin >= 0.0


def build_overlap_controlled_raw(
    cfg: core.Config,
    protection_mode: str = "all_critical_gaps",
) -> Dict[str, Any]:
    """Add nested BSs while preserving D16's critical blind gaps.

    All nodes in a fully blind longitudinal column and center-band nodes in a
    centerline blind column remain uncovered.  Additions may improve coverage
    elsewhere, which creates realistic clustered overlap without filling the
    bottlenecks that make the communication constraints nontrivial.
    """

    base_cfg = core.Config(**{**asdict(cfg), "n_bs": 16})
    base_builder = core.ScenarioBuilder(base_cfg)
    raw = base_builder.build()
    nodes = raw["nodes"]
    grid_nodes = [
        node for node in nodes.values() if node.kind == "grid"
    ]
    stations = list(raw["base_stations"])
    base_covered = {
        node.id
        for node in grid_nodes
        if any(raw["cover"][(node.id, station.id)] for station in stations)
    }
    nodes_by_column: Dict[int, List[core.Node]] = {}
    for node in grid_nodes:
        nodes_by_column.setdefault(int(node.ix), []).append(node)
    fully_blind_columns = {
        ix
        for ix, column in nodes_by_column.items()
        if not any(node.id in base_covered for node in column)
    }
    center_blind_columns = {
        ix
        for ix, column in nodes_by_column.items()
        if min(column, key=lambda node: abs(node.y_m)).id
        not in base_covered
    }
    if protection_mode == "single_bottleneck":
        runs: List[List[int]] = []
        for ix in sorted(center_blind_columns):
            if not runs or ix > runs[-1][-1] + 1:
                runs.append([ix])
            else:
                runs[-1].append(ix)
        if not runs:
            raise RuntimeError("D16 has no centerline coverage bottleneck.")
        longest_run = set(max(runs, key=lambda run: (len(run), -run[0])))
        protected_uncovered = [
            node
            for node in grid_nodes
            if node.id not in base_covered
            and int(node.ix) in longest_run
            and abs(node.y_m) <= 2.0 * cfg.grid_step_m + 1e-9
        ]
    else:
        protected_uncovered = [
            node
            for node in grid_nodes
            if node.id not in base_covered
            and (
                int(node.ix) in fully_blind_columns
                or (
                    int(node.ix) in center_blind_columns
                    and abs(node.y_m) <= cfg.grid_step_m + 1e-9
                )
            )
        ]
    covered = [
        node for node in grid_nodes if node.id in base_covered
    ]
    rng = random.Random(cfg.random_seed + 91_337)
    attempts = 0
    while len(stations) < cfg.n_bs and attempts < 250_000:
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
                station.x_m,
                station.y_m,
            )
            < cfg.bs_min_distance_m
            for station in stations
        ):
            continue
        if any(
            station_covers_node(node, candidate, cfg)
            for node in protected_uncovered
        ):
            continue
        if not any(
            station_covers_node(node, candidate, cfg)
            for node in covered
        ):
            continue
        stations.append(candidate)
    if len(stations) != cfg.n_bs:
        raise RuntimeError(
            "Unable to construct the overlap-controlled "
            f"layout: {len(stations)}/{cfg.n_bs} stations after {attempts} "
            "attempts."
        )
    communication = core.ScenarioBuilder(cfg)._build_communication_map(
        nodes,
        stations,
    )
    return {
        "nodes": nodes,
        "base_stations": stations,
        "edges": raw["edges"],
        "flight_cost": raw["flight_cost"],
        **communication,
    }


def run_cases(
    outdir: Path,
    validation_manifest: Path,
    case_ids: Sequence[str],
    methods: Sequence[str],
    time_limit_sec: float,
    resume: bool,
) -> None:
    bench.require_validation_gate(validation_manifest)
    outdir.mkdir(parents=True, exist_ok=True)
    summary_rows = bench.read_csv(outdir / "summary.csv")
    history_rows = bench.read_csv(outdir / "history.csv")
    completed = {row.get("run_id") for row in summary_rows}
    manifest_path = outdir / "benchmark_manifest.json"
    existing = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if resume and manifest_path.is_file()
        else {}
    )
    code_hashes = {
        name: bench.sha256(CODE_ROOT / name)
        for name in (
            "evtol_lbbd_solver.py",
            "exact_enumeration_validator.py",
            "run_paper_experiments.py",
            "state_expanded_milp_solver.py",
            "run_method_benchmarks.py",
            Path(__file__).name,
        )
    }
    if existing:
        mismatches = {
            name: (existing.get("code_hashes", {}).get(name), digest)
            for name, digest in code_hashes.items()
            if existing.get("code_hashes", {}).get(name) != digest
        }
        if (
            existing.get("schema_version") != SCHEMA_VERSION
            or existing.get("time_limit_sec") != time_limit_sec
            or mismatches
        ):
            raise RuntimeError(
                "Resume metadata mismatch; use a new output directory: "
                + json.dumps(mismatches, ensure_ascii=False)
            )
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "validation_gate": str(validation_manifest),
        "primary_cases": list(PRIMARY_CASE_IDS),
        "extended_cases": list(EXTENDED_CASE_IDS),
        "executed_cases": sorted(
            {*existing.get("executed_cases", []), *case_ids}
        ),
        "default_methods": list(DEFAULT_METHODS),
        "executed_methods": sorted(
            {*existing.get("executed_methods", []), *methods}
        ),
        "a1_scalability_policy": (
            "A1 is run on every selected case under the common 3,600 s limit."
        ),
        "time_limit_sec": time_limit_sec,
        "threads": 1,
        "parameter_profile": "V11_common_numerical_profile",
        "fixed_corridor_half_width_m": 2_000.0,
        "width_gradient_experiment_enabled": False,
        "code_hashes": code_hashes,
        "cases": dict(existing.get("cases", {})),
    }

    for case_id in case_ids:
        case = case_definition(case_id)
        base_cfg, raw = build_case(case, time_limit_sec)
        scenario_hash = bench.raw_scenario_hash(raw)
        scenario = core.IndexedScenario(raw, base_cfg)
        coverage = scenario.communication_coverage_statistics()
        manifest["cases"][case_id] = {
            "case": case,
            "base_config": asdict(base_cfg),
            "scenario_hash": scenario_hash,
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
            "coverage_statistics": coverage,
        }
        core.write_json(manifest_path, manifest)
        for method in methods:
            run_id = f"{case_id}_{method}"
            payload_path = outdir / "runs" / f"{run_id}.json"
            if resume and run_id in completed and payload_path.is_file():
                print(f"[RESUME] {run_id}")
                continue
            print(f"[SCALABILITY] start {run_id}")
            try:
                row, run_history, payload = bench._solve_method(
                    method,
                    raw,
                    base_cfg,
                    time_limit_sec,
                    run_id,
                    case_id,
                    scenario_hash,
                )
                payload.update(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "case": case,
                        "scenario_hash": scenario_hash,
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
                    "scenario_hash": scenario_hash,
                    "error": row["error"],
                }
            bench.upsert(summary_rows, row)
            bench.replace_history(history_rows, run_id, run_history)
            core.write_json(payload_path, payload)
            bench.write_csv(outdir / "summary.csv", summary_rows)
            bench.write_csv(outdir / "history.csv", history_rows)
            core.write_json(manifest_path, manifest)
            print(
                f"[SCALABILITY] finish {run_id}: "
                f"{row.get('status')}, gap={row.get('final_relative_gap')}"
            )
    core.write_json(manifest_path, manifest)
    print(f"[SCALABILITY] results: {outdir}")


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
        help="Repeat to select cases. Defaults to D16/D24/D32.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=ALL_METHODS,
        help="Repeat to select methods. Defaults to M0/A1/A2/A3.",
    )
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--include-a1", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-sec", type=float, default=3_600.0)
    args = parser.parse_args()

    case_ids: List[str] = list(args.case or PRIMARY_CASE_IDS)
    if args.extended:
        case_ids.extend(
            case_id
            for case_id in EXTENDED_CASE_IDS
            if case_id not in case_ids
        )
    methods: List[str] = list(args.method or DEFAULT_METHODS)
    if args.include_a1 and "A1" not in methods:
        methods.insert(1, "A1")
    run_cases(
        args.outdir.resolve(),
        args.validation_manifest.resolve(),
        case_ids,
        methods,
        float(args.time_limit_sec),
        bool(args.resume),
    )


if __name__ == "__main__":
    main()
