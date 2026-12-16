#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the large-scale M0-versus-A3 extension.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import evtol_lbbd_solver as core
import run_chapter6_section62_scale_extension as scale_extension
import run_method_benchmarks as bench
import run_paper_experiments as paper


ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTDIR = ROOT / "results" / "large"
DEFAULT_VALIDATION_MANIFEST = ROOT / "results" / "validation" / "validation_manifest.json"
SCHEMA_VERSION = "CHAPTER6_1_LARGE_SCALE_M0_A3_G80_G220_V1"
SCENARIO_HASH_METHOD = "sha256_stream_v1_full_raw_matrices"
METHODS: Tuple[str, ...] = ("M0", "A3")
CORE_STATION_COUNT = 36
TAIL_PHASE_SHIFT_M = 500.0
CASE_SPECS: Dict[str, Dict[str, Any]] = {
    "G80": {"corridor_length_m": 80_000.0, "n_bs": 80},
    "G100": {"corridor_length_m": 105_000.0, "n_bs": 100},
    "G120": {"corridor_length_m": 130_000.0, "n_bs": 120},
    "G140": {"corridor_length_m": 155_000.0, "n_bs": 140},
    "G160": {"corridor_length_m": 180_000.0, "n_bs": 160},
    "G180": {"corridor_length_m": 205_000.0, "n_bs": 180},
    "G200": {"corridor_length_m": 230_000.0, "n_bs": 200},
    "G220": {"corridor_length_m": 255_000.0, "n_bs": 220},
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
        "size_label": "large_scale_extension",
        "grid_step_m": 250.0,
        "corridor_half_width_m": 2_000.0,
        "cruise_altitude_m": 300.0,
        "reference_station_count": 36,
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
            "frozen_H36_difficult_core_plus_constant_density_covered_tail"
        ),
        "scale_law": "L_km=35+(n_bs-44)/0.8",
    }


def build_case(
    case: Dict[str, Any],
    time_limit_sec: float,
) -> Tuple[core.Config, Dict[str, Any], Dict[str, Any]]:
    """Build the frozen scale-extension layout with a valid boundary phase.

    The published extension places the first 1,250 m-spaced tail station only
    625 m after the 25 km boundary.  A frozen H36 core station lies almost on
    that boundary, so the cross-boundary pair violates the configured 1,000 m
    station separation.  A common 500 m tail phase shift repairs the boundary
    without changing counts, density, spacing, or any physical/model setting.
    """

    cfg, raw, layout = scale_extension.build_case(case, time_limit_sec)
    shifted: List[core.BaseStation] = []
    for index, station in enumerate(raw["base_stations"]):
        if index < CORE_STATION_COUNT:
            shifted.append(station)
            continue
        shifted.append(
            core.BaseStation(
                id=station.id,
                x_m=station.x_m + TAIL_PHASE_SHIFT_M,
                y_m=station.y_m,
                z_m=station.z_m,
            )
        )
    if max(station.x_m for station in shifted) > cfg.corridor_length_m + 1e-9:
        raise RuntimeError("Tail phase shift places a station beyond the corridor.")
    communication = core.ScenarioBuilder(cfg)._build_communication_map(
        raw["nodes"],
        shifted,
    )
    repaired_raw = {
        "nodes": raw["nodes"],
        "base_stations": shifted,
        "edges": raw["edges"],
        "flight_cost": raw["flight_cost"],
        **communication,
    }
    repaired_layout = {
        **layout,
        "construction": (
            "unchanged_H36_core_plus_constant_density_tail_with_"
            "cross_boundary_phase_repair"
        ),
        "tail_phase_shift_m": TAIL_PHASE_SHIFT_M,
        "repair_reason": (
            "satisfy_configured_1000m_cross_boundary_station_separation"
        ),
    }
    return cfg, repaired_raw, repaired_layout


def streaming_raw_scenario_hash(raw: Dict[str, Any]) -> str:
    """Hash every optimization-relevant raw value without a full-memory copy."""

    digest = hashlib.sha256()

    def feed(value: Any) -> None:
        if isinstance(value, float):
            encoded = value.hex().encode("ascii")
        elif isinstance(value, bool):
            encoded = b"1" if value else b"0"
        else:
            encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    feed(SCENARIO_HASH_METHOD)
    feed("nodes")
    for node_id in sorted(raw["nodes"]):
        for value in asdict(raw["nodes"][node_id]).values():
            feed(value)
    feed("base_stations")
    for station in sorted(raw["base_stations"], key=lambda item: item.id):
        for value in asdict(station).values():
            feed(value)
    feed("edges")
    for i, j in sorted(raw["edges"]):
        feed(i)
        feed(j)
        feed(raw["flight_cost"][(i, j)])
    feed("communication")
    for (node_id, station_id), covered in raw["cover"].items():
        feed(node_id)
        feed(station_id)
        feed(covered)
        feed(raw["joint_margin"][(node_id, station_id)])
        feed(raw["quality_deficit"][(node_id, station_id)])
    return digest.hexdigest()


def minimum_station_distance_m(
    stations: Sequence[core.BaseStation],
) -> float:
    return min(
        core.euclid_2d(
            stations[i].x_m,
            stations[i].y_m,
            stations[j].x_m,
            stations[j].y_m,
        )
        for i in range(len(stations))
        for j in range(i + 1, len(stations))
    )


def centerline_coverage_audit(
    raw: Dict[str, Any],
    cfg: core.Config,
) -> Dict[str, Any]:
    stations = raw["base_stations"]
    columns: Dict[int, List[core.Node]] = {}
    for node in raw["nodes"].values():
        if node.kind == "grid":
            columns.setdefault(int(node.ix), []).append(node)
    blind_columns: List[int] = []
    for ix, nodes in columns.items():
        center = min(nodes, key=lambda node: abs(node.y_m))
        if not any(raw["cover"][(center.id, bs.id)] for bs in stations):
            blind_columns.append(ix)
    longest = 0
    current = 0
    previous: int | None = None
    for ix in sorted(blind_columns):
        if previous is not None and ix == previous + 1:
            current += 1
        else:
            current = 1
        longest = max(longest, current)
        previous = ix
    return {
        "centerline_columns": len(columns),
        "centerline_blind_columns": len(blind_columns),
        "centerline_blind_share_pct": (
            100.0 * len(blind_columns) / len(columns)
            if columns
            else 0.0
        ),
        "longest_centerline_blind_run_columns": longest,
        "longest_centerline_blind_run_m": longest * cfg.grid_step_m,
    }


def station_rows(
    case_id: str,
    stations: Sequence[core.BaseStation],
) -> List[Dict[str, Any]]:
    return [
        {
            "case_id": case_id,
            "station_id": station.id,
            "x_m": station.x_m,
            "y_m": station.y_m,
            "z_m": station.z_m,
            "layout_role": (
                "frozen_H36_difficult_core"
                if index < 36
                else "constant_density_covered_tail"
            ),
        }
        for index, station in enumerate(stations)
    ]


def checkpoint(outdir: Path, stage: str, **fields: Any) -> None:
    path = outdir / "checkpoint.json"
    previous: Dict[str, Any] = {}
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
    previous.update(
        {
            "stage": stage,
            "updated_epoch_sec": time.time(),
            **fields,
        }
    )
    core.write_json(path, previous)


def code_hashes() -> Dict[str, str]:
    return {
        name: bench.sha256(CODE_ROOT / name)
        for name in (
            "evtol_lbbd_solver.py",
            "run_paper_experiments.py",
            "state_expanded_milp_solver.py",
            "run_method_benchmarks.py",
            "run_scalability_benchmarks.py",
            "run_chapter6_section62_scale_extension.py",
            Path(__file__).name,
        )
    }


def run_cases(
    outdir: Path,
    validation_manifest: Path,
    case_ids: Sequence[str],
    time_limit_sec: float,
    resume: bool,
    build_only: bool,
) -> None:
    bench.require_validation_gate(validation_manifest)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "runs").mkdir(parents=True, exist_ok=True)
    (outdir / "stations").mkdir(parents=True, exist_ok=True)
    summary_rows = bench.read_csv(outdir / "summary.csv")
    history_rows = bench.read_csv(outdir / "history.csv")
    scale_rows = bench.read_csv(outdir / "instance_scale.csv")
    completed = {row.get("run_id") for row in summary_rows}
    manifest_path = outdir / "benchmark_manifest.json"
    hashes = code_hashes()
    existing: Dict[str, Any] = {}
    if resume and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = {
            name: (existing.get("code_hashes", {}).get(name), digest)
            for name, digest in hashes.items()
            if existing.get("code_hashes", {}).get(name) != digest
        }
        if (
            existing.get("schema_version") != SCHEMA_VERSION
            or float(existing.get("time_limit_sec", -1)) != time_limit_sec
            or mismatches
        ):
            raise RuntimeError(
                "Resume metadata mismatch; use a new output directory: "
                + json.dumps(mismatches, ensure_ascii=False)
            )
    all_definitions = {
        case_id: case_definition(case_id) for case_id in CASE_SPECS
    }
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_role": (
            "large_scale_direct_MILP_vs_full_A3_extension"
        ),
        "formal_release_merged": False,
        "validation_gate": str(validation_manifest),
        "available_cases": list(CASE_SPECS),
        "case_definitions": all_definitions,
        "executed_cases": list(case_ids),
        "executed_methods": list(METHODS),
        "time_limit_sec": time_limit_sec,
        "threads": 1,
        "parameter_profile": "V11_common_numerical_profile",
        "fixed_cruise_altitude_m": 300.0,
        "fixed_grid_step_m": 250.0,
        "fixed_corridor_half_width_m": 2_000.0,
        "scale_law": "L_km=35+(n_bs-44)/0.8",
        "station_increment_rule": "20_stations_per_25_km",
        "outcome_independent_case_freeze": True,
        "scenario_hash_method": SCENARIO_HASH_METHOD,
        "code_hashes": hashes,
        "cases": dict(existing.get("cases", {})),
    }
    core.write_json(manifest_path, manifest)

    for case_id in case_ids:
        checkpoint(
            outdir,
            "building_case",
            active_case_id=case_id,
            active_run_id=None,
        )
        case = all_definitions[case_id]
        build_started = time.perf_counter()
        cfg, raw, layout = build_case(case, time_limit_sec)
        build_runtime_sec = time.perf_counter() - build_started
        checkpoint(
            outdir,
            "hashing_case",
            active_case_id=case_id,
            build_runtime_sec=build_runtime_sec,
        )
        scenario_hash = streaming_raw_scenario_hash(raw)
        scenario = core.IndexedScenario(raw, cfg)
        metrics = scale_extension.size_metrics(scenario)
        coverage = scenario.communication_coverage_statistics()
        centerline = centerline_coverage_audit(raw, cfg)
        min_distance = minimum_station_distance_m(raw["base_stations"])
        layout_audit = {
            **layout,
            "minimum_station_distance_m": min_distance,
            "configured_minimum_station_distance_m": cfg.bs_min_distance_m,
            "minimum_distance_satisfied": (
                min_distance >= cfg.bs_min_distance_m - 1e-9
            ),
            **centerline,
        }
        manifest["cases"][case_id] = {
            "case": case,
            "base_config": asdict(cfg),
            "scenario_hash": scenario_hash,
            "build_runtime_sec": build_runtime_sec,
            "layout_construction": layout_audit,
            **metrics,
            "coverage_statistics": coverage,
        }
        core.write_json(manifest_path, manifest)
        scale_rows = [
            row for row in scale_rows if row.get("case_id") != case_id
        ]
        scale_rows.append(
            {
                "case_id": case_id,
                "corridor_length_m": cfg.corridor_length_m,
                "n_bs": cfg.n_bs,
                **metrics,
                "scenario_hash": scenario_hash,
            }
        )
        scale_rows.sort(key=lambda row: list(CASE_SPECS).index(row["case_id"]))
        bench.write_csv(outdir / "instance_scale.csv", scale_rows)
        bench.write_csv(
            outdir / "stations" / f"{case_id}.csv",
            station_rows(case_id, raw["base_stations"]),
        )
        print(
            f"[BUILD] {case_id}: "
            f"{json.dumps(metrics, ensure_ascii=False)}; "
            f"build_runtime_sec={build_runtime_sec:.3f}; "
            f"min_station_distance_m={min_distance:.3f}",
            flush=True,
        )
        if build_only:
            continue
        for method in METHODS:
            run_id = f"{case_id}_{method}"
            payload_path = outdir / "runs" / f"{run_id}.json"
            if resume and run_id in completed and payload_path.is_file():
                print(f"[RESUME] {run_id}", flush=True)
                continue
            checkpoint(
                outdir,
                "solving",
                active_case_id=case_id,
                active_run_id=run_id,
            )
            print(f"[LARGE SCALE] start {run_id}", flush=True)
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
                        "experiment_role": manifest["experiment_role"],
                        "case": case,
                        "layout_construction": layout_audit,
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
                    "experiment_role": manifest["experiment_role"],
                    "case": case,
                    "layout_construction": layout_audit,
                    "error": row["error"],
                }
            bench.upsert(summary_rows, row)
            bench.replace_history(history_rows, run_id, run_history)
            core.write_json(payload_path, payload)
            bench.write_csv(outdir / "summary.csv", summary_rows)
            bench.write_csv(outdir / "history.csv", history_rows)
            print(
                f"[LARGE SCALE] finish {run_id}: "
                f"{row.get('status')}; runtime={row.get('runtime_sec')}; "
                f"gap={row.get('final_relative_gap')}",
                flush=True,
            )
    checkpoint(
        outdir,
        "completed",
        active_case_id=None,
        active_run_id=None,
    )
    core.write_json(manifest_path, manifest)
    print(f"[LARGE SCALE] results: {outdir}", flush=True)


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
        help="Repeat to select cases; default is all eight cases.",
    )
    parser.add_argument("--time-limit-sec", type=float, default=3_600.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    run_cases(
        args.outdir.resolve(),
        args.validation_manifest.resolve(),
        list(args.case or CASE_SPECS),
        float(args.time_limit_sec),
        bool(args.resume),
        bool(args.build_only),
    )


if __name__ == "__main__":
    main()
