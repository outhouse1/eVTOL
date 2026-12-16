#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import evtol_lbbd_solver as core
import exact_enumeration_validator as exact
import run_paper_experiments as paper
from state_expanded_milp_solver import (
    DIRECT_MILP_VERSION,
    StateExpandedMILPSolver,
)



ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTDIR = ROOT / "results" / "performance/R16"
DEFAULT_VALIDATION_MANIFEST = ROOT / "results" / "validation" / "validation_manifest.json"
SCHEMA_VERSION = "CHAPTER5_SINGLE_REFERENCE_BENCHMARK_V1"
METHODS: Tuple[str, ...] = ("M0", "A1", "A2", "A3")
GRID_STEP_M = 250.0
REFERENCE_CORRIDOR_HALF_WIDTH_M = 2_000.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        core.make_json_safe(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def raw_scenario_hash(raw: Dict[str, Any]) -> str:
    """Hash the optimization-relevant raw matrices without stringified keys."""

    payload = {
        "nodes": [
            asdict(raw["nodes"][nid]) for nid in sorted(raw["nodes"])
        ],
        "base_stations": [
            asdict(bs) for bs in sorted(raw["base_stations"], key=lambda x: x.id)
        ],
        "edges": [
            [i, j, raw["flight_cost"][(i, j)]]
            for i, j in sorted(raw["edges"])
        ],
        "communication": [
            [
                nid,
                bs,
                raw["cover"][(nid, bs)],
                raw["joint_margin"][(nid, bs)],
                raw["quality_deficit"][(nid, bs)],
            ]
            for nid, bs in sorted(raw["cover"])
        ],
    }
    return canonical_hash(payload)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def upsert(rows: List[Dict[str, Any]], new_row: Dict[str, Any]) -> None:
    run_id = new_row["run_id"]
    rows[:] = [row for row in rows if row.get("run_id") != run_id]
    rows.append(new_row)


def replace_history(
    rows: List[Dict[str, Any]],
    run_id: str,
    new_rows: Sequence[Dict[str, Any]],
) -> None:
    rows[:] = [row for row in rows if row.get("run_id") != run_id]
    rows.extend(new_rows)


def require_validation_gate(validation_manifest: Path) -> None:
    if not validation_manifest.exists():
        raise RuntimeError(
            "Exact cross-validation has not been run; execute "
            "validate_method_chain.py before performance benchmarks."
        )
    payload = json.loads(validation_manifest.read_text(encoding="utf-8"))
    if not payload.get("all_passed"):
        raise RuntimeError("Exact cross-validation did not pass.")


def benchmark_case(corridor_half_width_m: float) -> Dict[str, Any]:
    case = dict(paper.ALGORITHM_CASE)
    case["case_id"] = "I_REFERENCE_250M_W2000M"
    case["grid_step_m"] = GRID_STEP_M
    case["corridor_half_width_m"] = float(corridor_half_width_m)
    case["difficulty_mechanism"] = (
        "fixed_v11_reference_search_domain"
    )
    return case


def build_benchmark_case(
    case: Dict[str, Any],
    time_limit_sec: float,
) -> Tuple[core.Config, Dict[str, Any]]:
    corridor_length_m = float(paper.MAIN_SCENARIO["corridor_length_m"])
    cfg = paper.make_base_config(
        grid_step_m=GRID_STEP_M,
        corridor_half_width_m=float(case["corridor_half_width_m"]),
        n_bs=int(case["n_bs"]),
        dl_rx_threshold_dbm=float(case["dl_rx_threshold_dbm"]),
        max_lbbd_iters=paper.ALGORITHM_ABLATION_MAX_ITERS,
        overall_time_limit_sec=time_limit_sec,
        **paper.service_level_overrides(case, corridor_length_m),
    )
    return cfg, core.ScenarioBuilder(cfg).build()


def _independent_audit(
    raw: Dict[str, Any],
    cfg: core.Config,
    path_nodes: Optional[Sequence[str]],
    chosen_bs: Optional[Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    if not path_nodes or not chosen_bs:
        return None
    audit = exact.evaluate_route_association_independently(
        raw, cfg, path_nodes, chosen_bs
    )
    budget_checks: Dict[str, bool] = {}
    field_by_resource = {
        "quality_exposure": "quality_exposure_budget",
        "transition": "transition_budget",
        "service_deficit": "service_deficit_budget",
    }
    for resource, field in field_by_resource.items():
        budget = core.finite_budget(getattr(cfg, field))
        budget_checks[resource] = bool(
            audit["resources"][resource]
            <= budget + core.budget_tol(budget)
        )
    gamma = core.finite_budget(cfg.max_contiguous_service_deficit_m)
    budget_checks["max_contiguous_service_deficit"] = bool(
        audit["max_contiguous_service_deficit_m"]
        <= gamma + core.budget_tol(gamma)
    )
    audit["budget_checks"] = budget_checks
    audit["budget_feasible"] = all(budget_checks.values())
    return audit


def _normalized_history(
    method: str,
    raw_rows: Sequence[Dict[str, Any]],
    initialization_sec: float,
    run_id: str,
    case_id: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    best_lb: Optional[float] = None
    best_ub: Optional[float] = None
    for source in raw_rows:
        lb = source.get("lower_bound")
        ub = source.get("upper_bound")
        if method != "M0":
            # LBBD history uses master/incumbent terminology.  The certified
            # master objective bound is the global lower bound, while the
            # best feasible incumbent is the global upper bound.
            lb = source.get("master_objective_bound", lb)
            ub = source.get("incumbent_flight_cost", ub)
        lb = float(lb) if lb is not None and math.isfinite(float(lb)) else None
        ub = float(ub) if ub is not None and math.isfinite(float(ub)) else None
        if lb is not None:
            best_lb = lb if best_lb is None else max(best_lb, lb)
        if ub is not None:
            best_ub = ub if best_ub is None else min(best_ub, ub)
        absolute_gap = (
            max(0.0, best_ub - best_lb)
            if best_lb is not None and best_ub is not None
            else None
        )
        relative_gap = (
            absolute_gap / max(1.0, abs(best_ub))
            if absolute_gap is not None and best_ub is not None
            else None
        )
        rows.append(
            {
                "run_id": run_id,
                "case_id": case_id,
                "method": method,
                "runtime_sec": initialization_sec
                + float(source.get("runtime_sec", 0.0)),
                "lower_bound": best_lb,
                "upper_bound": best_ub,
                "absolute_gap": absolute_gap,
                "relative_gap": relative_gap,
            }
        )
    return rows


def _direct_summary(
    run_id: str,
    case_id: str,
    cfg: core.Config,
    scen: core.IndexedScenario,
    scenario_hash: str,
    result: Dict[str, Any],
    audit: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    stats = result["model_statistics"]
    return {
        "run_id": run_id,
        "case_id": case_id,
        "method": "M0",
        "status": result["status"],
        "certified": result["is_certified_optimal"],
        "has_incumbent": result["has_incumbent"],
        "objective": result["objective"],
        "lower_bound": result["objective_bound"],
        "upper_bound": result["objective"],
        "final_absolute_gap": result["final_absolute_gap"],
        "final_relative_gap": result["final_relative_gap"],
        "runtime_sec": result["runtime_sec"],
        "initialization_runtime_sec": result["build_runtime_sec"],
        "solve_runtime_sec": result["solve_runtime_sec"],
        "grid_step_m": cfg.grid_step_m,
        "random_seed": cfg.random_seed,
        "nodes": len(scen.node_ids),
        "edges": len(scen.edges),
        "node_state_pairs": stats["node_state_pairs"],
        "state_transition_arcs": stats["state_transition_arcs"],
        "model_variables": stats["variables"],
        "model_constraints": stats["constraints"],
        "model_nonzeros": stats["nonzeros"],
        "scenario_hash": scenario_hash,
        "config_hash": paper.config_hash(asdict(cfg)),
        "independent_association_feasible": (
            audit.get("association_feasible") if audit else None
        ),
        "independent_budget_feasible": (
            audit.get("budget_feasible") if audit else None
        ),
        "parameter_profile": "V11_common_numerical_profile",
    }


def _lbbd_summary(
    run_id: str,
    case_id: str,
    method: str,
    cfg: core.Config,
    scen: core.IndexedScenario,
    scenario_hash: str,
    result: Dict[str, Any],
    initialization_sec: float,
    audit: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    best = result.get("best_solution")
    return {
        "run_id": run_id,
        "case_id": case_id,
        "method": method,
        "status": result.get("stop_reason"),
        "certified": result.get("is_certified_optimal"),
        "has_incumbent": best is not None,
        "objective": best["flight_cost"] if best else None,
        "lower_bound": result.get("final_lb"),
        "upper_bound": result.get("final_ub"),
        "final_absolute_gap": result.get("final_absolute_gap"),
        "final_relative_gap": result.get("final_relative_gap"),
        "runtime_sec": initialization_sec + result["runtime_sec"],
        "initialization_runtime_sec": initialization_sec,
        "solve_runtime_sec": result["runtime_sec"],
        "master_runtime_sec": result.get("master_runtime_sec"),
        "subproblem_runtime_sec": result.get("subproblem_runtime_sec"),
        "cut_generation_runtime_sec": result.get(
            "cut_generation_runtime_sec"
        ),
        "iterations": len(result.get("history", [])),
        "total_subproblem_calls": result.get("total_subproblem_calls"),
        "cuts_joint_prefix": result.get("joint_prefix_candidates_added"),
        "cuts_contiguous_segment": result.get(
            "contiguous_segment_candidates_added"
        ),
        "candidate_batch_size": result.get("candidate_batch_size"),
        "batch_candidates_returned": result.get(
            "batch_candidates_returned"
        ),
        "batch_candidates_evaluated": result.get(
            "batch_candidates_evaluated"
        ),
        "batch_feasible_candidates": result.get(
            "batch_feasible_candidates"
        ),
        "minimal_conflict_cuts_enabled": result.get(
            "minimal_conflict_cuts_enabled"
        ),
        "single_tree_branch_and_check": result.get(
            "single_tree_branch_and_check",
            False,
        ),
        "grid_step_m": cfg.grid_step_m,
        "random_seed": cfg.random_seed,
        "nodes": len(scen.node_ids),
        "edges": len(scen.edges),
        "scenario_hash": scenario_hash,
        "config_hash": paper.config_hash(asdict(cfg)),
        "independent_association_feasible": (
            audit.get("association_feasible") if audit else None
        ),
        "independent_budget_feasible": (
            audit.get("budget_feasible") if audit else None
        ),
        "parameter_profile": "V11_common_numerical_profile",
    }


def _solve_method(
    method: str,
    raw: Dict[str, Any],
    base_cfg: core.Config,
    time_limit_sec: float,
    run_id: str,
    case_id: str,
    scenario_hash: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    if method == "M0":
        cfg = replace(
            base_cfg,
            overall_time_limit_sec=time_limit_sec,
            threads=1,
        )
        scen = core.IndexedScenario(raw, cfg)
        result = StateExpandedMILPSolver(
            scen,
            time_limit_sec=time_limit_sec,
        ).solve()
        best = result.get("best_solution")
        audit = _independent_audit(
            raw,
            cfg,
            best.get("path_nodes") if best else None,
            best.get("chosen_bs") if best else None,
        )
        history = _normalized_history(
            method,
            result.get("history", []),
            result["build_runtime_sec"],
            run_id,
            case_id,
        )
        summary = _direct_summary(
            run_id, case_id, cfg, scen, scenario_hash, result, audit
        )
        return summary, history, {
            "config": asdict(cfg),
            "result": result,
            "independent_audit": audit,
        }

    cfg = paper.make_variant_config(
        replace(
            base_cfg,
            overall_time_limit_sec=time_limit_sec,
            master_time_limit_sec=max(1, min(60, int(time_limit_sec))),
            threads=1,
        ),
        method,
    )
    scen = core.IndexedScenario(raw, cfg)
    started = time.perf_counter()
    solver = core.ServiceLevelLBBDSolver(scen)
    initialization = time.perf_counter() - started
    result = solver.solve()
    best = result.get("best_solution")
    audit = _independent_audit(
        raw,
        cfg,
        best["master"]["path_nodes"] if best else None,
        best["subproblem"]["chosen_bs"] if best else None,
    )
    history = _normalized_history(
        method,
        result.get("history", []),
        initialization,
        run_id,
        case_id,
    )
    summary = _lbbd_summary(
        run_id,
        case_id,
        method,
        cfg,
        scen,
        scenario_hash,
        result,
        initialization,
        audit,
    )
    return summary, history, {
        "config": asdict(cfg),
        "result": result,
        "independent_audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-sec", type=float, default=3_600.0)
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=DEFAULT_VALIDATION_MANIFEST,
        help="Validation manifest.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=METHODS,
        help="Repeat to run a subset; all M0/A1/A2/A3 run by default.",
    )
    args = parser.parse_args()
    validation_manifest = args.validation_manifest.resolve()
    require_validation_gate(validation_manifest)
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    widths = (REFERENCE_CORRIDOR_HALF_WIDTH_M,)
    selected_methods = tuple(args.method or METHODS)
    time_limit = (
        min(args.time_limit_sec, 600.0) if args.pilot else args.time_limit_sec
    )

    summary_rows = read_csv(outdir / "summary.csv")
    history_rows = read_csv(outdir / "history.csv")
    completed = {row.get("run_id") for row in summary_rows}
    resume_provenance: Optional[Dict[str, Any]] = None
    existing_manifest: Dict[str, Any] = {}
    solver_code_hashes = {
        name: sha256(CODE_ROOT / name)
        for name in (
            "evtol_lbbd_solver.py",
            "exact_enumeration_validator.py",
            "run_paper_experiments.py",
            "state_expanded_milp_solver.py",
        )
    }
    existing_manifest_path = outdir / "benchmark_manifest.json"
    if args.resume and existing_manifest_path.exists():
        existing_manifest = json.loads(
            existing_manifest_path.read_text(encoding="utf-8")
        )
        mismatches = {}
        for key, expected in (
            ("schema_version", SCHEMA_VERSION),
            ("direct_milp_version", DIRECT_MILP_VERSION),
            ("time_limit_sec", time_limit),
            ("threads", 1),
        ):
            if existing_manifest.get(key) != expected:
                mismatches[key] = (
                    existing_manifest.get(key),
                    expected,
                )
        old_hashes = existing_manifest.get("code_hashes", {})
        for name, expected in solver_code_hashes.items():
            if old_hashes.get(name) != expected:
                mismatches[f"code_hash:{name}"] = (
                    old_hashes.get(name),
                    expected,
                )
        if mismatches:
            raise RuntimeError(
                "Resume metadata mismatch; use a new --outdir: "
                + json.dumps(mismatches, ensure_ascii=False)
            )
        previous_driver_hash = old_hashes.get(Path(__file__).name)
        current_driver_hash = sha256(Path(__file__).resolve())
        if previous_driver_hash != current_driver_hash:
            resume_provenance = {
                "previous_driver_code_hash": previous_driver_hash,
                "current_driver_code_hash": current_driver_hash,
                "compatibility_basis": (
                    "solver code hashes, schema, time limit, threads, per-case "
                    "scenario hashes, and run payload presence"
                ),
            }
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "direct_milp_version": DIRECT_MILP_VERSION,
        "validation_gate": str(validation_manifest),
        "fixed_grid_step_m": GRID_STEP_M,
        "fixed_corridor_half_width_m": REFERENCE_CORRIDOR_HALF_WIDTH_M,
        "width_gradient_experiment_enabled": False,
        "executed_corridor_half_widths_m": sorted(
            {
                *existing_manifest.get(
                    "executed_corridor_half_widths_m", []
                ),
                *widths,
            }
        ),
        "time_limit_sec": time_limit,
        "threads": 1,
        "methods": list(METHODS),
        "executed_methods": sorted(
            {
                *existing_manifest.get("executed_methods", []),
                *selected_methods,
            }
        ),
        "parameter_profile": "V11_common_numerical_profile",
        "code_hashes": {
            **solver_code_hashes,
            Path(__file__).name: sha256(Path(__file__).resolve()),
        },
        "cases": dict(existing_manifest.get("cases", {})),
    }
    if resume_provenance:
        manifest["resume_provenance"] = resume_provenance

    for width in widths:
        case = benchmark_case(width)
        base_cfg, raw = build_benchmark_case(case, time_limit)
        scenario_hash = raw_scenario_hash(raw)
        scen = core.IndexedScenario(raw, base_cfg)
        manifest["cases"][case["case_id"]] = {
            "case": case,
            "base_config": asdict(base_cfg),
            "scenario_hash": scenario_hash,
            "nodes": len(scen.node_ids),
            "edges": len(scen.edges),
            "node_state_pairs": sum(
                len(scen.feasible_states(nid)) for nid in scen.node_ids
            ),
            "state_transition_arcs": sum(
                len(scen.feasible_states(i)) * len(scen.feasible_states(j))
                for i, j in scen.edges
            ),
        }
        for method in selected_methods:
            run_id = f"{case['case_id']}_{method}"
            payload_path = outdir / "runs" / f"{run_id}.json"
            if args.resume and run_id in completed and payload_path.is_file():
                print(f"[RESUME] {run_id}")
                continue
            print(f"[BENCHMARK] start {run_id}")
            try:
                row, run_history, payload = _solve_method(
                    method,
                    raw,
                    base_cfg,
                    time_limit,
                    run_id,
                    case["case_id"],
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
                    "case_id": case["case_id"],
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
            upsert(summary_rows, row)
            replace_history(history_rows, run_id, run_history)
            core.write_json(payload_path, payload)
            write_csv(outdir / "summary.csv", summary_rows)
            write_csv(outdir / "history.csv", history_rows)
            core.write_json(outdir / "benchmark_manifest.json", manifest)
            print(
                f"[BENCHMARK] finish {run_id}: "
                f"{row.get('status')}, gap={row.get('final_relative_gap')}"
            )

    core.write_json(outdir / "benchmark_manifest.json", manifest)
    print(f"[BENCHMARK] results: {outdir}")


if __name__ == "__main__":
    main()
