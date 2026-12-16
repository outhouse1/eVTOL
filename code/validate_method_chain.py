#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-validate enumeration, direct MILP, and all three LBBD variants.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import evtol_lbbd_solver as core
import exact_enumeration_validator as exact
import run_paper_experiments as paper
from state_expanded_milp_solver import (
    DIRECT_MILP_VERSION,
    StateExpandedMILPSolver,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "results" / "validation"
SCHEMA_VERSION = "METHOD_CHAIN_EXACT_VALIDATION_V1"
METHODS: Tuple[str, ...] = ("M0", "A1", "A2", "A3")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _budget_feasible(cfg: core.Config, audit: Dict[str, Any]) -> bool:
    values = audit["resources"]
    checks = []
    for resource in core.RESOURCE_NAMES:
        budget = core.finite_budget(getattr(
            cfg,
            {
                "quality_exposure": "quality_exposure_budget",
                "transition": "transition_budget",
                "service_deficit": "service_deficit_budget",
            }[resource],
        ))
        checks.append(
            values[resource] <= budget + core.budget_tol(budget)
        )
    gamma = core.finite_budget(cfg.max_contiguous_service_deficit_m)
    checks.append(
        audit["max_contiguous_service_deficit_m"]
        <= gamma + core.budget_tol(gamma)
    )
    return all(checks)


def _extract_solution(
    method: str,
    result: Dict[str, Any],
) -> Tuple[Optional[List[str]], Optional[Dict[str, str]], Optional[float], Any]:
    if method == "M0":
        best = result.get("best_solution")
        return (
            best.get("path_nodes") if best else None,
            best.get("chosen_bs") if best else None,
            result.get("objective"),
            best,
        )
    best = result.get("best_solution")
    if not best:
        return None, None, result.get("final_ub"), None
    return (
        best["master"]["path_nodes"],
        best["subproblem"]["chosen_bs"],
        best["flight_cost"],
        best["subproblem"],
    )


def _reported_resources(method: str, payload: Any) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    return {
        "resources": payload.get("resources"),
        "max_contiguous_service_deficit_m": payload.get(
            "max_contiguous_service_deficit_m"
        ),
    }


def _audit_method(
    method: str,
    result: Dict[str, Any],
    raw: Dict[str, Any],
    cfg: core.Config,
    enumeration: Dict[str, Any],
) -> Dict[str, Any]:
    path_nodes, chosen_bs, objective, reported_payload = _extract_solution(
        method, result
    )
    certified = bool(result.get("is_certified_optimal"))
    if path_nodes is None or chosen_bs is None:
        return {
            "certified": certified,
            "has_solution": False,
            "objective": objective,
            "objective_difference": None,
            "route_in_exact_optimal_set": False,
            "independent_association_feasible": False,
            "independent_budget_feasible": False,
            "resource_reconstruction_consistent": False,
            "passed": False,
            "independent_audit": None,
        }

    independent = exact.evaluate_route_association_independently(
        raw,
        cfg,
        path_nodes,
        chosen_bs,
    )
    reported = _reported_resources(method, reported_payload)
    resource_consistent = bool(
        reported
        and reported["resources"]
        and all(
            abs(
                independent["resources"][resource]
                - reported["resources"][resource]
            )
            <= 1e-6
            for resource in core.RESOURCE_NAMES
        )
        and abs(
            independent["max_contiguous_service_deficit_m"]
            - reported["max_contiguous_service_deficit_m"]
        )
        <= 1e-6
    )
    exact_objective = enumeration.get("objective")
    objective_difference = (
        objective - exact_objective
        if objective is not None and exact_objective is not None
        else None
    )
    route_signature = core.route_signature(independent["path_edges"])
    route_in_exact_set = route_signature in set(
        enumeration.get("optimal_route_signatures", [])
    )
    budget_feasible = _budget_feasible(cfg, independent)
    passed = bool(
        enumeration.get("exact_complete")
        and certified
        and objective_difference is not None
        and abs(objective_difference) <= 1e-6
        and route_in_exact_set
        and independent["association_feasible"]
        and budget_feasible
        and resource_consistent
    )
    return {
        "certified": certified,
        "has_solution": True,
        "objective": objective,
        "objective_difference": objective_difference,
        "route_in_exact_optimal_set": route_in_exact_set,
        "independent_association_feasible": independent[
            "association_feasible"
        ],
        "independent_budget_feasible": budget_feasible,
        "resource_reconstruction_consistent": resource_consistent,
        "passed": passed,
        "independent_audit": independent,
    }


def _solve_lbbd(
    raw: Dict[str, Any],
    cfg: core.Config,
    variant: str,
) -> Dict[str, Any]:
    effective = paper.make_variant_config(cfg, variant)
    scenario = core.IndexedScenario(raw, effective)
    started = time.perf_counter()
    solver = core.ServiceLevelLBBDSolver(scenario)
    initialization = time.perf_counter() - started
    result = solver.solve()
    result["initialization_runtime_sec"] = initialization
    result["end_to_end_runtime_sec"] = (
        initialization + result["runtime_sec"]
    )
    return result


def validate_case(
    case: Dict[str, Any],
    direct_time_limit_sec: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cfg = paper.exact_case_config(case)
    raw = exact.build_exact_validation_raw(case, cfg)
    enumeration = exact.ExactEnumerationSolver(raw, cfg).solve()
    scenario = core.IndexedScenario(raw, cfg)
    direct = StateExpandedMILPSolver(
        scenario,
        time_limit_sec=direct_time_limit_sec,
    ).solve()
    results: Dict[str, Dict[str, Any]] = {"M0": direct}
    for variant in ("A1", "A2", "A3"):
        results[variant] = _solve_lbbd(raw, cfg, variant)

    rows: List[Dict[str, Any]] = []
    audits: Dict[str, Dict[str, Any]] = {}
    for method in METHODS:
        result = results[method]
        audit = _audit_method(method, result, raw, cfg, enumeration)
        audits[method] = audit
        row = {
            "case_id": case["case_id"],
            "method": method,
            "status": result.get("status", result.get("stop_reason")),
            "exact_complete": enumeration["exact_complete"],
            "exact_objective": enumeration["objective"],
            "certified": audit["certified"],
            "has_solution": audit["has_solution"],
            "objective": audit["objective"],
            "objective_difference": audit["objective_difference"],
            "route_in_exact_optimal_set": audit[
                "route_in_exact_optimal_set"
            ],
            "independent_association_feasible": audit[
                "independent_association_feasible"
            ],
            "independent_budget_feasible": audit[
                "independent_budget_feasible"
            ],
            "resource_reconstruction_consistent": audit[
                "resource_reconstruction_consistent"
            ],
            "passed": audit["passed"],
            "runtime_sec": result.get(
                "runtime_sec", result.get("end_to_end_runtime_sec")
            ),
            "final_lower_bound": result.get(
                "objective_bound", result.get("final_lb")
            ),
            "final_upper_bound": result.get(
                "objective", result.get("final_ub")
            ),
            "final_relative_gap": result.get("final_relative_gap"),
        }
        rows.append(row)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "case": case,
        "config": asdict(cfg),
        "enumeration": enumeration,
        "methods": results,
        "audits": audits,
        "case_passed": all(row["passed"] for row in rows),
    }
    return rows, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--direct-time-limit-sec", type=float, default=120.0)
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cases = paper.EXACT_CASES[:2] if args.pilot else paper.EXACT_CASES

    all_rows: List[Dict[str, Any]] = []
    all_passed = True
    for case in cases:
        rows, payload = validate_case(
            case,
            direct_time_limit_sec=args.direct_time_limit_sec,
        )
        all_rows.extend(rows)
        all_passed = all_passed and payload["case_passed"]
        core.write_json(
            outdir / "runs" / f"{case['case_id']}.json",
            payload,
        )
        print(
            f"[VALIDATE] {case['case_id']}: "
            f"{'PASS' if payload['case_passed'] else 'FAIL'}"
        )

    write_csv(outdir / "summary.csv", all_rows)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "direct_milp_version": DIRECT_MILP_VERSION,
        "all_passed": all_passed,
        "cases": [case["case_id"] for case in cases],
        "methods": list(METHODS),
        "code_hashes": {
            name: sha256(ROOT / "code" / name)
            for name in (
                "evtol_lbbd_solver.py",
                "exact_enumeration_validator.py",
                "run_paper_experiments.py",
                "state_expanded_milp_solver.py",
                Path(__file__).name,
            )
        },
    }
    core.write_json(outdir / "validation_manifest.json", manifest)
    if not all_passed:
        raise SystemExit(
            "Method-chain validation failed; performance experiments are blocked."
        )
    print(f"[VALIDATE] All {len(cases)} cases passed: {outdir}")


if __name__ == "__main__":
    main()
