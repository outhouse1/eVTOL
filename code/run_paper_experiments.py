#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


import evtol_lbbd_solver as core
import exact_enumeration_validator as exact


# =============================================================================
# 1. Paths and centralized paper parameters
# =============================================================================

CODE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_ROOT.parent
RESULTS_ROOT = PROJECT_ROOT / "results"
MODE_DIRS = {
    "exact-validation": RESULTS_ROOT / "exact_validation",
    "algorithm-ablation": RESULTS_ROOT / "algorithm_ablation",
    "case-ablation": RESULTS_ROOT / "case_ablation",
    "sensitivity": RESULTS_ROOT / "sensitivity",
}

PAPER_SEED = 20260324
PAPER_ALGORITHM_VARIANT = "A3"
EXACT_VALIDATION_VARIANT = "A3"
RESULT_SCHEMA_VERSION = "2026-07-V11"

MAIN_SCENARIO: Dict[str, Any] = {
    "corridor_length_m": 25_000.0,
    "cruise_altitude_m": 300.0,
    "grid_step_m": 250.0,
    "corridor_half_width_m": 2_000.0,
    "lateral_bs_spread_m": 1_500.0,
    "n_bs": 16,
    "bs_min_distance_m": 1_000.0,
    "random_seed": PAPER_SEED,
    "dl_rx_threshold_dbm": -90.0,
    "ul_additional_loss_db": 0.0,
    "link_margin_buffer_db": 3.0,
    "nominal_cruise_speed_mps": 50.0,
    # Fixed synthetic calibration.  It is not recalibrated from optimization
    # results and is not presented as a measured city-specific value.
    "air_to_ground_calibration_db": -6.5,
}


@dataclass(frozen=True)
class SupplementalServiceProfile:
    """Auditable synthetic inputs used to derive one reference budget set."""

    profile_id: str
    max_total_outage_time_s: float
    max_continuous_outage_time_s: float
    max_association_state_transitions_per_min: float
    max_mean_link_margin_deficit_db: float
    provenance: str = "synthetic_reference_service_profile"


def derive_reference_budgets(
    profile: SupplementalServiceProfile,
    corridor_length_m: float,
    nominal_speed_mps: float,
) -> Dict[str, Any]:
    if corridor_length_m <= 0.0 or nominal_speed_mps <= 0.0:
        raise ValueError("Mission length and nominal speed must be positive.")
    numeric_inputs = {
        "max_total_outage_time_s": profile.max_total_outage_time_s,
        "max_continuous_outage_time_s": profile.max_continuous_outage_time_s,
        "max_association_state_transitions_per_min": (
            profile.max_association_state_transitions_per_min
        ),
        "max_mean_link_margin_deficit_db": (
            profile.max_mean_link_margin_deficit_db
        ),
    }
    if any(value < 0.0 for value in numeric_inputs.values()):
        raise ValueError("Service-profile inputs must be nonnegative.")

    mission_time_s = corridor_length_m / nominal_speed_mps
    total_outage_distance_m = (
        nominal_speed_mps * profile.max_total_outage_time_s
    )
    continuous_outage_distance_m = (
        nominal_speed_mps * profile.max_continuous_outage_time_s
    )
    if total_outage_distance_m > corridor_length_m + 1e-9:
        raise ValueError("Total outage allowance exceeds nominal mission length.")
    if continuous_outage_distance_m > total_outage_distance_m + 1e-9:
        raise ValueError("Continuous outage allowance exceeds total allowance.")

    transition_limit = math.floor(
        profile.max_association_state_transitions_per_min
        * mission_time_s
        / 60.0
        + 1e-12
    )
    return {
        "profile": asdict(profile),
        "mission_inputs": {
            "nominal_route_length_m": corridor_length_m,
            "nominal_cruise_speed_mps": nominal_speed_mps,
            "nominal_mission_time_s": mission_time_s,
        },
        "derived_budgets": {
            "mean_link_margin_deficit_db": (
                profile.max_mean_link_margin_deficit_db
            ),
            "link_margin_deficit_integral_limit_db_m": (
                corridor_length_m * profile.max_mean_link_margin_deficit_db
            ),
            "association_state_transition_limit": float(transition_limit),
            "total_outage_distance_limit_m": total_outage_distance_m,
            "maximum_continuous_outage_distance_limit_m": (
                continuous_outage_distance_m
            ),
        },
        "formulas": {
            "nominal_mission_time_s": (
                "nominal_route_length_m / nominal_cruise_speed_mps"
            ),
            "total_outage_distance_limit_m": (
                "nominal_cruise_speed_mps * max_total_outage_time_s"
            ),
            "maximum_continuous_outage_distance_limit_m": (
                "nominal_cruise_speed_mps * max_continuous_outage_time_s"
            ),
            "association_state_transition_limit": (
                "floor(max_transitions_per_min * nominal_mission_time_s / 60)"
            ),
            "link_margin_deficit_integral_limit_db_m": (
                "nominal_route_length_m * max_mean_link_margin_deficit_db"
            ),
        },
        "interpretation": (
            "Predefined synthetic reference profile for mechanism and "
            "trade-off experiments; not a regulatory or certification threshold."
        ),
    }


REFERENCE_SERVICE_PROFILE = SupplementalServiceProfile(
    profile_id="P1_REFERENCE",
    max_total_outage_time_s=75.0,
    max_continuous_outage_time_s=30.0,
    max_association_state_transitions_per_min=2.0,
    max_mean_link_margin_deficit_db=1.0,
)
REFERENCE_SERVICE_DERIVATION = derive_reference_budgets(
    REFERENCE_SERVICE_PROFILE,
    float(MAIN_SCENARIO["corridor_length_m"]),
    float(MAIN_SCENARIO["nominal_cruise_speed_mps"]),
)
MAIN_SERVICE_LEVEL = dict(REFERENCE_SERVICE_DERIVATION["derived_budgets"])

EXACT_CASES: List[Dict[str, Any]] = exact.default_exact_cases()

# The algorithm comparison uses one nontrivial 250 m reference instance.
ALGORITHM_CASE: Dict[str, Any] = {
    "case_id": "I_REFERENCE_250M",
    "grid_step_m": 250.0,
    "n_bs": 16,
    "dl_rx_threshold_dbm": -90.0,
    "mean_link_margin_deficit_db": 1.0,
    "association_state_transition_limit": 16.0,
    "total_outage_distance_limit_m": 3_750.0,
    "maximum_continuous_outage_distance_limit_m": 1_500.0,
    "difficulty_mechanism": "reference_service_constrained_250m_network",
}

ALGORITHM_VARIANTS: Tuple[str, ...] = ("A1", "A2", "A3")
ALGORITHM_ABLATION_TIME_LIMIT_SEC = 300.0
ALGORITHM_ABLATION_MAX_ITERS = 1_000

SENSITIVITY_LEVELS: Dict[str, List[float]] = {
    "total_outage_distance_limit_m": [
        2_250.0,
        2_625.0,
        3_000.0,
        3_375.0,
        3_750.0,
        4_125.0,
        4_500.0,
        4_875.0,
        5_250.0,
    ],
    "link_margin_deficit_integral_limit_db_m": [
        17_500.0,
        20_000.0,
        22_500.0,
        25_000.0,
        27_500.0,
        30_000.0,
        32_500.0,
        35_000.0,
        37_500.0,
    ],
    "n_bs": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0],
    "ul_additional_loss_db": [0.0, 0.25, 0.50, 0.75, 1.0, 1.25],
}


# =============================================================================
# 2. Common I/O and metadata
# =============================================================================


def safe_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(parsed) or math.isinf(parsed) else parsed


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result_metadata() -> Dict[str, Any]:
    return {
        "model_version": core.MODEL_VERSION,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "service_profile_id": REFERENCE_SERVICE_PROFILE.profile_id,
        "budget_provenance": REFERENCE_SERVICE_PROFILE.provenance,
        "cruise_altitude_m": MAIN_SCENARIO["cruise_altitude_m"],
        "core_code_hash": file_sha256(CODE_ROOT / "evtol_lbbd_solver.py"),
        "exact_code_hash": file_sha256(
            CODE_ROOT / "exact_enumeration_validator.py"
        ),
        "driver_code_hash": file_sha256(Path(__file__).resolve()),
    }


def write_budget_derivation(outdir: Path) -> None:
    core.write_json(
        outdir / "budget_derivation.json",
        {
            **result_metadata(),
            "selected_profile_id": REFERENCE_SERVICE_PROFILE.profile_id,
            "service_scope": (
                "supplemental non-safety-critical operational, health-"
                "monitoring, and payload data"
            ),
            "excluded_scope": (
                "route-control commands, control acknowledgements, and "
                "safety-critical flight-control traffic"
            ),
            "reference_profile": REFERENCE_SERVICE_DERIVATION,
            "selection_rule": (
                "The reference profile is fixed before optimization; "
                "feasibility and route outcomes do not retune its budgets."
            ),
        },
    )


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    metadata = result_metadata()
    enriched_rows = [{**metadata, **row} for row in rows]
    preferred = [
        "model_version",
        "result_schema_version",
        "service_profile_id",
        "budget_provenance",
        "cruise_altitude_m",
        "core_code_hash",
        "exact_code_hash",
        "driver_code_hash",
        "run_id",
        "mode",
        "case_id",
        "variant",
        "case_label",
        "series",
        "level",
        "status",
        "certified",
        "stop_reason",
        "error",
        "runtime_sec",
        "flight_cost",
        "flight_distance_2d_m",
        "path_stretch_2d_pct",
        "integrated_link_margin_deficit_db_m",
        "mean_link_margin_deficit_db",
        "association_state_transitions",
        "association_state_transition_rate_per_min",
        "total_cellular_outage_distance_m",
        "total_cellular_outage_time_s",
        "cellular_outage_distance_share_pct",
        "maximum_continuous_cellular_outage_distance_m",
        "maximum_continuous_cellular_outage_time_s",
        "real_bs_handovers",
        "service_entry_exit_events",
        "iterations",
        "final_lb",
        "final_ub",
        "final_absolute_gap",
        "final_relative_gap",
        "route_signature",
        "limit_integrated_link_margin_deficit_db_m",
        "limit_mean_link_margin_deficit_db",
        "limit_association_state_transitions",
        "limit_association_state_transitions_per_min",
        "limit_total_cellular_outage_distance_m",
        "limit_total_cellular_outage_time_s",
        "limit_maximum_continuous_cellular_outage_distance_m",
        "limit_maximum_continuous_cellular_outage_time_s",
        "grid_step_m",
        "n_bs",
        "dl_rx_threshold_dbm",
        "air_to_ground_calibration_db",
        "ul_additional_loss_db",
        "nodes",
        "edges",
        "random_seed",
    ]
    keys = {key for row in enriched_rows for key in row}
    columns = [key for key in preferred if key in keys] + sorted(
        keys - set(preferred)
    )
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in enriched_rows:
            writer.writerow({key: row.get(key) for key in columns})


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def config_hash(payload: Any) -> str:
    text = json.dumps(
        core.make_json_safe(payload),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def upsert_row(rows: List[Dict[str, Any]], row: Dict[str, Any]) -> None:
    run_id = str(row["run_id"])
    for index, existing in enumerate(rows):
        if str(existing.get("run_id")) == run_id:
            rows[index] = row
            return
    rows.append(row)


def replace_history_for_run(
    history_rows: List[Dict[str, Any]],
    run_id: str,
    new_rows: Sequence[Dict[str, Any]],
) -> None:
    history_rows[:] = [
        row for row in history_rows if str(row.get("run_id")) != str(run_id)
    ]
    history_rows.extend(new_rows)


def save_run_payload(outdir: Path, run_id: str, payload: Dict[str, Any]) -> None:
    core.write_json(
        outdir / "runs" / f"{run_id}.json",
        {
            **result_metadata(),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **payload,
        },
    )


def load_run_payload(outdir: Path, run_id: str) -> Optional[Dict[str, Any]]:
    return read_json(outdir / "runs" / f"{run_id}.json", None)


def path_distance_2d(
    scen: core.IndexedScenario,
    path_nodes: Sequence[str],
) -> float:
    return sum(
        core.euclid_2d(
            scen.nodes[i].x_m,
            scen.nodes[i].y_m,
            scen.nodes[j].x_m,
            scen.nodes[j].y_m,
        )
        for i, j in core.ordered_edges_from_path(path_nodes)
    )


def level_token(value: float) -> str:
    text = f"{float(value):.2f}".rstrip("0").rstrip(".")
    return text.replace("-", "m").replace(".", "p")


# =============================================================================
# 3. Configurations and LBBD result extraction
# =============================================================================


def make_base_config(**overrides: Any) -> core.Config:
    cfg = core.Config(
        **MAIN_SCENARIO,
        quality_exposure_budget=MAIN_SERVICE_LEVEL[
            "link_margin_deficit_integral_limit_db_m"
        ],
        transition_budget=MAIN_SERVICE_LEVEL[
            "association_state_transition_limit"
        ],
        service_deficit_budget=MAIN_SERVICE_LEVEL[
            "total_outage_distance_limit_m"
        ],
        max_contiguous_service_deficit_m=MAIN_SERVICE_LEVEL[
            "maximum_continuous_outage_distance_limit_m"
        ],
        max_lbbd_iters=ALGORITHM_ABLATION_MAX_ITERS,
        repeated_path_patience=30,
        overall_time_limit_sec=300.0,
        master_time_limit_sec=60,
        mip_gap=1e-6,
        mip_gap_abs=1e-5,
        certification_relative_gap=1e-6,
        certification_absolute_gap=1e-5,
        output_flag=0,
        threads=1,
        gurobi_seed=PAPER_SEED,
    )
    return replace(cfg, **overrides)


def make_variant_config(cfg: core.Config, variant: str) -> core.Config:
    if variant not in ALGORITHM_VARIANTS:
        raise ValueError(f"Unknown algorithm variant: {variant}")
    if variant == "A1":
        return replace(
            cfg,
            add_path_resource_cuts=False,
            add_joint_resource_prefix_cuts=False,
            add_contiguous_outage_segment_cuts=False,
            add_full_no_good_cuts=True,
            always_add_full_no_good_with_strong_cuts=True,
            use_minimal_conflict_cuts=False,
            candidate_batch_size=1,
            use_single_tree_branch_and_check=False,
            master_use_mtz_cycle_elimination=True,
        )
    return replace(
        cfg,
        add_path_resource_cuts=True,
        add_joint_resource_prefix_cuts=(variant == "A3"),
        add_contiguous_outage_segment_cuts=True,
        add_full_no_good_cuts=True,
        always_add_full_no_good_with_strong_cuts=True,
        max_joint_prefix_cuts_per_iter=6,
        max_contiguous_segment_cuts_per_iter=6,
        joint_label_cap=2_000,
        use_minimal_conflict_cuts=(variant == "A3"),
        candidate_batch_size=(8 if variant == "A3" else 1),
        candidate_pool_gap=0.05,
        use_single_tree_branch_and_check=False,
        # A3 omits explicit MTZ constraints as a formulation-level
        # acceleration. All flight-edge costs are strictly positive, and
        # removing a disconnected directed cycle preserves flow feasibility
        # while weakly relaxing every retained logic/resource cut. Hence an
        # optimal master solution always has a cycle-free representative.
        # This setting is part of the complete A3 configuration; A2--A3 is
        # not interpreted as a single-factor cut ablation.
        master_use_mtz_cycle_elimination=(variant != "A3"),
    )


def service_level_overrides(
    case: Dict[str, Any],
    corridor_length_m: float,
) -> Dict[str, Any]:
    return {
        "quality_exposure_budget": (
            corridor_length_m * float(case["mean_link_margin_deficit_db"])
        ),
        "transition_budget": float(
            case["association_state_transition_limit"]
        ),
        "service_deficit_budget": float(
            case["total_outage_distance_limit_m"]
        ),
        "max_contiguous_service_deficit_m": float(
            case["maximum_continuous_outage_distance_limit_m"]
        ),
    }


def build_algorithm_case(
    case: Dict[str, Any],
) -> Tuple[core.Config, Dict[str, Any]]:
    corridor = float(MAIN_SCENARIO["corridor_length_m"])
    cfg = make_base_config(
        grid_step_m=float(case["grid_step_m"]),
        n_bs=int(case["n_bs"]),
        dl_rx_threshold_dbm=float(case["dl_rx_threshold_dbm"]),
        max_lbbd_iters=ALGORITHM_ABLATION_MAX_ITERS,
        overall_time_limit_sec=ALGORITHM_ABLATION_TIME_LIMIT_SEC,
        **service_level_overrides(case, corridor),
    )
    return cfg, core.ScenarioBuilder(cfg).build()


def exact_case_config(case: Dict[str, Any]) -> core.Config:
    length = (int(case["inner_layers"]) + 1) * float(case["grid_step_m"])
    return core.Config(
        corridor_length_m=length,
        cruise_altitude_m=0.0,
        grid_step_m=float(case["grid_step_m"]),
        corridor_half_width_m=float(case["grid_step_m"]),
        n_bs=int(case["n_bs"]),
        random_seed=PAPER_SEED,
        dl_rx_threshold_dbm=float(case["threshold_dbm"]),
        link_margin_buffer_db=3.0,
        quality_exposure_budget=float(case["quality_exposure_budget"]),
        transition_budget=float(case["transition_budget"]),
        service_deficit_budget=float(case["service_deficit_budget"]),
        max_contiguous_service_deficit_m=float(
            case["max_contiguous_service_deficit_m"]
        ),
        max_lbbd_iters=50,
        repeated_path_patience=20,
        overall_time_limit_sec=120.0,
        master_time_limit_sec=30,
        output_flag=0,
        threads=1,
        gurobi_seed=PAPER_SEED,
    )


def extract_lbbd_summary(
    run_id: str,
    mode: str,
    case_id: str,
    variant: str,
    cfg: core.Config,
    scen: core.IndexedScenario,
    result: Optional[Dict[str, Any]],
    elapsed: float,
    error: Optional[str] = None,
    extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    coverage = scen.communication_coverage_statistics()
    nominal_mission_time_s = (
        cfg.corridor_length_m / cfg.nominal_cruise_speed_mps
    )
    row: Dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "case_id": case_id,
        "variant": variant,
        "status": "error" if error else "unresolved_no_incumbent",
        "certified": False,
        "error": error or "",
        "runtime_sec": elapsed,
        "grid_step_m": cfg.grid_step_m,
        "n_bs": cfg.n_bs,
        "random_seed": cfg.random_seed,
        "dl_rx_threshold_dbm": cfg.dl_rx_threshold_dbm,
        "air_to_ground_calibration_db": (
            cfg.resolved_air_to_ground_calibration_db()
        ),
        "ul_additional_loss_db": cfg.ul_additional_loss_db,
        "nodes": len(scen.node_ids),
        "edges": len(scen.edges),
        "limit_integrated_link_margin_deficit_db_m": (
            cfg.quality_exposure_budget
        ),
        "limit_mean_link_margin_deficit_db": (
            None
            if cfg.quality_exposure_budget is None
            else cfg.quality_exposure_budget / cfg.corridor_length_m
        ),
        "limit_association_state_transitions": cfg.transition_budget,
        "limit_association_state_transitions_per_min": (
            None
            if cfg.transition_budget is None
            else cfg.transition_budget / (nominal_mission_time_s / 60.0)
        ),
        "limit_total_cellular_outage_distance_m": (
            cfg.service_deficit_budget
        ),
        "limit_total_cellular_outage_time_s": (
            None
            if cfg.service_deficit_budget is None
            else cfg.service_deficit_budget / cfg.nominal_cruise_speed_mps
        ),
        "limit_maximum_continuous_cellular_outage_distance_m": (
            cfg.max_contiguous_service_deficit_m
        ),
        "limit_maximum_continuous_cellular_outage_time_s": (
            None
            if cfg.max_contiguous_service_deficit_m is None
            else cfg.max_contiguous_service_deficit_m
            / cfg.nominal_cruise_speed_mps
        ),
        "config_hash": config_hash(asdict(cfg)),
        **coverage,
    }
    if extras:
        row.update(extras)
    if result is None:
        return row

    history = result.get("history", [])
    row.update(
        {
            "iterations": len(history),
            "stop_reason": result.get("stop_reason"),
            "last_master_status": result.get("last_master_status"),
            "last_master_solution_count": result.get(
                "last_master_solution_count"
            ),
            "final_lb": result.get("final_lb"),
            "final_ub": result.get("final_ub"),
            "final_absolute_gap": result.get("final_absolute_gap"),
            "final_relative_gap": result.get("final_relative_gap"),
            "master_runtime_sec": result.get("master_runtime_sec"),
            "subproblem_runtime_sec": result.get("subproblem_runtime_sec"),
            "cut_generation_runtime_sec": result.get(
                "cut_generation_runtime_sec"
            ),
            "unique_routes_evaluated": result.get(
                "unique_routes_evaluated"
            ),
            "total_subproblem_calls": result.get("total_subproblem_calls"),
            "duplicate_route_evaluations": result.get(
                "duplicate_route_evaluations"
            ),
            "certified": bool(result.get("is_certified_optimal")),
            "status": (
                "certified"
                if result.get("is_certified_optimal")
                else "feasible_not_certified"
                if result.get("best_solution")
                else "proven_infeasible"
                if result.get("stop_reason") == "master_infeasible"
                else "unresolved_no_incumbent"
            ),
            "cuts_path_resource": sum(
                int(item.get("cuts_path_resource") or 0)
                for item in history
            ),
            "cuts_joint_prefix": sum(
                int(item.get("cuts_joint_prefix") or 0)
                for item in history
            ),
            "cuts_contiguous_segment": sum(
                int(item.get("cuts_contiguous_segment") or 0)
                for item in history
            ),
            "cuts_full_no_good": sum(
                int(item.get("cuts_full_no_good") or 0)
                for item in history
            ),
            "joint_prefix_candidates_found": result.get(
                "joint_prefix_candidates_found"
            ),
            "joint_prefix_candidates_added": result.get(
                "joint_prefix_candidates_added"
            ),
            "joint_prefix_cut_limit_hit": result.get(
                "joint_prefix_cut_limit_hit"
            ),
            "joint_prefix_layers_skipped_by_label_cap": result.get(
                "joint_prefix_layers_skipped_by_label_cap"
            ),
            "contiguous_segment_candidates_found": result.get(
                "contiguous_segment_candidates_found"
            ),
            "contiguous_segment_candidates_added": result.get(
                "contiguous_segment_candidates_added"
            ),
            "contiguous_segment_cut_limit_hit": result.get(
                "contiguous_segment_cut_limit_hit"
            ),
        }
    )
    for resource, value in result.get("root_resource_lower_bounds", {}).items():
        row[f"root_lb_{resource}"] = value

    best = result.get("best_solution")
    if best:
        master = best["master"]
        sub = best["subproblem"]
        resources = sub["resources"]
        route_nodes = master["path_nodes"]
        distance_2d = path_distance_2d(scen, route_nodes)
        cruise_distance = scen.cruise_path_distance_m(master["path_edges"])
        route_time_s = cruise_distance / cfg.nominal_cruise_speed_mps
        direct = core.euclid_2d(
            scen.nodes["S"].x_m,
            scen.nodes["S"].y_m,
            scen.nodes["D"].x_m,
            scen.nodes["D"].y_m,
        )
        row.update(
            {
                "flight_cost": best["flight_cost"],
                "flight_distance_2d_m": distance_2d,
                "path_stretch_2d_pct": 100.0 * (distance_2d / direct - 1.0),
                "integrated_link_margin_deficit_db_m": resources[
                    "quality_exposure"
                ],
                "mean_link_margin_deficit_db": resources[
                    "quality_exposure"
                ]
                / max(1.0, cruise_distance),
                "association_state_transitions": resources["transition"],
                "association_state_transition_rate_per_min": resources[
                    "transition"
                ]
                / max(1e-12, route_time_s / 60.0),
                "total_cellular_outage_distance_m": resources[
                    "service_deficit"
                ],
                "total_cellular_outage_time_s": sub[
                    "service_deficit_time_s"
                ],
                "cellular_outage_distance_share_pct": sub[
                    "service_deficit_share_pct"
                ],
                "maximum_continuous_cellular_outage_distance_m": sub[
                    "max_contiguous_service_deficit_m"
                ],
                "maximum_continuous_cellular_outage_time_s": sub[
                    "max_contiguous_service_deficit_time_s"
                ],
                "slack_integrated_link_margin_deficit_db_m": (
                    float(cfg.quality_exposure_budget)
                    - resources["quality_exposure"]
                ),
                "slack_association_state_transitions": (
                    float(cfg.transition_budget) - resources["transition"]
                ),
                "slack_total_cellular_outage_distance_m": (
                    float(cfg.service_deficit_budget)
                    - resources["service_deficit"]
                ),
                "slack_maximum_continuous_cellular_outage_distance_m": (
                    float(cfg.max_contiguous_service_deficit_m)
                    - sub["max_contiguous_service_deficit_m"]
                    if cfg.max_contiguous_service_deficit_m is not None
                    else None
                ),
                "real_bs_handovers": sub["real_bs_handovers"],
                "service_entry_exit_events": sub[
                    "service_entry_exit_events"
                ],
                "route_signature": core.route_signature(master["path_edges"]),
                "label_count": sub.get("label_count"),
                "labels_generated": sub.get("labels_generated"),
                "labels_pruned_by_budget": sub.get(
                    "labels_pruned_by_budget"
                ),
                "labels_pruned_by_dominance": sub.get(
                    "labels_pruned_by_dominance"
                ),
                "duplicate_labels_removed": sub.get(
                    "duplicate_labels_removed"
                ),
                "peak_labels_per_layer": sub.get(
                    "peak_labels_per_layer"
                ),
                **scen.route_communication_statistics(
                    route_nodes,
                    sub.get("chosen_bs"),
                ),
            }
        )
    return row


def run_lbbd(
    run_id: str,
    mode: str,
    case_id: str,
    variant: str,
    cfg: core.Config,
    raw: Dict[str, Any],
    extras: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    cfg = make_variant_config(cfg, variant)
    core.audit_explicit_budgets(cfg)
    scen = core.IndexedScenario(raw, cfg)
    solver: Optional[core.ServiceLevelLBBDSolver] = None
    started = time.time()
    try:
        solver = core.ServiceLevelLBBDSolver(scen)
        result = solver.solve()
        elapsed = time.time() - started
        row = extract_lbbd_summary(
            run_id,
            mode,
            case_id,
            variant,
            cfg,
            scen,
            result,
            elapsed,
            extras=extras,
        )
        history = [
            dict(
                item,
                run_id=run_id,
                mode=mode,
                case_id=case_id,
                variant=variant,
            )
            for item in result["history"]
        ]
        return row, history, result
    except Exception as exc:
        elapsed = time.time() - started
        row = extract_lbbd_summary(
            run_id,
            mode,
            case_id,
            variant,
            cfg,
            scen,
            None,
            elapsed,
            error=f"{type(exc).__name__}: {exc}",
            extras=extras,
        )
        raw_history = solver.history if solver is not None else []
        history = [
            dict(
                item,
                run_id=run_id,
                mode=mode,
                case_id=case_id,
                variant=variant,
            )
            for item in raw_history
        ]
        return row, history, {"error": row["error"], "history": raw_history}


def write_solver_protection_audit(outdir: Path) -> None:
    fields = (
        "joint_prefix_candidates_found",
        "joint_prefix_candidates_added",
        "joint_prefix_cut_limit_hit",
        "joint_prefix_layers_skipped_by_label_cap",
        "contiguous_segment_candidates_found",
        "contiguous_segment_candidates_added",
        "contiguous_segment_cut_limit_hit",
    )
    audit = []
    for row in read_csv(outdir / "summary.csv"):
        audit.append(
            {
                "run_id": row.get("run_id"),
                "variant": row.get("variant"),
                "status": row.get("status"),
                **{field: row.get(field) for field in fields},
            }
        )
    write_csv(outdir / "solver_protection_audit.csv", audit)


def build_case_c0_result(
    run_id: str,
    cfg: core.Config,
    raw: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    scen = core.IndexedScenario(raw, cfg)
    shortest = core.shortest_flight_path(scen)
    constrained = core.FixedRouteAssociationDP(
        scen,
        shortest["path_nodes"],
        enforce_budgets=True,
    ).solve()
    diagnostic = constrained
    if not constrained["feasible"]:
        diagnostic = core.FixedRouteAssociationDP(
            scen,
            shortest["path_nodes"],
            enforce_budgets=False,
        ).solve()

    distance_2d = path_distance_2d(scen, shortest["path_nodes"])
    row: Dict[str, Any] = {
        "run_id": run_id,
        "mode": "case-ablation",
        "case_id": "MAIN",
        "case_label": "C0_FIXED_SHORTEST_ROUTE",
        "variant": "fixed_shortest_route",
        "status": (
            "budget_feasible" if constrained["feasible"] else "budget_infeasible"
        ),
        "certified": bool(constrained["feasible"]),
        "flight_shortest_path_certified": True,
        "flight_cost": shortest["flight_cost"],
        "flight_distance_2d_m": distance_2d,
        "path_stretch_2d_pct": 100.0
        * (distance_2d / cfg.corridor_length_m - 1.0),
        "route_signature": core.route_signature(shortest["path_edges"]),
        "limit_integrated_link_margin_deficit_db_m": (
            cfg.quality_exposure_budget
        ),
        "limit_mean_link_margin_deficit_db": (
            float(cfg.quality_exposure_budget) / cfg.corridor_length_m
        ),
        "limit_association_state_transitions": cfg.transition_budget,
        "limit_association_state_transitions_per_min": (
            float(cfg.transition_budget)
            / ((cfg.corridor_length_m / cfg.nominal_cruise_speed_mps) / 60.0)
        ),
        "limit_total_cellular_outage_distance_m": (
            cfg.service_deficit_budget
        ),
        "limit_total_cellular_outage_time_s": (
            float(cfg.service_deficit_budget) / cfg.nominal_cruise_speed_mps
        ),
        "limit_maximum_continuous_cellular_outage_distance_m": (
            cfg.max_contiguous_service_deficit_m
        ),
        "limit_maximum_continuous_cellular_outage_time_s": (
            float(cfg.max_contiguous_service_deficit_m)
            / cfg.nominal_cruise_speed_mps
        ),
        "air_to_ground_calibration_db": (
            cfg.resolved_air_to_ground_calibration_db()
        ),
        **scen.communication_coverage_statistics(),
    }

    if diagnostic["feasible"]:
        resources = diagnostic["resources"]
        cruise_distance = scen.cruise_path_distance_m(shortest["path_edges"])
        route_time_s = cruise_distance / cfg.nominal_cruise_speed_mps
        row.update(
            {
                "integrated_link_margin_deficit_db_m": resources[
                    "quality_exposure"
                ],
                "mean_link_margin_deficit_db": resources[
                    "quality_exposure"
                ]
                / max(1.0, cruise_distance),
                "association_state_transitions": resources["transition"],
                "association_state_transition_rate_per_min": resources[
                    "transition"
                ]
                / max(1e-12, route_time_s / 60.0),
                "total_cellular_outage_distance_m": resources[
                    "service_deficit"
                ],
                "total_cellular_outage_time_s": diagnostic[
                    "service_deficit_time_s"
                ],
                "cellular_outage_distance_share_pct": diagnostic[
                    "service_deficit_share_pct"
                ],
                "maximum_continuous_cellular_outage_distance_m": diagnostic[
                    "max_contiguous_service_deficit_m"
                ],
                "maximum_continuous_cellular_outage_time_s": diagnostic[
                    "max_contiguous_service_deficit_time_s"
                ],
                "slack_integrated_link_margin_deficit_db_m": (
                    float(cfg.quality_exposure_budget)
                    - resources["quality_exposure"]
                ),
                "slack_association_state_transitions": (
                    float(cfg.transition_budget) - resources["transition"]
                ),
                "slack_total_cellular_outage_distance_m": (
                    float(cfg.service_deficit_budget)
                    - resources["service_deficit"]
                ),
                "slack_maximum_continuous_cellular_outage_distance_m": (
                    float(cfg.max_contiguous_service_deficit_m)
                    - diagnostic["max_contiguous_service_deficit_m"]
                ),
                "real_bs_handovers": diagnostic["real_bs_handovers"],
                "service_entry_exit_events": diagnostic[
                    "service_entry_exit_events"
                ],
                **scen.route_communication_statistics(
                    shortest["path_nodes"],
                    diagnostic.get("chosen_bs"),
                ),
            }
        )

    payload = {
        "config": asdict(cfg),
        "shortest_path": shortest,
        "budget_association": constrained,
        "diagnostic_association": diagnostic,
    }
    return row, payload


def write_case_nontriviality_audit(outdir: Path) -> None:
    rows = read_csv(outdir / "summary.csv")
    c0 = next((row for row in rows if row.get("run_id") == "CASE_C0"), None)
    c2 = next((row for row in rows if row.get("run_id") == "CASE_C2"), None)
    if c0 is None or c2 is None:
        return
    cruise_nodes = safe_float(c0.get("cruise_nodes")) or 0.0
    no_service_nodes = safe_float(c0.get("nodes_without_real_service")) or 0.0
    audit = {
        "covered_cruise_node_share_pct": c0.get(
            "covered_cruise_node_share_pct"
        ),
        "overlap_cruise_node_share_pct": c0.get(
            "overlap_cruise_node_share_pct"
        ),
        "no_service_cruise_node_share_pct": (
            100.0 * no_service_nodes / cruise_nodes if cruise_nodes else None
        ),
        "shortest_route_violates_link_margin_budget": (
            (safe_float(c0.get("slack_integrated_link_margin_deficit_db_m")) or 0.0)
            < -1e-6
        ),
        "shortest_route_violates_transition_budget": (
            (safe_float(c0.get("slack_association_state_transitions")) or 0.0)
            < -1e-6
        ),
        "shortest_route_violates_total_outage_budget": (
            (safe_float(c0.get("slack_total_cellular_outage_distance_m")) or 0.0)
            < -1e-6
        ),
        "shortest_route_violates_continuous_outage_budget": (
            (
                safe_float(
                    c0.get(
                        "slack_maximum_continuous_cellular_outage_distance_m"
                    )
                )
                or 0.0
            )
            < -1e-6
        ),
        "full_model_certified_feasible": c2.get("status") == "certified",
        "service_map_nontrivial": bool(
            no_service_nodes > 0.0
            and no_service_nodes < cruise_nodes
            and (safe_float(c0.get("overlap_cruise_nodes")) or 0.0) > 0.0
        ),
    }
    write_csv(outdir / "scenario_nontriviality_audit.csv", [audit])


def sensitivity_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [
        {
            "run_id": "SENS_BASE",
            "series": "base",
            "level": "base",
            "overrides": {},
        }
    ]

    for value in SENSITIVITY_LEVELS["total_outage_distance_limit_m"]:
        if abs(
            value - MAIN_SERVICE_LEVEL["total_outage_distance_limit_m"]
        ) <= 1e-12:
            continue
        specs.append(
            {
                "run_id": f"SENS_TOTAL_OUTAGE_{level_token(value)}",
                "series": "total_outage_distance_limit_m",
                "level": value,
                "overrides": {"service_deficit_budget": value},
            }
        )

    base_quality = MAIN_SERVICE_LEVEL[
        "link_margin_deficit_integral_limit_db_m"
    ]
    for value in SENSITIVITY_LEVELS[
        "link_margin_deficit_integral_limit_db_m"
    ]:
        if abs(value - base_quality) <= 1e-12:
            continue
        specs.append(
            {
                "run_id": f"SENS_QUALITY_{level_token(value)}",
                "series": "link_margin_deficit_integral_limit_db_m",
                "level": value,
                "overrides": {"quality_exposure_budget": value},
            }
        )

    for value in SENSITIVITY_LEVELS["n_bs"]:
        if int(value) == int(MAIN_SCENARIO["n_bs"]):
            continue
        specs.append(
            {
                "run_id": f"SENS_BS_{int(value)}",
                "series": "n_bs",
                "level": int(value),
                "overrides": {"n_bs": int(value)},
            }
        )

    for value in SENSITIVITY_LEVELS["ul_additional_loss_db"]:
        if abs(value - MAIN_SCENARIO["ul_additional_loss_db"]) <= 1e-12:
            continue
        specs.append(
            {
                "run_id": f"SENS_ULLOSS_{level_token(value)}",
                "series": "ul_additional_loss_db",
                "level": value,
                "overrides": {"ul_additional_loss_db": value},
            }
        )
    return specs


def sensitivity_design_manifest() -> Dict[str, Any]:
    baseline_levels = {
        "total_outage_distance_limit_m": float(
            MAIN_SERVICE_LEVEL["total_outage_distance_limit_m"]
        ),
        "link_margin_deficit_integral_limit_db_m": float(
            MAIN_SERVICE_LEVEL["link_margin_deficit_integral_limit_db_m"]
        ),
        "n_bs": int(MAIN_SCENARIO["n_bs"]),
        "ul_additional_loss_db": float(
            MAIN_SCENARIO["ul_additional_loss_db"]
        ),
    }
    specs = sensitivity_specs()
    return {
        "method": "deterministic_one_factor_at_a_time",
        "baseline_run_id": "SENS_BASE",
        "baseline_levels": baseline_levels,
        "tested_levels": {
            key: list(values) for key, values in SENSITIVITY_LEVELS.items()
        },
        "expected_run_ids": [spec["run_id"] for spec in specs],
        "expected_run_count": len(specs),
        "fixed_random_seed": int(MAIN_SCENARIO["random_seed"]),
        "nested_base_station_layouts": True,
    }


def audit_nested_bs_layout() -> Dict[str, Any]:
    layouts: Dict[int, List[Tuple[float, float, float]]] = {}
    counts = sorted({int(value) for value in SENSITIVITY_LEVELS["n_bs"]})
    for count in counts:
        cfg = make_base_config(n_bs=count)
        raw = core.ScenarioBuilder(cfg).build()
        layouts[count] = [
            (bs.x_m, bs.y_m, bs.z_m) for bs in raw["base_stations"]
        ]
    pairwise_checks = {
        f"bs{lower}_prefix_of_bs{upper}": (
            layouts[lower] == layouts[upper][:lower]
        )
        for lower, upper in zip(counts, counts[1:])
    }
    return {
        "tested_counts": counts,
        "pairwise_prefix_checks": pairwise_checks,
        "all_layouts_nested": all(pairwise_checks.values()),
        "layout_hashes": {
            str(count): config_hash(coordinates)
            for count, coordinates in layouts.items()
        },
    }


def sensitivity_rows_for_series(
    rows: Sequence[Dict[str, Any]],
    series: str,
) -> List[Tuple[float, Dict[str, Any]]]:
    base = next(
        (row for row in rows if row.get("run_id") == "SENS_BASE"),
        None,
    )
    base_levels = {
        "total_outage_distance_limit_m": MAIN_SERVICE_LEVEL[
            "total_outage_distance_limit_m"
        ],
        "link_margin_deficit_integral_limit_db_m": MAIN_SERVICE_LEVEL[
            "link_margin_deficit_integral_limit_db_m"
        ],
        "n_bs": float(MAIN_SCENARIO["n_bs"]),
        "ul_additional_loss_db": MAIN_SCENARIO["ul_additional_loss_db"],
    }
    output: List[Tuple[float, Dict[str, Any]]] = []
    if base is not None:
        output.append((float(base_levels[series]), base))
    for row in rows:
        if row.get("series") == series:
            level = safe_float(row.get("level"))
            if level is not None:
                output.append((level, row))
    return sorted(output, key=lambda item: item[0])


def write_sensitivity_comparability_audit(outdir: Path) -> None:
    rows = read_csv(outdir / "summary.csv")
    audit: List[Dict[str, Any]] = []
    for series in SENSITIVITY_LEVELS:
        data = sensitivity_rows_for_series(rows, series)
        for (lower_level, lower), (upper_level, upper) in zip(data, data[1:]):
            lower_objective = safe_float(lower.get("flight_cost"))
            upper_objective = safe_float(upper.get("flight_cost"))
            both_certified = bool(
                lower.get("status") == "certified"
                and upper.get("status") == "certified"
            )
            same_objective = bool(
                both_certified
                and lower_objective is not None
                and upper_objective is not None
                and abs(lower_objective - upper_objective) <= 1e-6
            )
            same_route = bool(
                same_objective
                and lower.get("route_signature")
                and lower.get("route_signature") == upper.get("route_signature")
            )
            audit.append(
                {
                    "series": series,
                    "lower_level": lower_level,
                    "upper_level": upper_level,
                    "lower_status": lower.get("status"),
                    "upper_status": upper.get("status"),
                    "same_primary_objective": same_objective,
                    "same_route_signature": same_route,
                    "communication_metrics_comparable": same_route,
                }
            )
    write_csv(outdir / "parameter_comparability_audit.csv", audit)
