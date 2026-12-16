#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

import evtol_lbbd_solver as core
import run_method_benchmarks as benchmark
import run_paper_experiments as paper


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SECTION52 = ROOT / "results" / "performance" / "R16"
DEFAULT_OUTDIR = ROOT / "results" / "mechanism_and_sensitivity"
SCHEMA_VERSION = "CHAPTER5_SECTION53_V1"
REFERENCE_RUN_ID = "I_REFERENCE_250M_W2000M_A3"


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> List[Dict[str, Any]]:
    return paper.read_csv(path)


def find_row(rows: Sequence[Dict[str, Any]], run_id: str) -> Dict[str, Any]:
    for row in rows:
        if row.get("run_id") == run_id:
            return dict(row)
    raise KeyError(f"Run {run_id} is absent from {rows!r}.")


def load_reference(
    section52: Path,
) -> tuple[
    core.Config,
    Dict[str, Any],
    core.IndexedScenario,
    Dict[str, Any],
    float,
    List[Dict[str, Any]],
]:
    payload_path = section52 / "runs" / f"{REFERENCE_RUN_ID}.json"
    summary_path = section52 / "summary.csv"
    history_path = section52 / "history.csv"
    if not payload_path.is_file():
        raise FileNotFoundError(
            f"Reference A3 payload is required: {payload_path}"
        )
    payload = read_json(payload_path)
    result = payload.get("result")
    if not result or not result.get("is_certified_optimal"):
        raise RuntimeError("Reference A3 is not certified optimal.")

    effective_cfg = core.Config(**payload["config"])
    raw = core.ScenarioBuilder(effective_cfg).build()
    scenario_hash = benchmark.raw_scenario_hash(raw)
    if scenario_hash != payload.get("scenario_hash"):
        raise RuntimeError("Reference and experiment raw scenario hash mismatch.")

    summary_row = find_row(read_rows(summary_path), REFERENCE_RUN_ID)
    reference_history = [
        dict(row)
        for row in read_rows(history_path)
        if row.get("run_id") == REFERENCE_RUN_ID
    ]
    return (
        effective_cfg,
        raw,
        core.IndexedScenario(raw, effective_cfg),
        result,
        float(summary_row["runtime_sec"]),
        reference_history,
    )


def write_manifest(
    outdir: Path,
    section52: Path,
    cfg: core.Config,
    raw: Dict[str, Any],
) -> None:
    core.write_json(
        outdir / "section53_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "parameter_profile": "V11_common_numerical_profile",
            "fixed_grid_step_m": 250.0,
            "fixed_corridor_half_width_m": 2_000.0,
            "width_gradient_experiment_enabled": False,
            "threads": 1,
            "baseline_reuse_policy": (
                "CASE_C2 and SENS_BASE reuse the reference A3; they are not "
                "solved again."
            ),
            "section52_reference_payload": str(
                section52 / "runs" / f"{REFERENCE_RUN_ID}.json"
            ),
            "scenario_hash": benchmark.raw_scenario_hash(raw),
            "base_config": asdict(cfg),
            "service_profile_provenance": (
                paper.REFERENCE_SERVICE_PROFILE.provenance
            ),
            "sensitivity_design": paper.sensitivity_design_manifest(),
            "nested_bs_layout_audit": paper.audit_nested_bs_layout(),
        },
    )


def run_mechanism(
    outdir: Path,
    base_cfg: core.Config,
    raw: Dict[str, Any],
    reference_scenario: core.IndexedScenario,
    reference_result: Dict[str, Any],
    reference_runtime: float,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    started = time.perf_counter()
    c0_row, c0_payload = paper.build_case_c0_result(
        "CASE_C0", base_cfg, raw
    )
    c0_row["runtime_sec"] = time.perf_counter() - started
    c0_row["execution_role"] = "deterministic_diagnostic_once"
    rows.append(c0_row)
    paper.save_run_payload(outdir, "CASE_C0", c0_payload)

    c1_cfg = replace(
        base_cfg,
        max_contiguous_service_deficit_m=None,
    )
    c1_row, c1_history, c1_result = paper.run_lbbd(
        "CASE_C1",
        "case-ablation",
        "MAIN",
        "A3",
        c1_cfg,
        raw,
        extras={
            "case_label": "C1_JOINT_WITHOUT_CONTINUOUS_OUTAGE_LIMIT",
            "execution_role": "solved_once",
        },
    )
    rows.append(c1_row)
    history.extend(c1_history)
    paper.save_run_payload(
        outdir,
        "CASE_C1",
        {"config": asdict(c1_cfg), "result": c1_result},
    )

    effective_cfg = paper.make_variant_config(base_cfg, "A3")
    c2_row = paper.extract_lbbd_summary(
        "CASE_C2",
        "case-ablation",
        "MAIN",
        "A3",
        effective_cfg,
        reference_scenario,
        reference_result,
        reference_runtime,
        extras={
            "case_label": "C2_FULL_JOINT_MODEL",
            "execution_role": "reused_section52_no_resolve",
        },
    )
    rows.append(c2_row)
    history.extend(
        {
            **row,
            "run_id": "CASE_C2",
            "mode": "case-ablation",
            "case_id": "MAIN",
            "variant": "A3",
        }
        for row in reference_result.get("history", [])
    )
    paper.save_run_payload(
        outdir,
        "CASE_C2",
        {"config": asdict(base_cfg), "result": reference_result},
    )

    paper.write_csv(outdir / "summary.csv", rows)
    paper.write_csv(outdir / "history.csv", history)
    paper.write_case_nontriviality_audit(outdir)
    paper.write_solver_protection_audit(outdir)


def run_sensitivity(
    outdir: Path,
    base_cfg: core.Config,
    reference_scenario: core.IndexedScenario,
    reference_result: Dict[str, Any],
    reference_runtime: float,
    resume: bool,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    nested_layout_audit = paper.audit_nested_bs_layout()
    if not nested_layout_audit["all_layouts_nested"]:
        raise RuntimeError(
            "The tested base-station layouts are not nested under the fixed seed."
        )
    rows = read_rows(outdir / "summary.csv") if resume else []
    history = read_rows(outdir / "history.csv") if resume else []
    completed = {row.get("run_id") for row in rows}

    for spec in paper.sensitivity_specs():
        run_id = spec["run_id"]
        if resume and run_id in completed:
            print(f"[RESUME] {run_id}")
            continue
        if run_id == "SENS_BASE":
            effective_cfg = paper.make_variant_config(base_cfg, "A3")
            row = paper.extract_lbbd_summary(
                run_id,
                "sensitivity",
                "MAIN",
                "A3",
                effective_cfg,
                reference_scenario,
                reference_result,
                reference_runtime,
                extras={
                    "series": "base",
                    "level": "base",
                    "execution_role": "reused_section52_no_resolve",
                },
            )
            run_history = [
                {
                    **item,
                    "run_id": run_id,
                    "mode": "sensitivity",
                    "case_id": "MAIN",
                    "variant": "A3",
                }
                for item in reference_result.get("history", [])
            ]
            result = reference_result
            cfg = base_cfg
        else:
            cfg = paper.make_base_config(
                **spec["overrides"],
                overall_time_limit_sec=base_cfg.overall_time_limit_sec,
                master_time_limit_sec=base_cfg.master_time_limit_sec,
                threads=1,
            )
            raw = core.ScenarioBuilder(cfg).build()
            row, run_history, result = paper.run_lbbd(
                run_id,
                "sensitivity",
                "MAIN",
                "A3",
                cfg,
                raw,
                extras={
                    "series": spec["series"],
                    "level": spec["level"],
                    "execution_role": "solved_once",
                },
            )
        paper.upsert_row(rows, row)
        paper.replace_history_for_run(history, run_id, run_history)
        paper.save_run_payload(
            outdir,
            run_id,
            {"spec": spec, "config": asdict(cfg), "result": result},
        )
        paper.write_csv(outdir / "summary.csv", rows)
        paper.write_csv(outdir / "history.csv", history)
        print(f"[SENS] {run_id}: {row['status']}")

    paper.write_sensitivity_comparability_audit(outdir)
    paper.write_solver_protection_audit(outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section52", type=Path, default=DEFAULT_SECTION52)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--part",
        choices=("all", "mechanism", "sensitivity"),
        default="all",
        help=(
            "Run both experiment groups or only one group. This permits "
            "independent Chapter 6.2/6.3 release reruns."
        ),
    )
    args = parser.parse_args()
    section52 = args.section52.resolve()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    (
        base_cfg,
        raw,
        reference_scenario,
        reference_result,
        reference_runtime,
        _,
    ) = load_reference(section52)
    write_manifest(outdir, section52, base_cfg, raw)
    if args.part in {"all", "mechanism"}:
        run_mechanism(
            outdir / "model_mechanism",
            base_cfg,
            raw,
            reference_scenario,
            reference_result,
            reference_runtime,
        )
    if args.part in {"all", "sensitivity"}:
        run_sensitivity(
            outdir / "sensitivity",
            base_cfg,
            reference_scenario,
            reference_result,
            reference_runtime,
            args.resume,
        )
    print(f"[EXPERIMENTS] results: {outdir}")


if __name__ == "__main__":
    main()
