#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the Section 6.4 Shenzhen--Zhuhai case.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_chapter5_straight_geographic_case as geographic


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "results" / "case"
SCHEMA_VERSION = "CHAPTER6_GEOGRAPHIC_PLANNING_CASE_V3"
MAX_CHAIN_GAP_M = 2_650.0
SPINE_ANCHORS: Tuple[Tuple[float, float, str], ...] = (
    (0.0, 0.0, "Shekou terminal"),
    (7_000.0, -550.0, "western Shenzhen coastal reach"),
    (14_000.0, -1_750.0, "Nei Lingding / Dongbeiao side"),
    (22_000.0, -650.0, "central estuary transition"),
    (30_500.0, 1_350.0, "fixed offshore-aid side"),
    (35_800.0, 1_550.0, "Jianghai Bridge-aid side"),
    (39_000.0, 900.0, "Jilong--Dajiuzhou approach"),
    (geographic.DIRECT_LENGTH_M, 0.0, "Jiuzhou terminal"),
)


def smooth_spine_y(x_m: float) -> float:
    """C1-smooth interpolation through conservative geographic anchor sides."""

    x_m = max(0.0, min(geographic.DIRECT_LENGTH_M, x_m))
    for left, right in zip(SPINE_ANCHORS, SPINE_ANCHORS[1:]):
        if left[0] <= x_m <= right[0]:
            t = (x_m - left[0]) / (right[0] - left[0])
            smooth = t * t * (3.0 - 2.0 * t)
            return left[1] + smooth * (right[1] - left[1])
    return SPINE_ANCHORS[-1][1]


def nearest_anchor_label(x_m: float) -> str:
    return min(SPINE_ANCHORS, key=lambda item: abs(item[0] - x_m))[2]


def _longest_bad_run(mask: Sequence[bool]) -> Optional[Tuple[int, int]]:
    return geographic.longest_bad_run(mask)


def add_curved_planned_relays(
    observed: Sequence[Dict[str, Any]],
    cfg: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Repair finite-coverage gaps along a smooth geographic support spine."""

    active = [
        row
        for row in observed
        if 0.0 <= float(row["x_m"]) <= geographic.DIRECT_LENGTH_M
        and abs(float(row["y_m"])) <= 5_000.0
    ]
    samples = [
        min(geographic.DIRECT_LENGTH_M, i * geographic.GRID_STEP_M)
        for i in range(
            int(
                math.floor(
                    geographic.DIRECT_LENGTH_M / geographic.GRID_STEP_M
                )
            )
            + 1
        )
    ]
    if geographic.DIRECT_LENGTH_M - samples[-1] > 1e-6:
        samples.append(geographic.DIRECT_LENGTH_M)
    planned: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []
    iteration = 0
    while True:
        all_sites = [*active, *planned]
        covered = []
        for x_m in samples:
            y_m = smooth_spine_y(x_m)
            covered.append(
                max(
                    geographic.path_loss_margin(
                        cfg,
                        x_m,
                        y_m,
                        float(site["x_m"]),
                        float(site["y_m"]),
                    )
                    for site in all_sites
                )
                >= 0.0
            )
        bad = _longest_bad_run([not value for value in covered])
        chain_sites = sorted(
            [
                row
                for row in all_sites
                if 0.0
                <= float(row["x_m"])
                <= geographic.DIRECT_LENGTH_M
                and abs(
                    float(row["y_m"])
                    - smooth_spine_y(float(row["x_m"]))
                )
                <= 1_500.0
            ],
            key=lambda row: float(row["x_m"]),
        )
        wide_pair = None
        if len(chain_sites) >= 2:
            wide_pair = max(
                zip(chain_sites, chain_sites[1:]),
                key=lambda pair: (
                    float(pair[1]["x_m"]) - float(pair[0]["x_m"])
                ),
            )
            if (
                float(wide_pair[1]["x_m"])
                - float(wide_pair[0]["x_m"])
                <= MAX_CHAIN_GAP_M
            ):
                wide_pair = None
        if bad is None and wide_pair is None:
            break
        if bad is not None:
            x_m = 0.5 * (samples[bad[0]] + samples[bad[1]])
            reason = "largest_uncovered_curved_service_spine_gap"
        else:
            assert wide_pair is not None
            x_m = 0.5 * (
                float(wide_pair[0]["x_m"])
                + float(wide_pair[1]["x_m"])
            )
            reason = "curved_service_chain_spacing_safeguard"
        if any(abs(float(row["x_m"]) - x_m) < 425.0 for row in all_sites):
            x_m += 425.0 if x_m < geographic.DIRECT_LENGTH_M / 2 else -425.0
        lateral_jitter = (0.0, 90.0, -75.0, 55.0, -40.0)[iteration % 5]
        target_y_m = smooth_spine_y(x_m)
        y_m = max(
            -1_900.0,
            min(1_900.0, target_y_m + lateral_jitter),
        )
        lon, lat = geographic.route_lonlat(x_m, y_m)
        row = {
            "site_id": f"PLAN-RELAY-{iteration + 1:02d}",
            "name": f"Planned fixed marine relay {iteration + 1:02d}",
            "lon": lon,
            "lat": lat,
            "x_m": x_m,
            "y_m": y_m,
            "target_spine_y_m": target_y_m,
            "cross_track_distance_m": abs(y_m),
            "inside_2km_corridor": True,
            "evidence_class": "model_derived_planned_fixed_relay",
            "source_dataset": (
                "deterministic_infrastructure_informed_gap_repair_rule"
            ),
            "source_url": geographic.PUBLIC_SOURCES[
                "deep_zhongshan_mobile_engineering"
            ],
            "operator_confirmed_tower": False,
            "planning_status": "planned_not_existing",
            "generation_iteration": iteration + 1,
            "generation_reason": reason,
            "nearest_geographic_support_side": nearest_anchor_label(x_m),
        }
        planned.append(row)
        audit.append(
            {
                "iteration": row["generation_iteration"],
                "site_id": row["site_id"],
                "x_m": x_m,
                "y_m": y_m,
                "target_spine_y_m": target_y_m,
                "generation_reason": reason,
                "nearest_geographic_support_side": (
                    row["nearest_geographic_support_side"]
                ),
            }
        )
        iteration += 1
        if iteration >= 40:
            raise RuntimeError(
                "Curved planned-relay gap repair did not converge."
            )
    return planned, audit


def enrich_methodology(outdir: Path) -> None:
    path = outdir / "source_and_methodology.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = SCHEMA_VERSION
    payload["planned_relay_rule"] = {
        "target": (
            "smooth infrastructure-informed alternating service spine "
            "inside the fixed 2 km geodesic corridor"
        ),
        "anchor_sides": [
            {"x_m": x_m, "y_m": y_m, "basis": basis}
            for x_m, y_m, basis in SPINE_ANCHORS
        ],
        "maximum_chain_gap_m": MAX_CHAIN_GAP_M,
        "selection": (
            "iteratively repair the largest zero-margin gap on the smooth "
            "spine, then enforce a finite-footprint chain-spacing safeguard"
        ),
        "route_station_relationship": (
            "stations are service candidates, not mandatory waypoints; "
            "the optimized route need only enter a feasible bidirectional "
            "service footprint"
        ),
    }
    payload["implementation_files_at_result_generation"] = [
        {
            "path": f"code/{name}",
            "sha256": geographic.sha256(ROOT / "code" / name),
        }
        for name in (
            "run_chapter6_section64_geographic_case.py",
            "run_chapter5_straight_geographic_case.py",
            "evtol_lbbd_solver.py",
        )
    ]
    payload.pop("implementation_files", None)
    guardrail = (
        "The curved service spine is a reproducible planning construct; "
        "it is not asserted to be the disclosed operational flight track."
    )
    if guardrail not in payload["semantic_guardrails"]:
        payload["semantic_guardrails"].append(guardrail)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_route_geometry_audit(outdir: Path) -> None:
    methodology = json.loads(
        (outdir / "source_and_methodology.json").read_text(encoding="utf-8")
    )
    result = json.loads(
        (outdir / "geographic_case_result.json").read_text(encoding="utf-8")
    )
    with (outdir / "solver_sites.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        sites = list(csv.DictReader(stream))
    cfg = geographic.core.Config(**methodology["config"])
    raw = geographic.build_raw(cfg, sites)
    scenario = geographic.core.IndexedScenario(raw, cfg)
    route_nodes = result["best_solution"]["master"]["path_nodes"]
    route = [scenario.nodes[node_id] for node_id in route_nodes]
    cruise = [node for node in route if node.kind == "grid"]
    proximity_rows: List[Dict[str, Any]] = []
    for site in sites:
        if site["planning_status"] != "planned_not_existing":
            continue
        distance = min(
            math.hypot(
                node.x_m - float(site["x_m"]),
                node.y_m - float(site["y_m"]),
            )
            for node in cruise
        )
        proximity_rows.append(
            {
                "site_id": site["site_id"],
                "minimum_route_horizontal_distance_m": distance,
                "route_passes_directly_over_site": distance <= 1e-6,
            }
        )
    geographic.write_csv(
        outdir / "site_route_proximity_audit.csv",
        proximity_rows,
    )
    y_values = [node.y_m for node in cruise]
    summary_path = outdir / "geographic_case_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["route_geometry_audit"] = {
        "minimum_cross_track_m": min(y_values),
        "maximum_cross_track_m": max(y_values),
        "maximum_absolute_cross_track_m": max(map(abs, y_values)),
        "rms_cross_track_m": math.sqrt(
            sum(value * value for value in y_values) / len(y_values)
        ),
        "planned_sites_passed_directly_over_count": sum(
            str(row["route_passes_directly_over_site"]).lower() == "true"
            for row in proximity_rows
        ),
        "planned_site_count": len(proximity_rows),
        "route_within_2km_corridor": (
            max(map(abs, y_values))
            <= geographic.CORRIDOR_HALF_WIDTH_M + 1e-9
        ),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--time-limit-sec", type=float, default=900.0)
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    geographic.DEFAULT_OUTDIR = outdir
    geographic.SCHEMA_VERSION = SCHEMA_VERSION
    geographic.add_planned_relays = add_curved_planned_relays
    original_argv = sys.argv
    try:
        sys.argv = [
            original_argv[0],
            "--outdir",
            str(outdir),
            "--time-limit-sec",
            str(float(args.time_limit_sec)),
        ]
        geographic.main()
    finally:
        sys.argv = original_argv
    enrich_methodology(outdir)
    write_route_geometry_audit(outdir)
    print(f"[SECTION 6.4 V3] results: {outdir}")


if __name__ == "__main__":
    main()
