#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import evtol_lbbd_solver as core


DEFAULT_MAX_EXACT_PATHS = 100_000
DEFAULT_MAX_ASSOCIATION_STATES = 5_000_000


def build_exact_validation_raw(case: Dict[str, Any], cfg: core.Config) -> Dict[str, Any]:
    """Create one deterministic forward layered DAG used by EE and LBBD.

    The graph has three lanes per layer.  Existing base stations and service
    margins are generated once and stored in the returned raw object.  The raw
    object must be reused by both solvers in a validation run.
    """

    step = float(case.get("grid_step_m", 500.0))
    inner_layers = int(case.get("inner_layers", 4))
    lane_count = int(case.get("lane_count", 3))
    if lane_count < 2:
        raise ValueError("Exact validation requires at least two lanes.")
    lane_offsets = [
        (idx - (lane_count - 1) / 2.0) * step
        for idx in range(lane_count)
    ]
    corridor_length = (inner_layers + 1) * step

    nodes: Dict[str, core.Node] = {
        "S": core.Node("S", 0.0, 0.0, 0.0, "S"),
        "D": core.Node("D", corridor_length, 0.0, 0.0, "D"),
    }
    for layer in range(1, inner_layers + 1):
        for lane, y in enumerate(lane_offsets):
            nid = f"L{layer}_Y{lane}"
            nodes[nid] = core.Node(
                nid,
                layer * step,
                y,
                0.0,
                "grid",
                layer,
                lane,
            )

    edges: List[Tuple[str, str]] = []
    flight_cost: Dict[Tuple[str, str], float] = {}

    first_layer = [f"L1_Y{lane}" for lane in range(lane_count)]
    for nid in first_layer:
        edge = ("S", nid)
        edges.append(edge)
        node = nodes[nid]
        flight_cost[edge] = core.euclid_2d(0.0, 0.0, node.x_m, node.y_m)

    for layer in range(1, inner_layers):
        for lane in range(lane_count):
            source = f"L{layer}_Y{lane}"
            for next_lane in range(max(0, lane - 1), min(lane_count, lane + 2)):
                target = f"L{layer + 1}_Y{next_lane}"
                edge = (source, target)
                edges.append(edge)
                flight_cost[edge] = core.euclid_2d(
                    nodes[source].x_m,
                    nodes[source].y_m,
                    nodes[target].x_m,
                    nodes[target].y_m,
                )

    for lane in range(lane_count):
        source = f"L{inner_layers}_Y{lane}"
        edge = (source, "D")
        edges.append(edge)
        flight_cost[edge] = core.euclid_2d(
            nodes[source].x_m,
            nodes[source].y_m,
            corridor_length,
            0.0,
        )

    n_bs = int(case.get("n_bs", 2))
    base_stations: List[core.BaseStation] = []
    for idx in range(n_bs):
        fraction = (idx + 1) / (n_bs + 1)
        lane = (idx * 2) % lane_count
        base_stations.append(core.BaseStation(
            id=f"BS{idx + 1}",
            x_m=fraction * corridor_length,
            y_m=lane_offsets[lane],
            z_m=0.0,
        ))

    threshold = float(case.get("threshold_dbm", -90.0))
    buffer_db = float(cfg.link_margin_buffer_db)
    margin_intercept = float(case.get("margin_intercept_db", 5.0))
    decay_m_per_db = float(case.get("decay_m_per_db", 325.0))
    ul_loss = float(case.get("ul_additional_loss_db", 0.0))

    cover: Dict[Tuple[str, str], int] = {}
    dl_rx: Dict[Tuple[str, str], float] = {}
    ul_rx: Dict[Tuple[str, str], float] = {}
    dl_margin: Dict[Tuple[str, str], float] = {}
    ul_margin: Dict[Tuple[str, str], float] = {}
    joint_margin: Dict[Tuple[str, str], float] = {}
    quality_deficit: Dict[Tuple[str, str], float] = {}

    for node in nodes.values():
        for bs in base_stations:
            distance = core.euclid_2d(node.x_m, node.y_m, bs.x_m, bs.y_m)
            dl_m = margin_intercept - distance / decay_m_per_db
            ul_m = dl_m - ul_loss
            joint = min(dl_m, ul_m)
            key = (node.id, bs.id)
            dl_margin[key] = dl_m
            ul_margin[key] = ul_m
            joint_margin[key] = joint
            dl_rx[key] = threshold + dl_m
            ul_rx[key] = threshold + ul_m
            cover[key] = int(joint >= 0.0)
            quality_deficit[key] = max(0.0, buffer_db - joint)

    allowed_bs_by_node = case.get("allowed_bs_by_node", {})
    forced_no_service_quality_deficit_db = float(
        case.get("forced_no_service_quality_deficit_db", buffer_db)
    )
    for nid, allowed in allowed_bs_by_node.items():
        if nid not in nodes:
            raise ValueError(f"Unknown exact-validation node in service mask: {nid}")
        allowed_set = set(allowed)
        unknown = allowed_set - {bs.id for bs in base_stations}
        if unknown:
            raise ValueError(
                f"Unknown base stations in service mask for {nid}: {sorted(unknown)}"
            )
        for bs in base_stations:
            cover[(nid, bs.id)] = int(
                bs.id in allowed_set and cover[(nid, bs.id)] == 1
            )

    for node in nodes.values():
        key = (node.id, "b0")
        has_real_service = any(
            cover[(node.id, bs.id)] == 1 for bs in base_stations
        )
        cover[key] = int(
            node.kind != "grid"
            or not has_real_service
            or cfg.allow_optional_service_suspension
        )
        dl_margin[key] = -999.0
        ul_margin[key] = -999.0
        joint_margin[key] = -999.0
        dl_rx[key] = -999.0
        ul_rx[key] = -999.0
        best_real_margin = max(
            joint_margin[(node.id, bs.id)] for bs in base_stations
        )
        if node.id in allowed_bs_by_node and not allowed_bs_by_node[node.id]:
            quality_deficit[key] = forced_no_service_quality_deficit_db
        else:
            quality_deficit[key] = max(0.0, buffer_db - best_real_margin)

    return {
        "nodes": nodes,
        "base_stations": base_stations,
        "edges": edges,
        "flight_cost": flight_cost,
        "cover": cover,
        "dl_rx_power": dl_rx,
        "ul_rx_power": ul_rx,
        "dl_margin": dl_margin,
        "ul_margin": ul_margin,
        "joint_margin": joint_margin,
        "quality_deficit": quality_deficit,
        "exact_case": dict(case),
    }


def evaluate_route_association_independently(
    raw: Dict[str, Any],
    cfg: core.Config,
    path_nodes: Sequence[str],
    chosen_bs: Dict[str, str],
) -> Dict[str, Any]:
    """Recompute a complete solution without calling core resource methods."""
    nodes: Dict[str, core.Node] = raw["nodes"]
    quality_deficit: Dict[Tuple[str, str], float] = raw["quality_deficit"]
    flight_cost_map: Dict[Tuple[str, str], float] = raw["flight_cost"]
    resources = {
        "quality_exposure": 0.0,
        "transition": 0.0,
        "service_deficit": 0.0,
    }
    association_feasible = True
    current_segment = 0.0
    max_segment = 0.0
    edges = core.ordered_edges_from_path(path_nodes)
    for i, j in edges:
        b = chosen_bs[i]
        bp = chosen_bs[j]
        if raw["cover"].get((i, b), 0) != 1 or raw["cover"].get((j, bp), 0) != 1:
            association_feasible = False
        cruise = nodes[i].kind == "grid" and nodes[j].kind == "grid"
        distance = (
            core.euclid_2d(nodes[i].x_m, nodes[i].y_m, nodes[j].x_m, nodes[j].y_m)
            if cruise
            else 0.0
        )
        quality = distance * quality_deficit[(j, bp)]
        transition = 1.0 if cruise and b != bp else 0.0
        deficit = distance if bp == "b0" else 0.0
        resources["quality_exposure"] += quality
        resources["transition"] += transition
        resources["service_deficit"] += deficit
        current_segment = current_segment + deficit if deficit > 0.0 else 0.0
        max_segment = max(max_segment, current_segment)
    return {
        "flight_cost": sum(flight_cost_map[e] for e in edges),
        "resources": resources,
        "max_contiguous_service_deficit_m": max_segment,
        "path_edges": edges,
        "association_feasible": association_feasible,
    }


class ExactEnumerationSolver:
    """Complete path-association enumeration with independent resource logic."""

    def __init__(
        self,
        raw: Dict[str, Any],
        cfg: core.Config,
        max_exact_paths: int = DEFAULT_MAX_EXACT_PATHS,
        max_association_states: int = DEFAULT_MAX_ASSOCIATION_STATES,
    ):
        self.raw = raw
        self.cfg = cfg
        self.nodes: Dict[str, core.Node] = raw["nodes"]
        self.edges: List[Tuple[str, str]] = raw["edges"]
        self.flight_cost: Dict[Tuple[str, str], float] = raw["flight_cost"]
        self.cover: Dict[Tuple[str, str], int] = raw["cover"]
        self.quality_deficit: Dict[Tuple[str, str], float] = raw["quality_deficit"]
        self.real_bs_ids = [bs.id for bs in raw["base_stations"]]
        self.max_exact_paths = int(max_exact_paths)
        self.max_association_states = int(max_association_states)

        self.out_arcs: Dict[str, List[Tuple[str, str]]] = {nid: [] for nid in self.nodes}
        for edge in self.edges:
            self.out_arcs[edge[0]].append(edge)

        self.paths_enumerated = 0
        self.association_states_visited = 0
        self.feasible_complete_solutions = 0
        self.pruned_by_budget = 0
        self.exact_complete = True
        self.stop_reason = "complete_enumeration"
        self.best_objective = float("inf")
        self.best_solution: Optional[Dict[str, Any]] = None
        self.optimal_route_signatures: set[str] = set()

    def _is_cruise(self, nid: str) -> bool:
        return self.nodes[nid].kind == "grid"

    def _distance(self, i: str, j: str) -> float:
        if not (self._is_cruise(i) and self._is_cruise(j)):
            return 0.0
        ni, nj = self.nodes[i], self.nodes[j]
        return core.euclid_2d(ni.x_m, ni.y_m, nj.x_m, nj.y_m)

    def _feasible_states(self, nid: str) -> List[str]:
        if not self._is_cruise(nid):
            return ["b0"]
        return [
            bs
            for bs in self.real_bs_ids + ["b0"]
            if self.cover[(nid, bs)] == 1
        ]

    def _transition_resources(
        self,
        i: str,
        j: str,
        b: str,
        bp: str,
    ) -> Dict[str, float]:
        distance = self._distance(i, j)
        quality = distance * self.quality_deficit[(j, bp)]
        transition = (
            1.0
            if self._is_cruise(i) and self._is_cruise(j) and b != bp
            else 0.0
        )
        deficit = distance if bp == "b0" else 0.0
        return {
            "quality_exposure": quality,
            "transition": transition,
            "service_deficit": deficit,
        }

    def _within_budgets(
        self,
        resources: Dict[str, float],
        max_segment: float,
    ) -> bool:
        checks = (
            resources["quality_exposure"]
            <= core.finite_budget(self.cfg.quality_exposure_budget)
            + core.budget_tol(core.finite_budget(self.cfg.quality_exposure_budget)),
            resources["transition"]
            <= core.finite_budget(self.cfg.transition_budget)
            + core.budget_tol(core.finite_budget(self.cfg.transition_budget)),
            resources["service_deficit"]
            <= core.finite_budget(self.cfg.service_deficit_budget)
            + core.budget_tol(core.finite_budget(self.cfg.service_deficit_budget)),
            max_segment
            <= core.finite_budget(self.cfg.max_contiguous_service_deficit_m)
            + core.budget_tol(
                core.finite_budget(self.cfg.max_contiguous_service_deficit_m)
            ),
        )
        return all(checks)

    def _enumerate_paths(self) -> Iterable[List[str]]:
        route = ["S"]

        def dfs(nid: str) -> Iterable[List[str]]:
            if not self.exact_complete:
                return
            if nid == "D":
                self.paths_enumerated += 1
                if self.paths_enumerated > self.max_exact_paths:
                    self.exact_complete = False
                    self.stop_reason = "path_enumeration_limit"
                    return
                yield list(route)
                return
            for _, nxt in self.out_arcs[nid]:
                route.append(nxt)
                yield from dfs(nxt)
                route.pop()
                if not self.exact_complete:
                    return

        yield from dfs("S")

    def _enumerate_associations(self, path_nodes: Sequence[str]) -> None:
        path_edges = core.ordered_edges_from_path(path_nodes)
        path_cost = sum(self.flight_cost[e] for e in path_edges)
        chosen = {"S": "b0"}
        resources = {
            "quality_exposure": 0.0,
            "transition": 0.0,
            "service_deficit": 0.0,
        }

        def recurse(
            position: int,
            previous_bs: str,
            current_segment: float,
            max_segment: float,
        ) -> None:
            if not self.exact_complete:
                return
            self.association_states_visited += 1
            if self.association_states_visited > self.max_association_states:
                self.exact_complete = False
                self.stop_reason = "association_enumeration_limit"
                return
            if position == len(path_nodes):
                self.feasible_complete_solutions += 1
                signature = core.route_signature(path_edges)
                if path_cost < self.best_objective - 1e-9:
                    self.best_objective = path_cost
                    self.optimal_route_signatures = {signature}
                    self.best_solution = {
                        "path_nodes": list(path_nodes),
                        "path_edges": path_edges,
                        "chosen_bs": dict(chosen),
                        "flight_cost": path_cost,
                        "resources": dict(resources),
                        "max_contiguous_service_deficit_m": max_segment,
                    }
                elif abs(path_cost - self.best_objective) <= 1e-9:
                    self.optimal_route_signatures.add(signature)
                return

            nid = path_nodes[position]
            prev_nid = path_nodes[position - 1]
            for state in self._feasible_states(nid):
                increment = self._transition_resources(
                    prev_nid,
                    nid,
                    previous_bs,
                    state,
                )
                next_resources = {
                    key: resources[key] + increment[key]
                    for key in resources
                }
                next_segment = (
                    current_segment + increment["service_deficit"]
                    if increment["service_deficit"] > 0.0
                    else 0.0
                )
                next_max = max(max_segment, next_segment)
                if not self._within_budgets(next_resources, next_max):
                    self.pruned_by_budget += 1
                    continue
                old_values = dict(resources)
                resources.update(next_resources)
                chosen[nid] = state
                recurse(position + 1, state, next_segment, next_max)
                chosen.pop(nid, None)
                resources.update(old_values)
                if not self.exact_complete:
                    return

        recurse(1, "b0", 0.0, 0.0)

    def solve(self) -> Dict[str, Any]:
        started = time.time()
        for path in self._enumerate_paths():
            self._enumerate_associations(path)
            if not self.exact_complete:
                break
        return {
            "method": "complete_exact_enumeration",
            "exact_complete": self.exact_complete,
            "stop_reason": self.stop_reason,
            "objective": None if math.isinf(self.best_objective) else self.best_objective,
            "optimal_route_signatures": sorted(self.optimal_route_signatures),
            "best_solution": self.best_solution,
            "paths_enumerated": self.paths_enumerated,
            "association_states_visited": self.association_states_visited,
            "feasible_complete_solutions": self.feasible_complete_solutions,
            "pruned_by_budget": self.pruned_by_budget,
            "runtime_sec": time.time() - started,
            "config": asdict(self.cfg),
        }


def default_exact_cases() -> List[Dict[str, Any]]:
    return [
        {
            "case_id": "E1_LINK_MARGIN_DEFICIT",
            "inner_layers": 3,
            "lane_count": 3,
            "grid_step_m": 500.0,
            "n_bs": 2,
            "threshold_dbm": -90.0,
            "margin_intercept_db": 4.3,
            "decay_m_per_db": 310.0,
            "quality_exposure_budget": 600.0,
            "transition_budget": 3.0,
            "service_deficit_budget": 0.0,
            "max_contiguous_service_deficit_m": 0.0,
        },
        {
            "case_id": "E2_STATE_CHANGE",
            "inner_layers": 3,
            "lane_count": 3,
            "grid_step_m": 500.0,
            "n_bs": 2,
            "threshold_dbm": -90.0,
            "margin_intercept_db": 5.0,
            "decay_m_per_db": 325.0,
            "allowed_bs_by_node": {
                "L1_Y0": ["BS1"],
                "L1_Y2": ["BS1"],
                "L2_Y0": ["BS1"],
                "L2_Y2": ["BS1"],
                "L3_Y0": ["BS1"],
                "L3_Y2": ["BS1"],
                "L1_Y1": ["BS1"],
                "L2_Y1": ["BS1", "BS2"],
                "L3_Y1": ["BS2"],
            },
            "quality_exposure_budget": 10_000.0,
            "transition_budget": 0.0,
            "service_deficit_budget": 0.0,
            "max_contiguous_service_deficit_m": 0.0,
        },
        {
            "case_id": "E3_TOTAL_OUTAGE_DISTANCE",
            "inner_layers": 3,
            "lane_count": 3,
            "grid_step_m": 500.0,
            "n_bs": 2,
            "threshold_dbm": -90.0,
            "margin_intercept_db": 5.0,
            "decay_m_per_db": 325.0,
            "allowed_bs_by_node": {
                "L2_Y0": [],
                "L2_Y1": [],
                "L2_Y2": [],
            },
            "forced_no_service_quality_deficit_db": 5.0,
            "quality_exposure_budget": 10_000.0,
            "transition_budget": 5.0,
            "service_deficit_budget": 500.0,
            "max_contiguous_service_deficit_m": 500.0,
        },
        {
            "case_id": "E4_CONTINUOUS_OUTAGE_DISTANCE",
            "inner_layers": 4,
            "lane_count": 3,
            "grid_step_m": 500.0,
            "n_bs": 2,
            "threshold_dbm": -90.0,
            "margin_intercept_db": 5.0,
            "decay_m_per_db": 325.0,
            "allowed_bs_by_node": {
                "L2_Y1": [],
                "L3_Y1": [],
            },
            "forced_no_service_quality_deficit_db": 5.0,
            "quality_exposure_budget": 10_000.0,
            "transition_budget": 5.0,
            "service_deficit_budget": 1_000.0,
            "max_contiguous_service_deficit_m": 500.0,
            "compare_without_continuous_outage_constraint": True,
        },
    ]


if __name__ == "__main__":
    for case in default_exact_cases():
        cfg = core.Config(
            corridor_length_m=(case["inner_layers"] + 1) * case["grid_step_m"],
            grid_step_m=case["grid_step_m"],
            corridor_half_width_m=case["grid_step_m"],
            n_bs=case["n_bs"],
            quality_exposure_budget=case["quality_exposure_budget"],
            transition_budget=case["transition_budget"],
            service_deficit_budget=case["service_deficit_budget"],
            max_contiguous_service_deficit_m=case[
                "max_contiguous_service_deficit_m"
            ],
        )
        raw = build_exact_validation_raw(case, cfg)
        result = ExactEnumerationSolver(raw, cfg).solve()
        print(
            case["case_id"],
            result["exact_complete"],
            result["objective"],
            result["paths_enumerated"],
            result["feasible_complete_solutions"],
        )
