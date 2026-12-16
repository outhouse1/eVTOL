#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Service-level-constrained LBBD for flying-car route and BS association.

The model minimizes a flight-operation cost proxy and treats communication
requirements as explicit service-level constraints:

* distance-integrated link-margin deficit;
* association-state transitions;
* total supplemental-cellular outage distance; and
* maximum continuous supplemental-cellular outage distance.

"""

from __future__ import annotations

import heapq
import json
import math
import random
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import gurobipy as gp
    from gurobipy import GRB
except Exception:  # pragma: no cover - permits parsing/testing without Gurobi
    gp = None  # type: ignore
    GRB = None  # type: ignore


# ---------------------------------------------------------------------------
# 1. Configuration and data structures
# ---------------------------------------------------------------------------

RESOURCE_NAMES: Tuple[str, ...] = (
    "quality_exposure",
    "transition",
    "service_deficit",
)

MODEL_VERSION = "SUPPLEMENTAL_CELLULAR_ROUTE_ASSOCIATION_V7"


@dataclass
class Config:
    # Spatial scenario
    corridor_length_m: float = 25_000.0
    cruise_altitude_m: float = 300.0
    grid_step_m: float = 250.0
    corridor_half_width_m: float = 2_000.0
    lateral_bs_spread_m: float = 1_500.0
    n_bs: int = 16
    bs_min_distance_m: float = 1_000.0
    bs_height_min_m: float = 15.0
    bs_height_max_m: float = 25.0
    random_seed: int = 20260324

    # Flight graph and cost proxy
    use_8_neighbors: bool = True
    start_end_connect_radius_steps: float = 1.5
    terminal_access_penalty: float = 35.0

    # Bidirectional supplemental cellular service map
    fc_hz: float = 3_410e6
    ptx_enb_dbm: float = 10.0
    ptx_uav_dbm: float = 6.0
    genb_dbi: float = 10.0
    guav_dbi: float = 2.0
    air_to_ground_calibration_db: Optional[float] = None
    link_offset_db: float = -10.0
    dl_rx_threshold_dbm: float = -90.0
    ul_rx_threshold_dbm: Optional[float] = None
    ul_additional_loss_db: float = 0.0
    require_bidirectional_link: bool = True
    link_margin_buffer_db: float = 3.0
    nominal_cruise_speed_mps: float = 50.0
    exclude_terminal_communication: bool = True
    allow_optional_service_suspension: bool = False

    # Explicit communication service-level budgets
    quality_exposure_budget: Optional[float] = None  # dB*m
    transition_budget: Optional[float] = None         # count
    service_deficit_budget: Optional[float] = None    # m
    max_contiguous_service_deficit_m: Optional[float] = None

    # LBBD controls
    max_lbbd_iters: int = 80
    repeated_path_patience: int = 30
    overall_time_limit_sec: Optional[float] = 300.0
    add_path_resource_cuts: bool = True
    add_joint_resource_prefix_cuts: bool = False
    add_contiguous_outage_segment_cuts: bool = True
    add_full_no_good_cuts: bool = True
    always_add_full_no_good_with_strong_cuts: bool = True
    max_contiguous_segment_cuts_per_iter: int = 6
    max_joint_prefix_cuts_per_iter: int = 6
    joint_label_cap: int = 2_000
    use_minimal_conflict_cuts: bool = False
    candidate_batch_size: int = 1
    candidate_pool_gap: float = 0.05
    use_single_tree_branch_and_check: bool = False
    master_use_mtz_cycle_elimination: bool = True
    return_partial_on_limit: bool = True

    # Gurobi controls
    master_time_limit_sec: int = 60
    mip_gap: float = 1e-6
    mip_gap_abs: float = 1e-5
    certification_relative_gap: float = 1e-6
    certification_absolute_gap: float = 1e-5
    output_flag: int = 0
    threads: int = 1
    gurobi_seed: int = 20260324

    def resolved_air_to_ground_calibration_db(self) -> float:
        if self.air_to_ground_calibration_db is not None:
            return float(self.air_to_ground_calibration_db)
        return float(self.link_offset_db)


@dataclass(frozen=True)
class Node:
    id: str
    x_m: float
    y_m: float
    z_m: float
    kind: str
    ix: Optional[int] = None
    iy: Optional[int] = None


@dataclass(frozen=True)
class BaseStation:
    id: str
    x_m: float
    y_m: float
    z_m: float


@dataclass
class ResourceLabel:
    bs: str
    quality_exposure: float
    transition: float
    service_deficit: float
    current_deficit_segment_m: float
    max_deficit_segment_m: float
    parent: Optional[int]


# ---------------------------------------------------------------------------
# 2. Generic helpers
# ---------------------------------------------------------------------------


def require_gurobi() -> None:
    if gp is None or GRB is None:
        raise RuntimeError(
            "gurobipy is required for LBBD/MILP solving. Install Gurobi and "
            "activate a valid license before running optimization modes."
        )


def euclid_2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def euclid_3d(
    x1: float,
    y1: float,
    z1: float,
    x2: float,
    y2: float,
    z2: float,
) -> float:
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)


def make_json_safe(obj: Any) -> Any:
    if is_dataclass(obj):
        return make_json_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(make_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def finite_budget(value: Optional[float]) -> float:
    return float("inf") if value is None else float(value)


def budget_tol(budget: float) -> float:
    if math.isinf(budget):
        return float("inf")
    return max(1e-9, 1e-10 * max(1.0, abs(budget)))


def budget_slack(value: float, budget: float) -> Optional[float]:
    return None if math.isinf(budget) else budget - value


def ordered_edges_from_path(path_nodes: Sequence[str]) -> List[Tuple[str, str]]:
    if len(path_nodes) < 2 or path_nodes[0] != "S" or path_nodes[-1] != "D":
        return []
    return list(zip(path_nodes[:-1], path_nodes[1:]))


def decode_path_from_edges(path_edges: Iterable[Tuple[str, str]]) -> List[str]:
    succ: Dict[str, str] = {}
    for i, j in path_edges:
        if i in succ and succ[i] != j:
            return []
        succ[i] = j
    if "S" not in succ:
        return []
    route = ["S"]
    seen = {"S"}
    current = "S"
    while current != "D":
        nxt = succ.get(current)
        if nxt is None or nxt in seen:
            return []
        route.append(nxt)
        seen.add(nxt)
        current = nxt
    return route


def route_signature(path_edges: Sequence[Tuple[str, str]]) -> str:
    return "|".join(f"{i}->{j}" for i, j in path_edges)


# ---------------------------------------------------------------------------
# 3. Scenario generation
# ---------------------------------------------------------------------------


class ScenarioBuilder:
    """Build a deterministic grid corridor and bidirectional service map."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = random.Random(cfg.random_seed)

    def build(self) -> Dict[str, Any]:
        nodes = self._build_nodes()
        base_stations = self._build_base_stations()
        edges, flight_cost = self._build_edges_and_cost(nodes)
        comm = self._build_communication_map(nodes, base_stations)
        return {
            "nodes": nodes,
            "base_stations": base_stations,
            "edges": edges,
            "flight_cost": flight_cost,
            **comm,
        }

    def _build_nodes(self) -> Dict[str, Node]:
        cfg = self.cfg
        nodes: Dict[str, Node] = {
            "S": Node("S", 0.0, 0.0, 0.0, "S"),
            "D": Node("D", cfg.corridor_length_m, 0.0, 0.0, "D"),
        }
        nx = int(math.floor(cfg.corridor_length_m / cfg.grid_step_m)) + 1
        ny = int(math.floor(2.0 * cfg.corridor_half_width_m / cfg.grid_step_m)) + 1
        y0 = -cfg.corridor_half_width_m
        for ix in range(nx):
            x = min(cfg.corridor_length_m, ix * cfg.grid_step_m)
            for iy in range(ny):
                y = y0 + iy * cfg.grid_step_m
                nid = f"G_{ix}_{iy}"
                nodes[nid] = Node(
                    nid,
                    x,
                    y,
                    cfg.cruise_altitude_m,
                    "grid",
                    ix,
                    iy,
                )
        return nodes

    def _build_base_stations(self) -> List[BaseStation]:
        cfg = self.cfg
        stations: List[BaseStation] = []
        attempts = 0
        while len(stations) < cfg.n_bs and attempts < 50_000:
            attempts += 1
            candidate = BaseStation(
                id=f"BS{len(stations) + 1}",
                x_m=self.rng.uniform(0.0, cfg.corridor_length_m),
                y_m=self.rng.uniform(-cfg.lateral_bs_spread_m, cfg.lateral_bs_spread_m),
                z_m=self.rng.uniform(cfg.bs_height_min_m, cfg.bs_height_max_m),
            )
            if all(
                euclid_2d(candidate.x_m, candidate.y_m, bs.x_m, bs.y_m)
                >= cfg.bs_min_distance_m
                for bs in stations
            ):
                stations.append(candidate)
        if len(stations) != cfg.n_bs:
            raise RuntimeError("Unable to generate the requested nested BS layout.")
        return stations

    def _build_edges_and_cost(
        self,
        nodes: Dict[str, Node],
    ) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], float]]:
        cfg = self.cfg
        grid = [n for n in nodes.values() if n.kind == "grid"]
        grid_map = {(n.ix, n.iy): n for n in grid}
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if cfg.use_8_neighbors:
            steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        edges: List[Tuple[str, str]] = []
        cost: Dict[Tuple[str, str], float] = {}
        for node in grid:
            for dx, dy in steps:
                nxt = grid_map.get((node.ix + dx, node.iy + dy))
                if nxt is None:
                    continue
                edge = (node.id, nxt.id)
                edges.append(edge)
                cost[edge] = euclid_3d(
                    node.x_m,
                    node.y_m,
                    node.z_m,
                    nxt.x_m,
                    nxt.y_m,
                    nxt.z_m,
                )

        radius = cfg.start_end_connect_radius_steps * cfg.grid_step_m
        start_candidates = [
            n for n in grid if euclid_2d(n.x_m, n.y_m, 0.0, 0.0) <= radius
        ]
        end_candidates = [
            n
            for n in grid
            if euclid_2d(
                n.x_m,
                n.y_m,
                cfg.corridor_length_m,
                0.0,
            )
            <= radius
        ]
        if not start_candidates or not end_candidates:
            raise RuntimeError("No start/end access nodes were generated.")

        s = nodes["S"]
        d = nodes["D"]
        for node in start_candidates:
            edge = ("S", node.id)
            edges.append(edge)
            cost[edge] = (
                euclid_3d(s.x_m, s.y_m, s.z_m, node.x_m, node.y_m, node.z_m)
                + cfg.terminal_access_penalty
            )
        for node in end_candidates:
            edge = (node.id, "D")
            edges.append(edge)
            cost[edge] = (
                euclid_3d(node.x_m, node.y_m, node.z_m, d.x_m, d.y_m, d.z_m)
                + cfg.terminal_access_penalty
            )
        return edges, cost

    def _build_communication_map(
        self,
        nodes: Dict[str, Node],
        stations: Sequence[BaseStation],
    ) -> Dict[str, Any]:
        cfg = self.cfg
        cover: Dict[Tuple[str, str], int] = {}
        dl_rx_power: Dict[Tuple[str, str], float] = {}
        ul_rx_power: Dict[Tuple[str, str], float] = {}
        dl_margin: Dict[Tuple[str, str], float] = {}
        ul_margin: Dict[Tuple[str, str], float] = {}
        joint_margin: Dict[Tuple[str, str], float] = {}
        quality_deficit: Dict[Tuple[str, str], float] = {}
        calibration_db = cfg.resolved_air_to_ground_calibration_db()

        ul_threshold = (
            cfg.ul_rx_threshold_dbm
            if cfg.ul_rx_threshold_dbm is not None
            else cfg.dl_rx_threshold_dbm - (cfg.ptx_enb_dbm - cfg.ptx_uav_dbm)
        )

        for node in nodes.values():
            for bs in stations:
                distance = max(
                    1.0,
                    euclid_3d(
                        node.x_m,
                        node.y_m,
                        node.z_m,
                        bs.x_m,
                        bs.y_m,
                        bs.z_m,
                    ),
                )
                path_loss = (
                    20.0 * math.log10(distance)
                    + 20.0 * math.log10(cfg.fc_hz)
                    - 147.55
                )
                dl = (
                    cfg.ptx_enb_dbm
                    + cfg.genb_dbi
                    - path_loss
                    + cfg.guav_dbi
                    + calibration_db
                )
                ul = (
                    cfg.ptx_uav_dbm
                    + cfg.guav_dbi
                    - path_loss
                    + cfg.genb_dbi
                    + calibration_db
                    - cfg.ul_additional_loss_db
                )
                dl_m = dl - cfg.dl_rx_threshold_dbm
                ul_m = ul - ul_threshold
                joint_m = min(dl_m, ul_m) if cfg.require_bidirectional_link else dl_m
                key = (node.id, bs.id)
                dl_rx_power[key] = dl
                ul_rx_power[key] = ul
                dl_margin[key] = dl_m
                ul_margin[key] = ul_m
                joint_margin[key] = joint_m
                cover[key] = int(joint_m >= 0.0)
                quality_deficit[key] = max(0.0, cfg.link_margin_buffer_db - joint_m)

        for node in nodes.values():
            key = (node.id, "b0")
            has_real_service = any(
                cover[(node.id, bs.id)] == 1 for bs in stations
            )
            cover[key] = int(
                node.kind != "grid"
                or not has_real_service
                or cfg.allow_optional_service_suspension
            )
            dl_rx_power[key] = -999.0
            ul_rx_power[key] = -999.0
            dl_margin[key] = -999.0
            ul_margin[key] = -999.0
            joint_margin[key] = -999.0
            best_real_margin = max(
                joint_margin[(node.id, bs.id)] for bs in stations
            )
            quality_deficit[key] = max(
                0.0,
                cfg.link_margin_buffer_db - best_real_margin,
            )

        return {
            "cover": cover,
            "dl_rx_power": dl_rx_power,
            "ul_rx_power": ul_rx_power,
            "dl_margin": dl_margin,
            "ul_margin": ul_margin,
            "joint_margin": joint_margin,
            "quality_deficit": quality_deficit,
        }


# ---------------------------------------------------------------------------
# 4. Indexed scenario and resource logic
# ---------------------------------------------------------------------------


class IndexedScenario:
    def __init__(self, raw: Dict[str, Any], cfg: Config):
        self.cfg = cfg
        self.raw = raw
        self.nodes: Dict[str, Node] = raw["nodes"]
        self.base_stations: List[BaseStation] = list(raw["base_stations"])
        self.edges: List[Tuple[str, str]] = list(raw["edges"])
        self.flight_cost: Dict[Tuple[str, str], float] = raw["flight_cost"]
        self.cover: Dict[Tuple[str, str], int] = raw["cover"]
        self.dl_rx_power: Dict[Tuple[str, str], float] = raw["dl_rx_power"]
        self.ul_rx_power: Dict[Tuple[str, str], float] = raw["ul_rx_power"]
        self.dl_margin: Dict[Tuple[str, str], float] = raw["dl_margin"]
        self.ul_margin: Dict[Tuple[str, str], float] = raw["ul_margin"]
        self.joint_margin: Dict[Tuple[str, str], float] = raw["joint_margin"]
        self.quality_deficit: Dict[Tuple[str, str], float] = raw["quality_deficit"]

        self.real_bs_ids = [bs.id for bs in self.base_stations]
        self.bs_ids = self.real_bs_ids + ["b0"]
        self.node_ids = list(self.nodes)
        self.grid_node_ids = [nid for nid, node in self.nodes.items() if node.kind == "grid"]
        self.out_arcs: Dict[str, List[Tuple[str, str]]] = {nid: [] for nid in self.node_ids}
        self.in_arcs: Dict[str, List[Tuple[str, str]]] = {nid: [] for nid in self.node_ids}
        for edge in self.edges:
            self.out_arcs[edge[0]].append(edge)
            self.in_arcs[edge[1]].append(edge)

    def is_cruise_node(self, nid: str) -> bool:
        return self.nodes[nid].kind == "grid"

    def feasible_states(self, nid: str) -> List[str]:
        # Fix terminal states to b0 to remove equivalent communication states.
        if self.cfg.exclude_terminal_communication and not self.is_cruise_node(nid):
            return ["b0"]
        real_states = [
            bs for bs in self.real_bs_ids if self.cover[(nid, bs)] == 1
        ]
        if real_states and not self.cfg.allow_optional_service_suspension:
            return real_states
        states = list(real_states)
        if self.cover[(nid, "b0")] == 1:
            states.append("b0")
        if not states:
            raise RuntimeError(f"Node {nid} has no feasible service state.")
        return states

    def cruise_edge_distance_m(self, i: str, j: str) -> float:
        if not (self.is_cruise_node(i) and self.is_cruise_node(j)):
            return 0.0
        ni, nj = self.nodes[i], self.nodes[j]
        return euclid_2d(ni.x_m, ni.y_m, nj.x_m, nj.y_m)

    def cruise_path_distance_m(self, path_edges: Sequence[Tuple[str, str]]) -> float:
        return sum(self.cruise_edge_distance_m(i, j) for i, j in path_edges)

    def transition_increment(self, i: str, j: str, b: str, bp: str) -> float:
        if self.cfg.exclude_terminal_communication and not (
            self.is_cruise_node(i) and self.is_cruise_node(j)
        ):
            return 0.0
        return 1.0 if b != bp else 0.0

    def quality_exposure_increment(self, i: str, j: str, arrival_bs: str) -> float:
        return (
            self.cruise_edge_distance_m(i, j)
            * self.quality_deficit[(j, arrival_bs)]
        )

    def service_deficit_increment(self, i: str, j: str, arrival_bs: str) -> float:
        return self.cruise_edge_distance_m(i, j) if arrival_bs == "b0" else 0.0

    def resource_increment(
        self,
        i: str,
        j: str,
        b: str,
        bp: str,
    ) -> Dict[str, float]:
        return {
            "quality_exposure": self.quality_exposure_increment(i, j, bp),
            "transition": self.transition_increment(i, j, b, bp),
            "service_deficit": self.service_deficit_increment(i, j, bp),
        }

    def budget(self, resource: str) -> float:
        mapping = {
            "quality_exposure": self.cfg.quality_exposure_budget,
            "transition": self.cfg.transition_budget,
            "service_deficit": self.cfg.service_deficit_budget,
        }
        if resource not in mapping:
            raise ValueError(resource)
        return finite_budget(mapping[resource])

    def count_transition_types(
        self,
        path_nodes: Sequence[str],
        chosen_bs: Dict[str, str],
    ) -> Dict[str, int]:
        real_handovers = 0
        entry_exit = 0
        for i, j in zip(path_nodes[:-1], path_nodes[1:]):
            if not (self.is_cruise_node(i) and self.is_cruise_node(j)):
                continue
            b, bp = chosen_bs[i], chosen_bs[j]
            if b == bp:
                continue
            if b != "b0" and bp != "b0":
                real_handovers += 1
            else:
                entry_exit += 1
        return {
            "real_bs_handovers": real_handovers,
            "service_entry_exit_events": entry_exit,
        }

    def communication_coverage_statistics(self) -> Dict[str, float]:
        cruise = self.grid_node_ids
        real_pairs = len(cruise) * len(self.real_bs_ids)
        candidate_counts = [
            sum(self.cover[(nid, bs)] for bs in self.real_bs_ids)
            for nid in cruise
        ]
        available = sum(candidate_counts)
        covered_nodes = sum(count >= 1 for count in candidate_counts)
        overlap_nodes = sum(count >= 2 for count in candidate_counts)
        no_service_nodes = len(cruise) - covered_nodes
        return {
            "cruise_nodes": len(cruise),
            "real_node_bs_pairs": real_pairs,
            "qualified_node_bs_pairs": available,
            "qualified_pair_share_pct": 100.0 * available / max(1, real_pairs),
            "nodes_with_real_service": covered_nodes,
            "nodes_without_real_service": no_service_nodes,
            "covered_cruise_node_share_pct": (
                100.0 * covered_nodes / max(1, len(cruise))
            ),
            "overlap_cruise_nodes": overlap_nodes,
            "overlap_cruise_node_share_pct": (
                100.0 * overlap_nodes / max(1, len(cruise))
            ),
            "overlap_share_among_covered_pct": (
                100.0 * overlap_nodes / max(1, covered_nodes)
            ),
            "mean_qualified_bs_per_cruise_node": (
                available / max(1, len(cruise))
            ),
            "mean_qualified_bs_per_covered_node": (
                available / max(1, covered_nodes)
            ),
            "max_qualified_bs_per_cruise_node": max(candidate_counts, default=0),
        }

    def route_communication_statistics(
        self,
        path_nodes: Sequence[str],
        chosen_bs: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        cruise = [nid for nid in path_nodes if self.is_cruise_node(nid)]
        candidate_counts = [
            sum(self.cover[(nid, bs)] for bs in self.real_bs_ids)
            for nid in cruise
        ]
        covered_nodes = sum(count >= 1 for count in candidate_counts)
        overlap_nodes = sum(count >= 2 for count in candidate_counts)
        forced_no_service_nodes = sum(count == 0 for count in candidate_counts)
        selected_no_service_nodes = (
            sum(chosen_bs.get(nid) == "b0" for nid in cruise)
            if chosen_bs is not None
            else forced_no_service_nodes
        )
        return {
            "route_cruise_nodes": len(cruise),
            "route_nodes_with_real_service": covered_nodes,
            "route_covered_node_share_pct": (
                100.0 * covered_nodes / max(1, len(cruise))
            ),
            "route_overlap_nodes": overlap_nodes,
            "route_overlap_node_share_pct": (
                100.0 * overlap_nodes / max(1, len(cruise))
            ),
            "route_overlap_share_among_covered_pct": (
                100.0 * overlap_nodes / max(1, covered_nodes)
            ),
            "route_forced_no_service_nodes": forced_no_service_nodes,
            "route_forced_no_service_node_share_pct": (
                100.0 * forced_no_service_nodes / max(1, len(cruise))
            ),
            "route_selected_no_service_nodes": selected_no_service_nodes,
            "route_selected_no_service_node_share_pct": (
                100.0 * selected_no_service_nodes / max(1, len(cruise))
            ),
            "route_mean_qualified_bs_per_covered_node": (
                sum(candidate_counts) / max(1, covered_nodes)
            ),
        }


# ---------------------------------------------------------------------------
# 5. Pure flight-cost shortest path (case baseline)
# ---------------------------------------------------------------------------


def shortest_flight_path(scen: IndexedScenario) -> Dict[str, Any]:
    dist = {nid: float("inf") for nid in scen.node_ids}
    parent: Dict[str, Optional[str]] = {"S": None}
    dist["S"] = 0.0
    heap: List[Tuple[float, str]] = [(0.0, "S")]
    while heap:
        value, nid = heapq.heappop(heap)
        if value > dist[nid] + 1e-12:
            continue
        if nid == "D":
            break
        for edge in scen.out_arcs[nid]:
            _, nxt = edge
            candidate = value + scen.flight_cost[edge]
            if candidate + 1e-12 < dist[nxt]:
                dist[nxt] = candidate
                parent[nxt] = nid
                heapq.heappush(heap, (candidate, nxt))
    if math.isinf(dist["D"]):
        raise RuntimeError("The spatial flight graph contains no S-D path.")
    rev = ["D"]
    current = "D"
    while current != "S":
        prev = parent.get(current)
        if prev is None:
            raise RuntimeError("Failed to reconstruct the shortest path.")
        rev.append(prev)
        current = prev
    path_nodes = list(reversed(rev))
    return {
        "path_nodes": path_nodes,
        "path_edges": ordered_edges_from_path(path_nodes),
        "flight_cost": dist["D"],
    }


# ---------------------------------------------------------------------------
# 6. Fixed-route nondominated-label association subproblem
# ---------------------------------------------------------------------------


class FixedRouteAssociationDP:
    """Exact fixed-route service-state association by nondominated labels."""

    def __init__(
        self,
        scen: IndexedScenario,
        path_nodes: Sequence[str],
        enforce_budgets: bool = True,
    ):
        self.scen = scen
        self.cfg = scen.cfg
        self.path_nodes = list(path_nodes)
        self.path_edges = ordered_edges_from_path(self.path_nodes)
        self.enforce_budgets = enforce_budgets
        self.budgets = {resource: scen.budget(resource) for resource in RESOURCE_NAMES}
        self.max_contiguous_budget = finite_budget(
            self.cfg.max_contiguous_service_deficit_m
        )
        self.labels_generated = 0
        self.labels_pruned_by_budget = 0
        self.labels_pruned_by_dominance = 0
        self.duplicate_labels_removed = 0
        self.peak_labels_per_layer = 0

    def _within_budget(self, label: ResourceLabel) -> bool:
        if not self.enforce_budgets:
            return True
        return (
            label.quality_exposure
            <= self.budgets["quality_exposure"]
            + budget_tol(self.budgets["quality_exposure"])
            and label.transition
            <= self.budgets["transition"] + budget_tol(self.budgets["transition"])
            and label.service_deficit
            <= self.budgets["service_deficit"]
            + budget_tol(self.budgets["service_deficit"])
            and label.max_deficit_segment_m
            <= self.max_contiguous_budget + budget_tol(self.max_contiguous_budget)
        )

    @staticmethod
    def dominates(a: ResourceLabel, b: ResourceLabel) -> bool:
        weak = (
            a.quality_exposure <= b.quality_exposure + 1e-12
            and a.transition <= b.transition + 1e-12
            and a.service_deficit <= b.service_deficit + 1e-12
            and a.current_deficit_segment_m <= b.current_deficit_segment_m + 1e-12
            and a.max_deficit_segment_m <= b.max_deficit_segment_m + 1e-12
        )
        strict = (
            a.quality_exposure < b.quality_exposure - 1e-12
            or a.transition < b.transition - 1e-12
            or a.service_deficit < b.service_deficit - 1e-12
            or a.current_deficit_segment_m < b.current_deficit_segment_m - 1e-12
            or a.max_deficit_segment_m < b.max_deficit_segment_m - 1e-12
        )
        return weak and strict

    @staticmethod
    def same_resources(a: ResourceLabel, b: ResourceLabel) -> bool:
        return (
            abs(a.quality_exposure - b.quality_exposure) <= 1e-12
            and abs(a.transition - b.transition) <= 1e-12
            and abs(a.service_deficit - b.service_deficit) <= 1e-12
            and abs(a.current_deficit_segment_m - b.current_deficit_segment_m) <= 1e-12
            and abs(a.max_deficit_segment_m - b.max_deficit_segment_m) <= 1e-12
        )

    def _prune(self, labels: Sequence[ResourceLabel]) -> List[ResourceLabel]:
        by_bs: Dict[str, List[ResourceLabel]] = {}
        for label in labels:
            if not self._within_budget(label):
                self.labels_pruned_by_budget += 1
                continue
            bucket = by_bs.setdefault(label.bs, [])
            if any(self.same_resources(old, label) for old in bucket):
                self.duplicate_labels_removed += 1
                continue
            if any(self.dominates(old, label) for old in bucket):
                self.labels_pruned_by_dominance += 1
                continue
            retained = [old for old in bucket if not self.dominates(label, old)]
            self.labels_pruned_by_dominance += len(bucket) - len(retained)
            bucket[:] = retained
            bucket.append(label)
        pruned = [label for bucket in by_bs.values() for label in bucket]
        self.peak_labels_per_layer = max(self.peak_labels_per_layer, len(pruned))
        return pruned

    def _min_single_resource(self, resource: str) -> float:
        states = self.scen.feasible_states(self.path_nodes[0])
        dp_prev = {state: 0.0 for state in states}
        for i, j in zip(self.path_nodes[:-1], self.path_nodes[1:]):
            dp_cur: Dict[str, float] = {}
            for bp in self.scen.feasible_states(j):
                best = float("inf")
                for b, prev in dp_prev.items():
                    increment = self.scen.resource_increment(i, j, b, bp)[resource]
                    best = min(best, prev + increment)
                if not math.isinf(best):
                    dp_cur[bp] = best
            dp_prev = dp_cur
            if not dp_prev:
                return float("inf")
        return min(dp_prev.values()) if dp_prev else float("inf")

    @staticmethod
    def _selection_key(label: ResourceLabel) -> Tuple[float, ...]:
        # Reporting tie-break: continuity first, then stability and margin quality.
        return (
            label.service_deficit,
            label.max_deficit_segment_m,
            label.transition,
            label.quality_exposure,
        )

    def solve(self) -> Dict[str, Any]:
        if not self.path_nodes or self.path_nodes[0] != "S" or self.path_nodes[-1] != "D":
            raise RuntimeError("Fixed-route DP received an invalid S-D path.")

        self.labels_generated = 0
        self.labels_pruned_by_budget = 0
        self.labels_pruned_by_dominance = 0
        self.duplicate_labels_removed = 0
        self.peak_labels_per_layer = 0
        layers: List[List[ResourceLabel]] = [[
            ResourceLabel(
                bs=state,
                quality_exposure=0.0,
                transition=0.0,
                service_deficit=0.0,
                current_deficit_segment_m=0.0,
                max_deficit_segment_m=0.0,
                parent=None,
            )
            for state in self.scen.feasible_states(self.path_nodes[0])
        ]]
        self.labels_generated += len(layers[0])
        layers[0] = self._prune(layers[0])

        for t, j in enumerate(self.path_nodes[1:], start=1):
            i = self.path_nodes[t - 1]
            candidates: List[ResourceLabel] = []
            for parent_idx, previous in enumerate(layers[-1]):
                for bp in self.scen.feasible_states(j):
                    inc = self.scen.resource_increment(i, j, previous.bs, bp)
                    deficit_inc = inc["service_deficit"]
                    current_segment = (
                        previous.current_deficit_segment_m + deficit_inc
                        if deficit_inc > 0.0
                        else 0.0
                    )
                    candidates.append(ResourceLabel(
                        bs=bp,
                        quality_exposure=(
                            previous.quality_exposure + inc["quality_exposure"]
                        ),
                        transition=previous.transition + inc["transition"],
                        service_deficit=(
                            previous.service_deficit + inc["service_deficit"]
                        ),
                        current_deficit_segment_m=current_segment,
                        max_deficit_segment_m=max(
                            previous.max_deficit_segment_m,
                            current_segment,
                        ),
                        parent=parent_idx,
                    ))
            self.labels_generated += len(candidates)
            layers.append(self._prune(candidates))
            if not layers[-1]:
                break

        minimums = {
            resource: self._min_single_resource(resource)
            for resource in RESOURCE_NAMES
        }
        complete = len(layers) == len(self.path_nodes) and bool(layers[-1])
        if not complete:
            return {
                "feasible": False,
                "min_resources": minimums,
                "label_count": sum(len(layer) for layer in layers),
                "prefix_layers": layers,
                "failed_prefix_len": len(layers) - 1,
                "labels_generated": self.labels_generated,
                "labels_pruned_by_budget": self.labels_pruned_by_budget,
                "labels_pruned_by_dominance": self.labels_pruned_by_dominance,
                "duplicate_labels_removed": self.duplicate_labels_removed,
                "peak_labels_per_layer": self.peak_labels_per_layer,
            }

        best_idx, best = min(
            enumerate(layers[-1]),
            key=lambda item: self._selection_key(item[1]),
        )
        states: List[Tuple[str, str]] = []
        current_idx = best_idx
        for t in range(len(self.path_nodes) - 1, -1, -1):
            label = layers[t][current_idx]
            states.append((self.path_nodes[t], label.bs))
            current_idx = label.parent if label.parent is not None else -1
        states.reverse()
        chosen_bs = dict(states)

        resources = {
            "quality_exposure": best.quality_exposure,
            "transition": best.transition,
            "service_deficit": best.service_deficit,
        }
        path_distance = self.scen.cruise_path_distance_m(self.path_edges)
        transition_types = self.scen.count_transition_types(self.path_nodes, chosen_bs)
        return {
            "feasible": True,
            "chosen_bs": chosen_bs,
            "resources": resources,
            "slack": {
                resource: budget_slack(resources[resource], self.budgets[resource])
                for resource in RESOURCE_NAMES
            },
            "max_contiguous_service_deficit_m": best.max_deficit_segment_m,
            "current_service_deficit_segment_m": best.current_deficit_segment_m,
            "service_deficit_share_pct": (
                100.0 * resources["service_deficit"] / path_distance
                if path_distance > 0.0
                else 0.0
            ),
            "service_deficit_time_s": (
                resources["service_deficit"] / self.cfg.nominal_cruise_speed_mps
            ),
            "max_contiguous_service_deficit_time_s": (
                best.max_deficit_segment_m / self.cfg.nominal_cruise_speed_mps
            ),
            "cruise_distance_m": path_distance,
            "min_resources": minimums,
            "label_count": sum(len(layer) for layer in layers),
            "labels_generated": self.labels_generated,
            "labels_pruned_by_budget": self.labels_pruned_by_budget,
            "labels_pruned_by_dominance": self.labels_pruned_by_dominance,
            "duplicate_labels_removed": self.duplicate_labels_removed,
            "peak_labels_per_layer": self.peak_labels_per_layer,
            "prefix_layers": layers,
            **transition_types,
        }


# ---------------------------------------------------------------------------
# 7. Resource lower bounds for the master problem
# ---------------------------------------------------------------------------


class ResourceLowerBoundOracle:
    def __init__(self, scen: IndexedScenario):
        self.scen = scen
        self.edge_lb: Dict[str, Dict[Tuple[str, str], float]] = {
            resource: {} for resource in RESOURCE_NAMES
        }
        self.prefix_lb: Dict[str, Dict[str, float]] = {}
        self.suffix_lb: Dict[str, Dict[str, float]] = {}
        self._precompute()

    def _precompute(self) -> None:
        for resource in RESOURCE_NAMES:
            for edge in self.scen.edges:
                i, j = edge
                best = float("inf")
                for b in self.scen.feasible_states(i):
                    for bp in self.scen.feasible_states(j):
                        best = min(
                            best,
                            self.scen.resource_increment(i, j, b, bp)[resource],
                        )
                self.edge_lb[resource][edge] = best
            self.prefix_lb[resource] = self._shortest_resource_dist("S", resource, reverse=False)
            self.suffix_lb[resource] = self._shortest_resource_dist("D", resource, reverse=True)

    def _shortest_resource_dist(
        self,
        source: str,
        resource: str,
        reverse: bool,
    ) -> Dict[str, float]:
        dist = {nid: float("inf") for nid in self.scen.node_ids}
        dist[source] = 0.0
        heap: List[Tuple[float, str]] = [(0.0, source)]
        while heap:
            value, nid = heapq.heappop(heap)
            if value > dist[nid] + 1e-12:
                continue
            arcs = self.scen.in_arcs[nid] if reverse else self.scen.out_arcs[nid]
            for edge in arcs:
                i, j = edge
                nxt = i if reverse else j
                candidate = value + self.edge_lb[resource][edge]
                if candidate + 1e-12 < dist[nxt]:
                    dist[nxt] = candidate
                    heapq.heappush(heap, (candidate, nxt))
        return dist

    def path_lower_bound(
        self,
        path_edges: Sequence[Tuple[str, str]],
        resource: str,
    ) -> float:
        return sum(self.edge_lb[resource][edge] for edge in path_edges)


# ---------------------------------------------------------------------------
# 8. Master problem and cuts
# ---------------------------------------------------------------------------


class ServiceLevelMasterProblem:
    def __init__(self, scen: IndexedScenario, oracle: ResourceLowerBoundOracle):
        require_gurobi()
        self.scen = scen
        self.cfg = scen.cfg
        self.oracle = oracle
        self.model = gp.Model("service_level_route_master")
        self.x: Dict[Tuple[str, str], Any] = {}
        self.v: Dict[str, Any] = {}
        self.u: Dict[str, Any] = {}
        self.eta: Dict[str, Any] = {}
        self.added_path_resource_cuts: set = set()
        self.added_joint_prefix_cuts: set = set()
        self.added_contiguous_segment_cuts: set = set()
        self.added_no_good_cuts: set = set()
        self.last_solve_status: Optional[int] = None
        self.last_solve_sol_count: int = 0
        self._build()

    def _build(self) -> None:
        m = self.model
        cfg = self.cfg
        scen = self.scen
        m.Params.OutputFlag = cfg.output_flag
        m.Params.TimeLimit = cfg.master_time_limit_sec
        m.Params.MIPGap = cfg.mip_gap
        m.Params.MIPGapAbs = cfg.mip_gap_abs
        m.Params.Seed = cfg.gurobi_seed
        if cfg.threads > 0:
            m.Params.Threads = cfg.threads

        self.x = m.addVars(scen.edges, vtype=GRB.BINARY, name="x")
        self.v = m.addVars(scen.node_ids, vtype=GRB.BINARY, name="v")
        self.eta = {
            resource: m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"eta_{resource}")
            for resource in RESOURCE_NAMES
        }
        m.setObjective(
            gp.quicksum(scen.flight_cost[edge] * self.x[edge] for edge in scen.edges),
            GRB.MINIMIZE,
        )

        for nid in scen.node_ids:
            outgoing = gp.quicksum(self.x[edge] for edge in scen.out_arcs[nid])
            incoming = gp.quicksum(self.x[edge] for edge in scen.in_arcs[nid])
            if nid == "S":
                m.addConstr(outgoing - incoming == 1, name="flow_S")
            elif nid == "D":
                m.addConstr(outgoing - incoming == -1, name="flow_D")
            else:
                m.addConstr(outgoing - incoming == 0, name=f"flow_{nid}")

        for nid in scen.node_ids:
            if nid == "D":
                m.addConstr(self.v[nid] == 1, name="visit_D")
            else:
                m.addConstr(
                    self.v[nid]
                    == gp.quicksum(self.x[edge] for edge in scen.out_arcs[nid]),
                    name=f"visit_{nid}",
                )
        m.addConstr(self.v["S"] == 1, name="visit_S")
        m.addConstr(
            gp.quicksum(self.x[edge] for edge in scen.in_arcs["S"]) == 0,
            name="no_in_S",
        )
        m.addConstr(
            gp.quicksum(self.x[edge] for edge in scen.out_arcs["D"]) == 0,
            name="no_out_D",
        )

        if cfg.master_use_mtz_cycle_elimination:
            n = len(scen.grid_node_ids) + 2
            mtz_nodes = [nid for nid in scen.node_ids if nid != "S"]
            self.u = m.addVars(
                mtz_nodes,
                lb=0.0,
                ub=float(n),
                vtype=GRB.CONTINUOUS,
                name="u",
            )
            big_m = float(n)
            for i, j in scen.edges:
                if j == "S" or i == "D":
                    continue
                if i == "S":
                    m.addConstr(
                        self.u[j] >= self.x[(i, j)],
                        name=f"mtz_start_{j}",
                    )
                else:
                    m.addConstr(
                        self.u[j]
                        >= self.u[i] + 1 - big_m * (1 - self.x[(i, j)]),
                        name=f"mtz_{i}_{j}",
                    )
            for nid in mtz_nodes:
                m.addConstr(
                    self.u[nid] <= big_m * self.v[nid],
                    name=f"u_ub_{nid}",
                )
                m.addConstr(
                    self.u[nid] >= self.v[nid],
                    name=f"u_lb_{nid}",
                )

        for resource in RESOURCE_NAMES:
            lower_bound_expr = gp.quicksum(
                self.oracle.edge_lb[resource][edge] * self.x[edge]
                for edge in scen.edges
            )
            m.addConstr(
                self.eta[resource] >= lower_bound_expr,
                name=f"global_lb_{resource}",
            )
            budget = scen.budget(resource)
            if not math.isinf(budget):
                m.addConstr(
                    self.eta[resource] <= budget,
                    name=f"budget_{resource}",
                )
        m.update()

    def _extract(
        self,
        solution_number: int = 0,
        primary: bool = True,
    ) -> Dict[str, Any]:
        if solution_number > 0:
            self.model.Params.SolutionNumber = solution_number
        value = (
            (lambda variable: variable.X)
            if solution_number == 0
            else (lambda variable: variable.Xn)
        )
        x_values = {edge: value(self.x[edge]) for edge in self.scen.edges}
        objective = (
            float(self.model.ObjVal)
            if solution_number == 0
            else float(self.model.PoolObjVal)
        )
        eta_values = {
            resource: value(self.eta[resource]) for resource in RESOURCE_NAMES
        }
        raw_edges = [edge for edge, value in x_values.items() if value > 0.5]
        path_nodes = decode_path_from_edges(raw_edges)
        path_edges = ordered_edges_from_path(path_nodes)
        return {
            "status": int(self.model.Status),
            "master_certified": bool(
                primary and int(self.model.Status) == int(GRB.OPTIMAL)
            ),
            "objective": objective,
            "objective_bound": float(self.model.ObjBound),
            "mip_gap": float(self.model.MIPGap) if self.model.SolCount > 0 else None,
            "mip_gap_abs": (
                max(0.0, float(self.model.ObjVal) - float(self.model.ObjBound))
                if self.model.SolCount > 0
                else None
            ),
            "path_nodes": path_nodes,
            "path_edges": path_edges,
            "flight_cost": sum(self.scen.flight_cost[e] for e in path_edges),
            "eta": eta_values,
            "resource_lbs": {
                resource: self.oracle.path_lower_bound(path_edges, resource)
                for resource in RESOURCE_NAMES
            },
            "solution_pool_rank": int(solution_number),
        }

    def solve_candidate(self) -> Optional[Dict[str, Any]]:
        candidates = self.solve_candidates(1)
        return candidates[0] if candidates else None

    def solve_candidates(self, batch_size: int) -> List[Dict[str, Any]]:
        batch_size = max(1, int(batch_size))
        self.model.Params.PoolSolutions = batch_size
        # Retain additional incumbents found during the ordinary solve without
        # spending extra time on a dedicated solution-pool search.  The pool
        # is a batching opportunity, not a second optimization objective.
        self.model.Params.PoolSearchMode = 0
        self.model.Params.PoolGap = max(0.0, float(self.cfg.candidate_pool_gap))
        self.model.optimize()
        status = self.model.Status
        self.last_solve_status = int(status)
        self.last_solve_sol_count = int(self.model.SolCount)
        if status == GRB.INFEASIBLE:
            return []
        if status not in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL):
            raise RuntimeError(f"Master problem failed with Gurobi status {status}.")
        if self.model.SolCount <= 0:
            return []
        candidates: List[Dict[str, Any]] = []
        seen_paths: set[Tuple[Tuple[str, str], ...]] = set()
        for solution_number in range(min(batch_size, int(self.model.SolCount))):
            candidate = self._extract(
                solution_number=solution_number,
                primary=(solution_number == 0),
            )
            signature = tuple(candidate["path_edges"])
            if signature in seen_paths:
                continue
            seen_paths.add(signature)
            candidates.append(candidate)
        self.model.Params.SolutionNumber = 0
        return candidates

    def add_path_resource_cut(
        self,
        resource: str,
        path_edges: Sequence[Tuple[str, str]],
        minimum_value: float,
        iteration: int,
    ) -> int:
        clean = tuple(path_edges)
        if not clean or math.isinf(minimum_value):
            return 0
        key = (resource, clean, round(float(minimum_value), 9))
        if key in self.added_path_resource_cuts:
            return 0
        self.model.addConstr(
            self.eta[resource]
            >= minimum_value
            * (gp.quicksum(self.x[e] for e in clean) - len(clean) + 1),
            name=f"path_resource_{resource}_{iteration}_{len(self.added_path_resource_cuts)}",
        )
        self.added_path_resource_cuts.add(key)
        self.model.update()
        return 1

    def _add_edge_exclusion_cut(
        self,
        edges: Sequence[Tuple[str, str]],
        registry: set,
        name: str,
    ) -> int:
        clean = tuple(edges)
        if not clean or clean in registry:
            return 0
        self.model.addConstr(
            gp.quicksum(self.x[e] for e in clean) <= len(clean) - 1,
            name=name,
        )
        registry.add(clean)
        self.model.update()
        return 1

    def add_joint_prefix_cut(
        self,
        edges: Sequence[Tuple[str, str]],
        iteration: int,
        tag: int,
    ) -> int:
        return self._add_edge_exclusion_cut(
            edges,
            self.added_joint_prefix_cuts,
            f"joint_prefix_{iteration}_{tag}",
        )

    def add_contiguous_segment_cut(
        self,
        edges: Sequence[Tuple[str, str]],
        iteration: int,
        tag: int,
    ) -> int:
        return self._add_edge_exclusion_cut(
            edges,
            self.added_contiguous_segment_cuts,
            f"contiguous_outage_segment_{iteration}_{tag}",
        )

    def add_no_good_cut(
        self,
        path_edges: Sequence[Tuple[str, str]],
        iteration: int,
    ) -> int:
        return self._add_edge_exclusion_cut(
            path_edges,
            self.added_no_good_cuts,
            f"full_no_good_{iteration}_{len(self.added_no_good_cuts)}",
        )


# ---------------------------------------------------------------------------
# 9. Resource-constrained LBBD
# ---------------------------------------------------------------------------


class ServiceLevelLBBDSolver:
    def __init__(self, scen: IndexedScenario):
        require_gurobi()
        self.scen = scen
        self.cfg = scen.cfg
        self.oracle = ResourceLowerBoundOracle(scen)
        self.master = ServiceLevelMasterProblem(scen, self.oracle)
        self.history: List[Dict[str, Any]] = []
        self.best_incumbent: Optional[Dict[str, Any]] = None
        self.seen_paths: Dict[Tuple[Tuple[str, str], ...], int] = {}
        self.unique_routes_evaluated: set[Tuple[Tuple[str, str], ...]] = set()
        self.total_subproblem_calls = 0
        self.duplicate_route_evaluations = 0
        self.total_master_runtime_sec = 0.0
        self.total_subproblem_runtime_sec = 0.0
        self.total_cut_generation_runtime_sec = 0.0
        self.joint_prefix_candidates_found = 0
        self.joint_prefix_candidates_added = 0
        self.joint_prefix_cut_limit_hit = 0
        self.joint_prefix_layers_skipped_by_label_cap = 0
        self.contiguous_segment_candidates_found = 0
        self.contiguous_segment_candidates_added = 0
        self.contiguous_segment_cut_limit_hit = 0
        self.batch_candidates_returned = 0
        self.batch_candidates_evaluated = 0
        self.batch_feasible_candidates = 0

    @staticmethod
    def _empty_cut_counts() -> Dict[str, int]:
        return {
            "path_resource": 0,
            "joint_prefix": 0,
            "contiguous_segment": 0,
            "full_no_good": 0,
        }

    @staticmethod
    def _label_values(label: ResourceLabel) -> Dict[str, float]:
        return {
            "quality_exposure": label.quality_exposure,
            "transition": label.transition,
            "service_deficit": label.service_deficit,
        }

    def _violation(self, values: Dict[str, float]) -> float:
        violations = []
        for resource in RESOURCE_NAMES:
            budget = self.scen.budget(resource)
            if math.isinf(budget):
                continue
            violations.append(values[resource] - budget - budget_tol(budget))
        return max(violations) if violations else -float("inf")

    def _prune_unbounded(
        self,
        labels: Sequence[ResourceLabel],
    ) -> Optional[List[ResourceLabel]]:
        by_bs: Dict[str, List[ResourceLabel]] = {}
        for label in labels:
            bucket = by_bs.setdefault(label.bs, [])
            if any(
                FixedRouteAssociationDP.dominates(old, label)
                or FixedRouteAssociationDP.same_resources(old, label)
                for old in bucket
            ):
                continue
            bucket[:] = [
                old
                for old in bucket
                if not FixedRouteAssociationDP.dominates(label, old)
            ]
            bucket.append(label)
        pruned = [label for bucket in by_bs.values() for label in bucket]
        if len(pruned) > max(1, self.cfg.joint_label_cap):
            return None
        return pruned

    def _joint_prefix_candidates(
        self,
        path_edges: Sequence[Tuple[str, str]],
        path_nodes: Sequence[str],
        subproblem: Dict[str, Any],
    ) -> Tuple[List[Tuple[float, int, List[Tuple[str, str]]]], int]:
        candidates: List[Tuple[float, int, List[Tuple[str, str]]]] = []
        skipped_by_label_cap = 0
        layers = subproblem.get("prefix_layers", [])
        for r in range(1, min(len(path_edges), len(layers) - 1) + 1):
            labels: List[ResourceLabel] = layers[r]
            end_node = path_nodes[r]
            if not labels:
                candidates.append((float("inf"), r, list(path_edges[:r])))
                continue
            if len(labels) > self.cfg.joint_label_cap:
                skipped_by_label_cap += 1
                continue
            scores = []
            all_bad = True
            for label in labels:
                values = self._label_values(label)
                combined = {
                    resource: values[resource]
                    + self.oracle.suffix_lb[resource].get(end_node, float("inf"))
                    for resource in RESOURCE_NAMES
                }
                score = self._violation(combined)
                scores.append(score)
                if score <= 0.0:
                    all_bad = False
                    break
            if all_bad and scores:
                candidates.append((min(scores), r, list(path_edges[:r])))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if self.cfg.use_minimal_conflict_cuts and candidates:
            # All candidates are prefixes of the same S--D path.  The
            # shortest valid prefix dominates every longer prefix because its
            # edge-exclusion cut already removes any route containing it.
            shortest = min(candidates, key=lambda item: (item[1], -item[0]))
            candidates = [shortest]
        return candidates, skipped_by_label_cap

    def _forced_continuous_outage_segments(
        self,
        path_edges: Sequence[Tuple[str, str]],
    ) -> List[List[Tuple[str, str]]]:
        """Return forced-b0 edge runs exceeding the contiguous-deficit budget.

        The cut is valid only when every arrival node in the run has no
        qualified real BS, so any route containing the entire run must remain
        in b0 throughout that distance.
        """
        budget = finite_budget(self.cfg.max_contiguous_service_deficit_m)
        if math.isinf(budget):
            return []
        candidates: List[List[Tuple[str, str]]] = []
        current: List[Tuple[str, str]] = []
        current_distance = 0.0

        def minimal_windows(
            run: Sequence[Tuple[str, str]],
        ) -> List[List[Tuple[str, str]]]:
            if not self.cfg.use_minimal_conflict_cuts:
                return [list(run)]
            windows: List[List[Tuple[str, str]]] = []
            left = 0
            distance = 0.0
            for right, edge in enumerate(run):
                distance += self.scen.cruise_edge_distance_m(*edge)
                while left <= right:
                    left_distance = self.scen.cruise_edge_distance_m(
                        *run[left]
                    )
                    if (
                        distance - left_distance
                        > budget + budget_tol(budget)
                    ):
                        distance -= left_distance
                        left += 1
                    else:
                        break
                if distance > budget + budget_tol(budget):
                    window = list(run[left : right + 1])
                    # Removing either endpoint must restore feasibility; this
                    # makes the conflict inclusion-minimal on the path.
                    without_first = distance - self.scen.cruise_edge_distance_m(
                        *window[0]
                    )
                    without_last = distance - self.scen.cruise_edge_distance_m(
                        *window[-1]
                    )
                    if (
                        without_first <= budget + budget_tol(budget)
                        and without_last <= budget + budget_tol(budget)
                    ):
                        windows.append(window)
            unique: List[List[Tuple[str, str]]] = []
            seen: set[Tuple[Tuple[str, str], ...]] = set()
            for window in sorted(windows, key=lambda item: (len(item), item)):
                key = tuple(window)
                if key not in seen:
                    seen.add(key)
                    unique.append(window)
            return unique

        def flush() -> None:
            nonlocal current, current_distance
            if current and current_distance > budget + budget_tol(budget):
                candidates.extend(minimal_windows(current))
            current = []
            current_distance = 0.0

        for edge in path_edges:
            i, j = edge
            distance = self.scen.cruise_edge_distance_m(i, j)
            forced_b0 = (
                distance > 0.0
                and all(
                    self.scen.cover[(j, bs)] == 0
                    for bs in self.scen.real_bs_ids
                )
            )
            if forced_b0:
                current.append(edge)
                current_distance += distance
            else:
                flush()
        flush()
        return candidates

    def _add_infeasibility_cuts(
        self,
        master_row: Dict[str, Any],
        subproblem: Dict[str, Any],
        iteration: int,
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        path_edges = master_row["path_edges"]
        path_nodes = master_row["path_nodes"]
        counts = self._empty_cut_counts()
        audit = {
            "joint_prefix_candidates_found": 0,
            "joint_prefix_candidates_added": 0,
            "joint_prefix_cut_limit_hit": 0,
            "joint_prefix_layers_skipped_by_label_cap": 0,
            "contiguous_segment_candidates_found": 0,
            "contiguous_segment_candidates_added": 0,
            "contiguous_segment_cut_limit_hit": 0,
        }

        if self.cfg.add_path_resource_cuts:
            for resource in RESOURCE_NAMES:
                budget = self.scen.budget(resource)
                minimum = subproblem["min_resources"].get(resource, float("inf"))
                if minimum > budget + budget_tol(budget):
                    counts["path_resource"] += self.master.add_path_resource_cut(
                        resource,
                        path_edges,
                        minimum,
                        iteration,
                    )

        if self.cfg.add_joint_resource_prefix_cuts:
            candidates, skipped_by_label_cap = self._joint_prefix_candidates(
                path_edges,
                path_nodes,
                subproblem,
            )
            audit["joint_prefix_candidates_found"] = len(candidates)
            audit["joint_prefix_cut_limit_hit"] = int(
                len(candidates) > self.cfg.max_joint_prefix_cuts_per_iter
            )
            audit["joint_prefix_layers_skipped_by_label_cap"] = skipped_by_label_cap
            for tag, (_, _, edges) in enumerate(
                candidates[: self.cfg.max_joint_prefix_cuts_per_iter],
                start=1,
            ):
                counts["joint_prefix"] += self.master.add_joint_prefix_cut(
                    edges,
                    iteration,
                    tag,
                )
            audit["joint_prefix_candidates_added"] = counts["joint_prefix"]

        if self.cfg.add_contiguous_outage_segment_cuts:
            forced_segments = self._forced_continuous_outage_segments(path_edges)
            audit["contiguous_segment_candidates_found"] = len(forced_segments)
            audit["contiguous_segment_cut_limit_hit"] = int(
                len(forced_segments) > self.cfg.max_contiguous_segment_cuts_per_iter
            )
            for tag, edges in enumerate(
                forced_segments[: self.cfg.max_contiguous_segment_cuts_per_iter],
                start=1,
            ):
                counts["contiguous_segment"] += (
                    self.master.add_contiguous_segment_cut(
                        edges,
                        iteration,
                        tag,
                    )
                )
            audit["contiguous_segment_candidates_added"] = counts[
                "contiguous_segment"
            ]

        strong_count = sum(counts.values())
        if self.cfg.add_full_no_good_cuts and (
            strong_count == 0
            or self.cfg.always_add_full_no_good_with_strong_cuts
        ):
            counts["full_no_good"] += self.master.add_no_good_cut(
                path_edges,
                iteration,
            )
        self.joint_prefix_candidates_found += audit[
            "joint_prefix_candidates_found"
        ]
        self.joint_prefix_candidates_added += audit[
            "joint_prefix_candidates_added"
        ]
        self.joint_prefix_cut_limit_hit += audit["joint_prefix_cut_limit_hit"]
        self.joint_prefix_layers_skipped_by_label_cap += audit[
            "joint_prefix_layers_skipped_by_label_cap"
        ]
        self.contiguous_segment_candidates_found += audit[
            "contiguous_segment_candidates_found"
        ]
        self.contiguous_segment_candidates_added += audit[
            "contiguous_segment_candidates_added"
        ]
        self.contiguous_segment_cut_limit_hit += audit[
            "contiguous_segment_cut_limit_hit"
        ]
        return counts, audit

    @staticmethod
    def _absolute_gap(
        lower_bound: Optional[float],
        upper_bound: Optional[float],
    ) -> Optional[float]:
        if lower_bound is None or upper_bound is None:
            return None
        return max(0.0, upper_bound - lower_bound)

    @classmethod
    def _relative_gap(
        cls,
        lower_bound: Optional[float],
        upper_bound: Optional[float],
    ) -> Optional[float]:
        absolute = cls._absolute_gap(lower_bound, upper_bound)
        if absolute is None or upper_bound is None:
            return None
        return absolute / max(1.0, abs(upper_bound))

    def _within_certification_tolerance(
        self,
        lower_bound: Optional[float],
        upper_bound: Optional[float],
    ) -> bool:
        absolute = self._absolute_gap(lower_bound, upper_bound)
        relative = self._relative_gap(lower_bound, upper_bound)
        return bool(
            absolute is not None
            and relative is not None
            and (
                absolute <= self.cfg.certification_absolute_gap
                or relative <= self.cfg.certification_relative_gap
            )
        )

    def _solve_single_tree(self) -> Dict[str, Any]:
        """Exact branch-and-check implementation of the A3 logic.

        Integer route incumbents are checked by the fixed-route association
        DP inside one Gurobi branch-and-bound tree.  Infeasible routes receive
        the same valid logic cuts as the outer-loop implementation through
        lazy constraints.  A route that survives the callback is feasible for
        the original joint problem, so an optimal master incumbent certifies
        the joint optimum.
        """

        start_time = time.time()
        model = self.master.model
        model.Params.LazyConstraints = 1
        model.Params.PoolSearchMode = 0
        model.Params.PoolSolutions = 1
        if self.cfg.overall_time_limit_sec is not None:
            model.Params.TimeLimit = max(
                0.001,
                float(self.cfg.overall_time_limit_sec),
            )
        path_resource_registry: set = set()
        edge_cut_registry: set = set()
        route_cache: Dict[
            Tuple[Tuple[str, str], ...],
            Dict[str, Any],
        ] = {}
        callback_error: List[BaseException] = []
        last_history_time = -float("inf")

        def lazy_edge_exclusion(
            callback_model: Any,
            edges: Sequence[Tuple[str, str]],
            family: str,
        ) -> int:
            clean = tuple(edges)
            key = (family, clean)
            if not clean or key in edge_cut_registry:
                return 0
            callback_model.cbLazy(
                gp.quicksum(self.master.x[edge] for edge in clean)
                <= len(clean) - 1
            )
            edge_cut_registry.add(key)
            return 1

        def callback(callback_model: Any, where: int) -> None:
            nonlocal last_history_time
            if where != GRB.Callback.MIPSOL:
                return
            try:
                runtime = float(
                    callback_model.cbGet(GRB.Callback.RUNTIME)
                )
                x_values = {
                    edge: callback_model.cbGetSolution(variable)
                    for edge, variable in self.master.x.items()
                }
                raw_edges = [
                    edge for edge, value in x_values.items() if value > 0.5
                ]
                path_nodes = decode_path_from_edges(raw_edges)
                path_edges = ordered_edges_from_path(path_nodes)
                signature = tuple(path_edges)
                self.total_subproblem_calls += 1
                if signature in self.unique_routes_evaluated:
                    self.duplicate_route_evaluations += 1
                else:
                    self.unique_routes_evaluated.add(signature)
                sub_started = time.time()
                subproblem = route_cache.get(signature)
                if subproblem is None:
                    subproblem = FixedRouteAssociationDP(
                        self.scen,
                        path_nodes,
                        enforce_budgets=True,
                    ).solve()
                    route_cache[signature] = subproblem
                self.total_subproblem_runtime_sec += (
                    time.time() - sub_started
                )
                flight_cost = sum(
                    self.scen.flight_cost[edge] for edge in path_edges
                )
                cut_counts = self._empty_cut_counts()
                audit = {
                    "joint_prefix_candidates_found": 0,
                    "joint_prefix_candidates_added": 0,
                    "joint_prefix_cut_limit_hit": 0,
                    "joint_prefix_layers_skipped_by_label_cap": 0,
                    "contiguous_segment_candidates_found": 0,
                    "contiguous_segment_candidates_added": 0,
                    "contiguous_segment_cut_limit_hit": 0,
                }
                cut_started = time.time()
                if subproblem["feasible"]:
                    solution = {
                        "iteration": self.total_subproblem_calls,
                        "master": {
                            "status": int(GRB.OPTIMAL),
                            "master_certified": False,
                            "objective": flight_cost,
                            "objective_bound": float(
                                callback_model.cbGet(
                                    GRB.Callback.MIPSOL_OBJBND
                                )
                            ),
                            "mip_gap": None,
                            "mip_gap_abs": None,
                            "path_nodes": path_nodes,
                            "path_edges": path_edges,
                            "flight_cost": flight_cost,
                            "eta": {
                                resource: callback_model.cbGetSolution(
                                    self.master.eta[resource]
                                )
                                for resource in RESOURCE_NAMES
                            },
                            "resource_lbs": {
                                resource: self.oracle.path_lower_bound(
                                    path_edges,
                                    resource,
                                )
                                for resource in RESOURCE_NAMES
                            },
                            "solution_pool_rank": 0,
                        },
                        "subproblem": subproblem,
                        "flight_cost": flight_cost,
                    }
                    if (
                        self.best_incumbent is None
                        or flight_cost
                        < self.best_incumbent["flight_cost"] - 1e-9
                    ):
                        self.best_incumbent = solution
                    self.batch_feasible_candidates += 1
                else:
                    if self.cfg.add_path_resource_cuts:
                        for resource in RESOURCE_NAMES:
                            budget = self.scen.budget(resource)
                            minimum = subproblem["min_resources"].get(
                                resource,
                                float("inf"),
                            )
                            key = (
                                resource,
                                signature,
                                round(float(minimum), 9),
                            )
                            if (
                                minimum
                                > budget + budget_tol(budget)
                                and key not in path_resource_registry
                            ):
                                callback_model.cbLazy(
                                    self.master.eta[resource]
                                    >= minimum
                                    * (
                                        gp.quicksum(
                                            self.master.x[edge]
                                            for edge in path_edges
                                        )
                                        - len(path_edges)
                                        + 1
                                    )
                                )
                                path_resource_registry.add(key)
                                cut_counts["path_resource"] += 1

                    if self.cfg.add_joint_resource_prefix_cuts:
                        candidates, skipped = (
                            self._joint_prefix_candidates(
                                path_edges,
                                path_nodes,
                                subproblem,
                            )
                        )
                        audit["joint_prefix_candidates_found"] = len(
                            candidates
                        )
                        audit[
                            "joint_prefix_layers_skipped_by_label_cap"
                        ] = skipped
                        audit["joint_prefix_cut_limit_hit"] = int(
                            len(candidates)
                            > self.cfg.max_joint_prefix_cuts_per_iter
                        )
                        for _, _, edges in candidates[
                            : self.cfg.max_joint_prefix_cuts_per_iter
                        ]:
                            cut_counts["joint_prefix"] += (
                                lazy_edge_exclusion(
                                    callback_model,
                                    edges,
                                    "joint_prefix",
                                )
                            )
                        audit["joint_prefix_candidates_added"] = (
                            cut_counts["joint_prefix"]
                        )

                    if self.cfg.add_contiguous_outage_segment_cuts:
                        segments = (
                            self._forced_continuous_outage_segments(
                                path_edges
                            )
                        )
                        audit[
                            "contiguous_segment_candidates_found"
                        ] = len(segments)
                        audit["contiguous_segment_cut_limit_hit"] = int(
                            len(segments)
                            > self.cfg.max_contiguous_segment_cuts_per_iter
                        )
                        for edges in segments[
                            : self.cfg.max_contiguous_segment_cuts_per_iter
                        ]:
                            cut_counts["contiguous_segment"] += (
                                lazy_edge_exclusion(
                                    callback_model,
                                    edges,
                                    "contiguous_segment",
                                )
                            )
                        audit[
                            "contiguous_segment_candidates_added"
                        ] = cut_counts["contiguous_segment"]

                    strong_count = sum(cut_counts.values())
                    if self.cfg.add_full_no_good_cuts and (
                        strong_count == 0
                        or self.cfg.always_add_full_no_good_with_strong_cuts
                    ):
                        cut_counts["full_no_good"] += lazy_edge_exclusion(
                            callback_model,
                            path_edges,
                            "full_no_good",
                        )
                self.total_cut_generation_runtime_sec += (
                    time.time() - cut_started
                )
                self.joint_prefix_candidates_found += audit[
                    "joint_prefix_candidates_found"
                ]
                self.joint_prefix_candidates_added += audit[
                    "joint_prefix_candidates_added"
                ]
                self.joint_prefix_cut_limit_hit += audit[
                    "joint_prefix_cut_limit_hit"
                ]
                self.joint_prefix_layers_skipped_by_label_cap += audit[
                    "joint_prefix_layers_skipped_by_label_cap"
                ]
                self.contiguous_segment_candidates_found += audit[
                    "contiguous_segment_candidates_found"
                ]
                self.contiguous_segment_candidates_added += audit[
                    "contiguous_segment_candidates_added"
                ]
                self.contiguous_segment_cut_limit_hit += audit[
                    "contiguous_segment_cut_limit_hit"
                ]
                self.batch_candidates_returned += 1
                self.batch_candidates_evaluated += 1
                lower_bound = float(
                    callback_model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                )
                upper_bound = (
                    self.best_incumbent["flight_cost"]
                    if self.best_incumbent is not None
                    else None
                )
                if runtime - last_history_time >= 0.01:
                    self.history.append(
                        {
                            "iteration": self.total_subproblem_calls,
                            "master_status": "MIPSOL",
                            "master_certified": False,
                            "master_flight_cost": flight_cost,
                            "master_objective_bound": lower_bound,
                            "master_mip_gap": None,
                            "master_mip_gap_abs": None,
                            "master_path_feasible": bool(
                                subproblem["feasible"]
                            ),
                            "incumbent_flight_cost": upper_bound,
                            "global_absolute_gap": self._absolute_gap(
                                lower_bound,
                                upper_bound,
                            ),
                            "global_relative_gap": self._relative_gap(
                                lower_bound,
                                upper_bound,
                            ),
                            "path_repeat": 1,
                            "runtime_sec": runtime,
                            "master_runtime_sec": runtime,
                            "subproblem_runtime_sec": (
                                self.total_subproblem_runtime_sec
                            ),
                            "cut_generation_runtime_sec": (
                                self.total_cut_generation_runtime_sec
                            ),
                            "unique_routes_evaluated": len(
                                self.unique_routes_evaluated
                            ),
                            "total_subproblem_calls": (
                                self.total_subproblem_calls
                            ),
                            "duplicate_route_evaluations": (
                                self.duplicate_route_evaluations
                            ),
                            "batch_candidates_returned": 1,
                            "batch_candidates_evaluated": 1,
                            "batch_feasible_candidates": int(
                                subproblem["feasible"]
                            ),
                            **{
                                f"cuts_{key}": value
                                for key, value in cut_counts.items()
                            },
                            **audit,
                        }
                    )
                    last_history_time = runtime
            except BaseException as exc:  # pragma: no cover - solver callback
                callback_error.append(exc)
                callback_model.terminate()

        master_started = time.time()
        model.optimize(callback)
        self.total_master_runtime_sec = time.time() - master_started
        self.master.last_solve_status = int(model.Status)
        self.master.last_solve_sol_count = int(model.SolCount)
        if callback_error:
            raise RuntimeError(
                "Single-tree callback failed: "
                f"{type(callback_error[0]).__name__}: {callback_error[0]}"
            ) from callback_error[0]

        final_lower_bound = (
            float(model.ObjBound)
            if int(model.Status)
            not in (int(GRB.INFEASIBLE), int(GRB.INF_OR_UNBD))
            else None
        )
        upper_bound = (
            self.best_incumbent["flight_cost"]
            if self.best_incumbent is not None
            else None
        )
        certified = bool(
            int(model.Status) == int(GRB.OPTIMAL)
            and self.best_incumbent is not None
            and self._within_certification_tolerance(
                final_lower_bound,
                upper_bound,
            )
        )
        if certified:
            stop_reason = "certified_optimal"
        elif int(model.Status) == int(GRB.TIME_LIMIT):
            stop_reason = "overall_time_limit"
        elif int(model.Status) == int(GRB.INFEASIBLE):
            stop_reason = "master_infeasible"
        else:
            stop_reason = f"single_tree_status_{int(model.Status)}"
        return {
            "model": "supplemental_cellular_constrained_route_bs_association",
            "model_version": MODEL_VERSION,
            "algorithm_engine": "single_tree_branch_and_check",
            "best_solution": self.best_incumbent,
            "history": self.history,
            "final_lb": final_lower_bound,
            "final_ub": upper_bound,
            "final_absolute_gap": self._absolute_gap(
                final_lower_bound,
                upper_bound,
            ),
            "final_relative_gap": self._relative_gap(
                final_lower_bound,
                upper_bound,
            ),
            "final_gap": self._relative_gap(
                final_lower_bound,
                upper_bound,
            ),
            "is_certified_optimal": certified,
            "stop_reason": stop_reason,
            "runtime_sec": time.time() - start_time,
            "master_runtime_sec": self.total_master_runtime_sec,
            "subproblem_runtime_sec": self.total_subproblem_runtime_sec,
            "cut_generation_runtime_sec": (
                self.total_cut_generation_runtime_sec
            ),
            "unique_routes_evaluated": len(self.unique_routes_evaluated),
            "total_subproblem_calls": self.total_subproblem_calls,
            "duplicate_route_evaluations": self.duplicate_route_evaluations,
            "joint_prefix_candidates_found": (
                self.joint_prefix_candidates_found
            ),
            "joint_prefix_candidates_added": (
                self.joint_prefix_candidates_added
            ),
            "joint_prefix_cut_limit_hit": self.joint_prefix_cut_limit_hit,
            "joint_prefix_layers_skipped_by_label_cap": (
                self.joint_prefix_layers_skipped_by_label_cap
            ),
            "contiguous_segment_candidates_found": (
                self.contiguous_segment_candidates_found
            ),
            "contiguous_segment_candidates_added": (
                self.contiguous_segment_candidates_added
            ),
            "contiguous_segment_cut_limit_hit": (
                self.contiguous_segment_cut_limit_hit
            ),
            "batch_candidates_returned": self.batch_candidates_returned,
            "batch_candidates_evaluated": self.batch_candidates_evaluated,
            "batch_feasible_candidates": self.batch_feasible_candidates,
            "candidate_batch_size": 1,
            "minimal_conflict_cuts_enabled": (
                self.cfg.use_minimal_conflict_cuts
            ),
            "single_tree_branch_and_check": True,
            "certification_relative_tolerance": (
                self.cfg.certification_relative_gap
            ),
            "certification_absolute_tolerance": (
                self.cfg.certification_absolute_gap
            ),
            "last_master_status": self.master.last_solve_status,
            "last_master_solution_count": self.master.last_solve_sol_count,
            "budgets": {
                "quality_exposure": self.cfg.quality_exposure_budget,
                "transition": self.cfg.transition_budget,
                "service_deficit": self.cfg.service_deficit_budget,
                "max_contiguous_service_deficit_m": (
                    self.cfg.max_contiguous_service_deficit_m
                ),
            },
            "root_resource_lower_bounds": {
                resource: self.oracle.prefix_lb[resource].get(
                    "D",
                    float("inf"),
                )
                for resource in RESOURCE_NAMES
            },
        }

    def solve(self) -> Dict[str, Any]:
        if self.cfg.use_single_tree_branch_and_check:
            return self._solve_single_tree()
        start_time = time.time()
        stop_reason = "iteration_limit"
        repeated = 0
        previous_signature: Optional[Tuple[Tuple[str, str], ...]] = None
        final_lower_bound: Optional[float] = None

        for iteration in range(1, self.cfg.max_lbbd_iters + 1):
            if (
                self.cfg.overall_time_limit_sec is not None
                and time.time() - start_time >= self.cfg.overall_time_limit_sec
            ):
                stop_reason = "overall_time_limit"
                break

            master_started = time.time()
            master_candidates = self.master.solve_candidates(
                self.cfg.candidate_batch_size
            )
            master_runtime = time.time() - master_started
            self.total_master_runtime_sec += master_runtime
            if not master_candidates:
                if self.master.last_solve_status == int(GRB.INFEASIBLE):
                    stop_reason = "master_infeasible"
                else:
                    stop_reason = "master_no_incumbent"
                break
            master_best = master_candidates[0]
            final_lower_bound = master_best["objective_bound"]
            path_signature_key = tuple(master_best["path_edges"])
            self.seen_paths[path_signature_key] = self.seen_paths.get(path_signature_key, 0) + 1

            aggregate_cuts = self._empty_cut_counts()
            iteration_audit: Dict[str, int] = {}
            best_subproblem: Optional[Dict[str, Any]] = None
            best_master_for_sub: Optional[Dict[str, Any]] = None
            subproblem_runtime = 0.0
            cut_runtime = 0.0
            batch_returned = len(master_candidates)
            batch_evaluated = 0
            batch_feasible = 0
            self.batch_candidates_returned += batch_returned
            for candidate_index, master_candidate in enumerate(
                master_candidates,
                start=1,
            ):
                # A certified feasible primary candidate is already globally
                # optimal for the relaxed master; no auxiliary pool solution
                # can improve the proof.
                if candidate_index > 1 and bool(
                    best_subproblem and best_subproblem.get("feasible")
                ):
                    break
                signature = tuple(master_candidate["path_edges"])
                self.total_subproblem_calls += 1
                batch_evaluated += 1
                if signature in self.unique_routes_evaluated:
                    self.duplicate_route_evaluations += 1
                else:
                    self.unique_routes_evaluated.add(signature)
                subproblem_started = time.time()
                subproblem = FixedRouteAssociationDP(
                    self.scen,
                    master_candidate["path_nodes"],
                    enforce_budgets=True,
                ).solve()
                subproblem_runtime += time.time() - subproblem_started
                if candidate_index == 1:
                    best_subproblem = subproblem
                    best_master_for_sub = master_candidate
                if subproblem["feasible"]:
                    batch_feasible += 1
                    solution = {
                        "iteration": iteration,
                        "master": master_candidate,
                        "subproblem": subproblem,
                        "flight_cost": master_candidate["flight_cost"],
                    }
                    if (
                        self.best_incumbent is None
                        or solution["flight_cost"]
                        < self.best_incumbent["flight_cost"] - 1e-9
                    ):
                        self.best_incumbent = solution
                    continue
                cut_started = time.time()
                counts, candidate_audit = self._add_infeasibility_cuts(
                    master_candidate,
                    subproblem,
                    iteration * 100 + candidate_index,
                )
                cut_runtime += time.time() - cut_started
                for key, value in counts.items():
                    aggregate_cuts[key] += value
                for key, value in candidate_audit.items():
                    iteration_audit[key] = (
                        iteration_audit.get(key, 0) + int(value)
                    )
            self.batch_candidates_evaluated += batch_evaluated
            self.batch_feasible_candidates += batch_feasible

            upper_bound = (
                self.best_incumbent["flight_cost"]
                if self.best_incumbent is not None
                else None
            )
            absolute_gap = self._absolute_gap(final_lower_bound, upper_bound)
            relative_gap = self._relative_gap(final_lower_bound, upper_bound)
            master_sub_feasible = bool(best_subproblem and best_subproblem.get("feasible"))
            self.total_subproblem_runtime_sec += subproblem_runtime
            self.total_cut_generation_runtime_sec += cut_runtime
            row = {
                "iteration": iteration,
                "master_status": master_best["status"],
                "master_certified": master_best["master_certified"],
                "master_flight_cost": master_best["flight_cost"],
                "master_objective_bound": master_best["objective_bound"],
                "master_mip_gap": master_best["mip_gap"],
                "master_mip_gap_abs": master_best.get("mip_gap_abs"),
                "master_path_feasible": master_sub_feasible,
                "incumbent_flight_cost": upper_bound,
                "global_absolute_gap": absolute_gap,
                "global_relative_gap": relative_gap,
                "path_repeat": self.seen_paths[path_signature_key],
                "runtime_sec": time.time() - start_time,
                "master_runtime_sec": master_runtime,
                "subproblem_runtime_sec": subproblem_runtime,
                "cut_generation_runtime_sec": cut_runtime,
                "unique_routes_evaluated": len(self.unique_routes_evaluated),
                "total_subproblem_calls": self.total_subproblem_calls,
                "duplicate_route_evaluations": self.duplicate_route_evaluations,
                "batch_candidates_returned": batch_returned,
                "batch_candidates_evaluated": batch_evaluated,
                "batch_feasible_candidates": batch_feasible,
                **{f"cuts_{key}": value for key, value in aggregate_cuts.items()},
                **iteration_audit,
            }
            if best_subproblem is not None:
                for resource in RESOURCE_NAMES:
                    row[f"min_{resource}"] = best_subproblem["min_resources"].get(resource)
                    row[f"used_{resource}"] = best_subproblem.get("resources", {}).get(resource)
                    path_lb = best_master_for_sub["resource_lbs"].get(resource)
                    minimum = best_subproblem["min_resources"].get(resource)
                    row[f"path_lb_{resource}"] = path_lb
                    row[f"path_lb_gap_{resource}"] = (
                        minimum - path_lb
                        if minimum is not None and path_lb is not None
                        else None
                    )
                row["max_contiguous_service_deficit_m"] = best_subproblem.get(
                    "max_contiguous_service_deficit_m"
                )
                row["label_count"] = best_subproblem.get("label_count")
                for key in (
                    "labels_generated",
                    "labels_pruned_by_budget",
                    "labels_pruned_by_dominance",
                    "duplicate_labels_removed",
                    "peak_labels_per_layer",
                ):
                    row[key] = best_subproblem.get(key)
            self.history.append(row)

            if (
                self.best_incumbent is not None
                and master_best["master_certified"]
                and self._within_certification_tolerance(
                    final_lower_bound,
                    self.best_incumbent["flight_cost"],
                )
            ):
                stop_reason = "certified_optimal"
                break
            if master_sub_feasible and not master_best["master_certified"]:
                stop_reason = "feasible_master_not_certified"
                break

            if previous_signature == path_signature_key:
                repeated += 1
            else:
                repeated = 0
            previous_signature = path_signature_key
            if repeated >= self.cfg.repeated_path_patience:
                stop_reason = "repeated_path_limit"
                break

        upper_bound = (
            self.best_incumbent["flight_cost"]
            if self.best_incumbent is not None
            else None
        )
        final_absolute_gap = self._absolute_gap(final_lower_bound, upper_bound)
        final_relative_gap = self._relative_gap(final_lower_bound, upper_bound)
        certified = stop_reason == "certified_optimal"
        result = {
            "model": "supplemental_cellular_constrained_route_bs_association",
            "model_version": MODEL_VERSION,
            "best_solution": self.best_incumbent,
            "history": self.history,
            "final_lb": final_lower_bound,
            "final_ub": upper_bound,
            "final_absolute_gap": final_absolute_gap,
            "final_relative_gap": final_relative_gap,
            "final_gap": final_relative_gap,
            "is_certified_optimal": certified,
            "stop_reason": stop_reason,
            "runtime_sec": time.time() - start_time,
            "master_runtime_sec": self.total_master_runtime_sec,
            "subproblem_runtime_sec": self.total_subproblem_runtime_sec,
            "cut_generation_runtime_sec": self.total_cut_generation_runtime_sec,
            "unique_routes_evaluated": len(self.unique_routes_evaluated),
            "total_subproblem_calls": self.total_subproblem_calls,
            "duplicate_route_evaluations": self.duplicate_route_evaluations,
            "batch_candidates_returned": self.batch_candidates_returned,
            "batch_candidates_evaluated": self.batch_candidates_evaluated,
            "batch_feasible_candidates": self.batch_feasible_candidates,
            "candidate_batch_size": self.cfg.candidate_batch_size,
            "minimal_conflict_cuts_enabled": self.cfg.use_minimal_conflict_cuts,
            "joint_prefix_candidates_found": self.joint_prefix_candidates_found,
            "joint_prefix_candidates_added": self.joint_prefix_candidates_added,
            "joint_prefix_cut_limit_hit": self.joint_prefix_cut_limit_hit,
            "joint_prefix_layers_skipped_by_label_cap": (
                self.joint_prefix_layers_skipped_by_label_cap
            ),
            "contiguous_segment_candidates_found": (
                self.contiguous_segment_candidates_found
            ),
            "contiguous_segment_candidates_added": (
                self.contiguous_segment_candidates_added
            ),
            "contiguous_segment_cut_limit_hit": (
                self.contiguous_segment_cut_limit_hit
            ),
            "certification_relative_tolerance": self.cfg.certification_relative_gap,
            "certification_absolute_tolerance": self.cfg.certification_absolute_gap,
            "last_master_status": self.master.last_solve_status,
            "last_master_solution_count": self.master.last_solve_sol_count,
            "budgets": {
                "quality_exposure": self.cfg.quality_exposure_budget,
                "transition": self.cfg.transition_budget,
                "service_deficit": self.cfg.service_deficit_budget,
                "max_contiguous_service_deficit_m": (
                    self.cfg.max_contiguous_service_deficit_m
                ),
            },
            "root_resource_lower_bounds": {
                resource: self.oracle.prefix_lb[resource].get("D", float("inf"))
                for resource in RESOURCE_NAMES
            },
        }
        if not certified and self.best_incumbent is None and not self.cfg.return_partial_on_limit:
            raise RuntimeError(
                f"LBBD terminated without a feasible solution: {stop_reason}."
            )
        return result


# ---------------------------------------------------------------------------
# 10. Solution traces, audits, and compact self-tests
# ---------------------------------------------------------------------------


def solution_trace(
    scen: IndexedScenario,
    path_nodes: Sequence[str],
    chosen_bs: Dict[str, str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cumulative_distance = 0.0
    cumulative_quality = 0.0
    cumulative_deficit = 0.0
    cumulative_transitions = 0.0
    current_deficit = 0.0
    max_deficit = 0.0
    for seq, nid in enumerate(path_nodes):
        if seq == 0:
            edge_distance = 0.0
            increments = {resource: 0.0 for resource in RESOURCE_NAMES}
        else:
            i = path_nodes[seq - 1]
            j = nid
            b = chosen_bs[i]
            bp = chosen_bs[j]
            edge_distance = scen.cruise_edge_distance_m(i, j)
            increments = scen.resource_increment(i, j, b, bp)
            cumulative_distance += edge_distance
            cumulative_quality += increments["quality_exposure"]
            cumulative_deficit += increments["service_deficit"]
            cumulative_transitions += increments["transition"]
            current_deficit = (
                current_deficit + increments["service_deficit"]
                if increments["service_deficit"] > 0.0
                else 0.0
            )
            max_deficit = max(max_deficit, current_deficit)
        bs = chosen_bs[nid]
        node = scen.nodes[nid]
        best_real_joint_margin = max(
            scen.joint_margin[(nid, real_bs)] for real_bs in scen.real_bs_ids
        )
        rows.append({
            "seq": seq,
            "node_id": nid,
            "x_m": node.x_m,
            "y_m": node.y_m,
            "z_m": node.z_m,
            "serving_state": bs,
            "is_service_deficit": int(bs == "b0"),
            "dl_margin_db": scen.dl_margin[(nid, bs)],
            "ul_margin_db": scen.ul_margin[(nid, bs)],
            "joint_margin_db": scen.joint_margin[(nid, bs)],
            "best_real_joint_margin_db": best_real_joint_margin,
            "quality_deficit_db": scen.quality_deficit[(nid, bs)],
            "edge_cruise_distance_m": edge_distance,
            "quality_exposure_increment_db_m": increments["quality_exposure"],
            "transition_increment": increments["transition"],
            "service_deficit_increment_m": increments["service_deficit"],
            "cumulative_cruise_distance_m": cumulative_distance,
            "cumulative_quality_exposure_db_m": cumulative_quality,
            "cumulative_transitions": cumulative_transitions,
            "cumulative_service_deficit_m": cumulative_deficit,
            "current_service_deficit_segment_m": current_deficit,
            "max_contiguous_service_deficit_m": max_deficit,
        })
    return rows


def audit_explicit_budgets(cfg: Config) -> None:
    missing = []
    for name in (
        "quality_exposure_budget",
        "transition_budget",
        "service_deficit_budget",
    ):
        if getattr(cfg, name) is None:
            missing.append(name)
    if missing:
        raise ValueError(
            "Paper optimization requires explicit service budgets; missing: "
            + ", ".join(missing)
        )


def build_tiny_test_scenario() -> IndexedScenario:
    cfg = Config(
        corridor_length_m=3.0,
        cruise_altitude_m=0.0,
        grid_step_m=1.0,
        corridor_half_width_m=1.0,
        n_bs=2,
        quality_exposure_budget=0.5,
        transition_budget=0.0,
        service_deficit_budget=0.0,
        max_contiguous_service_deficit_m=0.0,
        output_flag=0,
    )
    nodes = {
        "S": Node("S", 0.0, 0.0, 0.0, "S"),
        "A": Node("A", 1.0, 0.0, 0.0, "grid", 1, 0),
        "B": Node("B", 1.0, 1.0, 0.0, "grid", 1, 1),
        "C": Node("C", 2.0, 0.0, 0.0, "grid", 2, 0),
        "E": Node("E", 2.0, 1.0, 0.0, "grid", 2, 1),
        "D": Node("D", 3.0, 0.0, 0.0, "D"),
    }
    base_stations = [
        BaseStation("BS1", 0.0, 0.0, 0.0),
        BaseStation("BS2", 3.0, 0.0, 0.0),
    ]
    edges = [
        ("S", "A"), ("A", "C"), ("C", "D"),
        ("S", "B"), ("B", "E"), ("E", "D"),
    ]
    flight_cost = {
        ("S", "A"): 0.7, ("A", "C"): 0.7, ("C", "D"): 0.7,
        ("S", "B"): 0.9, ("B", "E"): 0.9, ("E", "D"): 0.9,
    }
    cover: Dict[Tuple[str, str], int] = {}
    dl_rx: Dict[Tuple[str, str], float] = {}
    ul_rx: Dict[Tuple[str, str], float] = {}
    dl_margin: Dict[Tuple[str, str], float] = {}
    ul_margin: Dict[Tuple[str, str], float] = {}
    joint_margin: Dict[Tuple[str, str], float] = {}
    quality_deficit: Dict[Tuple[str, str], float] = {}
    for nid in nodes:
        for bs in ("BS1", "BS2", "b0"):
            cover[(nid, bs)] = 1
            margin = -999.0 if bs == "b0" else 4.0
            dl_rx[(nid, bs)] = margin
            ul_rx[(nid, bs)] = margin
            dl_margin[(nid, bs)] = margin
            ul_margin[(nid, bs)] = margin
            joint_margin[(nid, bs)] = margin
            quality_deficit[(nid, bs)] = 0.0
    # The shorter route is made infeasible by weak-margin exposure.
    quality_deficit[("A", "BS1")] = 2.0
    quality_deficit[("A", "BS2")] = 2.0
    quality_deficit[("C", "BS1")] = 2.0
    quality_deficit[("C", "BS2")] = 2.0
    raw = {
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
    }
    return IndexedScenario(raw, cfg)


def audit_joint_prefix_candidate_test() -> Dict[str, Any]:
    """Exercise the genuinely joint prefix-conflict logic without Gurobi."""
    cfg = Config(
        quality_exposure_budget=10.0,
        transition_budget=10.0,
        service_deficit_budget=100.0,
        joint_label_cap=20,
    )

    class _FakeScenario:
        def budget(self, resource: str) -> float:
            return {
                "quality_exposure": 10.0,
                "transition": 10.0,
                "service_deficit": 100.0,
            }[resource]

    solver = object.__new__(ServiceLevelLBBDSolver)
    solver.cfg = cfg
    solver.scen = _FakeScenario()
    solver.oracle = type(
        "_FakeOracle",
        (),
        {
            "suffix_lb": {
                "quality_exposure": {"A": 3.0, "D": 0.0},
                "transition": {"A": 3.0, "D": 0.0},
                "service_deficit": {"A": 0.0, "D": 0.0},
            }
        },
    )()
    labels = [
        ResourceLabel("BS1", 8.0, 0.0, 0.0, 0.0, 0.0, None),
        ResourceLabel("BS2", 0.0, 8.0, 0.0, 0.0, 0.0, None),
    ]
    candidates, skipped = solver._joint_prefix_candidates(
        [("S", "A"), ("A", "D")],
        ["S", "A", "D"],
        {"prefix_layers": [[], labels, labels]},
    )
    prefix_triggered = any(length == 1 for _, length, _ in candidates)
    single_resource_quality_conflict = min(label.quality_exposure for label in labels) + 3.0 > 10.0
    single_resource_transition_conflict = min(label.transition for label in labels) + 3.0 > 10.0
    passed = bool(
        prefix_triggered
        and skipped == 0
        and not single_resource_quality_conflict
        and not single_resource_transition_conflict
    )
    return {
        "passed": passed,
        "joint_prefix_triggered": prefix_triggered,
        "candidate_count": len(candidates),
        "layers_skipped_by_label_cap": skipped,
        "single_resource_quality_conflict": single_resource_quality_conflict,
        "single_resource_transition_conflict": single_resource_transition_conflict,
    }


def run_non_gurobi_self_tests() -> None:
    scen = build_tiny_test_scenario()
    if "b0" in scen.feasible_states("A"):
        raise AssertionError("Optional no-service state was not disabled.")
    good_path = ["S", "B", "E", "D"]
    bad_path = ["S", "A", "C", "D"]
    good = FixedRouteAssociationDP(scen, good_path).solve()
    bad = FixedRouteAssociationDP(scen, bad_path).solve()
    if not good["feasible"] or bad["feasible"]:
        raise AssertionError("Fixed-route service-level DP test failed.")

    relaxed_cfg = Config(**asdict(scen.cfg))
    relaxed_cfg.quality_exposure_budget = 10.0
    relaxed = IndexedScenario(scen.raw, relaxed_cfg)
    if not FixedRouteAssociationDP(relaxed, bad_path).solve()["feasible"]:
        raise AssertionError("Budget monotonicity test failed.")

    cfg0 = Config(
        corridor_length_m=2_000.0,
        grid_step_m=500.0,
        corridor_half_width_m=500.0,
        n_bs=4,
        random_seed=20260324,
    )
    cfg2 = Config(**asdict(cfg0))
    cfg2.ul_additional_loss_db = 2.0
    raw0 = ScenarioBuilder(cfg0).build()
    raw2 = ScenarioBuilder(cfg2).build()
    s0 = IndexedScenario(raw0, cfg0).communication_coverage_statistics()
    s2 = IndexedScenario(raw2, cfg2).communication_coverage_statistics()
    if s2["qualified_node_bs_pairs"] > s0["qualified_node_bs_pairs"]:
        raise AssertionError("UL-loss monotonicity test failed.")

    sparse_cfg = Config(**asdict(cfg0))
    sparse_cfg.air_to_ground_calibration_db = -60.0
    sparse = IndexedScenario(ScenarioBuilder(sparse_cfg).build(), sparse_cfg)
    uncovered = next(
        nid
        for nid in sparse.grid_node_ids
        if all(sparse.cover[(nid, bs)] == 0 for bs in sparse.real_bs_ids)
    )
    if sparse.quality_deficit[(uncovered, "b0")] <= 0.0:
        raise AssertionError("No-service quality severity test failed.")

    joint_audit = audit_joint_prefix_candidate_test()
    if not joint_audit["passed"]:
        raise AssertionError("Joint-resource prefix candidate test failed.")


if __name__ == "__main__":
    run_non_gurobi_self_tests()
    print("[SELF-TEST] Core non-Gurobi tests passed.")
