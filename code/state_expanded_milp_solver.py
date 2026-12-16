#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct state-expanded MILP for the route--association model.

This module is an independent monolithic baseline.  It consumes the same
``IndexedScenario`` as the LBBD implementation but does not use the route
master, the resource lower-bound oracle, the fixed-route DP, or any LBBD cut.

The binary variable q[i,j,b,bp] selects spatial edge (i,j) while changing the
service state from b to bp.  Node-state variables enforce a single unbranched
state-expanded path, MTZ variables rule out spatial cycles, additive resource
constraints impose total budgets, and a continuous prefix variable enforces
the maximum contiguous outage-distance budget.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import evtol_lbbd_solver as core

try:
    import gurobipy as gp
    from gurobipy import GRB
except Exception:  # pragma: no cover - permits import without Gurobi
    gp = None  # type: ignore
    GRB = None  # type: ignore


State = Tuple[str, str]
Transition = Tuple[str, str, str, str]
DIRECT_MILP_VERSION = "STATE_EXPANDED_DIRECT_MILP_V1"


def _require_gurobi() -> None:
    if gp is None or GRB is None:
        raise RuntimeError(
            "gurobipy and a valid Gurobi license are required for direct MILP."
        )


class StateExpandedMILPSolver:
    """Build and solve the exact state-expanded monolithic MILP."""

    def __init__(
        self,
        scen: core.IndexedScenario,
        *,
        time_limit_sec: Optional[float] = None,
        record_history: bool = True,
    ):
        _require_gurobi()
        self.scen = scen
        self.cfg = scen.cfg
        self.time_limit_sec = (
            float(time_limit_sec)
            if time_limit_sec is not None
            else (
                float(self.cfg.overall_time_limit_sec)
                if self.cfg.overall_time_limit_sec is not None
                else math.inf
            )
        )
        self.record_history = record_history
        self.states_by_node: Dict[str, List[str]] = {
            nid: list(scen.feasible_states(nid)) for nid in scen.node_ids
        }
        self.state_nodes: List[State] = [
            (nid, bs)
            for nid in scen.node_ids
            for bs in self.states_by_node[nid]
        ]
        self.transition_arcs: List[Transition] = [
            (i, j, b, bp)
            for i, j in scen.edges
            for b in self.states_by_node[i]
            for bp in self.states_by_node[j]
        ]
        self.transitions_out: Dict[State, List[Transition]] = {
            state: [] for state in self.state_nodes
        }
        self.transitions_in: Dict[State, List[Transition]] = {
            state: [] for state in self.state_nodes
        }
        self.transitions_by_edge: Dict[Tuple[str, str], List[Transition]] = {
            edge: [] for edge in scen.edges
        }
        for transition in self.transition_arcs:
            i, j, b, bp = transition
            self.transitions_out[(i, b)].append(transition)
            self.transitions_in[(j, bp)].append(transition)
            self.transitions_by_edge[(i, j)].append(transition)

        self.model: Any = None
        self.q: Any = None
        self.z: Any = None
        self.u: Any = None
        self.h: Any = None
        self.history: List[Dict[str, Any]] = []
        self._last_history_signature: Optional[Tuple[float, float, int]] = None
        started = time.perf_counter()
        self._build()
        self.build_runtime_sec = time.perf_counter() - started

    def _build(self) -> None:
        scen = self.scen
        cfg = self.cfg
        model = gp.Model("direct_state_expanded_route_association")
        model.Params.OutputFlag = cfg.output_flag
        model.Params.MIPGap = cfg.mip_gap
        model.Params.MIPGapAbs = cfg.mip_gap_abs
        model.Params.Seed = cfg.gurobi_seed
        if cfg.threads > 0:
            model.Params.Threads = cfg.threads
        if math.isfinite(self.time_limit_sec):
            model.Params.TimeLimit = self.time_limit_sec

        self.q = model.addVars(
            self.transition_arcs,
            vtype=GRB.BINARY,
            name="q",
        )
        self.z = model.addVars(
            self.state_nodes,
            vtype=GRB.BINARY,
            name="z",
        )

        model.setObjective(
            gp.quicksum(
                scen.flight_cost[(i, j)] * self.q[(i, j, b, bp)]
                for i, j, b, bp in self.transition_arcs
            ),
            GRB.MINIMIZE,
        )

        for nid in scen.node_ids:
            node_states = self.states_by_node[nid]
            selected_state = gp.quicksum(self.z[(nid, b)] for b in node_states)
            if nid in ("S", "D"):
                model.addConstr(selected_state == 1, name=f"terminal_state_{nid}")
            else:
                model.addConstr(selected_state <= 1, name=f"one_state_{nid}")

            for b in node_states:
                state = (nid, b)
                incoming = gp.quicksum(
                    self.q[transition]
                    for transition in self.transitions_in[state]
                )
                outgoing = gp.quicksum(
                    self.q[transition]
                    for transition in self.transitions_out[state]
                )
                if nid == "S":
                    model.addConstr(incoming == 0, name=f"state_in_S_{b}")
                    model.addConstr(
                        outgoing == self.z[state],
                        name=f"state_out_S_{b}",
                    )
                elif nid == "D":
                    model.addConstr(outgoing == 0, name=f"state_out_D_{b}")
                    model.addConstr(
                        incoming == self.z[state],
                        name=f"state_in_D_{b}",
                    )
                else:
                    model.addConstr(
                        incoming == self.z[state],
                        name=f"state_in_{nid}_{b}",
                    )
                    model.addConstr(
                        outgoing == self.z[state],
                        name=f"state_out_{nid}_{b}",
                    )

        # Spatial MTZ order prevents a state-expanded circulation from being
        # appended to the S-D path.  State selection already limits each
        # spatial node to at most one service state.
        n_nodes = len(scen.grid_node_ids) + 2
        mtz_nodes = [nid for nid in scen.node_ids if nid != "S"]
        self.u = model.addVars(
            mtz_nodes,
            lb=0.0,
            ub=float(n_nodes),
            vtype=GRB.CONTINUOUS,
            name="u",
        )
        for i, j in scen.edges:
            edge_used = gp.quicksum(
                self.q[transition]
                for transition in self.transitions_by_edge[(i, j)]
            )
            if i == "S":
                model.addConstr(
                    self.u[j] >= edge_used,
                    name=f"mtz_start_{j}",
                )
            elif j != "S" and i != "D":
                model.addConstr(
                    self.u[j]
                    >= self.u[i] + 1.0 - n_nodes * (1.0 - edge_used),
                    name=f"mtz_{i}_{j}",
                )
        for nid in mtz_nodes:
            visit = gp.quicksum(
                self.z[(nid, b)] for b in self.states_by_node[nid]
            )
            model.addConstr(
                self.u[nid] <= n_nodes * visit,
                name=f"u_ub_{nid}",
            )
            model.addConstr(
                self.u[nid] >= visit,
                name=f"u_lb_{nid}",
            )

        for resource in core.RESOURCE_NAMES:
            budget = scen.budget(resource)
            if not math.isfinite(budget):
                continue
            model.addConstr(
                gp.quicksum(
                    scen.resource_increment(i, j, b, bp)[resource]
                    * self.q[(i, j, b, bp)]
                    for i, j, b, bp in self.transition_arcs
                )
                <= budget,
                name=f"budget_{resource}",
            )

        gamma = cfg.max_contiguous_service_deficit_m
        self.h = None
        if gamma is not None and math.isfinite(float(gamma)):
            gamma = float(gamma)
            if gamma < 0.0:
                raise ValueError(
                    "max_contiguous_service_deficit_m must be nonnegative."
                )
            self.h = model.addVars(
                self.state_nodes,
                lb=0.0,
                ub=gamma,
                vtype=GRB.CONTINUOUS,
                name="h",
            )
            for nid, b in self.state_nodes:
                if b != "b0" or not scen.is_cruise_node(nid):
                    model.addConstr(
                        self.h[(nid, b)] == 0.0,
                        name=f"h_reset_{nid}_{b}",
                    )
                else:
                    model.addConstr(
                        self.h[(nid, b)] <= gamma * self.z[(nid, b)],
                        name=f"h_visit_{nid}_{b}",
                    )

            max_step = max(
                (
                    scen.cruise_edge_distance_m(i, j)
                    for i, j in scen.edges
                ),
                default=0.0,
            )
            big_m = gamma + max_step
            for i, j, b, bp in self.transition_arcs:
                if bp != "b0" or not scen.is_cruise_node(j):
                    continue
                distance = scen.cruise_edge_distance_m(i, j)
                model.addConstr(
                    self.h[(j, bp)]
                    >= self.h[(i, b)]
                    + distance
                    - big_m * (1.0 - self.q[(i, j, b, bp)]),
                    name=f"h_acc_{i}_{j}_{b}_{bp}",
                )

        model.update()
        self.model = model

    def _record_callback(self, model: Any, where: int) -> None:
        if not self.record_history or where != GRB.Callback.MIP:
            return
        runtime = float(model.cbGet(GRB.Callback.RUNTIME))
        incumbent = float(model.cbGet(GRB.Callback.MIP_OBJBST))
        bound = float(model.cbGet(GRB.Callback.MIP_OBJBND))
        solutions = int(model.cbGet(GRB.Callback.MIP_SOLCNT))
        bound_value: Optional[float] = (
            None if abs(bound) >= GRB.INFINITY / 2 else bound
        )
        if incumbent >= GRB.INFINITY / 2:
            incumbent_value: Optional[float] = None
        else:
            incumbent_value = incumbent
        signature = (
            round(bound_value, 9) if bound_value is not None else -math.inf,
            round(incumbent_value, 9) if incumbent_value is not None else math.inf,
            solutions,
        )
        if signature == self._last_history_signature:
            return
        self._last_history_signature = signature
        absolute_gap = (
            max(0.0, incumbent_value - bound_value)
            if incumbent_value is not None and bound_value is not None
            else None
        )
        relative_gap = (
            absolute_gap / max(1.0, abs(incumbent_value))
            if absolute_gap is not None and incumbent_value is not None
            else None
        )
        self.history.append(
            {
                "runtime_sec": runtime,
                "lower_bound": bound_value,
                "upper_bound": incumbent_value,
                "absolute_gap": absolute_gap,
                "relative_gap": relative_gap,
                "solution_count": solutions,
            }
        )

    @staticmethod
    def _status_name(status: int) -> str:
        mapping = {
            GRB.LOADED: "loaded",
            GRB.OPTIMAL: "optimal",
            GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "infeasible_or_unbounded",
            GRB.UNBOUNDED: "unbounded",
            GRB.CUTOFF: "cutoff",
            GRB.ITERATION_LIMIT: "iteration_limit",
            GRB.NODE_LIMIT: "node_limit",
            GRB.TIME_LIMIT: "time_limit",
            GRB.SOLUTION_LIMIT: "solution_limit",
            GRB.INTERRUPTED: "interrupted",
            GRB.NUMERIC: "numeric",
            GRB.SUBOPTIMAL: "suboptimal",
            GRB.USER_OBJ_LIMIT: "user_objective_limit",
        }
        return mapping.get(status, f"status_{status}")

    def _selected_solution(self) -> Dict[str, Any]:
        selected = [
            transition
            for transition in self.transition_arcs
            if self.q[transition].X > 0.5
        ]
        outgoing: Dict[State, Transition] = {}
        for transition in selected:
            i, _, b, _ = transition
            key = (i, b)
            if key in outgoing:
                raise RuntimeError(
                    f"Direct MILP extraction found branching at state {key}."
                )
            outgoing[key] = transition

        current: State = ("S", self.states_by_node["S"][0])
        path_nodes = ["S"]
        path_edges: List[Tuple[str, str]] = []
        chosen_bs: Dict[str, str] = {"S": current[1]}
        selected_transitions: List[Transition] = []
        seen_nodes = {"S"}
        while current[0] != "D":
            transition = outgoing.get(current)
            if transition is None:
                raise RuntimeError(
                    f"Direct MILP path extraction stopped at state {current}."
                )
            i, j, b, bp = transition
            if i != current[0] or b != current[1]:
                raise RuntimeError("Inconsistent direct-MILP transition chain.")
            if j in seen_nodes:
                raise RuntimeError(
                    f"Direct MILP extraction found a spatial cycle at {j}."
                )
            seen_nodes.add(j)
            path_nodes.append(j)
            path_edges.append((i, j))
            chosen_bs[j] = bp
            selected_transitions.append(transition)
            current = (j, bp)

        if len(selected_transitions) != len(selected):
            raise RuntimeError(
                "Direct MILP selected disconnected state transitions."
            )

        resources = {resource: 0.0 for resource in core.RESOURCE_NAMES}
        current_segment = 0.0
        max_segment = 0.0
        for i, j, b, bp in selected_transitions:
            increments = self.scen.resource_increment(i, j, b, bp)
            for resource in resources:
                resources[resource] += increments[resource]
            if increments["service_deficit"] > 0.0:
                current_segment += increments["service_deficit"]
            else:
                current_segment = 0.0
            max_segment = max(max_segment, current_segment)

        return {
            "path_nodes": path_nodes,
            "path_edges": path_edges,
            "chosen_bs": chosen_bs,
            "selected_state_transitions": selected_transitions,
            "flight_cost": sum(
                self.scen.flight_cost[edge] for edge in path_edges
            ),
            "resources": resources,
            "max_contiguous_service_deficit_m": max_segment,
        }

    def solve(self) -> Dict[str, Any]:
        solve_started = time.perf_counter()
        self.model.optimize(self._record_callback)
        solve_runtime = time.perf_counter() - solve_started
        status = int(self.model.Status)
        solution_count = int(self.model.SolCount)
        best_solution = self._selected_solution() if solution_count > 0 else None
        objective = float(self.model.ObjVal) if solution_count > 0 else None
        objective_bound = None
        if status not in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
            candidate_bound = float(self.model.ObjBound)
            if abs(candidate_bound) < GRB.INFINITY / 2:
                objective_bound = candidate_bound
        absolute_gap = (
            max(0.0, objective - objective_bound)
            if objective is not None and objective_bound is not None
            else None
        )
        relative_gap = (
            absolute_gap / max(1.0, abs(objective))
            if absolute_gap is not None and objective is not None
            else None
        )
        certified = bool(
            solution_count > 0
            and (
                status == GRB.OPTIMAL
                or (
                    absolute_gap is not None
                    and absolute_gap <= self.cfg.certification_absolute_gap
                )
                or (
                    relative_gap is not None
                    and relative_gap <= self.cfg.certification_relative_gap
                )
            )
        )

        if objective_bound is not None:
            final_signature = (
                round(objective_bound, 9),
                round(objective, 9) if objective is not None else math.inf,
                solution_count,
            )
            if final_signature != self._last_history_signature:
                self.history.append(
                    {
                        "runtime_sec": solve_runtime,
                        "lower_bound": objective_bound,
                        "upper_bound": objective,
                        "absolute_gap": absolute_gap,
                        "relative_gap": relative_gap,
                        "solution_count": solution_count,
                    }
                )

        return {
            "method": "M0_DIRECT_STATE_EXPANDED_MILP",
            "direct_milp_version": DIRECT_MILP_VERSION,
            "status": self._status_name(status),
            "gurobi_status": status,
            "has_incumbent": solution_count > 0,
            "solution_count": solution_count,
            "is_certified_optimal": certified,
            "objective": objective,
            "objective_bound": objective_bound,
            "final_absolute_gap": absolute_gap,
            "final_relative_gap": relative_gap,
            "best_solution": best_solution,
            "build_runtime_sec": self.build_runtime_sec,
            "solve_runtime_sec": solve_runtime,
            "runtime_sec": self.build_runtime_sec + solve_runtime,
            "history": list(self.history),
            "model_statistics": {
                "spatial_nodes": len(self.scen.node_ids),
                "spatial_edges": len(self.scen.edges),
                "node_state_pairs": len(self.state_nodes),
                "state_transition_arcs": len(self.transition_arcs),
                "variables": int(self.model.NumVars),
                "binary_variables": int(self.model.NumBinVars),
                "continuous_variables": int(
                    self.model.NumVars - self.model.NumBinVars
                ),
                "constraints": int(self.model.NumConstrs),
                "nonzeros": int(self.model.NumNZs),
            },
            "config": asdict(self.cfg),
        }


def solve_direct_milp(
    scen: core.IndexedScenario,
    *,
    time_limit_sec: Optional[float] = None,
    record_history: bool = True,
) -> Dict[str, Any]:
    """Convenience wrapper used by validation and benchmark drivers."""

    return StateExpandedMILPSolver(
        scen,
        time_limit_sec=time_limit_sec,
        record_history=record_history,
    ).solve()
