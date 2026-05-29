"""
mapd_cbs_solver.py — Online MAPD solver with MA-CBS(B) local planner
====================================================================

Architecture:
  1. Target selection (assignment layer):
     - Carrying orders → deliver (closest, earliest deadline, highest priority)
     - Idle or has capacity → pickup (congestion-aware reward scoring)
     - Deconflict pickup assignments (no two shippers target same unpicked order)

  2. Local MAPF via MA-CBS(B):
     - Short-horizon planner from current positions to selected targets
     - 150ms time limit per call
     - On timeout/failure: fallback to independent BFS next-move

  3. Action emission:
     - op=1 only when next position is the pickup target
     - op=2 only when next position is the delivery target
     - op=0 otherwise

Congestion-aware assignment (v2):
  - Spatial density penalty: discourages multiple shippers converging on same area
  - Corridor bottleneck penalty: penalizes pickups at narrow chokepoints
  - Target clustering penalty: penalizes assigning targets close to already-assigned ones
  - C-scaled: penalties scale with agent count — near zero for C≤2
  - Capped: total discount never exceeds 30% of base score
"""

from __future__ import annotations

import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

from env import (
    DeliveryEnv,
    Order,
    Shipper,
    delivery_reward,
    is_valid_cell,
    manhattan,
    valid_next_pos,
)
from solvers.solver import Solver

try:
    from solvers.macbs import MACBSSolver
except ImportError:
    from macbs import MACBSSolver

# ---------------------------------------------------------------------------
# Types and constants
# ---------------------------------------------------------------------------
Move = str
Position = Tuple[int, int]
Action = Tuple[Move, int]

INF = 10**9
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")
MOVE_DELTAS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1), "S": (0, 0)}

# ---------------------------------------------------------------------------
# Congestion-aware assignment hyperparameters (v2 — tuned)
# ---------------------------------------------------------------------------
CONGESTION_RADIUS = 4       # BFS radius for spatial density counting
CLUSTER_RADIUS = 5          # Radius for target clustering penalty
CORRIDOR_DEGREE_THRESH = 2  # Cells with ≤ this many neighbors are "corridor"

# Weighted combination for congestion discount
DENSITY_WEIGHT = 0.4        # Weight for spatial density metric
CORRIDOR_WEIGHT = 0.2       # Weight for corridor chokepoint metric
CLUSTER_WEIGHT = 0.4        # Weight for target clustering metric

# Hard cap: never reduce score by more than this fraction
MAX_CONGESTION_DISCOUNT = 0.30

# ---------------------------------------------------------------------------
# Commit horizon / replanning parameters
# ---------------------------------------------------------------------------
K_COMMIT = 2                # Default committed steps before replan
OSCILLATION_WINDOW = 6      # Target history window for oscillation detection
LOCK_DURATION = 4           # Forced commitment after oscillation detected
TERMINAL_RESERVATION_HORIZON = 35
USE_CBS_BYPASS = True
USE_CBS_CONFLICT_SELECTION = True
USE_CBS_CG_HEURISTIC = True
USE_EXACT_PICKUP_ASSIGNMENT = True
EXACT_PICKUP_MIN_SHIPPERS = 4
EXACT_PICKUP_TOP_K = 4
EXACT_PICKUP_MAX_BRANCH_SHIPPERS = 5
USE_ENROUTE_BUNDLE_PICKUP = True
USE_ZERO_DETOUR_BUNDLE_PICKUP = True
BUNDLE_MAX_SHIPPERS = 4
BUNDLE_MAX_DETOUR = 2
BUNDLE_MIN_SLACK = 4
USE_SLACK_BASED_PICKUP_URGENCY = True
USE_LATE_PICKUP_PENALTY = True
LATE_PICKUP_MIN_MULTIPLIER = 0.85
LATE_PICKUP_MAX_GEOMETRY_PRESSURE = 0.75
USE_MEDIUM_DENSITY_HOPELESS_DEFER = True
MEDIUM_DENSITY_SHIPPERS = 4
HOPELESS_PICKUP_LATENESS_LIMIT = 3
USE_SHORT_HORIZON_FEASIBLE_RESCUE = True
SHORT_HORIZON_TIGHT_NEW_SLACK = 4
USE_SCORE_BASED_RETARGET = True
SCORE_RETARGET_MIN_SHIPPERS = 5
SCORE_RETARGET_MAX_HORIZON = 800
SCORE_RETARGET_RATIO = 1.35
SCORE_RETARGET_MAX_EXTRA_DIST = 1
SCORE_RETARGET_SLACK_TOLERANCE = 2
USE_LONG_HORIZON_SCORE_RETARGET = True
LONG_HORIZON_SCORE_RETARGET_RATIO = 2.00
LONG_HORIZON_SCORE_RETARGET_MAX_EXTRA_DIST = 1
LONG_HORIZON_SCORE_RETARGET_SLACK_TOLERANCE = 1
LONG_HORIZON_STRICT_RETARGET_RATIO = 2.50
LONG_HORIZON_STRICT_RETARGET_MAX_EXTRA_DIST = 0
LONG_HORIZON_STRICT_RETARGET_SLACK_TOLERANCE = 0
LONG_HORIZON_RETARGET_MAX_AVG_SRC_DST = 55.0
USE_PICKUP_CONGESTION_DISCOUNT = True
USE_SELECTIVE_CLUSTERING = True
BUNDLE_DETOUR_HIGH_DENSITY = 0



class MAPDCBSSolver(Solver):
    """
    Online MAPD solver using congestion-aware target assignment + MA-CBS(B) local planner.
    """

    method_name = "MAPD-CBS"

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        self.grid = self.env.observe()["grid"]
        # BFS distance caches (keyed by goal, returns {pos: dist})
        self._dist_from_goal: Dict[Position, Dict[Position, int]] = {}
        # Next-move cache for BFS fallback
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}
        # Reverse-BFS heuristic cache shared by rolling-horizon CBS instances.
        self._macbs_dist_maps: Dict[Position, List[List[int]]] = {}
        # Precomputed cell degree map for corridor detection
        self._degree_map: Dict[Position, int] = {}
        self._precompute_degree_map()

        # ---------- Congestion logging metrics ----------
        self._step_nearby_counts: List[float] = []   # avg nearby agents per step
        self._cbs_calls: int = 0
        self._cbs_fallback_count: int = 0
        self._cbs_total_time: float = 0.0
        self._global_cbs_count: int = 0
        self._cbs_prefix_safe_returns: int = 0
        self._cbs_bypass_count: int = 0
        self._total_conflicts_detected: int = 0

        # ---------- Deep CBS instrumentation metrics ----------
        self._expanded_ct_nodes: int = 0
        self._low_level_calls: int = 0
        self._cardinal_conflicts: int = 0
        self._semi_cardinal_conflicts: int = 0
        self._non_cardinal_conflicts: int = 0
        self._merge_count: int = 0
        self._max_meta_agent_size: int = 1
        self._prioritized_fallback_calls: int = 0
        self._prioritized_fallback_successes: int = 0
        self._total_root_soc: int = 0
        self._total_final_soc: int = 0
        self._total_detour_steps: int = 0
        self._total_wait_steps: int = 0

        # ---------- Deadline slack tracking ----------
        self._step_slacks_before_cbs: List[float] = []
        self._step_slacks_after_cbs: List[float] = []

        # ---------- Commit horizon & hybrid replanning state ----------
        # Per-shipper committed plan: shipper_id -> List[Action] (move, op)
        self._committed_plans: Dict[int, List[Action]] = {}
        # Per-shipper current target: shipper_id -> (goal_pos, op_type, order_id_or_None)
        self._current_targets: Dict[int, Tuple[Position, int, Optional[int]]] = {}
        # Per-shipper target history for oscillation detection
        self._target_history: Dict[int, List[Position]] = {}
        # Per-shipper oscillation lock countdown
        self._osc_lock: Dict[int, int] = {}
        # Track the expected position of each shipper at start of next step: shipper_id -> Position
        self._expected_positions: Dict[int, Position] = {}
        # Track how many steps have been executed since last replan: shipper_id -> int
        self._steps_since_replan: Dict[int, int] = {}

        # ---------- Replanning metrics ----------
        self._replan_count: int = 0
        self._oscillation_count: int = 0
        self._commit_executions: int = 0  # steps where committed plan was used
        self._late_pickup_penalty_active: bool = True
        self._zero_detour_bundle_active: bool = True
        self._visible_avg_src_dst: float = 0.0

    # ------------------------------------------------------------------
    # Precomputation
    # ------------------------------------------------------------------

    def _precompute_degree_map(self) -> None:
        """
        Build degree map: for each free cell, count how many valid
        orthogonal neighbors it has. Cells with degree ≤ CORRIDOR_DEGREE_THRESH
        are corridor/chokepoint cells.
        """
        grid = self.grid
        rows = len(grid)
        cols = len(grid[0]) if rows > 0 else 0
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] != 0:
                    continue
                degree = 0
                for move in MOVES:
                    nxt = valid_next_pos((r, c), move, grid)
                    if nxt != (r, c):
                        degree += 1
                self._degree_map[(r, c)] = degree

    # ------------------------------------------------------------------
    # Replanning and Commit Horizon Helpers
    # ------------------------------------------------------------------

    def _needs_replan(self, shipper: Shipper, obs: dict) -> Tuple[bool, str]:
        """
        Check all reactive triggers for a shipper.
        Returns (needs_replan, reason_str).
        """
        sid = shipper.id
        orders = obs["orders"]
        t = obs["t"]
        T = obs["T"]
        shippers = obs.get("shippers", [shipper])

        # Trigger 0: Oscillation lock.
        # If shipper is under oscillation lock, we force-commit to current plan/target!
        # Unless target is invalidated or we mismatch position.
        lock_active = self._osc_lock.get(sid, 0) > 0

        # Trigger 1: Position Mismatch (Critical Safety Trigger)
        expected_pos = self._expected_positions.get(sid, shipper.position)
        if shipper.position != expected_pos:
            return True, "POSITION_MISMATCH"

        # Trigger 2: Target Invalidated (Critical Safety Trigger)
        curr_target = self._current_targets.get(sid)
        if curr_target is not None:
            goal_pos, target_op, order_id = curr_target
            if order_id is not None:
                if target_op == 1:
                    order = orders.get(order_id)
                    if order is None or (order.picked and order.carrier != sid) or order.delivered:
                        return True, "TARGET_INVALIDATED"
                elif target_op == 2:
                    if order_id not in shipper.bag:
                        return True, "TARGET_INVALIDATED"

        # If lock is active, do not allow non-critical replans
        if lock_active:
            plan = self._committed_plans.get(sid, [])
            if len(plan) > 0:
                return False, "LOCK_ACTIVE"

        # Trigger 3: Commit plan exhausted
        plan = self._committed_plans.get(sid, [])
        if not plan:
            return True, "COMMIT_EXHAUSTED"

        # Trigger 4: Carried order near deadline
        for oid in shipper.bag:
            if oid in orders:
                order = orders[oid]
                if not order.delivered:
                    dist_to_delivery = self._distance(shipper.position, (order.ex, order.ey))
                    if order.et - t <= 3 * dist_to_delivery + 2:
                        if curr_target is None or curr_target[1] != 2 or curr_target[2] != oid:
                            return True, "NEAR_DEADLINE"

        # Trigger 5: Opportunistic replan for closer/urgent unpicked orders
        # Block if the shipper has executed fewer than K_COMMIT steps on the current plan
        if curr_target is not None and curr_target[1] == 1:
            if self._steps_since_replan.get(sid, 0) >= K_COMMIT:
                goal_pos = curr_target[0]
                curr_order_id = curr_target[2]
                dist_to_current = self._distance(shipper.position, goal_pos)
                w_carried = sum(orders[oid].w for oid in shipper.bag if oid in orders)

                # Get priority and slack of current target order
                curr_order_p = 1
                curr_slack = INF
                if curr_order_id is not None and curr_order_id in orders:
                    curr_order = orders[curr_order_id]
                    curr_order_p = curr_order.p
                    dist_curr_pickup_to_deliver = self._distance((curr_order.sx, curr_order.sy), (curr_order.ex, curr_order.ey))
                    curr_slack = curr_order.et - (t + dist_to_current + dist_curr_pickup_to_deliver)

                if (
                    USE_SHORT_HORIZON_FEASIBLE_RESCUE
                    and len(shippers) >= SCORE_RETARGET_MIN_SHIPPERS
                    and T <= SCORE_RETARGET_MAX_HORIZON
                    and curr_slack < 0
                ):
                    for order in orders.values():
                        if (
                            order.id == curr_order_id
                            or order.picked
                            or order.delivered
                            or len(shipper.bag) >= shipper.K_max
                            or w_carried + order.w > shipper.W_max
                        ):
                            continue
                        dist_to_new = self._distance(shipper.position, (order.sx, order.sy))
                        dist_new_to_delivery = self._distance(
                            (order.sx, order.sy), (order.ex, order.ey)
                        )
                        if t + dist_to_new + dist_new_to_delivery <= order.et:
                            return True, "FEASIBLE_ORDER_AVAILABLE"

                if (
                    USE_SHORT_HORIZON_FEASIBLE_RESCUE
                    and len(shippers) >= SCORE_RETARGET_MIN_SHIPPERS
                    and T <= SCORE_RETARGET_MAX_HORIZON
                ):
                    for oid in obs.get("new_order_ids", []):
                        order = orders.get(oid)
                        if (
                            order is None
                            or order.picked
                            or order.delivered
                            or len(shipper.bag) >= shipper.K_max
                            or w_carried + order.w > shipper.W_max
                        ):
                            continue
                        dist_to_new = self._distance(shipper.position, (order.sx, order.sy))
                        dist_new_to_delivery = self._distance(
                            (order.sx, order.sy), (order.ex, order.ey)
                        )
                        new_slack = order.et - (t + dist_to_new + dist_new_to_delivery)
                        if 0 <= new_slack <= SHORT_HORIZON_TIGHT_NEW_SLACK:
                            return True, "NEW_TIGHT_FEASIBLE_ORDER"

                # 5.1. Extreme Urgency: scan ALL active unpicked orders in the queue to save dying packages
                for order in orders.values():
                    if order.picked or order.delivered:
                        continue
                    if len(shipper.bag) < shipper.K_max and w_carried + order.w <= shipper.W_max:
                        dist_to_new = self._distance(shipper.position, (order.sx, order.sy))
                        # Only consider if we are extremely close (<= 3) or it is closer than our current target
                        if dist_to_new <= 3 or dist_to_new < dist_to_current:
                            dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                            est_delivery_new = t + dist_to_new + dist_pickup_to_deliver

                            # Only save if we can deliver it on-time
                            if est_delivery_new <= order.et:
                                new_slack = order.et - est_delivery_new
                                # Extreme Urgency threshold: new order has very low slack, and is more urgent than our current target
                                if new_slack <= 3 and new_slack < curr_slack:
                                    return True, "EXTREMELY_URGENT_ORDER"

                # 5.2. Score-based retarget: compare with the same pickup utility used by assignment.
                short_horizon_retarget = (
                    USE_SCORE_BASED_RETARGET
                    and T <= SCORE_RETARGET_MAX_HORIZON
                )
                long_horizon_retarget = (
                    USE_LONG_HORIZON_SCORE_RETARGET
                    and T > SCORE_RETARGET_MAX_HORIZON
                )
                if (
                    len(shippers) >= SCORE_RETARGET_MIN_SHIPPERS
                    and (short_horizon_retarget or long_horizon_retarget)
                    and curr_order_id is not None
                    and curr_order_id in orders
                ):
                    if short_horizon_retarget:
                        retarget_ratio = SCORE_RETARGET_RATIO
                        max_extra_dist = SCORE_RETARGET_MAX_EXTRA_DIST
                        slack_tolerance = SCORE_RETARGET_SLACK_TOLERANCE
                    elif (
                        self._late_pickup_penalty_active
                        and self._visible_avg_src_dst <= LONG_HORIZON_RETARGET_MAX_AVG_SRC_DST
                    ):
                        retarget_ratio = LONG_HORIZON_SCORE_RETARGET_RATIO
                        max_extra_dist = LONG_HORIZON_SCORE_RETARGET_MAX_EXTRA_DIST
                        slack_tolerance = LONG_HORIZON_SCORE_RETARGET_SLACK_TOLERANCE
                    else:
                        retarget_ratio = LONG_HORIZON_STRICT_RETARGET_RATIO
                        max_extra_dist = LONG_HORIZON_STRICT_RETARGET_MAX_EXTRA_DIST
                        slack_tolerance = LONG_HORIZON_STRICT_RETARGET_SLACK_TOLERANCE
                    curr_order = orders[curr_order_id]
                    other_positions = [
                        other.position for other in shippers if other.id != sid
                    ]
                    current_score = self._estimate_pickup_value(
                        shipper,
                        curr_order,
                        t,
                        T,
                        other_positions,
                        [],
                        len(shippers),
                        [],
                    )
                    if current_score > 0:
                        for order in orders.values():
                            if order.id == curr_order_id or order.picked or order.delivered:
                                continue
                            if len(shipper.bag) >= shipper.K_max or w_carried + order.w > shipper.W_max:
                                continue
                            dist_to_new = self._distance(shipper.position, (order.sx, order.sy))
                            if dist_to_new > dist_to_current + max_extra_dist:
                                continue
                            dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                            new_slack = order.et - (t + dist_to_new + dist_pickup_to_deliver)
                            if new_slack + slack_tolerance < curr_slack:
                                continue
                            new_score = self._estimate_pickup_value(
                                shipper,
                                order,
                                t,
                                T,
                                other_positions,
                                [],
                                len(shippers),
                                [],
                            )
                            if new_score >= retarget_ratio * current_score:
                                return True, "SCORE_BASED_RETARGET"

                # 5.3. Proximity and Priority: ONLY scan BRAND NEW orders to maintain long-term stability and prevent dithering!
                for oid in obs.get("new_order_ids", []):
                    if oid in orders:
                        order = orders[oid]
                        if len(shipper.bag) < shipper.K_max and w_carried + order.w <= shipper.W_max:
                            dist_to_new = self._distance(shipper.position, (order.sx, order.sy))
                            if dist_to_new < dist_to_current:
                                if order.p >= 2 and (dist_to_new < 4 or dist_to_current >= 6):
                                    return True, "NEW_HIGH_VALUE_ORDER"
                                elif order.p == 1 and dist_to_new <= 2 and dist_to_current >= 5:
                                    return True, "NEW_HIGH_VALUE_ORDER"

        return False, ""

    def _detect_oscillation(self, sid: int) -> bool:
        """Examine target history for target flip-flopping."""
        history = self._target_history.get(sid, [])
        if len(history) < 4:
            return False
        # Pattern 1: A-B-A-B
        if history[-1] == history[-3] and history[-2] == history[-4] and history[-1] != history[-2]:
            return True
        # Pattern 2: A-B-A-C-A
        if len(history) >= 5 and history[-1] == history[-3] and history[-3] == history[-5] and history[-1] != history[-2] and history[-1] != history[-4]:
            return True
        return False

    def _accumulate_cbs_stats(self, stats: dict) -> None:
        if not stats:
            return
        self._expanded_ct_nodes += stats.get("expanded_ct_nodes", 0)
        self._low_level_calls += stats.get("low_level_calls", 0)
        self._cardinal_conflicts += stats.get("cardinal_conflicts", 0)
        self._semi_cardinal_conflicts += stats.get("semi_cardinal_conflicts", 0)
        self._non_cardinal_conflicts += stats.get("non_cardinal_conflicts", 0)
        self._merge_count += stats.get("merge_count", 0)
        self._max_meta_agent_size = max(self._max_meta_agent_size, stats.get("max_meta_agent_size", 1))
        self._prioritized_fallback_calls += stats.get("prioritized_fallback_calls", 0)
        self._prioritized_fallback_successes += stats.get("prioritized_fallback_successes", 0)
        self._total_root_soc += stats.get("root_soc", 0)
        self._total_final_soc += stats.get("final_soc", 0)
        self._total_detour_steps += stats.get("detour_steps", 0)
        self._total_wait_steps += stats.get("wait_steps", 0)

    def _compute_slack_before(self, obs: dict) -> List[float]:
        t = obs["t"]
        orders = obs["orders"]
        shippers = obs["shippers"]
        slacks = []
        for order in orders.values():
            if order.delivered:
                continue
            if order.picked:
                carrier = next((s for s in shippers if order.id in s.bag), None)
                if carrier is not None:
                    dist = self._distance(carrier.position, (order.ex, order.ey))
                    if dist < INF:
                        slacks.append(order.et - (t + dist))
            else:
                closest_dist = min(
                    (self._distance(s.position, (order.sx, order.sy)) for s in shippers),
                    default=INF
                )
                dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                if closest_dist < INF and dist_pickup_to_deliver < INF:
                    slacks.append(order.et - (t + closest_dist + dist_pickup_to_deliver))
        return slacks

    def _compute_slack_prefix(self, obs: dict) -> List[float]:
        t = obs["t"]
        orders = obs["orders"]
        shippers = obs["shippers"]

        slacks = []
        for order in orders.values():
            if order.delivered:
                continue

            planned_t = None
            for shipper in shippers:
                sid = shipper.id
                if order.id in shipper.bag:
                    plan = self._committed_plans.get(sid, [])
                    curr_pos = shipper.position
                    step_count = 0
                    delivery_found = False
                    for move, op in plan:
                        step_count += 1
                        curr_pos = valid_next_pos(curr_pos, move, self.grid)
                        if op == 2 and curr_pos == (order.ex, order.ey):
                            planned_t = t + step_count
                            delivery_found = True
                            break
                    if not delivery_found:
                        planned_t = t + len(plan) + self._distance(curr_pos, (order.ex, order.ey))
                    break

                curr_target = self._current_targets.get(sid)
                if curr_target is not None and curr_target[2] == order.id and curr_target[1] == 1:
                    plan = self._committed_plans.get(sid, [])
                    curr_pos = shipper.position
                    step_count = 0
                    pickup_found = False
                    for move, op in plan:
                        step_count += 1
                        curr_pos = valid_next_pos(curr_pos, move, self.grid)
                        if op == 1 and curr_pos == (order.sx, order.sy):
                            pickup_found = True
                            break

                    dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                    if pickup_found:
                        planned_t = t + step_count + dist_pickup_to_deliver
                    else:
                        planned_t = t + len(plan) + self._distance(curr_pos, (order.sx, order.sy)) + dist_pickup_to_deliver
                    break

            if planned_t is not None:
                slacks.append(order.et - planned_t)
            else:
                closest_dist = min(
                    (self._distance(s.position, (order.sx, order.sy)) for s in shippers),
                    default=INF
                )
                dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                if closest_dist < INF and dist_pickup_to_deliver < INF:
                    slacks.append(order.et - (t + closest_dist + dist_pickup_to_deliver))
        return slacks

    def _path_to_actions(self, path: List[Tuple[int, int, int]], goal: Position, target_op: int) -> List[Action]:
        """Convert CBS timed path to a sequence of (move, op) actions."""
        actions: List[Action] = []
        if not path:
            return actions
        if len(path) == 1:
            pos = (path[0][0], path[0][1])
            op = target_op if pos == goal else 0
            actions.append(("S", op))
            return actions

        for i in range(len(path) - 1):
            cur = (path[i][0], path[i][1])
            nxt = (path[i+1][0], path[i+1][1])
            move = self._pos_to_move(cur, nxt)
            is_last = (i == len(path) - 2)
            op = target_op if (is_last and nxt == goal) else 0
            actions.append((move, op))
        return actions

    def _stable_reservation_constraints(
        self,
        stable_shipper: Shipper,
        replanning_count: int,
    ) -> List[Tuple[str, int, Position, Optional[Position], int]]:
        """Reserve a stable shipper path prefix for local CBS."""
        plan = self._committed_plans.get(stable_shipper.id, [])
        path = [stable_shipper.position]
        curr_pos = stable_shipper.position
        for move, _ in plan:
            curr_pos = valid_next_pos(curr_pos, move, self.grid)
            path.append(curr_pos)

        constraints: List[Tuple[str, int, Position, Optional[Position], int]] = []
        for local_idx in range(replanning_count):
            for t_idx, pos_t in enumerate(path):
                constraints.append(("vertex", local_idx, pos_t, None, t_idx))
                if t_idx > 0:
                    pos_prev = path[t_idx - 1]
                    constraints.append(("edge", local_idx, pos_t, pos_prev, t_idx))
            final_pos = path[-1]
            for t_idx in range(len(path), TERMINAL_RESERVATION_HORIZON):
                constraints.append(("vertex", local_idx, final_pos, None, t_idx))
        return constraints

    # ------------------------------------------------------------------
    # BFS utilities
    # ------------------------------------------------------------------

    def _bfs_dist_map(self, goal: Position) -> Dict[Position, int]:
        """Reverse BFS from goal. Returns {pos: distance_to_goal}."""
        if goal in self._dist_from_goal:
            return self._dist_from_goal[goal]
        dist: Dict[Position, int] = {goal: 0}
        q: deque[Position] = deque([goal])
        while q:
            cur = q.popleft()
            d = dist[cur]
            for move in MOVES:
                nxt = valid_next_pos(cur, move, self.grid)
                if nxt != cur and nxt not in dist:
                    dist[nxt] = d + 1
                    q.append(nxt)
        self._dist_from_goal[goal] = dist
        return dist

    def _distance(self, start: Position, goal: Position) -> int:
        """True BFS distance from start to goal on the grid."""
        if start == goal:
            return 0
        dm = self._bfs_dist_map(goal)
        return dm.get(start, INF)

    def _neighbors(self, pos: Position) -> List[Tuple[Move, Position]]:
        """Valid (move, next_pos) pairs from pos."""
        result = []
        for move in MOVES:
            nxt = valid_next_pos(pos, move, self.grid)
            if nxt != pos:
                result.append((move, nxt))
        return result

    def _next_move_bfs(self, start: Position, goal: Position) -> Move:
        """First move on shortest BFS path from start to goal."""
        if start == goal:
            return "S"
        key = (start, goal)
        if key in self._next_move_cache:
            return self._next_move_cache[key]

        dm = self._bfs_dist_map(goal)
        d = dm.get(start, INF)
        if d >= INF:
            self._next_move_cache[key] = "S"
            return "S"

        # Greedy descent: pick neighbor with dist = d-1
        for move, nxt in self._neighbors(start):
            if dm.get(nxt, INF) == d - 1:
                self._next_move_cache[key] = move
                return move

        self._next_move_cache[key] = "S"
        return "S"

    def _move_towards(self, pos: Position, goal: Position) -> Tuple[Move, Position]:
        """Get (move, resulting_position) for one step towards goal."""
        move = self._next_move_bfs(pos, goal)
        nxt = valid_next_pos(pos, move, self.grid)
        return move, nxt

    # ------------------------------------------------------------------
    # Congestion metrics (v2 — lightweight, C-scaled, capped)
    # ------------------------------------------------------------------

    def _compute_congestion_discount(
        self,
        pickup_pos: Position,
        other_positions: List[Position],
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> float:
        """
        Compute a congestion discount factor in [0, MAX_CONGESTION_DISCOUNT].

        Returns 0.0 when no penalty is needed (e.g., few agents).
        The final score is: base_score * (1.0 - discount).

        Design principles:
          - C-scaled: with C≤2 agents, returns 0 (no penalty)
          - Saturating functions prevent extreme values
          - Hard-capped to avoid dominating the base reward signal
          - O(C) per call — no path retracing
        """
        # Scale factor: congestion matters more with more agents
        # C=2 → 0.0, C=3 → 0.33, C=4 → 0.67, C=5 → 1.0
        scale = max(0.0, min(1.0, (num_shippers - 2) / 3.0))
        if scale <= 0.0:
            return 0.0

        # Precompute BFS distance map from pickup (cached)
        pickup_dm = self._bfs_dist_map(pickup_pos)

        # --- Metric 1: Spatial density (ρ) ---
        # Count agents and assigned targets within CONGESTION_RADIUS
        rho = 0.0
        for pos in other_positions:
            if pickup_dm.get(pos, INF) <= CONGESTION_RADIUS:
                rho += 1.0
        for target in assigned_targets:
            if pickup_dm.get(target, INF) <= CONGESTION_RADIUS:
                rho += 1.0
        # Saturating: 0→0, 1→0.33, 2→0.5, 4→0.67
        density_score = rho / (rho + 2.0)

        # --- Metric 2: Corridor chokepoint (O(1) — no path retrace) ---
        # Simply check if the pickup cell itself is a corridor/chokepoint
        pickup_degree = self._degree_map.get(pickup_pos, 4)
        corridor_score = 1.0 if pickup_degree <= CORRIDOR_DEGREE_THRESH else 0.0

        # --- Metric 3: Target clustering (τ) ---
        tau = 0.0
        clustering_targets = (
            assigned_pickup_targets
            if (USE_SELECTIVE_CLUSTERING and assigned_pickup_targets is not None)
            else assigned_targets
        )
        for target in clustering_targets:
            d = pickup_dm.get(target, INF)
            if d < CLUSTER_RADIUS:
                tau += (CLUSTER_RADIUS - d) / CLUSTER_RADIUS
        # Saturating: 0→0, 1→0.4, 2→0.57, 3→0.67
        cluster_score = tau / (tau + 1.5)

        # Weighted combination → raw discount
        raw_discount = (
            DENSITY_WEIGHT * density_score
            + CORRIDOR_WEIGHT * corridor_score
            + CLUSTER_WEIGHT * cluster_score
        )

        # Apply C-scale and hard cap
        return min(MAX_CONGESTION_DISCOUNT, raw_discount * scale)

    # ------------------------------------------------------------------
    # Target selection
    # ------------------------------------------------------------------

    def _optimize_delivery(
        self,
        start_pos: Position,
        start_t: int,
        carried_orders: List[Order],
        T: int,
    ) -> Tuple[float, Dict[int, int]]:
        """
        Find the permutation of carried_orders that maximizes total delivery reward.
        Returns (max_reward, delivery_times_dict).
        """
        if not carried_orders:
            return 0.0, {}

        dest_to_orders: Dict[Position, List[Order]] = {}
        for o in carried_orders:
            dest = (o.ex, o.ey)
            dest_to_orders.setdefault(dest, []).append(o)

        dests = list(dest_to_orders.keys())

        import itertools
        best_reward = -INF
        best_times = {}

        for perm in itertools.permutations(dests):
            curr_pos = start_pos
            curr_t = start_t
            reward = 0.0
            times = {}
            for dest in perm:
                dist = self._distance(curr_pos, dest)
                if dist >= INF:
                    reward = -INF
                    break
                curr_t += dist
                for o in dest_to_orders[dest]:
                    reward += delivery_reward(o, curr_t, T)
                    times[o.id] = curr_t
                curr_pos = dest

            if reward > best_reward:
                best_reward = reward
                best_times = times

        return best_reward, best_times

    def _select_delivery_target(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        t: int,
        T: int,
    ) -> Optional[Order]:
        """
        Select which carried order to deliver next using reward-optimal permutation search.
        """
        carried = [
            orders[oid]
            for oid in shipper.bag
            if oid in orders and not orders[oid].delivered
        ]
        if not carried:
            return None

        if len(carried) == 1:
            return carried[0]

        dest_to_orders: Dict[Position, List[Order]] = {}
        for o in carried:
            dest = (o.ex, o.ey)
            dest_to_orders.setdefault(dest, []).append(o)

        dests = list(dest_to_orders.keys())

        import itertools
        best_reward = -1.0
        best_first_dest = None
        best_perm = None

        for perm in itertools.permutations(dests):
            curr_pos = shipper.position
            curr_t = t
            reward = 0.0
            for dest in perm:
                dist = self._distance(curr_pos, dest)
                if dist >= INF:
                    reward = -INF
                    break
                curr_t += dist
                for o in dest_to_orders[dest]:
                    reward += delivery_reward(o, curr_t, T)
                curr_pos = dest

            if reward > best_reward:
                best_reward = reward
                best_first_dest = perm[0]
                best_perm = perm
            elif reward == best_reward and perm:
                if best_first_dest is not None:
                    d1 = self._distance(shipper.position, perm[0])
                    d2 = self._distance(shipper.position, best_first_dest)
                    if d1 < d2:
                        best_first_dest = perm[0]
                        best_perm = perm

        if best_first_dest is None:
            return min(
                carried,
                key=lambda o: (
                    self._distance(shipper.position, (o.ex, o.ey)),
                    o.et,
                    -o.p,
                    o.id,
                ),
            )

        candidates = dest_to_orders[best_first_dest]
        return min(candidates, key=lambda o: (o.et, -o.p, o.id))

    def _select_enroute_bundle_pickup(
        self,
        shipper: Shipper,
        delivery_order: Order,
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        other_positions: List[Position],
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> Optional[Order]:
        """
        Pick up a nearby order if it doesn't jeopardize any carried orders,
        has a small detour, and increases our total expected reward.
        """
        if not USE_ENROUTE_BUNDLE_PICKUP or len(shipper.bag) >= shipper.K_max:
            return None

        zero_detour_only = num_shippers > BUNDLE_MAX_SHIPPERS
        if zero_detour_only and (
            not USE_ZERO_DETOUR_BUNDLE_PICKUP
            or not self._zero_detour_bundle_active
        ):
            return None

        carried = [
            orders[oid]
            for oid in shipper.bag
            if oid in orders and not orders[oid].delivered
        ]
        if not carried:
            return None

        curr_opt_reward, curr_del_times = self._optimize_delivery(
            shipper.position, t, carried, T
        )
        if curr_opt_reward < 0:
            return None

        delivery_pos = (delivery_order.ex, delivery_order.ey)
        direct_delivery_dist = self._distance(shipper.position, delivery_pos)
        if direct_delivery_dist >= INF:
            return None

        carried_weight = sum(o.w for o in carried)
        best_score = -INF
        best_order = None

        for order in orders.values():
            if order.id in shipper.bag:
                continue
            if order.id in reserved or order.picked or order.delivered:
                continue
            if carried_weight + order.w > shipper.W_max:
                continue

            pickup_pos = (order.sx, order.sy)
            dist_to_pickup = self._distance(shipper.position, pickup_pos)
            pickup_to_delivery = self._distance(pickup_pos, delivery_pos)
            if dist_to_pickup >= INF or pickup_to_delivery >= INF:
                continue

            detour = dist_to_pickup + pickup_to_delivery - direct_delivery_dist
            latest_delivery_t = t + dist_to_pickup + pickup_to_delivery
            if zero_detour_only:
                allowed_detour = 0
            else:
                allowed_detour = BUNDLE_MAX_DETOUR if num_shippers <= 2 else BUNDLE_DETOUR_HIGH_DENSITY
            if detour > allowed_detour:
                continue
            if delivery_order.et - latest_delivery_t < BUNDLE_MIN_SLACK:
                continue

            t_pickup = t + dist_to_pickup
            new_bag = carried + [order]

            new_opt_reward, new_del_times = self._optimize_delivery(
                pickup_pos, t_pickup, new_bag, T
            )
            if new_opt_reward < 0:
                continue

            # Strict Jeopardy Constraint
            jeopardy = False
            for o in carried:
                t_del_old = curr_del_times[o.id]
                t_del_new = new_del_times[o.id]
                if t_del_new > max(o.et, t_del_old):
                    jeopardy = True
                    break

            if jeopardy:
                continue

            if new_del_times[order.id] > order.et:
                continue

            gain = new_opt_reward - curr_opt_reward
            if gain <= 0:
                continue

            discount = 0.0
            if USE_PICKUP_CONGESTION_DISCOUNT:
                discount = self._compute_congestion_discount(
                    pickup_pos, other_positions, assigned_targets, num_shippers, assigned_pickup_targets
                )
            score = (gain / max(1, dist_to_pickup)) * (1.0 - discount)

            if score > best_score:
                best_score = score
                best_order = order

        return best_order

    def _estimate_pickup_value(
        self,
        shipper: Shipper,
        order: Order,
        t: int,
        T: int,
        other_positions: List[Position],
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> float:
        """
        Estimate net value of picking up this order with congestion awareness.
        Higher is better. Returns negative infinity for infeasible.
        """
        dist_to_pickup = self._distance(shipper.position, (order.sx, order.sy))
        if dist_to_pickup >= INF:
            return -INF

        dist_pickup_to_deliver = self._distance(
            (order.sx, order.sy), (order.ex, order.ey)
        )
        if dist_pickup_to_deliver >= INF:
            return -INF

        total_travel = dist_to_pickup + dist_pickup_to_deliver
        est_delivery_t = t + total_travel

        # With four shippers, chasing substantially overdue pickups blocks scarce
        # capacity long enough to lose feasible arrivals. Denser maps still gain
        # more from completing late high-value work, so keep this gate narrow.
        if (
            USE_MEDIUM_DENSITY_HOPELESS_DEFER
            and num_shippers == MEDIUM_DENSITY_SHIPPERS
            and est_delivery_t > order.et + HOPELESS_PICKUP_LATENESS_LIMIT
        ):
            return -INF

        # Estimate reward at estimated delivery time
        est_reward = delivery_reward(order, est_delivery_t, T)

        # Tight travel slack is a better online urgency signal than absolute et.
        if USE_SLACK_BASED_PICKUP_URGENCY:
            slack = order.et - est_delivery_t
            urgency = 1.0 / max(1, slack + 1) if slack >= 0 else 2.0
        else:
            urgency = 1.0 / max(1, order.et - t) if order.et > t else 2.0

        # Base score (empty travel is weighted more heavily to encourage closer pickups)
        score_travel = 1.3 * dist_to_pickup + dist_pickup_to_deliver
        if score_travel == 0:
            score_travel = 1
        base_score = est_reward * (1.0 + urgency) * order.p / score_travel
        if USE_LATE_PICKUP_PENALTY and self._late_pickup_penalty_active:
            base_score *= self._late_pickup_multiplier(
                order,
                t,
                est_delivery_t,
                total_travel,
            )

        # --- Congestion discount (v2: additive, capped, C-scaled) ---
        pickup_pos = (order.sx, order.sy)
        discount = 0.0
        suppress_congestion_for_rescue = (
            USE_SHORT_HORIZON_FEASIBLE_RESCUE
            and num_shippers >= SCORE_RETARGET_MIN_SHIPPERS
            and T <= SCORE_RETARGET_MAX_HORIZON
        )
        if USE_PICKUP_CONGESTION_DISCOUNT and not suppress_congestion_for_rescue:
            discount = self._compute_congestion_discount(
                pickup_pos, other_positions, assigned_targets, num_shippers, assigned_pickup_targets
            )

        score = base_score * (1.0 - discount)
        return score

    def _late_pickup_multiplier(
        self,
        order: Order,
        t: int,
        est_delivery_t: int,
        total_travel: int,
    ) -> float:
        slack = order.et - est_delivery_t
        if slack >= 0:
            return 1.0

        lateness = -slack
        scale = max(1, total_travel, order.et - t)
        pressure = lateness / (lateness + scale)
        return max(LATE_PICKUP_MIN_MULTIPLIER, 1.0 - 0.6 * pressure)

    def _should_apply_late_pickup_penalty(self, orders: Dict[int, Order]) -> bool:
        total_pressure = 0.0
        total_src_dst = 0.0
        count = 0
        for order in orders.values():
            if order.picked or order.delivered:
                continue
            window = max(1, order.et - order.appear_t)
            src_dst = self._distance((order.sx, order.sy), (order.ex, order.ey))
            if src_dst >= INF:
                continue
            total_pressure += src_dst / window
            total_src_dst += src_dst
            count += 1

        if count == 0:
            self._visible_avg_src_dst = 0.0
            return True
        self._visible_avg_src_dst = total_src_dst / count
        avg_pressure = total_pressure / count
        return avg_pressure <= LATE_PICKUP_MAX_GEOMETRY_PRESSURE

    def _select_pickup_target(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        other_positions: List[Position],
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> Optional[Order]:
        """
        Select best unpicked order to go pick up (congestion-aware).
        Must satisfy K_max and W_max constraints.
        """
        candidates: List[Tuple[float, Order]] = []

        w_carried = sum(orders[oid].w for oid in shipper.bag if oid in orders)

        for order in orders.values():
            if order.id in reserved:
                continue
            if order.picked or order.delivered:
                continue
            # Check capacity constraints
            if len(shipper.bag) >= shipper.K_max:
                continue
            if w_carried + order.w > shipper.W_max:
                continue

            val = self._estimate_pickup_value(
                shipper, order, t, T,
                other_positions, assigned_targets, num_shippers, assigned_pickup_targets
            )
            if val <= -INF:
                continue
            candidates.append((val, order))

        if not candidates:
            return None

        # Sort by value descending, break ties by (-priority, et, id)
        candidates.sort(key=lambda x: (-x[0], -x[1].p, x[1].et, x[1].id))
        return candidates[0][1]

    def _assign_pickups_global(
        self,
        pickup_shippers: List[Shipper],
        all_shippers: List[Shipper],
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> Tuple[Dict[int, Order], float, int]:
        """Greedily match pending pickup shippers by pair value, not shipper id."""
        assignments: Dict[int, Order] = {}
        pending = {shipper.id: shipper for shipper in pickup_shippers}
        nearby_sum = 0.0
        nearby_count = 0

        if assigned_pickup_targets is None:
            assigned_pickup_targets = []

        while pending:
            best_pair: Optional[Tuple[Shipper, Order, float]] = None
            best_key: Optional[Tuple[float, int, int, int, int]] = None

            for shipper in pending.values():
                other_positions = [
                    other.position for other in all_shippers if other.id != shipper.id
                ]
                carried_weight = sum(
                    orders[oid].w for oid in shipper.bag if oid in orders
                )
                for order in orders.values():
                    if order.id in reserved or order.picked or order.delivered:
                        continue
                    if len(shipper.bag) >= shipper.K_max:
                        continue
                    if carried_weight + order.w > shipper.W_max:
                        continue

                    score = self._estimate_pickup_value(
                        shipper,
                        order,
                        t,
                        T,
                        other_positions,
                        assigned_targets,
                        num_shippers,
                        assigned_pickup_targets,
                    )
                    if score <= -INF:
                        continue
                    key = (score, order.p, -order.et, -order.id, -shipper.id)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_pair = shipper, order, score

            if best_pair is None:
                break

            shipper, order, _ = best_pair
            pickup_pos = (order.sx, order.sy)
            assignments[shipper.id] = order
            assigned_targets.append(pickup_pos)
            assigned_pickup_targets.append(pickup_pos)
            reserved.add(order.id)
            pending.pop(shipper.id)

            pickup_dm = self._bfs_dist_map(pickup_pos)
            nearby_sum += sum(
                1
                for other in all_shippers
                if other.id != shipper.id
                and pickup_dm.get(other.position, INF) <= CONGESTION_RADIUS
            )
            nearby_count += 1

        return assignments, nearby_sum, nearby_count

    def _pickup_candidates(
        self,
        shipper: Shipper,
        all_shippers: List[Shipper],
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        assigned_targets: List[Position],
        num_shippers: int,
        limit: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> List[Order]:
        other_positions = [
            other.position for other in all_shippers if other.id != shipper.id
        ]
        carried_weight = sum(orders[oid].w for oid in shipper.bag if oid in orders)
        candidates: List[Tuple[float, Order]] = []
        for order in orders.values():
            if order.id in reserved or order.picked or order.delivered:
                continue
            if len(shipper.bag) >= shipper.K_max:
                continue
            if carried_weight + order.w > shipper.W_max:
                continue
            score = self._estimate_pickup_value(
                shipper,
                order,
                t,
                T,
                other_positions,
                assigned_targets,
                num_shippers,
                assigned_pickup_targets,
            )
            if score <= -INF:
                continue
            candidates.append((score, order))
        candidates.sort(key=lambda item: (-item[0], -item[1].p, item[1].et, item[1].id))
        if (
            USE_SHORT_HORIZON_FEASIBLE_RESCUE
            and num_shippers >= SCORE_RETARGET_MIN_SHIPPERS
            and T <= SCORE_RETARGET_MAX_HORIZON
        ):
            feasible_candidates = [
                item
                for item in candidates
                if t
                + self._distance(shipper.position, (item[1].sx, item[1].sy))
                + self._distance((item[1].sx, item[1].sy), (item[1].ex, item[1].ey))
                <= item[1].et
            ]
            if feasible_candidates:
                candidates = feasible_candidates
        return [order for _, order in candidates[:limit]]

    def _generate_pickup_candidates(
        self,
        pickup_shippers: List[Shipper],
        all_shippers: List[Shipper],
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
        limit_k: int = 3,
    ) -> List[Tuple[Dict[int, Order], float]]:
        if not pickup_shippers:
            return [({}, 0.0)]

        candidates = []

        # 1. Candidate 1: The standard greedy assignment
        r1 = set(reserved)
        at1 = list(assigned_targets)
        apt1 = list(assigned_pickup_targets) if assigned_pickup_targets is not None else []
        a1, _, _ = self._assign_pickups_global(
            pickup_shippers, all_shippers, orders, r1, t, T, at1, num_shippers, apt1
        )

        # Compute its heuristic score
        s1 = 0.0
        for sid, order in a1.items():
            other_positions = [other.position for other in all_shippers if other.id != sid]
            s1 += self._estimate_pickup_value(
                next(s for s in all_shippers if s.id == sid),
                order, t, T, other_positions, assigned_targets, num_shippers, assigned_pickup_targets
            )
        candidates.append((a1, s1))

        # If we only want 1 candidate or if a1 is empty, we can stop
        if limit_k <= 1 or not a1:
            return candidates

        # Let's generate alternative candidates by excluding one of the assignments from a1
        assigned_pairs = []
        for sid, order in a1.items():
            other_positions = [other.position for other in all_shippers if other.id != sid]
            score = self._estimate_pickup_value(
                next(s for s in all_shippers if s.id == sid),
                order, t, T, other_positions, assigned_targets, num_shippers, assigned_pickup_targets
            )
            assigned_pairs.append((sid, order, score))

        # Sort by score descending
        assigned_pairs.sort(key=lambda x: -x[2])

        # We will exclude the top assigned pairs one-by-one to force alternative assignments
        for idx in range(min(len(assigned_pairs), limit_k - 1)):
            exclude_sid, exclude_order, _ = assigned_pairs[idx]

            # Run greedy with the excluded order reserved (effectively excluding it from being picked)
            r_alt = set(reserved)
            r_alt.add(exclude_order.id)
            at_alt = list(assigned_targets)
            apt_alt = list(assigned_pickup_targets) if assigned_pickup_targets is not None else []

            a_alt, _, _ = self._assign_pickups_global(
                pickup_shippers, all_shippers, orders, r_alt, t, T, at_alt, num_shippers, apt_alt
            )

            # Compute heuristic score of this alternative assignment
            s_alt = 0.0
            for sid, order in a_alt.items():
                other_positions = [other.position for other in all_shippers if other.id != sid]
                s_alt += self._estimate_pickup_value(
                    next(s for s in all_shippers if s.id == sid),
                    order, t, T, other_positions, assigned_targets, num_shippers, assigned_pickup_targets
                )
            candidates.append((a_alt, s_alt))

        # De-duplicate candidates
        seen = set()
        unique_candidates = []
        for assign_dict, score in candidates:
            frozen = tuple(sorted((sid, order.id) for sid, order in assign_dict.items()))
            if frozen not in seen:
                seen.add(frozen)
                unique_candidates.append((assign_dict, score))

        # Sort unique candidates by score descending
        unique_candidates.sort(key=lambda x: -x[1])
        return unique_candidates[:limit_k]

    def _assign_pickups_exact(
        self,
        pickup_shippers: List[Shipper],
        all_shippers: List[Shipper],
        orders: Dict[int, Order],
        reserved: set,
        t: int,
        T: int,
        assigned_targets: List[Position],
        num_shippers: int,
        assigned_pickup_targets: Optional[List[Position]] = None,
    ) -> Optional[Tuple[Dict[int, Order], float, int]]:
        """Search small top-k pickup matchings before falling back to greedy."""
        if (
            not pickup_shippers
            or num_shippers < EXACT_PICKUP_MIN_SHIPPERS
            or len(pickup_shippers) > EXACT_PICKUP_MAX_BRANCH_SHIPPERS
        ):
            return None

        ordered_shippers = sorted(pickup_shippers, key=lambda shipper: shipper.id)
        if assigned_pickup_targets is None:
            assigned_pickup_targets = []

        candidates = {
            shipper.id: self._pickup_candidates(
                shipper,
                all_shippers,
                orders,
                reserved,
                t,
                T,
                assigned_targets,
                num_shippers,
                EXACT_PICKUP_TOP_K,
                assigned_pickup_targets,
            )
            for shipper in ordered_shippers
        }
        if not any(candidates.values()):
            return None

        best_score = -INF
        best_key: Optional[Tuple[int, ...]] = None
        best_assignment: Dict[int, Order] = {}
        chosen: Dict[int, Order] = {}
        used_orders = set(reserved)

        def assignment_key() -> Tuple[int, ...]:
            return tuple(chosen[s.id].id if s.id in chosen else INF for s in ordered_shippers)

        def dfs(index: int, score: float, target_positions: List[Position], pickup_positions: List[Position]) -> None:
            nonlocal best_score, best_key, best_assignment
            if index >= len(ordered_shippers):
                key = assignment_key()
                if score > best_score or (
                    score == best_score and (best_key is None or key < best_key)
                ):
                    best_score = score
                    best_key = key
                    best_assignment = dict(chosen)
                return

            shipper = ordered_shippers[index]
            other_positions = [
                other.position for other in all_shippers if other.id != shipper.id
            ]
            for order in candidates[shipper.id]:
                if order.id in used_orders:
                    continue
                value = self._estimate_pickup_value(
                    shipper,
                    order,
                    t,
                    T,
                    other_positions,
                    target_positions,
                    num_shippers,
                    pickup_positions,
                )
                if value <= -INF:
                    continue
                used_orders.add(order.id)
                chosen[shipper.id] = order
                dfs(
                    index + 1,
                    score + value,
                    target_positions + [(order.sx, order.sy)],
                    pickup_positions + [(order.sx, order.sy)],
                )
                chosen.pop(shipper.id)
                used_orders.remove(order.id)

            # Skipping is necessary when not every shipper has a useful candidate.
            dfs(index + 1, score, target_positions, pickup_positions)

        dfs(0, 0.0, list(assigned_targets), list(assigned_pickup_targets))
        if not best_assignment:
            return None

        nearby_sum = 0.0
        nearby_count = 0
        for shipper in ordered_shippers:
            order = best_assignment.get(shipper.id)
            if order is None:
                continue
            pickup_pos = (order.sx, order.sy)
            assigned_targets.append(pickup_pos)
            assigned_pickup_targets.append(pickup_pos)
            reserved.add(order.id)
            pickup_dm = self._bfs_dist_map(pickup_pos)
            nearby_sum += sum(
                1
                for other in all_shippers
                if other.id != shipper.id
                and pickup_dm.get(other.position, INF) <= CONGESTION_RADIUS
            )
            nearby_count += 1
        return best_assignment, nearby_sum, nearby_count

    # ------------------------------------------------------------------
    # Core decision logic
    # ------------------------------------------------------------------

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        orders: Dict[int, Order] = obs["orders"]
        shippers: List[Shipper] = obs["shippers"]
        t: int = obs["t"]
        T: int = obs["T"]
        num_shippers: int = len(shippers)
        self._late_pickup_penalty_active = self._should_apply_late_pickup_penalty(orders)
        self._zero_detour_bundle_active = self._late_pickup_penalty_active

        sorted_shippers = sorted(shippers, key=lambda s: s.id)

        # 1. Determine which shippers need a replan
        replan_needed = set()
        for shipper in sorted_shippers:
            needs, reason = self._needs_replan(shipper, obs)
            if needs:
                replan_needed.add(shipper.id)

        # 2. If any shipper needs a replan, trigger a full planning cycle
        if replan_needed:
            self._replan_count += 1

            # Calculate slack before planning
            slacks_before = self._compute_slack_before(obs)
            if slacks_before:
                self._step_slacks_before_cbs.append(sum(slacks_before) / len(slacks_before))

            # Phase 1: Assign targets
            targets: Dict[int, Tuple[Position, int, Optional[int]]] = {}
            reserved_pickups: set = set()
            assigned_targets: List[Position] = []
            assigned_pickup_targets: List[Position] = []

            # Step 1.1: Persist targets for stable shippers
            for shipper in sorted_shippers:
                if shipper.id not in replan_needed and shipper.id in self._current_targets:
                    goal_pos, target_op, order_id = self._current_targets[shipper.id]
                    targets[shipper.id] = (goal_pos, target_op, order_id)
                    assigned_targets.append(goal_pos)
                    if target_op == 1 and order_id is not None:
                        reserved_pickups.add(order_id)
                        assigned_pickup_targets.append(goal_pos)

            # Step 1.2: Assign new targets for replanning shippers
            step_nearby_sum = 0.0
            step_nearby_count = 0

            pickup_shippers: List[Shipper] = []
            for shipper in sorted_shippers:
                if shipper.id not in replan_needed and shipper.id in self._current_targets:
                    continue

                # Priority 1: carrying shippers keep delivery-first semantics.
                delivery_order = self._select_delivery_target(shipper, orders, t, T)
                if delivery_order is not None:
                    other_positions = [
                        other.position
                        for other in sorted_shippers
                        if other.id != shipper.id
                    ]
                    bundle_pickup = self._select_enroute_bundle_pickup(
                        shipper,
                        delivery_order,
                        orders,
                        reserved_pickups,
                        t,
                        T,
                        other_positions,
                        assigned_targets,
                        num_shippers,
                        assigned_pickup_targets,
                    )
                    if bundle_pickup is not None:
                        pickup_pos = (bundle_pickup.sx, bundle_pickup.sy)
                        targets[shipper.id] = (
                            pickup_pos,
                            1,
                            bundle_pickup.id,
                        )
                        reserved_pickups.add(bundle_pickup.id)
                        assigned_targets.append(pickup_pos)
                        assigned_pickup_targets.append(pickup_pos)
                        pickup_dm = self._bfs_dist_map(pickup_pos)
                        step_nearby_sum += sum(
                            1
                            for pos in other_positions
                            if pickup_dm.get(pos, INF) <= CONGESTION_RADIUS
                        )
                        step_nearby_count += 1
                        continue
                    targets[shipper.id] = (
                        (delivery_order.ex, delivery_order.ey),
                        2,
                        delivery_order.id,
                    )
                    assigned_targets.append((delivery_order.ex, delivery_order.ey))
                    continue
                pickup_shippers.append(shipper)

            # Create copies of collections before standard greedy match runs (in case we need alternative candidates)
            reserved_pickups_init = set(reserved_pickups)
            assigned_targets_init = list(assigned_targets)
            assigned_pickup_targets_init = list(assigned_pickup_targets)

            # Step 1.3: Run standard greedy match or exact match for pickup shippers (baseline anchor)
            exact_res = None
            if USE_EXACT_PICKUP_ASSIGNMENT:
                exact_res = self._assign_pickups_exact(
                    pickup_shippers, sorted_shippers, orders, reserved_pickups, t, T,
                    assigned_targets, num_shippers, assigned_pickup_targets
                )
            if exact_res is not None:
                pickup_assignments, step_nearby_sum, step_nearby_count = exact_res
            else:
                pickup_assignments, step_nearby_sum, step_nearby_count = self._assign_pickups_global(
                    pickup_shippers, sorted_shippers, orders, reserved_pickups, t, T,
                    assigned_targets, num_shippers, assigned_pickup_targets
                )

            for shipper in pickup_shippers:
                pickup_order = pickup_assignments.get(shipper.id)
                if pickup_order is None:
                    targets[shipper.id] = (shipper.position, 0, None)
                    continue
                targets[shipper.id] = (
                    (pickup_order.sx, pickup_order.sy),
                    1,
                    pickup_order.id,
                )

            # Phase 2: Build reservation-table light constraints and run CBS for replanning shippers
            replanning_ids = sorted(list(replan_needed))
            shippers_dict = {s.id: s for s in sorted_shippers}

            # Map from stable shippers to their planned paths (so we can avoid them)
            external_constraints = []
            for stable_sid in sorted_shippers:
                if stable_sid.id not in replan_needed:
                    external_constraints.extend(
                        self._stable_reservation_constraints(
                            stable_sid,
                            len(replanning_ids),
                        )
                    )

            # Run standard CBS solve on the baseline anchor (time_limit = 0.15s)
            cbs_agents = [(shippers_dict[sid].position, targets[sid][0]) for sid in replanning_ids]
            cbs = MACBSSolver(self.grid, cbs_agents, self._macbs_dist_maps)
            self._cbs_calls += 1
            cbs_start = time.time()
            cbs_paths = cbs.solve(
                B=3,
                time_limit=0.15,
                external_constraints=frozenset(external_constraints),
                use_bypass=USE_CBS_BYPASS,
                use_conflict_selection=USE_CBS_CONFLICT_SELECTION,
                use_cg_heuristic=USE_CBS_CG_HEURISTIC,
            )
            cbs_elapsed = time.time() - cbs_start
            self._cbs_total_time += cbs_elapsed

            best_candidate_for_nearby = pickup_assignments

            # Phase 3: Populate committed plans with multi-level fallbacks
            if cbs_paths is not None:
                # Level 1: Standard local CBS succeeded! Commit immediately
                try:
                    from solvers.macbs import _detect_first_conflict
                    conflict = _detect_first_conflict(cbs_paths)
                    if conflict is not None:
                        self._total_conflicts_detected += 1
                except ImportError:
                    pass

                for idx, sid in enumerate(replanning_ids):
                    shipper = shippers_dict[sid]
                    path = cbs_paths.get(idx)
                    goal, target_op, order_id = targets[sid]

                    if path is not None:
                        actions_list = self._path_to_actions(path, goal, target_op)
                    else:
                        move, next_pos = self._move_towards(shipper.position, goal)
                        op = target_op if next_pos == goal else 0
                        actions_list = [(move, op)]
                        self._cbs_fallback_count += 1

                    self._committed_plans[sid] = actions_list
                    self._steps_since_replan[sid] = 0
                    self._current_targets[sid] = (goal, target_op, order_id)

                    history = self._target_history.setdefault(sid, [])
                    history.append(goal)
                    if len(history) > OSCILLATION_WINDOW:
                        history.pop(0)

                    if self._detect_oscillation(sid):
                        self._oscillation_count += 1
                        self._osc_lock[sid] = LOCK_DURATION

                self._accumulate_cbs_stats(cbs.last_stats)
                self._cbs_prefix_safe_returns += int(
                    bool(cbs.last_stats.get("returned_prefix_safe", False))
                )
                self._cbs_bypass_count += int(cbs.last_stats.get("bypass_count", 0))

            else:
                # Level 2: Standard local CBS failed. Try global CBS (no external constraints, time_limit = 0.15s)
                agents_for_cbs = [(shipper.position, targets[shipper.id][0]) for shipper in sorted_shippers]
                cbs_global = MACBSSolver(self.grid, agents_for_cbs, self._macbs_dist_maps)
                self._cbs_calls += 1
                self._global_cbs_count += 1
                cbs_start_global = time.time()
                cbs_paths_global = cbs_global.solve(
                    B=3,
                    time_limit=0.15,
                    use_bypass=USE_CBS_BYPASS,
                    use_conflict_selection=USE_CBS_CONFLICT_SELECTION,
                    use_cg_heuristic=USE_CBS_CG_HEURISTIC,
                )
                self._cbs_total_time += time.time() - cbs_start_global

                if cbs_paths_global is not None:
                    # Global CBS succeeded! Commit immediately
                    try:
                        from solvers.macbs import _detect_first_conflict
                        conflict = _detect_first_conflict(cbs_paths_global)
                        if conflict is not None:
                            self._total_conflicts_detected += 1
                    except ImportError:
                        pass

                    for idx, shipper in enumerate(sorted_shippers):
                        path = cbs_paths_global.get(idx)
                        goal, target_op, order_id = targets[shipper.id]

                        if path is not None:
                            actions_list = self._path_to_actions(path, goal, target_op)
                        else:
                            move, next_pos = self._move_towards(shipper.position, goal)
                            op = target_op if next_pos == goal else 0
                            actions_list = [(move, op)]
                            self._cbs_fallback_count += 1

                        self._committed_plans[shipper.id] = actions_list
                        self._steps_since_replan[shipper.id] = 0
                        self._current_targets[shipper.id] = (goal, target_op, order_id)

                        history = self._target_history.setdefault(shipper.id, [])
                        history.append(goal)
                        if len(history) > OSCILLATION_WINDOW:
                            history.pop(0)

                        if self._detect_oscillation(shipper.id):
                            self._oscillation_count += 1
                            self._osc_lock[shipper.id] = LOCK_DURATION

                    self._accumulate_cbs_stats(cbs_global.last_stats)
                    self._cbs_prefix_safe_returns += int(
                        bool(cbs_global.last_stats.get("returned_prefix_safe", False))
                    )
                    self._cbs_bypass_count += int(cbs_global.last_stats.get("bypass_count", 0))

                else:
                    # BOTH Local and Global CBS failed on standard greedy!
                    # Level 3: Explore alternative coordinated target assignments
                    candidates = self._generate_pickup_candidates(
                        pickup_shippers,
                        sorted_shippers,
                        orders,
                        reserved_pickups_init,
                        t,
                        T,
                        assigned_targets_init,
                        num_shippers,
                        assigned_pickup_targets_init,
                        limit_k=3,
                    )

                    best_targets = None
                    best_cbs_paths = None
                    best_cbs_solver = None
                    best_cbs_elapsed = 0.0
                    best_score = -INF
                    best_candidate = pickup_assignments
                    best_heuristic_score = -INF

                    for pickup_assignment, heuristic_score in candidates:
                        candidate_targets = dict(targets)
                        for shipper in pickup_shippers:
                            if shipper.id in pickup_assignment:
                                order = pickup_assignment[shipper.id]
                                candidate_targets[shipper.id] = (
                                    (order.sx, order.sy),
                                    1,
                                    order.id,
                                )
                            else:
                                candidate_targets[shipper.id] = (shipper.position, 0, None)

                        # Solve CBS for this alternative
                        cbs_agents_alt = [(shippers_dict[sid].position, candidate_targets[sid][0]) for sid in replanning_ids]
                        cbs_alt = MACBSSolver(self.grid, cbs_agents_alt, self._macbs_dist_maps)
                        self._cbs_calls += 1
                        cbs_start_alt = time.time()
                        cbs_paths_alt = cbs_alt.solve(
                            B=3,
                            time_limit=0.10,
                            external_constraints=frozenset(external_constraints),
                            use_bypass=USE_CBS_BYPASS,
                            use_conflict_selection=USE_CBS_CONFLICT_SELECTION,
                            use_cg_heuristic=USE_CBS_CG_HEURISTIC,
                        )
                        cbs_elapsed_alt = time.time() - cbs_start_alt
                        self._cbs_total_time += cbs_elapsed_alt

                        # Score the alternative candidate
                        candidate_score = 0.0
                        if cbs_paths_alt is not None:
                            for idx, sid in enumerate(replanning_ids):
                                shipper = shippers_dict[sid]
                                goal_pos, target_op, order_id = candidate_targets[sid]
                                path = cbs_paths_alt.get(idx)
                                if path is not None:
                                    actual_travel_time = len(path) - 1
                                else:
                                    actual_travel_time = self._distance(shipper.position, goal_pos)

                                if order_id is not None:
                                    order = orders[order_id]
                                    if target_op == 2:
                                        t_delivery = t + actual_travel_time
                                        reward = delivery_reward(order, t_delivery, T)
                                        score = reward - 0.1 * actual_travel_time
                                    else:
                                        dist_pickup_to_deliver = self._distance((order.sx, order.sy), (order.ex, order.ey))
                                        t_delivery = t + actual_travel_time + dist_pickup_to_deliver
                                        reward = delivery_reward(order, t_delivery, T)
                                        score = reward - 0.1 * (actual_travel_time + dist_pickup_to_deliver)
                                    candidate_score += score
                                else:
                                    candidate_score -= 0.1 * actual_travel_time
                        else:
                            candidate_score = -10000.0 + heuristic_score

                        if candidate_score > best_score:
                            best_score = candidate_score
                            best_targets = candidate_targets
                            best_cbs_paths = cbs_paths_alt
                            best_cbs_solver = cbs_alt
                            best_cbs_elapsed = cbs_elapsed_alt
                            best_candidate = pickup_assignment
                            best_heuristic_score = heuristic_score

                    # If an alternative candidate successfully solved CBS, commit to it!
                    # BUT only if it is economically viable (heuristic score >= 85% of optimal standard greedy)
                    s1 = candidates[0][1] if candidates else 0.0
                    is_economically_viable = (best_heuristic_score >= 0.85 * s1) if s1 > 0 else True

                    if best_cbs_paths is not None and is_economically_viable:
                        targets = best_targets
                        # Populate committed plans directly for the alternative candidate
                        for idx, sid in enumerate(replanning_ids):
                            shipper = shippers_dict[sid]
                            path = best_cbs_paths.get(idx)
                            goal, target_op, order_id = targets[sid]

                            if path is not None:
                                actions_list = self._path_to_actions(path, goal, target_op)
                            else:
                                move, next_pos = self._move_towards(shipper.position, goal)
                                op = target_op if next_pos == goal else 0
                                actions_list = [(move, op)]
                                self._cbs_fallback_count += 1

                            self._committed_plans[sid] = actions_list
                            self._steps_since_replan[sid] = 0
                            self._current_targets[sid] = (goal, target_op, order_id)

                            history = self._target_history.setdefault(sid, [])
                            history.append(goal)
                            if len(history) > OSCILLATION_WINDOW:
                                history.pop(0)

                            if self._detect_oscillation(sid):
                                self._oscillation_count += 1
                                self._osc_lock[sid] = LOCK_DURATION

                        self._accumulate_cbs_stats(best_cbs_solver.last_stats)
                        self._cbs_prefix_safe_returns += int(
                            bool(best_cbs_solver.last_stats.get("returned_prefix_safe", False))
                        )
                        self._cbs_bypass_count += int(best_cbs_solver.last_stats.get("bypass_count", 0))

                        best_candidate_for_nearby = best_candidate
                    else:
                        # Level 4: Fallback to independent BFS next-move for all replanning shippers
                        self._cbs_fallback_count += len(replanning_ids)
                        for sid in replanning_ids:
                            shipper = shippers_dict[sid]
                            goal, target_op, order_id = targets[sid]
                            move, next_pos = self._move_towards(shipper.position, goal)
                            op = target_op if next_pos == goal else 0

                            self._committed_plans[sid] = [(move, op)]
                            self._steps_since_replan[sid] = 0
                            self._current_targets[sid] = (goal, target_op, order_id)

                        best_candidate_for_nearby = pickup_assignments

            # Record congestion metrics for chosen candidate
            step_nearby_sum = 0.0
            step_nearby_count = 0
            for shipper in pickup_shippers:
                if shipper.id in best_candidate_for_nearby:
                    order = best_candidate_for_nearby[shipper.id]
                    pickup_pos = (order.sx, order.sy)
                    other_positions = [
                        other.position for other in sorted_shippers if other.id != shipper.id
                    ]
                    pickup_dm = self._bfs_dist_map(pickup_pos)
                    step_nearby_sum += sum(
                        1
                        for pos in other_positions
                        if pickup_dm.get(pos, INF) <= CONGESTION_RADIUS
                    )
                    step_nearby_count += 1
            if step_nearby_count > 0:
                self._step_nearby_counts.append(step_nearby_sum / step_nearby_count)

        # 3. Pop and execute the next action from the committed plans
        actions: Dict[int, Action] = {}
        for shipper in sorted_shippers:
            plan = self._committed_plans.get(shipper.id, [])
            if plan:
                action = plan.pop(0)
                actions[shipper.id] = action
                self._commit_executions += 1
                self._steps_since_replan[shipper.id] = self._steps_since_replan.get(shipper.id, 0) + 1

                if self._osc_lock.get(shipper.id, 0) > 0:
                    self._osc_lock[shipper.id] -= 1

                move, op = action
                next_pos = valid_next_pos(shipper.position, move, self.grid)
                self._expected_positions[shipper.id] = next_pos
            else:
                actions[shipper.id] = ("S", 0)
                self._expected_positions[shipper.id] = shipper.position

        # Calculate slack after planning prefix
        if replan_needed:
            slacks_after = self._compute_slack_prefix(obs)
            if slacks_after:
                self._step_slacks_after_cbs.append(sum(slacks_after) / len(slacks_after))

        return actions

    def _pos_to_move(self, cur: Position, nxt: Position) -> Move:
        """Determine move string from current position to adjacent next position."""
        dr = nxt[0] - cur[0]
        dc = nxt[1] - cur[1]
        for m, (mdr, mdc) in MOVE_DELTAS.items():
            if dr == mdr and dc == mdc:
                return m
        return "S"

    def _assert_visible_orders(self, obs: dict) -> None:
        t = obs["t"]
        for order in obs["orders"].values():
            release_t = getattr(
                order,
                "release_time",
                getattr(order, "st", getattr(order, "created_at", getattr(order, "appear_t", None))),
            )
            if release_t is not None:
                assert release_t <= t

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        start_time = time.time()
        obs = self.env.reset()
        self._assert_visible_orders(obs)

        # Reset logging metrics
        self._step_nearby_counts = []
        self._cbs_calls = 0
        self._cbs_fallback_count = 0
        self._cbs_total_time = 0.0
        self._global_cbs_count = 0
        self._cbs_prefix_safe_returns = 0
        self._cbs_bypass_count = 0
        self._total_conflicts_detected = 0

        # Reset deep CBS metrics
        self._expanded_ct_nodes = 0
        self._low_level_calls = 0
        self._cardinal_conflicts = 0
        self._semi_cardinal_conflicts = 0
        self._non_cardinal_conflicts = 0
        self._merge_count = 0
        self._max_meta_agent_size = 1
        self._prioritized_fallback_calls = 0
        self._prioritized_fallback_successes = 0
        self._total_root_soc = 0
        self._total_final_soc = 0
        self._total_detour_steps = 0
        self._total_wait_steps = 0

        # Reset slack variables
        self._step_slacks_before_cbs = []
        self._step_slacks_after_cbs = []

        # Reset replanning state
        self._committed_plans = {}
        self._current_targets = {}
        self._target_history = {}
        self._osc_lock = {}
        self._expected_positions = {}
        self._steps_since_replan = {}

        self._replan_count = 0
        self._oscillation_count = 0
        self._commit_executions = 0

        while not obs.get("done", False):
            try:
                actions = self._decide_actions(obs)
            except Exception:
                # Absolute safety net: if anything fails, do nothing
                actions = {s.id: ("S", 0) for s in obs["shippers"]}

            obs, _, done, _ = self.env.step(actions)
            self._assert_visible_orders(obs)
            if done:
                break

        elapsed = time.time() - start_time
        result = self.env.result(self.method_name, elapsed_sec=elapsed)

        # --- Append congestion benchmark metrics ---
        avg_nearby = (
            sum(self._step_nearby_counts) / len(self._step_nearby_counts)
            if self._step_nearby_counts
            else 0.0
        )
        T_steps = obs["t"]
        result["congestion_metrics"] = {
            "avg_nearby_agents": round(avg_nearby, 3),
            "cbs_calls": self._cbs_calls,
            "cbs_fallback_count": self._cbs_fallback_count,
            "cbs_fallback_rate": round(
                self._cbs_fallback_count / max(1, self._cbs_calls), 4
            ),
            "cbs_total_time_sec": round(self._cbs_total_time, 4),
            "cbs_avg_time_ms": round(
                1000 * self._cbs_total_time / max(1, self._cbs_calls), 2
            ),
            "global_cbs_count": self._global_cbs_count,
            "cbs_prefix_safe_returns": self._cbs_prefix_safe_returns,
            "cbs_bypass_count": self._cbs_bypass_count,
            "conflicts_detected": self._total_conflicts_detected,

            # --- New deep CBS stats ---
            "expanded_ct_nodes": self._expanded_ct_nodes,
            "avg_ct_nodes_expanded": round(self._expanded_ct_nodes / max(1, self._cbs_calls), 2),
            "low_level_calls": self._low_level_calls,
            "cardinal_conflicts": self._cardinal_conflicts,
            "semi_cardinal_conflicts": self._semi_cardinal_conflicts,
            "non_cardinal_conflicts": self._non_cardinal_conflicts,
            "merge_count": self._merge_count,
            "max_meta_agent_size": self._max_meta_agent_size,
            "prioritized_fallback_calls": self._prioritized_fallback_calls,
            "prioritized_fallback_successes": self._prioritized_fallback_successes,
            "total_root_soc": self._total_root_soc,
            "total_final_soc": self._total_final_soc,
            "total_detour_steps": self._total_detour_steps,
            "total_wait_steps": self._total_wait_steps,

            # --- Deadline slack ---
            "avg_slack_before_cbs": round(
                sum(self._step_slacks_before_cbs) / len(self._step_slacks_before_cbs)
                if self._step_slacks_before_cbs else 0.0, 2
            ),
            "avg_slack_after_cbs": round(
                sum(self._step_slacks_after_cbs) / len(self._step_slacks_after_cbs)
                if self._step_slacks_after_cbs else 0.0, 2
            )
        }

        result["replanning_metrics"] = {
            "total_steps": T_steps,
            "replan_count": self._replan_count,
            "replan_frequency": round(self._replan_count / max(1, T_steps), 4),
            "commit_executions": self._commit_executions,
            "commit_rate": round(self._commit_executions / max(1, T_steps * len(obs["shippers"])), 4),
            "oscillation_count": self._oscillation_count,
        }

        return result
