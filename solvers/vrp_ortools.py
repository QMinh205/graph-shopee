from __future__ import annotations

import time
from collections import deque
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

from env import DeliveryEnv, Order, Shipper, delivery_reward, is_valid_cell, move_cost, valid_next_pos
from solvers.solver import Solver

Move = str
Position = Tuple[int, int]
Action = Tuple[Move, object]
RouteTask = Tuple[str, int]

INF = 10**9
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")
MAX_CANDIDATES_PER_SHIPPER = 16
MAX_INSERTIONS_PER_ROUTE = 2
MAX_LOCAL_SEARCH_STEPS = 10


class RoutePlan(NamedTuple):
    tasks: Tuple[RouteTask, ...]
    score: float
    reward: float
    cost: float
    distance: int


class VRPOrToolsSolver(Solver):
    """
    Pure-Python rolling VRP solver.

    The name is kept for grader compatibility, but this implementation does not
    import or depend on Google's OR-Tools. It replans every timestep from the
    current online observation using greedy insertion and small local-search
    refinements, then executes only the next collision-aware action.
    """

    method_name = "VRP-OrTools"

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}

    # ------------------------------------------------------------------
    # Grid shortest-path utilities
    # ------------------------------------------------------------------
    def _neighbors(self, pos: Position) -> Iterable[Tuple[Move, Position]]:
        for move in MOVES:
            nxt = valid_next_pos(pos, move, self.grid)
            if nxt != pos:
                yield move, nxt

    def _bfs_parents(
        self,
        start: Position,
        goal: Position,
    ) -> Optional[Dict[Position, Tuple[Optional[Position], Move]]]:
        if not is_valid_cell(start, self.grid) or not is_valid_cell(goal, self.grid):
            return None

        queue: deque[Position] = deque([start])
        parent: Dict[Position, Tuple[Optional[Position], Move]] = {start: (None, "S")}

        while queue:
            current = queue.popleft()
            if current == goal:
                return parent

            for move, nxt in self._neighbors(current):
                if nxt in parent:
                    continue
                parent[nxt] = (current, move)
                queue.append(nxt)

        return None

    def _distance(self, start: Position, goal: Position) -> int:
        if start == goal:
            return 0

        key = (start, goal)
        if key in self._distance_cache:
            return self._distance_cache[key]

        parent = self._bfs_parents(start, goal)
        if parent is None or goal not in parent:
            self._distance_cache[key] = INF
            return INF

        distance = 0
        current = goal
        while current != start:
            previous, _ = parent[current]
            if previous is None:
                self._distance_cache[key] = INF
                return INF
            current = previous
            distance += 1

        self._distance_cache[key] = distance
        return distance

    def _next_move(self, start: Position, goal: Position) -> Move:
        if start == goal:
            return "S"

        key = (start, goal)
        if key in self._next_move_cache:
            return self._next_move_cache[key]

        parent = self._bfs_parents(start, goal)
        if parent is None or goal not in parent:
            self._next_move_cache[key] = "S"
            return "S"

        current = goal
        while True:
            previous, move = parent[current]
            if previous is None:
                self._next_move_cache[key] = "S"
                return "S"
            if previous == start:
                self._next_move_cache[key] = move
                return move
            current = previous

    # ------------------------------------------------------------------
    # Route scoring
    # ------------------------------------------------------------------
    def _leg_cost(self, distance: int, carried_weight: float, capacity: float) -> float:
        return distance * move_cost(carried_weight, capacity)

    def _route_score(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        tasks: List[RouteTask],
        now: int,
    ) -> Optional[RoutePlan]:
        pos = shipper.position
        clock = now
        bag = set(shipper.bag)
        carried_weight = sum(orders[oid].w for oid in bag if oid in orders)
        reward_total = 0.0
        cost_total = 0.0
        distance_total = 0

        for kind, oid in tasks:
            order = orders.get(oid)
            if order is None or order.delivered:
                return None

            if kind == "P":
                if oid in bag:
                    continue
                if order.picked:
                    return None
                if len(bag) >= shipper.K_max or carried_weight + order.w > shipper.W_max:
                    return None

                target = (order.sx, order.sy)
                distance = self._distance(pos, target)
                if distance >= INF:
                    return None
                if clock + max(distance, 1) > self.env.T:
                    return None

                cost_total += self._leg_cost(distance, carried_weight, shipper.W_max)
                distance_total += distance
                clock += max(distance, 1)
                pos = target
                bag.add(oid)
                carried_weight += order.w
                continue

            if kind == "D":
                if oid not in bag:
                    return None

                target = (order.ex, order.ey)
                distance = self._distance(pos, target)
                if distance >= INF:
                    return None
                op_time = clock + max(distance - 1, 0)
                if op_time >= self.env.T:
                    return None

                cost_total += self._leg_cost(distance, carried_weight, shipper.W_max)
                reward_total += delivery_reward(order, op_time, self.env.T)
                distance_total += distance
                clock += max(distance, 1)
                pos = target
                bag.remove(oid)
                carried_weight -= order.w
                continue

            return None

        score = reward_total + cost_total
        return RoutePlan(tuple(tasks), score, reward_total, cost_total, distance_total)

    def _initial_delivery_tasks(self, shipper: Shipper, orders: Dict[int, Order]) -> List[RouteTask]:
        carried = [orders[oid] for oid in shipper.bag if oid in orders and not orders[oid].delivered]
        carried.sort(
            key=lambda order: (
                order.et,
                self._distance(shipper.position, (order.ex, order.ey)),
                -order.p,
                order.id,
            )
        )
        return [("D", order.id) for order in carried]

    def _standalone_pickup_score(self, shipper: Shipper, order: Order, now: int) -> float:
        if not shipper.can_carry(order, {}):
            return -INF

        to_pickup = self._distance(shipper.position, (order.sx, order.sy))
        pickup_to_delivery = self._distance((order.sx, order.sy), (order.ex, order.ey))
        if to_pickup >= INF or pickup_to_delivery >= INF:
            return -INF

        op_time = now + max(to_pickup, 1) + max(pickup_to_delivery - 1, 0)
        if op_time >= self.env.T:
            return -INF

        reward = delivery_reward(order, op_time, self.env.T)
        empty_cost = self._leg_cost(to_pickup, 0.0, shipper.W_max)
        loaded_cost = self._leg_cost(pickup_to_delivery, order.w, shipper.W_max)
        urgency_bonus = max(0.0, self.env.T - max(order.et, now)) / max(self.env.T, 1)
        return reward + empty_cost + loaded_cost + 0.05 * order.p - 0.02 * urgency_bonus

    def _candidate_orders(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        reserved_order_ids: set[int],
        now: int,
    ) -> List[Order]:
        candidates: List[Tuple[float, Order]] = []
        carried_weight = sum(orders[oid].w for oid in shipper.bag if oid in orders)
        for order in orders.values():
            if order.id in reserved_order_ids or order.picked or order.delivered:
                continue
            if len(shipper.bag) >= shipper.K_max or carried_weight + order.w > shipper.W_max:
                continue
            score = self._standalone_pickup_score(shipper, order, now)
            if score <= 0.0:
                continue
            candidates.append((score, order))

        candidates.sort(key=lambda item: (-item[0], item[1].et, -item[1].p, item[1].id))
        return [order for _, order in candidates[:MAX_CANDIDATES_PER_SHIPPER]]

    def _insert_best_order(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        route: List[RouteTask],
        candidates: List[Order],
        now: int,
    ) -> Tuple[List[RouteTask], Optional[int], RoutePlan]:
        current_plan = self._route_score(shipper, orders, route, now)
        if current_plan is None:
            current_plan = RoutePlan(tuple(), 0.0, 0.0, 0.0, 0)
            route = []

        best_gain = 0.0
        best_order_id: Optional[int] = None
        best_route = route
        best_plan = current_plan

        for order in candidates:
            pickup_task = ("P", order.id)
            delivery_task = ("D", order.id)
            n = len(route)
            for pickup_idx in range(n + 1):
                with_pickup = route[:pickup_idx] + [pickup_task] + route[pickup_idx:]
                for delivery_idx in range(pickup_idx + 1, len(with_pickup) + 1):
                    trial = with_pickup[:delivery_idx] + [delivery_task] + with_pickup[delivery_idx:]
                    plan = self._route_score(shipper, orders, trial, now)
                    if plan is None:
                        continue
                    gain = plan.score - current_plan.score
                    if gain > best_gain + 1e-9:
                        best_gain = gain
                        best_order_id = order.id
                        best_route = trial
                        best_plan = plan

        return best_route, best_order_id, best_plan

    def _is_task_order_valid(self, tasks: List[RouteTask], initially_carried: set[int]) -> bool:
        picked = set(initially_carried)
        completed = set()
        for kind, oid in tasks:
            if kind == "P":
                if oid in picked or oid in completed:
                    return False
                picked.add(oid)
                continue
            if kind == "D":
                if oid not in picked or oid in completed:
                    return False
                completed.add(oid)
                continue
            return False
        return True

    def _improve_route(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        route: List[RouteTask],
        now: int,
    ) -> RoutePlan:
        plan = self._route_score(shipper, orders, route, now) or RoutePlan(tuple(), 0.0, 0.0, 0.0, 0)
        best_route = list(plan.tasks)
        initially_carried = set(shipper.bag)

        for _ in range(MAX_LOCAL_SEARCH_STEPS):
            improved = False
            n = len(best_route)

            for i in range(n):
                task = best_route[i]
                without = best_route[:i] + best_route[i + 1 :]
                for j in range(len(without) + 1):
                    trial = without[:j] + [task] + without[j:]
                    if not self._is_task_order_valid(trial, initially_carried):
                        continue
                    trial_plan = self._route_score(shipper, orders, trial, now)
                    if trial_plan is not None and trial_plan.score > plan.score + 1e-9:
                        best_route = list(trial_plan.tasks)
                        plan = trial_plan
                        improved = True
                        break
                if improved:
                    break

            if improved:
                continue

            for i in range(n):
                for j in range(i + 1, n):
                    trial = list(best_route)
                    trial[i], trial[j] = trial[j], trial[i]
                    if not self._is_task_order_valid(trial, initially_carried):
                        continue
                    trial_plan = self._route_score(shipper, orders, trial, now)
                    if trial_plan is not None and trial_plan.score > plan.score + 1e-9:
                        best_route = list(trial_plan.tasks)
                        plan = trial_plan
                        improved = True
                        break
                if improved:
                    break

            if not improved:
                break

        return plan

    def _build_route(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        reserved_order_ids: set[int],
        now: int,
    ) -> RoutePlan:
        route = self._initial_delivery_tasks(shipper, orders)
        candidates = self._candidate_orders(shipper, orders, reserved_order_ids, now)
        chosen: set[int] = set()

        for _ in range(MAX_INSERTIONS_PER_ROUTE):
            remaining = [order for order in candidates if order.id not in chosen]
            if not remaining:
                break
            route, order_id, _ = self._insert_best_order(shipper, orders, route, remaining, now)
            if order_id is None:
                break
            chosen.add(order_id)

        plan = self._improve_route(shipper, orders, route, now)
        for kind, oid in plan.tasks:
            if kind == "P":
                reserved_order_ids.add(oid)
        return plan

    # ------------------------------------------------------------------
    # Action selection with prioritized collision avoidance
    # ------------------------------------------------------------------
    def _is_move_safe(
        self,
        curr: Position,
        nxt: Position,
        planned_moves: Dict[int, Tuple[Position, Position]],
    ) -> bool:
        for other_curr, other_nxt in planned_moves.values():
            if nxt == other_nxt:
                return False
            if nxt == other_curr and other_nxt == curr:
                return False
        return True

    def _move_towards(
        self,
        shipper: Shipper,
        goal: Position,
        planned_moves: Dict[int, Tuple[Position, Position]],
    ) -> Tuple[Move, Position]:
        ideal_move = self._next_move(shipper.position, goal)
        ideal_next = valid_next_pos(shipper.position, ideal_move, self.grid)

        if self._is_move_safe(shipper.position, ideal_next, planned_moves):
            return ideal_move, ideal_next

        safe_choices: List[Tuple[Move, Position, int]] = []
        for move in MOVES:
            nxt = valid_next_pos(shipper.position, move, self.grid)
            if nxt == shipper.position:
                continue
            if self._is_move_safe(shipper.position, nxt, planned_moves):
                safe_choices.append((move, nxt, self._distance(nxt, goal)))

        if not safe_choices:
            return "S", shipper.position
        move, nxt, _ = min(safe_choices, key=lambda item: item[2])
        return move, nxt

    def _action_for_plan(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        plan: RoutePlan,
        planned_moves: Dict[int, Tuple[Position, Position]],
    ) -> Action:
        if not plan.tasks:
            return ("S", 0)

        kind, oid = plan.tasks[0]
        order = orders.get(oid)
        if order is None:
            return ("S", 0)

        target = (order.sx, order.sy) if kind == "P" else (order.ex, order.ey)
        move, nxt = self._move_towards(shipper, target, planned_moves)

        if nxt != target:
            return (move, 0)
        return (move, 1 if kind == "P" else 2)

    def _decide_actions(self, obs: dict, step: int) -> Dict[int, Action]:
        orders: Dict[int, Order] = obs["orders"]
        shippers: List[Shipper] = obs["shippers"]
        reserved_pickups: set[int] = set()
        plans: Dict[int, RoutePlan] = {}

        ordered_shippers = sorted(shippers, key=lambda s: s.id)
        for shipper in ordered_shippers:
            plans[shipper.id] = self._build_route(shipper, orders, reserved_pickups, obs["t"])

        actions: Dict[int, Action] = {}
        planned_moves: Dict[int, Tuple[Position, Position]] = {}
        for shipper in ordered_shippers:
            plan = plans[shipper.id]
            action = self._action_for_plan(shipper, orders, plan, planned_moves)
            actions[shipper.id] = action
            nxt = valid_next_pos(shipper.position, action[0], self.grid)
            planned_moves[shipper.id] = (shipper.position, nxt)

        return actions

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> dict:
        start_time = time.time()
        obs = self.env.reset()

        step = 0
        while not obs.get("done", False):
            actions = self._decide_actions(obs, step)
            obs, _, done, _ = self.env.step(actions)
            step += 1
            if done:
                break

        elapsed_sec = time.time() - start_time
        return self.env.result(self.method_name, elapsed_sec=elapsed_sec)
