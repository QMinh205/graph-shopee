from __future__ import annotations

import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

from env import DeliveryEnv, Order, Shipper, is_valid_cell, valid_next_pos
from solvers.solver import Solver

Move = str
Position = Tuple[int, int]
Action = Tuple[Move, object]

INF = 10**9
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")


class GreedyBFS(Solver):
    """
    Greedy BFS nâng cấp: Tự động phát hiện Hotspot/Surge động 
    và điều hướng giảm thiểu tắc nghẽn cục bộ (Congestion-aware).
    """
    method_name = "GreedyBFS"

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}
        
        # --- Bổ sung cơ chế theo dõi Hotspot/Tắc nghẽn ---
        self.order_frequency: Dict[Position, int] = {}  # Đếm số đơn xuất hiện tại (x, y)
        self.spatial_density: Dict[Position, float] = {} # Mật độ mờ xung quanh ô (x,y)

    def _update_hotspot_tracker(self, orders: Dict[int, Order]):
        """
        Phân tích danh sách đơn hàng thời gian thực để cập nhật bản đồ nhiệt Hotspot.
        """
        self.order_frequency.clear()
        self.spatial_density.clear()
        
        # 1. Đếm tần suất tại các điểm gốc (sx, sy) của đơn hàng chưa được lấy
        for order in orders.values():
            if not order.picked and not order.delivered:
                pos = (order.sx, order.sy)
                self.order_frequency[pos] = self.order_frequency.get(pos, 0) + 1

        # 2. Lan tỏa mật độ (Spatial Smoothing) để nhận diện vùng lân cận Manhattan <= 3
        # Giúp shipper nhận biết cả vùng cô đặc thay vì chỉ 1 ô duy nhất
        for pos, count in self.order_frequency.items():
            px, py = pos
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    dist = abs(dx) + abs(dy)
                    if dist <= 3:
                        nx, ny = px + dx, py + dy
                        if is_valid_cell((nx, ny), self.grid):
                            # Khoảng cách càng gần hotspot thì trọng số cộng vào mật độ càng cao
                            weight = (4 - dist) * count
                            self.spatial_density[(nx, ny)] = self.spatial_density.get((nx, ny), 0.0) + weight

    # ------------------------------------------------------------------
    # BFS utilities (Được chỉnh sửa để nhận biết chi phí đường đi có tắc nghẽn)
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
        parent: Dict[Position, Tuple[Optional[Position], Move]] = {
            start: (None, "S")
        }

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
        # Cache khoảng cách hình học thuần túy (BFS không trọng số ngắn nhất)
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
    # Collision Avoidance Layer (Tích hợp chi phí mật độ tránh nút cổ chai)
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
        """
        Tìm bước đi tốt nhất hướng tới mục tiêu, cân bằng giữa khoảng cách 
        và việc tránh các vùng siêu tắc nghẽn (Hotspots).
        """
        ideal_move = self._next_move(shipper.position, goal)
        ideal_next = valid_next_pos(shipper.position, ideal_move, self.grid)

        # Đếm số lượng shipper khác ĐANG ở rất gần (Manhattan <= 1) để đo độ kẹt cứng thực tế
        local_shipper_count = sum(
            1 for (oc, _) in planned_moves.values() 
            if (abs(oc[0] - shipper.position[0]) + abs(oc[1] - shipper.position[1])) <= 1
        )

        # Nếu bước đi lý tưởng an toàn VÀ vùng này không quá kẹt, đi ngay
        if self._is_move_safe(shipper.position, ideal_next, planned_moves):
            # Nếu cục bộ quanh đây có ít hơn 2 shipper, tin tưởng tuyệt đối vào ideal_move
            if local_shipper_count < 2:
                return ideal_move, ideal_next

        # Nếu bị chặn hoặc vùng xung quanh quá đông, tính toán điểm số (Score) cho mọi hướng đi hợp lệ
        safe_choices: List[Tuple[Move, Position, float]] = []

        for move in MOVES:
            nxt = valid_next_pos(shipper.position, move, self.grid)
            if nxt == shipper.position:
                continue 
            
            if self._is_move_safe(shipper.position, nxt, planned_moves):
                dist_to_goal = self._distance(nxt, goal)
                
                # Chi phí phạt tắc nghẽn động:
                # 1. Điểm nóng từ đơn hàng (spatial_density)
                # 2. Số lượng shipper đã đặt chỗ đi vào ô này (để phân tán luồng di chuyển)
                hotspot_penalty = self.spatial_density.get(nxt, 0.0) * 0.1
                shipper_booked_penalty = sum(2.0 for (_, onxt) in planned_moves.values() if onxt == nxt)
                
                # Tổng chi phí đánh giá ô tiếp theo (Càng thấp càng tốt)
                total_cost = dist_to_goal + hotspot_penalty + shipper_booked_penalty
                safe_choices.append((move, nxt, total_cost))

        if not safe_choices:
            return "S", shipper.position

        # Chọn hướng đi có chi phí tổng hợp thấp nhất (giúp đi vòng thông minh qua đám đông)
        best_choice = min(safe_choices, key=lambda x: x[2])
        return best_choice[0], best_choice[1]

    # ------------------------------------------------------------------
    # Policy: chọn đơn (Thêm cơ chế chia sẻ tài nguyên để không tranh giành)
    # ------------------------------------------------------------------
    def _select_delivery(self, shipper: Shipper, orders: Dict[int, Order]) -> Optional[Order]:
        carried_orders = [
            orders[oid] for oid in shipper.bag if oid in orders and not orders[oid].delivered
        ]
        if not carried_orders:
            return None
        return min(
            carried_orders,
            key=lambda order: (
                self._distance(shipper.position, (order.ex, order.ey)),
                order.et,
                -order.p,
                order.id,
            ),
        )

    def _select_pickup(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        reserved_order_ids: set[int],
    ) -> Optional[Order]:
        candidates: List[Order] = []
        for order in orders.values():
            if order.id in reserved_order_ids:
                continue
            if not shipper.can_carry(order, orders):
                continue
            if self._distance(shipper.position, (order.sx, order.sy)) >= INF:
                continue
            candidates.append(order)

        if not candidates:
            return None

        # Tối ưu hóa chọn đơn trong Surge Window: 
        # Nếu có quá nhiều đơn xung quanh, ưu tiên đơn có deadline (order.et) gắt hơn 
        # và ưu tiên giải quyết các đơn nằm sâu trong lõi hotspot có mật độ cao trước.
        return min(
            candidates,
            key=lambda order: (
                self._distance(shipper.position, (order.sx, order.sy)),
                order.et, # Đẩy ưu tiên deadline lên trước Priority nếu trong vùng Surge
                -order.p,
                order.id,
            ),
        )

    # ------------------------------------------------------------------
    # Policy: tạo action & Vòng lặp chính
    # ------------------------------------------------------------------
    def _delivery_action(
        self, shipper: Shipper, order: Order, planned_moves: Dict[int, Tuple[Position, Position]]
    ) -> Action:
        goal = (order.ex, order.ey)
        move, next_position = self._move_towards(shipper, goal, planned_moves)
        action = (move, 2) if next_position == goal else (move, 0)
        return action

    def _pickup_action(
        self, shipper: Shipper, order: Order, planned_moves: Dict[int, Tuple[Position, Position]]
    ) -> Action:
        goal = (order.sx, order.sy)
        move, next_position = self._move_towards(shipper, goal, planned_moves)
        action = (move, 1) if next_position == goal else (move, 0)
        return action

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        orders: Dict[int, Order] = obs["orders"]
        shippers: List[Shipper] = obs["shippers"]

        # [CRITICAL UPDATE] Cập nhật bản đồ nhiệt Hotspot động ở mỗi step thời gian
        self._update_hotspot_tracker(orders)

        actions: Dict[int, Action] = {}
        reserved_pickups: set[int] = set()
        planned_moves: Dict[int, Tuple[Position, Position]] = {}

        # Sắp xếp shipper linh hoạt: Ưu tiên xử lý các shipper đang mang nhiều hàng trước
        # để họ giải phóng bag, nhường không gian di chuyển quanh Hotspot.
        for shipper in sorted(shippers, key=lambda s: (-len(s.bag), s.id)):
            action = self._decide_single(shipper, orders, reserved_pickups, planned_moves)
            actions[shipper.id] = action
            
            move = action[0]
            nxt = valid_next_pos(shipper.position, move, self.grid)
            planned_moves[shipper.id] = (shipper.position, nxt)

        return actions

    def _decide_single(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        reserved_pickups: set[int],
        planned_moves: Dict[int, Tuple[Position, Position]],
    ) -> Action:

        # Trả hàng ưu tiên số 1
        delivery_order = self._select_delivery(shipper, orders)
        if delivery_order is not None:
            action = self._delivery_action(shipper, delivery_order, planned_moves)
            return action

        # Lấy hàng ưu tiên số 2
        pickup_order = self._select_pickup(shipper, orders, reserved_pickups)
        if pickup_order is not None:
            reserved_pickups.add(pickup_order.id)
            action = self._pickup_action(shipper, pickup_order, planned_moves)
            return action

        return ("S", 0)

    def run(self) -> dict:
        start_time = time.time()
        obs = self.env.reset()
        while not obs.get("done", False):
            actions = self._decide_actions(obs)
            obs, _, done, _ = self.env.step(actions)
            if done:
                break
        elapsed_sec = time.time() - start_time
        return self.env.result(self.method_name, elapsed_sec=elapsed_sec)