from __future__ import annotations

import random
import time
import heapq
from collections import OrderedDict, deque
from typing import Dict, Iterable, List, Optional, Tuple

from env import DeliveryEnv, Order, Shipper, delivery_reward, is_valid_cell, valid_next_pos
from solvers.solver import Solver


# Các alias kiểu dữ liệu giúp code bên dưới ngắn và dễ đọc hơn.
Move = str
Position = Tuple[int, int]
Action = Tuple[Move, object]

# INF dùng để biểu diễn khoảng cách không tới được.
INF = 10**9

# Env hỗ trợ thêm "S" là đứng yên, nhưng BFS chỉ cần 4 hướng di chuyển thật.
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")


class _Candidate:
    """Một lựa chọn mà ACO có thể gán cho một shipper ở timestep hiện tại."""

    def __init__(
        self,
        kind: str,             # Loại task: "pickup", "deliver", "hotspot", hoặc "idle".
        target: Position,      # Ô mà shipper nên đi tới.
        order: Optional[Order],# Đơn liên quan tới task; None nếu là hotspot/idle.
        value: float,          # Giá trị heuristic của task, càng cao càng hấp dẫn.
        distance: int,         # Khoảng cách từ shipper tới target.
    ):
        # Lưu nguyên các thông tin để ACO tính xác suất chọn và tạo action.
        self.kind = kind
        self.target = target
        self.order = order
        self.value = value
        self.distance = distance
        self.first_move: Move = "S"
        self.next_position: Position = target
        self.choice_weight: float = 0.0


class ACOSolver(Solver):
    """
    Online ACO policy for MAPD.

    The solver cannot see future orders, so ants construct a short-horizon
    assignment from the current observation. Pheromone is kept on
    shipper/task/target choices and reinforced when a chosen task produces
    useful movement or reward.
    """

    method_name = "ACO"

    def __init__(
        self,
        env: DeliveryEnv,
        # ants: số phương án phân công được thử ở mỗi timestep.
        ants: Optional[int] = None,
        # iterations: số vòng ACO; tổng số nghiệm thử = ants * iterations.
        iterations: Optional[int] = 1,
        # alpha: trọng số pheromone trong công thức chọn task.
        alpha: Optional[float] = None,
        # beta: trọng số heuristic trong công thức chọn task.
        beta: Optional[float] = None,
        # rho: tỉ lệ bay hơi pheromone sau mỗi bước.
        rho: Optional[float] = None,
        # q: lượng pheromone cộng thêm khi task được reinforce.
        q: Optional[float] = None,
        # seed: giữ exploration có thể lặp lại giữa các lần chạy.
        seed: int = 42,
    ):
        # Khởi tạo base Solver, lấy self.env và self.grid.
        super().__init__(env)

        # Env bản mới không còn self.cfg, nên lấy metadata public trực tiếp từ env.
        n = int(getattr(self.env, "N", 0))
        c = int(getattr(self.env, "C", 1))
        self._n = n
        self._fast_large = n >= 80 and c >= 20

        # Với đội shipper nhỏ trên map vừa, tăng exploitation để tránh bỏ đơn gần.
        small_fleet = c <= 2 and n >= 9

        # Bộ tham số mặc định được chọn theo kích thước config public.
        default_ants = 12
        default_alpha = 1.30 if small_fleet else 1.00
        default_beta = 3.80
        default_rho = 0.10
        default_q = 1.80

        # Size buckets keep the tuning general instead of binding params to
        # one public config name. Small/medium maps benefit from different
        # pheromone memory because order density and travel distance change.
        if 11 <= n <= 13:
            default_alpha = 0.80
        elif 14 <= n <= 16:
            default_rho = 0.06
        elif 17 <= n <= 19:
            default_alpha = 1.20
        elif 25 <= n <= 34:
            default_alpha = 1.00
            default_beta = 3.80
            default_rho = 0.10
        elif 35 <= n <= 49:
            default_alpha = 0.95
            default_beta = 3.90
            default_rho = 0.12
        elif 50 <= n <= 79:
            default_alpha = 0.90
            default_beta = 4.00
            default_rho = 0.15
            default_q = 1.60
        elif n >= 80:
            default_alpha = 0.90
            default_beta = 4.10
            default_rho = 0.18
            default_q = 1.50
            if self._fast_large:
                default_ants = 8

        # Nếu người dùng truyền tham số vào constructor thì dùng tham số đó.
        # Nếu không, dùng default đã tinh chỉnh ở trên.
        self.ants = default_ants if ants is None else ants
        self.iterations = iterations or 2
        self.alpha = default_alpha if alpha is None else alpha
        self.beta = default_beta if beta is None else beta
        self.rho = default_rho if rho is None else rho
        self.q = default_q if q is None else q

        # Seed phụ thuộc config_name để mỗi config có chuỗi random ổn định riêng.
        config_name = str(getattr(self.env, "config_name", ""))
        name_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(config_name))
        self.rng = random.Random(seed + name_seed)

        # Cache khoảng cách BFS giữa hai ô để tránh chạy BFS lặp lại quá nhiều.
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}

        # Cache bước đi đầu tiên trên đường ngắn nhất từ start tới goal.
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}

        # Cache quãng đường pickup -> dropoff theo order; mỗi order cố định trong episode.
        self._order_trip_cache: Dict[Tuple[int, int], int] = {}

        self._source_cache: "OrderedDict[Position, Tuple[Dict[Position, int], Dict[Position, Move]]]" = OrderedDict()
        if n <= 20:
            self._source_cache_limit = 220
            self._candidate_limit = 40
            self._candidate_pool_factor = 2
            self._evap_interval = 1
        elif n >= 80:
            self._source_cache_limit = 48
            self._candidate_limit = 10
            self._candidate_pool_factor = 2 if self._fast_large else 3
            self._evap_interval = 3
        elif n >= 50:
            self._source_cache_limit = 72
            self._candidate_limit = 12
            self._candidate_pool_factor = 3
            self._evap_interval = 2
        elif n >= 35:
            self._source_cache_limit = 96
            self._candidate_limit = 16
            self._candidate_pool_factor = 3
            self._evap_interval = 2
        else:
            self._source_cache_limit = 160
            self._candidate_limit = 28
            self._candidate_pool_factor = 1
            self._evap_interval = 1
        self._reinforce_calls = 0

        # Pheromone lưu theo key: (shipper_id, loại task, order_id, target).
        self._pheromone: Dict[Tuple[int, str, int, Position], float] = {}

        # Heat map học từ vị trí xuất hiện đơn mới, dùng để suy luận hotspot.
        self._heat: Dict[Position, float] = {}

        # Lưu lựa chọn ở timestep vừa rồi để reinforce sau khi env trả reward.
        self._last_choices: Dict[int, _Candidate] = {}

        # Theo dõi action/vị trí gần nhất để nhận ra shipper bị kẹt do collision/deadlock.
        self._last_actions: Dict[int, Action] = {}
        self._stuck_counts: Dict[int, int] = {}

    def _manhattan(self, a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # ------------------------------------------------------------------
    # Grid utilities
    # ------------------------------------------------------------------
    def _neighbors(self, pos: Position) -> Iterable[Tuple[Move, Position]]:
        """Trả về các ô kề hợp lệ có thể đi tới từ pos."""

        for move in MOVES:
            # valid_next_pos tự xử lý obstacle/out-of-map; nếu bị chặn sẽ trả lại pos.
            nxt = valid_next_pos(pos, move, self.grid)
            if nxt != pos:
                yield move, nxt

    def _bfs_parents(
        self,
        start: Position,
        goal: Position,
    ) -> Optional[Dict[Position, Tuple[Optional[Position], Move]]]:
        """Chạy BFS và lưu parent để tính khoảng cách hoặc truy vết bước đầu."""

        # Nếu start/goal không hợp lệ thì không có đường đi.
        if not is_valid_cell(start, self.grid) or not is_valid_cell(goal, self.grid):
            return None

        # queue chứa các ô đang chờ mở rộng.
        queue: deque[Position] = deque([start])

        # parent[pos] = (ô trước đó, move đã dùng để đi từ ô trước tới pos).
        parent: Dict[Position, Tuple[Optional[Position], Move]] = {start: (None, "S")}

        while queue:
            current = queue.popleft()
            if current == goal:
                return parent

            # Mở rộng 4 ô hàng xóm hợp lệ.
            for move, nxt in self._neighbors(current):
                if nxt in parent:
                    continue
                parent[nxt] = (current, move)
                queue.append(nxt)
        return None

    def _source_paths(self, start: Position) -> Tuple[Dict[Position, int], Dict[Position, Move]]:
        cached = self._source_cache.get(start)
        if cached is not None:
            self._source_cache.move_to_end(start)
            return cached

        if not is_valid_cell(start, self.grid):
            return {}, {}

        dist: Dict[Position, int] = {start: 0}
        first_move: Dict[Position, Move] = {start: "S"}
        queue: deque[Position] = deque([start])

        while queue:
            current = queue.popleft()
            for move, nxt in self._neighbors(current):
                if nxt in dist:
                    continue
                dist[nxt] = dist[current] + 1
                first_move[nxt] = move if current == start else first_move[current]
                queue.append(nxt)

        self._source_cache[start] = (dist, first_move)
        if len(self._source_cache) > self._source_cache_limit:
            self._source_cache.popitem(last=False)
        return dist, first_move

    def _distance(self, start: Position, goal: Position) -> int:
        """Khoảng cách đường đi ngắn nhất trên grid, có xét obstacle."""

        if start == goal:
            return 0

        if self._fast_large:
            return self._manhattan(start, goal)

        dist, _ = self._source_paths(start)
        return dist.get(goal, INF)

    def _true_distance(self, start: Position, goal: Position) -> int:
        """Khoảng cách BFS thật, dùng có chọn lọc trong fast_large để tăng chất lượng."""

        if start == goal:
            return 0

        key = (start, goal)
        cached = self._distance_cache.get(key)
        if cached is not None:
            return cached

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
        """Lấy bước đi đầu tiên trên đường BFS ngắn nhất từ start tới goal."""

        if start == goal:
            return "S"

        if self._fast_large:
            key = (start, goal)
            if key in self._next_move_cache:
                return self._next_move_cache[key]

            parent = self._bfs_parents(start, goal)
            if parent is None or goal not in parent:
                self._next_move_cache[key] = self._greedy_move(start, goal)
                return self._next_move_cache[key]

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

        _, first_move = self._source_paths(start)
        return first_move.get(goal, "S")

    def _greedy_move(self, start: Position, goal: Position) -> Move:
        """Bước hợp lệ làm giảm Manhattan nhiều nhất, dùng để scoring nhanh trên map rất lớn."""

        if start == goal:
            return "S"

        best_move = "S"
        best_score = self._manhattan(start, goal)
        for move, nxt in self._neighbors(start):
            score = self._manhattan(nxt, goal)
            if score < best_score:
                best_score = score
                best_move = move
        return best_move

    # ------------------------------------------------------------------
    # ACO scoring
    # ------------------------------------------------------------------
    def _pheromone_key(self, shipper: Shipper, cand: _Candidate) -> Tuple[int, str, int, Position]:
        """Tạo key duy nhất để lưu pheromone cho một lựa chọn."""

        oid = cand.order.id if cand.order is not None else -1
        return (shipper.id, cand.kind, oid, cand.target)

    def _tau(self, shipper: Shipper, cand: _Candidate) -> float:
        """Lấy pheromone hiện tại; nếu chưa có thì dùng mức nền 1.0."""

        return self._pheromone.get(self._pheromone_key(shipper, cand), 1.0)

    def _update_heat(self, obs: dict) -> None:
        """Cập nhật heat map để suy luận hotspot từ các đơn mới vừa xuất hiện."""

        # Heat cũ giảm dần theo thời gian để solver không bám vùng cũ mãi.
        for pos in list(self._heat):
            self._heat[pos] *= 0.94
            if self._heat[pos] < 0.05:
                del self._heat[pos]

        # Chỉ dùng new_order_ids trong observation, không đọc hotspot/surge ẩn.
        orders: Dict[int, Order] = obs["orders"]
        for oid in obs.get("new_order_ids", []):
            order = orders.get(oid)
            if order is not None:
                # Đơn priority cao làm pickup cell nóng hơn.
                self._heat[(order.sx, order.sy)] = self._heat.get((order.sx, order.sy), 0.0) + 3.0 + order.p

    def _delivery_candidate(self, shipper: Shipper, order: Order, t: int, T: int) -> Optional[_Candidate]:
        """Tạo candidate giao một đơn đang nằm trong túi shipper."""

        # Target của delivery là điểm đích của đơn.
        target = (order.ex, order.ey)

        # Khoảng cách từ vị trí hiện tại tới điểm giao.
        dist = self._distance(shipper.position, target)
        if dist >= INF:
            return None

        # Ước lượng thời điểm giao nếu đi thẳng tới đích.
        eta_t = min(T - 1, t + dist)

        # Dùng đúng hàm reward của env để heuristic gần với evaluator.
        reward = delivery_reward(order, eta_t, T)

        # slack >= 0 nghĩa là còn kịp deadline.
        slack = order.et - eta_t

        # Urgency tăng khi đơn sát deadline hoặc đã trễ.
        urgency = 1.0 + max(0.0, -slack) / max(T, 1) + 2.0 / (max(slack, 0) + 2.0)

        # Priority cao hơn thì candidate hấp dẫn hơn.
        priority = 1.0 + 0.28 * order.p

        # Chia cho dist + 1 để ưu tiên việc giao gần và có reward cao.
        value = (reward + 1.5 * order.p) * urgency * priority / (dist + 1.0)
        return _Candidate("deliver", target, order, max(value, 0.001), dist)

    def _pickup_candidate(
        self,
        shipper: Shipper,
        order: Order,
        orders: Dict[int, Order],
        t: int,
        T: int,
        use_true_distance: bool = False,
    ) -> Optional[_Candidate]:
        """Tạo candidate đi lấy một đơn visible chưa được pickup."""

        # Không xét nếu shipper hết slot hoặc quá tải.
        if not shipper.can_carry(order, orders):
            return None

        # Pickup là điểm lấy hàng, dropoff là điểm giao hàng.
        pickup = (order.sx, order.sy)
        dropoff = (order.ex, order.ey)

        # to_pick: đi tới điểm lấy; trip: từ điểm lấy tới điểm giao.
        if use_true_distance:
            to_pick = self._true_distance(shipper.position, pickup)
        else:
            to_pick = self._distance(shipper.position, pickup)
        trip_key = (order.id, 1 if use_true_distance else 0)
        trip = self._order_trip_cache.get(trip_key)
        if trip is None:
            trip = self._true_distance(pickup, dropoff) if use_true_distance else self._distance(pickup, dropoff)
            self._order_trip_cache[trip_key] = trip
        if to_pick >= INF or trip >= INF:
            return None

        # Ước lượng thời điểm giao nếu nhận đơn này rồi giao luôn.
        eta_delivery = min(T - 1, t + to_pick + trip)
        reward = delivery_reward(order, eta_delivery, T)

        # slack dùng để thưởng/phạt khả năng đúng hạn.
        slack = order.et - eta_delivery
        on_time_bonus = 1.9 if slack >= 0 else 0.65

        # Đơn càng gấp càng được ưu tiên.
        urgency = 1.0 + 3.5 / (max(slack, 0) + 4.0)

        # Pickup nằm ở vùng nóng thì tăng điểm để phản ứng hotspot/surge.
        heat = 1.0 + 0.10 * self._heat.get(pickup, 0.0)

        # Đơn quá nặng so với W_max bị giảm nhẹ để tránh làm chậm shipper.
        load_fit = 1.0 - 0.12 * max(0.0, order.w / max(shipper.W_max, 1.0))

        # Priority cao được nhân thêm trọng số.
        priority = 1.0 + 0.36 * order.p

        # Giá trị tổng hợp: reward, đúng hạn, hotspot, priority, khoảng cách.
        value = reward * on_time_bonus * urgency * heat * load_fit * priority / (to_pick + trip + 1.0)
        return _Candidate("pickup", pickup, order, max(value, 0.001), to_pick)

    def _hotspot_candidate(self, shipper: Shipper) -> Optional[_Candidate]:
        """Tạo candidate đưa shipper rảnh về vùng có nhiều đơn mới xuất hiện."""

        if not self._heat:
            return None

        # Tìm ô có heat/distance tốt nhất.
        best_pos = None
        best_value = 0.0
        best_dist = INF
        for pos, heat in self._heat.items():
            dist = self._distance(shipper.position, pos)
            if dist >= INF:
                continue

            # Cộng 3 để tránh quá ưu tiên hotspot ngay sát nhưng heat thấp.
            value = heat / (dist + 3.0)
            if value > best_value:
                best_pos = pos
                best_value = value
                best_dist = dist
        if best_pos is None:
            return None
        return _Candidate("hotspot", best_pos, None, max(best_value, 0.001), best_dist)

    def _candidates(
        self,
        shipper: Shipper,
        orders: Dict[int, Order],
        t: int,
        T: int,
    ) -> List[_Candidate]:
        """Sinh danh sách task khả thi cho một shipper tại observation hiện tại."""

        candidates: List[_Candidate] = []

        # Nếu shipper đang mang hàng, luôn xét các lựa chọn đi giao trước.
        for oid in shipper.bag:
            order = orders.get(oid)
            if order is None or order.delivered:
                continue
            cand = self._delivery_candidate(shipper, order, t, T)
            if cand is not None:
                candidates.append(cand)

        # Nếu còn sức chứa, xét thêm các đơn chưa được pickup.
        room_left = len(shipper.bag) < shipper.K_max
        if room_left:
            # Chỉ xét đơn visible trong obs, không biết đơn tương lai.
            visible = [o for o in orders.values() if not o.picked and not o.delivered]

            # Giới hạn 28 đơn để runtime ổn định khi nhiều đơn visible.
            pool_limit = self._candidate_limit * self._candidate_pool_factor
            visible = heapq.nsmallest(
                pool_limit,
                visible,
                key=lambda o: (
                    self._manhattan(shipper.position, (o.sx, o.sy))
                    + self._manhattan((o.sx, o.sy), (o.ex, o.ey)),
                    o.et,
                    -o.p,
                    o.id,
                ),
            )
            pickup_added = 0
            true_eval_limit = 1 if self._fast_large else 0
            for idx, order in enumerate(visible):
                cand = self._pickup_candidate(
                    shipper,
                    order,
                    orders,
                    t,
                    T,
                    use_true_distance=idx < true_eval_limit,
                )
                if cand is not None:
                    candidates.append(cand)
                    pickup_added += 1
                    if pickup_added >= self._candidate_limit:
                        break

        # Nếu shipper rảnh, cho phép di chuyển về hotspot dự đoán.
        if not shipper.bag:
            hotspot = self._hotspot_candidate(shipper)
            if hotspot is not None:
                candidates.append(hotspot)

        # Nếu không có gì làm, thêm task idle để action hợp lệ.
        if not candidates:
            candidates.append(_Candidate("idle", shipper.position, None, 0.001, 0))
        return candidates

    def _choice_weight(self, shipper: Shipper, cand: _Candidate) -> float:
        """Trọng số chọn task theo công thức ACO: tau^alpha * eta^beta."""

        eta = max(0.001, cand.value)
        return (self._tau(shipper, cand) ** self.alpha) * (eta ** self.beta)

    def _sample_candidate(
        self,
        shipper: Shipper,
        candidates: List[_Candidate],
        reserved_pickups: set[object],
        exploit: bool,
    ) -> _Candidate:
        """Chọn một candidate cho shipper bằng exploitation hoặc roulette sampling."""

        # Không cho hai shipper cùng reserve một đơn pickup trong cùng phương án.
        available = [
            c for c in candidates
            if (
                c.kind != "pickup"
                or c.order is None
                or c.order.id not in reserved_pickups
            )
        ]
        if not available:
            return _Candidate("idle", shipper.position, None, 0.001, 0)

        # exploit=True hoặc xác suất 18%: chọn candidate tốt nhất hiện tại.
        if exploit or self.rng.random() < 0.18:
            return max(available, key=lambda c: c.choice_weight)

        # Ngược lại dùng roulette wheel: candidate có weight cao có xác suất cao hơn.
        weights = [c.choice_weight for c in available]
        total = sum(weights)
        if total <= 0:
            return self.rng.choice(available)

        # Lấy một điểm ngẫu nhiên trên tổng trọng số rồi quét tích lũy.
        pick = self.rng.random() * total
        acc = 0.0
        for cand, weight in zip(available, weights):
            acc += weight
            if acc >= pick:
                return cand
        return available[-1]

    def _construct_solution(
        self,
        shippers: List[Shipper],
        candidate_map: Dict[int, List[_Candidate]],
        exploit: bool,
    ) -> Tuple[float, Dict[int, _Candidate]]:
        """Một ant xây dựng một phương án phân công task cho toàn bộ shipper."""

        # reserved_pickups tránh xung đột nhiều shipper cùng nhắm một đơn.
        reserved_pickups: set[object] = set()

        # chosen là lời giải: shipper_id -> candidate.
        chosen: Dict[int, _Candidate] = {}
        score = 0.0

        # Khi exploration, đảo thứ tự shipper để tạo nhiều phương án khác nhau.
        ordered = list(shippers)
        if not exploit:
            self.rng.shuffle(ordered)

        # Đếm vị trí dự kiến sau bước đầu để phạt nhẹ việc nhiều shipper dồn cùng ô.
        next_positions: Dict[Position, int] = {}
        for shipper in ordered:
            cand = self._sample_candidate(shipper, candidate_map[shipper.id], reserved_pickups, exploit)
            chosen[shipper.id] = cand
            if cand.kind == "pickup" and cand.order is not None:
                reserved_pickups.add(cand.order.id)

            # Ước lượng ô shipper sẽ tới sau action đầu tiên.
            nxt = cand.next_position

            # Phạt nhẹ nếu nhiều shipper cùng muốn tới một ô.
            traffic_penalty = 0.18 * next_positions.get(nxt, 0)
            next_positions[nxt] = next_positions.get(nxt, 0) + 1

            # Score càng cao thì phương án càng tốt.
            score += cand.value - traffic_penalty - 0.006 * cand.distance

        score -= self._traffic_penalty(shippers, chosen)
        return score, chosen

    def _solution_score(self, shippers: List[Shipper], chosen: Dict[int, _Candidate]) -> float:
        score = 0.0
        next_positions: Dict[Position, int] = {}
        for shipper in shippers:
            cand = chosen.get(shipper.id)
            if cand is None:
                continue
            next_positions[cand.next_position] = next_positions.get(cand.next_position, 0) + 1
            score += cand.value - 0.006 * cand.distance

        for count in next_positions.values():
            if count > 1:
                score -= 0.18 * count * (count - 1) / 2.0

        score -= self._traffic_penalty(shippers, chosen)
        return score

    def _improve_solution(
        self,
        shippers: List[Shipper],
        candidate_map: Dict[int, List[_Candidate]],
        best_solution: Dict[int, _Candidate],
        best_score: float,
    ) -> Tuple[float, Dict[int, _Candidate]]:
        improved = dict(best_solution)
        for shipper in sorted(shippers, key=lambda s: s.id):
            current = improved.get(shipper.id)
            used_pickups = {
                cand.order.id
                for sid, cand in improved.items()
                if sid != shipper.id and cand.kind == "pickup" and cand.order is not None
            }
            alternatives = heapq.nlargest(
                6,
                candidate_map[shipper.id],
                key=lambda cand: cand.choice_weight,
            )
            if current is not None and current not in alternatives:
                alternatives.append(current)

            for cand in alternatives:
                if cand.kind == "pickup" and cand.order is not None and cand.order.id in used_pickups:
                    continue
                if cand is current:
                    continue
                trial = dict(improved)
                trial[shipper.id] = cand
                score = self._solution_score(shippers, trial)
                if score > best_score + 1e-9:
                    improved = trial
                    best_score = score
                    current = cand
        return best_score, improved

    def _traffic_penalty(self, shippers: List[Shipper], chosen: Dict[int, _Candidate]) -> float:
        """Phạt phương án có khả năng gây collision, swap, hoặc tiếp tục kẹt."""

        old_positions = {shipper.id: shipper.position for shipper in shippers}
        desired: Dict[int, Position] = {}
        for shipper in shippers:
            cand = chosen.get(shipper.id)
            if cand is None:
                desired[shipper.id] = shipper.position
                continue
            desired[shipper.id] = cand.next_position

        penalty = 0.0

        # Phạt nhiều shipper cùng muốn vào một ô.
        desired_counts: Dict[Position, int] = {}
        for pos in desired.values():
            desired_counts[pos] = desired_counts.get(pos, 0) + 1
        for count in desired_counts.values():
            if count > 1:
                penalty += 0.35 * (count - 1)

        # Phạt swap A<->B, dùng map vị trí cũ -> shipper để tránh quét O(C^2).
        old_pos_owner = {pos: sid for sid, pos in old_positions.items()}
        counted_swaps: set[Tuple[int, int]] = set()
        for sid, target in desired.items():
            other_sid = old_pos_owner.get(target)
            if other_sid is None or other_sid == sid:
                continue
            if desired.get(other_sid) != old_positions.get(sid):
                continue
            pair = (sid, other_sid) if sid < other_sid else (other_sid, sid)
            if pair not in counted_swaps:
                counted_swaps.add(pair)
                penalty += 0.75

        # Mô phỏng đúng luật _apply_moves: shipper id nhỏ được xử lý trước.
        occupied = set(old_positions.values())
        for shipper in sorted(shippers, key=lambda s: s.id):
            old = old_positions[shipper.id]
            target = desired[shipper.id]
            occupied.discard(old)
            blocked = target in occupied
            actual = old if blocked else target
            occupied.add(actual)

            if blocked and target != old:
                penalty += 0.80

            stuck = self._stuck_counts.get(shipper.id, 0)
            if stuck >= 2:
                cand = chosen.get(shipper.id)
                if cand is not None and cand.kind != "idle":
                    if blocked or target == old:
                        penalty += 0.55 * min(stuck, 5)
                    else:
                        # Thưởng nhẹ phương án thật sự thoát khỏi ô hiện tại.
                        penalty -= 0.18 * min(stuck, 5)

        return max(0.0, penalty)

    def _select_tasks(self, obs: dict) -> Dict[int, _Candidate]:
        """Chạy nhiều ant và chọn phương án phân công tốt nhất."""

        # Lấy dữ liệu public từ observation hiện tại.
        orders: Dict[int, Order] = obs["orders"]
        shippers: List[Shipper] = obs["shippers"]
        t, T = int(obs["t"]), int(obs["T"])

        # Tạo candidate riêng cho từng shipper.
        candidate_map = {
            shipper.id: self._candidates(shipper, orders, t, T)
            for shipper in shippers
        }
        for shipper in shippers:
            for cand in candidate_map[shipper.id]:
                if self._fast_large:
                    cand.first_move = self._greedy_move(shipper.position, cand.target)
                else:
                    cand.first_move = self._next_move(shipper.position, cand.target)
                cand.next_position = valid_next_pos(shipper.position, cand.first_move, self.grid)
                cand.choice_weight = self._choice_weight(shipper, cand)

        # best_solution giữ phương án có score cao nhất sau nhiều lần thử.
        best_score = -float("inf")
        best_solution: Dict[int, _Candidate] = {}

        # Tổng số nghiệm thử ở timestep này.
        rounds = max(1, self.iterations) * max(1, self.ants)
        for i in range(rounds):
            # Lần đầu exploit để luôn có một nghiệm greedy mạnh làm baseline.
            score, solution = self._construct_solution(shippers, candidate_map, exploit=(i == 0))
            if score > best_score:
                best_score = score
                best_solution = solution
        if 14 <= self._n <= 16:
            best_score, best_solution = self._improve_solution(shippers, candidate_map, best_solution, best_score)
        return best_solution

    # ------------------------------------------------------------------
    # Actions and pheromone update
    # ------------------------------------------------------------------
    def _action_for(self, shipper: Shipper, cand: _Candidate) -> Action:
        """Chuyển candidate đã chọn thành action đúng format env: (move, op)."""

        if cand.kind == "idle":
            return ("S", 0)

        # Move là bước đầu tiên trên đường đi tới target.
        if self._fast_large:
            move = self._next_move(shipper.position, cand.target)
            next_position = valid_next_pos(shipper.position, move, self.grid)
        else:
            move = cand.first_move
            next_position = cand.next_position

        # Nếu sau bước này tới điểm giao thì op=2 để env giao hàng.
        if cand.kind == "deliver" and next_position == cand.target:
            return (move, 2)

        # Nếu sau bước này tới điểm lấy thì op=1 để env pickup_best().
        if cand.kind == "pickup" and next_position == cand.target:
            return (move, 1)

        # Chưa tới target thì chỉ di chuyển, không pickup/deliver.
        return (move, 0)

    def _break_deadlocks(
        self,
        obs: dict,
        choices: Dict[int, _Candidate],
        actions: Dict[int, Action],
    ) -> Dict[int, Action]:
        """Đổi hướng cục bộ cho shipper bị kẹt lâu để giảm deadlock ở hành lang hẹp."""

        shippers: List[Shipper] = obs["shippers"]
        old_positions = {shipper.id: shipper.position for shipper in shippers}
        desired = {
            sid: valid_next_pos(old_positions[sid], move, self.grid)
            for sid, (move, _) in actions.items()
            if sid in old_positions
        }

        occupied_now = set(old_positions.values())
        reserved_next: Dict[Position, int] = {}
        for sid, pos in desired.items():
            reserved_next[pos] = reserved_next.get(pos, 0) + 1

        adjusted = dict(actions)
        for shipper in sorted(shippers, key=lambda s: -self._stuck_counts.get(s.id, 0)):
            stuck = self._stuck_counts.get(shipper.id, 0)
            if stuck < 2:
                continue

            move, op = adjusted.get(shipper.id, ("S", 0))
            if move == "S" or op != 0:
                continue

            current = shipper.position
            planned = valid_next_pos(current, move, self.grid)
            planned_blocked = planned in occupied_now or reserved_next.get(planned, 0) > 1
            if not planned_blocked:
                continue

            cand = choices.get(shipper.id)
            target = cand.target if cand is not None else current

            alternatives: List[Tuple[int, int, Move, Position]] = []
            for alt_move in MOVES:
                alt_pos = valid_next_pos(current, alt_move, self.grid)
                if alt_pos == current:
                    continue
                if alt_pos in occupied_now:
                    continue
                if reserved_next.get(alt_pos, 0) > 0:
                    continue
                alternatives.append((
                    self._distance(alt_pos, target),
                    self._manhattan(alt_pos, target),
                    alt_move,
                    alt_pos,
                ))

            if not alternatives:
                continue

            alternatives.sort()
            _, _, alt_move, alt_pos = alternatives[0]
            reserved_next[planned] = max(0, reserved_next.get(planned, 0) - 1)
            reserved_next[alt_pos] = reserved_next.get(alt_pos, 0) + 1
            adjusted[shipper.id] = (alt_move, 0)

        return adjusted

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        """Từ observation tạo action cho tất cả shipper."""

        # Cập nhật heat map trước để candidate pickup/hotspot dùng thông tin mới nhất.
        self._update_heat(obs)

        # ACO chọn task cho từng shipper.
        choices = self._select_tasks(obs)

        # Lưu choices để sau env.step có thể reinforce pheromone.
        self._last_choices = choices

        actions: Dict[int, Action] = {}
        for shipper in obs["shippers"]:
            actions[shipper.id] = self._action_for(
                shipper,
                choices.get(shipper.id, _Candidate("idle", shipper.position, None, 0.001, 0)),
            )
        actions = self._break_deadlocks(obs, choices, actions)
        self._last_actions = actions
        return actions

    def _evaporate(self, steps: int = 1) -> None:
        """Bay hơi pheromone để quên dần lựa chọn cũ."""

        factor = (1.0 - self.rho) ** max(1, steps)
        for key in list(self._pheromone):
            self._pheromone[key] *= factor
            if self._pheromone[key] < 0.05:
                del self._pheromone[key]

    def _order_was_picked(self, order_id: int, obs_before: dict, obs_after: dict) -> bool:
        before = obs_before["orders"].get(order_id)
        after = obs_after["orders"].get(order_id)
        return before is not None and not before.picked and after is not None and after.picked

    def _order_was_delivered(self, order_id: int, obs_before: dict, obs_after: dict) -> bool:
        before = obs_before["orders"].get(order_id)
        after = obs_after["orders"].get(order_id)
        return before is not None and not before.delivered and after is None

    def _shipper_progress(self, shipper: Shipper, cand: _Candidate, obs_after: dict) -> float:
        """Đo shipper có tiến gần target hơn sau action vừa rồi không."""

        after_shipper = {s.id: s for s in obs_after["shippers"]}.get(shipper.id)
        if after_shipper is None:
            return 0.0

        before_dist = cand.distance
        after_dist = self._distance(after_shipper.position, cand.target)
        if after_dist >= INF:
            return 0.0
        return max(0.0, float(before_dist - after_dist))

    def _update_stuck_counts(self, obs_before: dict, obs_after: dict) -> None:
        """Tăng bộ đếm khi shipper muốn đi nhưng vẫn đứng yên, giảm khi thoát được."""

        before = {s.id: s for s in obs_before["shippers"]}
        after = {s.id: s for s in obs_after["shippers"]}
        for sid, shipper in before.items():
            after_shipper = after.get(sid)
            if after_shipper is None:
                continue

            move, _ = self._last_actions.get(sid, ("S", 0))
            wanted = valid_next_pos(shipper.position, move, self.grid)
            moved = after_shipper.position != shipper.position
            wanted_move = move != "S" and wanted != shipper.position

            if wanted_move and not moved:
                self._stuck_counts[sid] = self._stuck_counts.get(sid, 0) + 1
            elif moved:
                self._stuck_counts[sid] = 0
            else:
                self._stuck_counts[sid] = max(0, self._stuck_counts.get(sid, 0) - 1)

    def _reinforce(self, obs_before: dict, obs_after: dict, reward: float) -> None:
        """Cộng pheromone cho các lựa chọn vừa được dùng ở timestep trước."""

        # Luôn bay hơi trước khi cộng pheromone mới.
        self._reinforce_calls += 1
        if self._reinforce_calls % self._evap_interval == 0:
            self._evaporate(self._evap_interval)

        # Snapshot shipper trước step giúp tạo đúng pheromone key cho lựa chọn vừa qua.
        shippers = {s.id: s for s in obs_before["shippers"]}

        # Reward tổng vẫn hữu ích, nhưng chỉ là tín hiệu phụ vì một step có nhiều shipper.
        global_reward_hint = max(0.0, reward) / max(1, len(shippers))

        for sid, cand in self._last_choices.items():
            shipper = shippers.get(sid)
            if shipper is None or cand.kind == "idle":
                continue

            # Key xác định pheromone của lựa chọn cụ thể.
            key = self._pheromone_key(shipper, cand)

            progress_steps = self._shipper_progress(shipper, cand, obs_after)
            progress = 1.0 / (cand.distance + 1.0) + 0.30 * progress_steps

            # Gán credit theo kết quả trực tiếp của candidate, thay vì chỉ dùng reward chung.
            completed_bonus = 0.0
            picked_bonus = 0.0
            if cand.order is not None:
                if cand.kind == "deliver" and self._order_was_delivered(cand.order.id, obs_before, obs_after):
                    completed_bonus = delivery_reward(cand.order, int(obs_before["t"]), int(obs_before["T"]))
                elif cand.kind == "pickup" and self._order_was_picked(cand.order.id, obs_before, obs_after):
                    picked_bonus = 0.55 + 0.15 * cand.order.p

            # Nếu shipper cố đi nhưng bị collision giữ nguyên, giảm reinforce để tránh học đường kẹt.
            stuck = self._stuck_counts.get(sid, 0)
            stuck_factor = 1.0 / (1.0 + 0.35 * stuck)

            task_bonus = cand.value * (1.0 + 0.10 * global_reward_hint + picked_bonus + completed_bonus)
            deposit = self.q * (0.08 * task_bonus + progress)

            # Delivery được ưu tiên vì trực tiếp tạo reward và giảm hàng trong túi.
            if cand.kind == "deliver":
                deposit *= 1.35
            elif cand.kind == "hotspot":
                # Hotspot chỉ là định vị chiến lược, nên reinforce nhẹ hơn pickup/delivery.
                deposit *= 0.45
            if completed_bonus > 0.0:
                deposit *= 1.50
            elif picked_bonus > 0.0:
                deposit *= 1.20

            # Chặn pheromone tối đa để tránh một lựa chọn thống trị tuyệt đối.
            self._pheromone[key] = min(12.0, self._pheromone.get(key, 1.0) + deposit * stuck_factor)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Chạy full episode online và trả result theo format evaluator."""

        # Bắt đầu đo runtime.
        start_time = time.time()

        # reset() đưa env về đầu episode và trả observation đầu tiên.
        obs = self.env.reset()

        while not obs.get("done", False):
            # Tạo action chỉ từ observation hiện tại.
            actions = self._decide_actions(obs)

            # Giữ snapshot trước step để reinforce đúng lựa chọn vừa dùng.
            previous_obs = obs

            # Env xử lý move, pickup/deliver, sinh đơn mới và trả observation tiếp theo.
            obs, reward, done, _ = self.env.step(actions)

            # Cập nhật pheromone dựa trên reward/tiến triển của bước vừa rồi.
            self._update_stuck_counts(previous_obs, obs)
            self._reinforce(previous_obs, obs, reward)
            if done:
                break

        # Trả kết quả bằng API chuẩn của env để không đổi format output.
        return self.env.result(
            self.method_name,
            elapsed_sec=time.time() - start_time,
        )
