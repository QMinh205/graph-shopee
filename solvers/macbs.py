"""
macbs.py — Meta-Agent Conflict-Based Search (MA-CBS(B)) for local MAPF
======================================================================

Short-horizon MAPF planner used as a subroutine by the online MAPD solver.
Implements base MA-CBS(B) from Sharon et al. 2015.

Key design decisions for online use:
  - Strict wall-clock time limits (default ~50ms per call)
  - Agents may already be at their goal (distance 0) — handled gracefully
  - SoC = sum of individual path lengths (arrival time at goal)
  - Heuristic: true BFS distance from reverse flood-fill
  - On timeout/failure: returns None so caller can fallback
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from itertools import product
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
Pos = Tuple[int, int]
TimedPos = Tuple[int, int, int]
Path = List[TimedPos]

Constraint = Tuple[str, int, Pos, Optional[Pos], int]
# ('vertex', agent_id, (r,c), None, t)
# ('edge',   agent_id, (r_from,c_from), (r_to,c_to), t)
#   meaning: agent cannot move from loc to loc_to arriving at time t
ConstraintIndex = Tuple[
    Dict[Tuple[int, int], Set[Pos]],
    Dict[Tuple[int, int], Set[Tuple[Pos, Pos]]],
]

MetaAgent = FrozenSet[int]

INF = 10**9
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # U D L R S


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def _is_valid(pos: Pos, grid: List[List[int]]) -> bool:
    r, c = pos
    return 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] == 0


def _neighbors(pos: Pos, grid: List[List[int]]) -> List[Pos]:
    result = []
    for dr, dc in MOVES:
        np = (pos[0] + dr, pos[1] + dc)
        if _is_valid(np, grid):
            result.append(np)
    return result


# ---------------------------------------------------------------------------
# BFS distance map (reverse flood-fill from goal)
# ---------------------------------------------------------------------------

def _bfs_distances(goal: Pos, grid: List[List[int]]) -> List[List[int]]:
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    dist = [[INF] * cols for _ in range(rows)]
    dist[goal[0]][goal[1]] = 0
    q = deque([goal])
    while q:
        r, c = q.popleft()
        d = dist[r][c]
        for nr, nc in _neighbors((r, c), grid):
            if dist[nr][nc] == INF:
                dist[nr][nc] = d + 1
                q.append((nr, nc))
    return dist


def _degree_map(grid: List[List[int]]) -> Dict[Pos, int]:
    degree: Dict[Pos, int] = {}
    for row in range(len(grid)):
        for col in range(len(grid[0])):
            pos = (row, col)
            if _is_valid(pos, grid):
                degree[pos] = len(_neighbors(pos, grid)) - 1
    return degree


# ---------------------------------------------------------------------------
# Constraint checking
# ---------------------------------------------------------------------------

def _build_constraint_index(constraints: FrozenSet[Constraint]) -> ConstraintIndex:
    neg_vertex: Dict[Tuple[int, int], Set[Pos]] = {}
    neg_edge: Dict[Tuple[int, int], Set[Tuple[Pos, Pos]]] = {}

    for ctype, agent_id, loc, loc_to, t in constraints:
        if ctype == "vertex":
            neg_vertex.setdefault((agent_id, t), set()).add(loc)
        elif ctype == "edge" and loc_to is not None:
            neg_edge.setdefault((agent_id, t), set()).add((loc, loc_to))

    return neg_vertex, neg_edge


def _violates_indexed(
    agent_id: int,
    pos: Pos,
    prev_pos: Optional[Pos],
    t: int,
    constraint_index: ConstraintIndex,
) -> bool:
    neg_vertex, neg_edge = constraint_index

    # 1. Negative vertex constraint
    if pos in neg_vertex.get((agent_id, t), set()):
        return True

    # 2. Negative edge constraint
    if prev_pos is not None:
        if (prev_pos, pos) in neg_edge.get((agent_id, t), set()):
            return True

    return False


def _is_goal_safe(
    agent_id: int,
    goal: Pos,
    t: int,
    max_t: int,
    constraint_index: ConstraintIndex,
) -> bool:
    neg_vertex, _ = constraint_index
    for t_prime in range(t, min(t + 1, max_t) + 1):
        if goal in neg_vertex.get((agent_id, t_prime), set()):
            return False
    return True


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------

class _Conflict:
    __slots__ = ("ai", "aj", "ctype", "loc", "loc_to", "time")

    def __init__(self, ai: int, aj: int, ctype: str, loc: Pos, t: int, loc_to: Optional[Pos] = None):
        self.ai = ai
        self.aj = aj
        self.ctype = ctype
        self.loc = loc
        self.loc_to = loc_to
        self.time = t


def _position_arrays(
    solution: Dict[int, Path],
    horizon: Optional[int] = None,
) -> Tuple[List[int], Dict[int, List[Pos]], int]:
    agents = sorted(solution.keys())
    max_t = max(p[-1][2] for p in solution.values()) if solution else 0
    max_t_check = min(max_t, max(0, horizon)) if horizon is not None else max_t

    # Pre-build position arrays for speed
    pos_arrays: Dict[int, List[Pos]] = {}
    for aid in agents:
        path = solution[aid]
        arr: List[Pos] = []
        for t in range(max_t_check + 1):
            if t < len(path):
                arr.append((path[t][0], path[t][1]))
            else:
                arr.append((path[-1][0], path[-1][1]))
        pos_arrays[aid] = arr
    return agents, pos_arrays, max_t_check


def _iter_conflicts(
    solution: Dict[int, Path],
    horizon: Optional[int] = None,
):
    agents, pos_arrays, max_t_check = _position_arrays(solution, horizon)
    if len(agents) < 2:
        return

    # Check vertex then edge conflicts, time-first for earliest detection
    for t in range(max_t_check + 1):
        for ii in range(len(agents)):
            pi = pos_arrays[agents[ii]][t]
            for jj in range(ii + 1, len(agents)):
                pj = pos_arrays[agents[jj]][t]
                if pi == pj:
                    yield _Conflict(agents[ii], agents[jj], "vertex", pi, t)

    for t in range(1, max_t_check + 1):
        for ii in range(len(agents)):
            ai = agents[ii]
            pi_prev, pi_cur = pos_arrays[ai][t - 1], pos_arrays[ai][t]
            for jj in range(ii + 1, len(agents)):
                aj = agents[jj]
                pj_prev, pj_cur = pos_arrays[aj][t - 1], pos_arrays[aj][t]
                if pi_prev == pj_cur and pj_prev == pi_cur:
                    yield _Conflict(ai, aj, "edge", pi_prev, t, pi_cur)


def _detect_first_conflict(
    solution: Dict[int, Path],
    horizon: Optional[int] = None,
) -> Optional[_Conflict]:
    return next(_iter_conflicts(solution, horizon), None)


def _is_prefix_safe(solution: Dict[int, Path], prefix_len: int) -> bool:
    return _detect_first_conflict(solution, horizon=max(0, prefix_len)) is None


def _count_conflicts(
    solution: Dict[int, Path],
    horizon: Optional[int] = None,
    limit: Optional[int] = None,
) -> int:
    count = 0
    for _ in _iter_conflicts(solution, horizon):
        count += 1
        if limit is not None and count >= limit:
            return count
    return count


def _is_cardinal_estimate(
    conflict: _Conflict,
    solution: Dict[int, Path],
    grid: List[List[int]],
    dist_maps: List[List[List[int]]],
) -> int:
    """
    Estimate conflict cardinality:
      2: Cardinal (both agents have no alternative equal-cost moves or are resting at goal)
      1: Semi-cardinal (only one agent is restricted)
      0: Non-cardinal
    """
    t = conflict.time
    path_i = solution[conflict.ai]
    path_j = solution[conflict.aj]

    if t == 0:
        return 0

    prev_i = path_i[t - 1][:2] if t - 1 < len(path_i) else path_i[-1][:2]
    prev_j = path_j[t - 1][:2] if t - 1 < len(path_j) else path_j[-1][:2]

    loc_i = conflict.loc
    loc_j = conflict.loc if conflict.ctype == "vertex" else conflict.loc_to

    # Check agent i
    at_goal_i = (t >= len(path_i) - 1)
    if at_goal_i:
        has_alt_i = False
    else:
        dm_i = dist_maps[conflict.ai]
        best_dist_i = dm_i[loc_i[0]][loc_i[1]]
        has_alt_i = False
        for nbr in _neighbors(prev_i, grid):
            if nbr == loc_i:
                continue
            if dm_i[nbr[0]][nbr[1]] <= best_dist_i:
                has_alt_i = True
                break

    # Check agent j
    at_goal_j = (t >= len(path_j) - 1)
    if at_goal_j:
        has_alt_j = False
    else:
        dm_j = dist_maps[conflict.aj]
        best_dist_j = dm_j[loc_j[0]][loc_j[1]]
        has_alt_j = False
        for nbr in _neighbors(prev_j, grid):
            if nbr == loc_j:
                continue
            if dm_j[nbr[0]][nbr[1]] <= best_dist_j:
                has_alt_j = True
                break

    score = 0
    if not has_alt_i:
        score += 1
    if not has_alt_j:
        score += 1
    return score


def _select_conflict(
    solution: Dict[int, Path],
    degree_map: Optional[Dict[Pos, int]] = None,
    horizon: Optional[int] = None,
    conflict_counts: Optional[Dict[Tuple[int, int], int]] = None,
    grid: Optional[List[List[int]]] = None,
    dist_maps: Optional[List[Dict[Pos, int]]] = None,
) -> Optional[_Conflict]:
    """Select an early conflict, preferring repeated pairs, narrow cells, and cardinal conflicts."""
    best: Optional[_Conflict] = None
    best_key: Optional[Tuple[int, int, int, int, int, int, str]] = None
    for conflict in _iter_conflicts(solution, horizon):
        pair = (min(conflict.ai, conflict.aj), max(conflict.ai, conflict.aj))
        repeat_count = conflict_counts.get(pair, 0) if conflict_counts else 0
        degree = degree_map.get(conflict.loc, 4) if degree_map else 4

        cardinality = 0
        if grid is not None and dist_maps is not None:
            cardinality = _is_cardinal_estimate(conflict, solution, grid, dist_maps)

        key = (
            conflict.time,
            -cardinality,
            0 if degree <= 2 else 1,
            -repeat_count,
            pair[0],
            pair[1],
            conflict.ctype,
        )
        if best_key is None or key < best_key:
            best = conflict
            best_key = key
    return best


# ---------------------------------------------------------------------------
# Low-level: single-agent A*
# ---------------------------------------------------------------------------

def _plan_single(
    agent_id: int,
    start: Pos,
    goal: Pos,
    grid: List[List[int]],
    constraints: FrozenSet[Constraint],
    dist_map: List[List[int]],
    max_t: int = 200,
    deadline: Optional[float] = None,
    constraint_index: Optional[ConstraintIndex] = None,
) -> Optional[Path]:
    """A* for one agent respecting constraints. Returns path or None."""
    if not _is_valid(start, grid) or not _is_valid(goal, grid):
        return None
    h0 = dist_map[start[0]][start[1]]
    if h0 >= INF:
        return None
    indexed_constraints = constraint_index or _build_constraint_index(constraints)

    # state = (r, c, t), open = (f, g, r, c, t)
    open_list: list = [(h0, 0, start[0], start[1], 0)]
    g_best: Dict[Tuple[int, int, int], int] = {(start[0], start[1], 0): 0}
    parent: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {
        (start[0], start[1], 0): None
    }

    expansions = 0
    while open_list:
        if deadline is not None and expansions & 255 == 0 and time.time() > deadline:
            return None
        expansions += 1

        f, g, r, c, t = heapq.heappop(open_list)
        state = (r, c, t)

        if g > g_best.get(state, INF):
            continue

        if (r, c) == goal and _is_goal_safe(agent_id, goal, t, max_t, indexed_constraints):
            # Reconstruct
            path: List[TimedPos] = []
            cur: Optional[Tuple[int, int, int]] = state
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path

        if t >= max_t:
            continue

        for nr, nc in _neighbors((r, c), grid):
            nt = t + 1
            ns = (nr, nc, nt)

            if _violates_indexed(agent_id, (nr, nc), (r, c), nt, indexed_constraints):
                continue
            ng = g + 1
            if ng < g_best.get(ns, INF):
                g_best[ns] = ng
                h = dist_map[nr][nc]
                if h >= INF:
                    continue
                parent[ns] = state
                heapq.heappush(open_list, (ng + h, ng, nr, nc, nt))

    return None


# ---------------------------------------------------------------------------
# Low-level: joint A* for merged meta-agents
# ---------------------------------------------------------------------------

def _plan_joint(
    agent_ids: List[int],
    starts: List[Pos],
    goals: List[Pos],
    grid: List[List[int]],
    constraints: FrozenSet[Constraint],
    dist_maps: List[List[List[int]]],
    max_t: int = 60,
    deadline: Optional[float] = None,
    constraint_index: Optional[ConstraintIndex] = None,
) -> Optional[Dict[int, Path]]:
    """Joint A* for a merged meta-agent. Very expensive — use small max_t."""
    n = len(agent_ids)
    if n == 1:
        p = _plan_single(
            agent_ids[0],
            starts[0],
            goals[0],
            grid,
            constraints,
            dist_maps[0],
            max_t,
            deadline,
            constraint_index,
        )
        return {agent_ids[0]: p} if p else None

    # Cap joint search for large meta-agents
    if n > 3:
        max_t = min(max_t, 20)

    # Joint state: (pos0_r, pos0_c, pos1_r, pos1_c, ..., t)
    start_flat = tuple(x for s in starts for x in s) + (0,)
    h0 = sum(dm[s[0]][s[1]] for dm, s in zip(dist_maps, starts))
    if h0 >= INF:
        return None
    indexed_constraints = constraint_index or _build_constraint_index(constraints)

    goal_tuple = tuple(goals)

    open_list: list = [(h0, 0, start_flat)]
    g_best: Dict[tuple, int] = {start_flat: 0}
    parent_map: Dict[tuple, Optional[tuple]] = {start_flat: None}

    # Pre-compute neighbor lists per cell for speed
    nb_cache: Dict[Pos, List[Pos]] = {}

    def get_nb(p: Pos) -> List[Pos]:
        if p not in nb_cache:
            nb_cache[p] = _neighbors(p, grid)
        return nb_cache[p]

    expansions = 0
    while open_list:
        if deadline is not None and expansions & 127 == 0 and time.time() > deadline:
            return None
        expansions += 1

        f, g, st = heapq.heappop(open_list)

        if g > g_best.get(st, INF):
            continue

        t = st[-1]
        positions = [(st[2 * i], st[2 * i + 1]) for i in range(n)]

        # Goal check
        if all(positions[i] == goals[i] and _is_goal_safe(agent_ids[i], goals[i], t, max_t, indexed_constraints) for i in range(n)):
            # Reconstruct
            path_lists: List[List[TimedPos]] = [[] for _ in range(n)]
            cur: Optional[tuple] = st
            while cur is not None:
                ct = cur[-1]
                for i in range(n):
                    path_lists[i].append((cur[2 * i], cur[2 * i + 1], ct))
                cur = parent_map[cur]
            for pl in path_lists:
                pl.reverse()
            return {aid: pl for aid, pl in zip(agent_ids, path_lists)}

        if t >= max_t:
            continue

        # Enumerate joint moves
        per_agent_moves = [get_nb(p) for p in positions]

        for combo in product(*per_agent_moves):
            next_pos = list(combo)
            nt = t + 1

            # Internal vertex conflict
            if len(set(next_pos)) < n:
                continue

            # Internal edge-swap conflict
            edge_ok = True
            for i in range(n):
                for j in range(i + 1, n):
                    if positions[i] == next_pos[j] and positions[j] == next_pos[i]:
                        edge_ok = False
                        break
                if not edge_ok:
                    break
            if not edge_ok:
                continue

            # External constraints
            cons_ok = True
            for i in range(n):
                if _violates_indexed(
                    agent_ids[i],
                    next_pos[i],
                    positions[i],
                    nt,
                    indexed_constraints,
                ):
                    cons_ok = False
                    break
            if not cons_ok:
                continue

            ns = tuple(x for p in next_pos for x in p) + (nt,)
            ng = g + 1  # SoC: each step costs 1 for the group

            if ng < g_best.get(ns, INF):
                g_best[ns] = ng
                h = sum(dm[np[0]][np[1]] for dm, np in zip(dist_maps, next_pos))
                if h >= INF:
                    continue
                parent_map[ns] = st
                heapq.heappush(open_list, (ng + h, ng, ns))

    return None


def _plan_prioritized(
    agent_ids: List[int],
    starts: List[Pos],
    goals: List[Pos],
    grid: List[List[int]],
    constraints: FrozenSet[Constraint],
    dist_maps: List[List[List[int]]],
    max_t: int = 200,
    deadline: Optional[float] = None,
) -> Optional[Dict[int, Path]]:
    n = len(agent_ids)
    if n == 0:
        return {}

    # Sort agents by distance to goal to prioritize longer paths first (heuristic)
    indices = list(range(n))
    indices.sort(key=lambda idx: dist_maps[idx][starts[idx][0]][starts[idx][1]], reverse=True)

    current_constraints = set(constraints)
    solution: Dict[int, Path] = {}

    for idx in indices:
        aid = agent_ids[idx]
        start = starts[idx]
        goal = goals[idx]
        dm = dist_maps[idx]

        # Plan for aid
        path = _plan_single(aid, start, goal, grid, frozenset(current_constraints), dm, max_t, deadline)
        if path is None:
            return None

        solution[aid] = path

        # Add path of aid to current_constraints for all OTHER agents in the group
        for other_idx in indices:
            if other_idx == idx:
                continue
            other_aid = agent_ids[other_idx]

            # 1. Vertex constraints
            for t_step in range(len(path)):
                r, c, t = path[t_step]
                current_constraints.add(("vertex", other_aid, (r, c), None, t))

            # 2. Edge constraints
            for t_step in range(1, len(path)):
                prev_r, prev_c, _ = path[t_step - 1]
                curr_r, curr_c, t = path[t_step]
                current_constraints.add(("edge", other_aid, (curr_r, curr_c), (prev_r, prev_c), t))

            # 3. Terminal constraints
            t_arrive = len(path) - 1
            goal_r, goal_c, _ = path[-1]
            for t_prime in range(t_arrive, min(t_arrive + 1, max_t) + 1):
                current_constraints.add(("vertex", other_aid, (goal_r, goal_c), None, t_prime))

    return solution


def _min_vertex_cover(graph: Dict[int, Set[int]]) -> int:
    # graph maps vertex -> set of neighbors
    edges = []
    for u, neighbors in graph.items():
        for v in neighbors:
            if u < v:
                edges.append((u, v))
    if not edges:
        return 0

    # Simple backtracking search with pruning
    best_size = len(graph)

    def search(edge_idx: int, cover: Set[int]):
        nonlocal best_size
        if len(cover) >= best_size:
            return
        if edge_idx == len(edges):
            best_size = min(best_size, len(cover))
            return

        u, v = edges[edge_idx]
        if u in cover or v in cover:
            search(edge_idx + 1, cover)
        else:
            # Option 1: add u to cover
            cover.add(u)
            search(edge_idx + 1, cover)
            cover.remove(u)

            # Option 2: add v to cover
            cover.add(v)
            search(edge_idx + 1, cover)
            cover.remove(v)

    search(0, set())
    return best_size


def _conflict_graph_heuristic(
    solution: Dict[int, Path],
    grid: List[List[int]],
    dist_maps: List[Dict[Pos, int]],
    horizon: Optional[int] = None,
) -> int:
    # Build cardinal conflict graph
    graph: Dict[int, Set[int]] = {}
    for conflict in _iter_conflicts(solution, horizon):
        cardinality = _is_cardinal_estimate(conflict, solution, grid, dist_maps)
        if cardinality == 2:
            u, v = conflict.ai, conflict.aj
            graph.setdefault(u, set()).add(v)
            graph.setdefault(v, set()).add(u)

    return _min_vertex_cover(graph)


# ---------------------------------------------------------------------------
# MA-CBS(B) solver
# ---------------------------------------------------------------------------

class MACBSSolver:
    """
    Meta-Agent Conflict-Based Search for short-horizon MAPF.

    Usage:
        solver = MACBSSolver(grid, [(start, goal), ...])
        paths = solver.solve(B=1, time_limit=0.05)
        # paths: {agent_idx: [(r,c,t), ...]} or None
    """

    def __init__(
        self,
        grid: List[List[int]],
        agents: List[Tuple[Pos, Pos]],
        dist_maps_cache: Optional[Dict[Pos, List[List[int]]]] = None,
    ):
        self.grid = grid
        self.agents = agents
        self.n = len(agents)
        # Reuse reverse-BFS heuristics across rolling-horizon CBS calls.
        self._dist_maps = dist_maps_cache if dist_maps_cache is not None else {}
        self._degree_map: Optional[Dict[Pos, int]] = None
        self.last_stats: Dict[str, object] = {}

    def _get_dist_map(self, goal: Pos) -> List[List[int]]:
        if goal not in self._dist_maps:
            self._dist_maps[goal] = _bfs_distances(goal, self.grid)
        return self._dist_maps[goal]

    def _soc(self, solution: Dict[int, Path]) -> int:
        """Sum of individual path costs (arrival timestep at goal)."""
        return sum(p[-1][2] for p in solution.values())

    def _finalize_stats(self, solution: Dict[int, Path]) -> None:
        if not solution:
            return
        final_soc = self._soc(solution)
        self.last_stats["final_soc"] = final_soc
        self.last_stats["detour_steps"] = max(0, final_soc - int(self.last_stats.get("root_soc", 0)))

        wait_steps = 0
        for p in solution.values():
            for i in range(1, len(p)):
                if p[i][0] == p[i-1][0] and p[i][1] == p[i-1][1]:
                    wait_steps += 1
        self.last_stats["wait_steps"] = wait_steps

    def solve(
        self,
        B: int = 1,
        time_limit: float = 0.05,
        external_constraints: FrozenSet[Constraint] = frozenset(),
        safe_prefix: int = 2,
        allow_prefix_on_timeout: bool = True,
        conflict_check_horizon: Optional[int] = None,
        use_bypass: bool = True,
        use_conflict_selection: bool = False,
        use_cg_heuristic: bool = True,
    ) -> Optional[Dict[int, Path]]:
        self.last_stats = {
            "timeout": False,
            "returned_prefix_safe": False,
            "expanded_ct_nodes": 0,
            "low_level_calls": 0,
            "best_prefix_safe": False,
            "bypass_count": 0,
            "cardinal_conflicts": 0,
            "semi_cardinal_conflicts": 0,
            "non_cardinal_conflicts": 0,
            "merge_count": 0,
            "max_meta_agent_size": 1,
            "prioritized_fallback_calls": 0,
            "prioritized_fallback_successes": 0,
            "root_soc": 0,
            "final_soc": 0,
            "detour_steps": 0,
            "wait_steps": 0,
        }
        if self.n == 0:
            return {}

        deadline = time.time() + time_limit

        # Compute distance maps
        dist_maps = [self._get_dist_map(self.agents[i][1]) for i in range(self.n)]

        # Max planning horizon
        max_horizon = 0
        for i in range(self.n):
            start, goal = self.agents[i]
            d = dist_maps[i][start[0]][start[1]]
            if d >= INF:
                return None  # unreachable goal
            max_horizon = max(max_horizon, d)
        max_horizon = min(max_horizon + self.n * 4, 200)  # some slack

        # Build root CT node
        root_solution: Dict[int, Path] = {}
        for i in range(self.n):
            start, goal = self.agents[i]
            if start == goal:
                root_solution[i] = [(start[0], start[1], 0)]
                continue
            self.last_stats["low_level_calls"] = int(self.last_stats["low_level_calls"]) + 1
            p = _plan_single(i, start, goal, self.grid, external_constraints, dist_maps[i], max_horizon, deadline)
            if p is None:
                self.last_stats["timeout"] = time.time() > deadline
                return None
            root_solution[i] = p

        best_prefix_safe_solution: Optional[Dict[int, Path]] = None
        if _is_prefix_safe(root_solution, safe_prefix):
            best_prefix_safe_solution = root_solution
            self.last_stats["best_prefix_safe"] = True

        root_cost = self._soc(root_solution)
        self.last_stats["root_soc"] = root_cost

        if time.time() > deadline:
            self.last_stats["timeout"] = True
            if allow_prefix_on_timeout and best_prefix_safe_solution is not None:
                self.last_stats["returned_prefix_safe"] = True
                self._finalize_stats(best_prefix_safe_solution)
                return best_prefix_safe_solution
            return None

        root_cost = self._soc(root_solution)
        root_cm: Dict[Tuple[int, int], int] = {}
        root_meta: Dict[int, MetaAgent] = {i: frozenset([i]) for i in range(self.n)}

        # Compute CG heuristic for root
        root_h = 0
        if use_cg_heuristic:
            root_h = _conflict_graph_heuristic(root_solution, self.grid, dist_maps, conflict_check_horizon)

        # CT node: (f_val, node_id, cost, constraints_frozenset, solution, cm, meta_agents)
        node_id = 0
        open_list: list = [(root_cost + root_h, node_id, root_cost, external_constraints, root_solution, root_cm, root_meta)]
        node_id += 1

        best_solution = root_solution
        conflict_count_horizon = max(safe_prefix + 8, 10)
        if conflict_check_horizon is not None:
            conflict_count_horizon = min(conflict_count_horizon, conflict_check_horizon)
        if use_conflict_selection and self._degree_map is None:
            self._degree_map = _degree_map(self.grid)

        while open_list and time.time() < deadline:
            f_val, _, cost, constraints, solution, cm, meta_agents = heapq.heappop(open_list)
            self.last_stats["expanded_ct_nodes"] = int(self.last_stats["expanded_ct_nodes"]) + 1

            if _is_prefix_safe(solution, safe_prefix):
                best_prefix_safe_solution = solution
                self.last_stats["best_prefix_safe"] = True

            if use_conflict_selection:
                conflict = _select_conflict(
                    solution,
                    degree_map=self._degree_map,
                    horizon=conflict_check_horizon,
                    conflict_counts=cm,
                    grid=self.grid,
                    dist_maps=dist_maps,
                )
            else:
                conflict = _detect_first_conflict(solution, horizon=conflict_check_horizon)
            if conflict is None:
                self._finalize_stats(solution)
                return solution  # conflict-free!

            best_solution = solution

            # Classify selected conflict
            cardinality = _is_cardinal_estimate(conflict, solution, self.grid, dist_maps)
            if cardinality == 2:
                self.last_stats["cardinal_conflicts"] = int(self.last_stats["cardinal_conflicts"]) + 1
            elif cardinality == 1:
                self.last_stats["semi_cardinal_conflicts"] = int(self.last_stats["semi_cardinal_conflicts"]) + 1
            else:
                self.last_stats["non_cardinal_conflicts"] = int(self.last_stats["non_cardinal_conflicts"]) + 1

            ai, aj = conflict.ai, conflict.aj
            key = (min(ai, aj), max(ai, aj))
            cm_count = cm.get(key, 0) + 1

            if cm_count > B:
                # --- MERGE ---
                ma_i = meta_agents[ai]
                ma_j = meta_agents[aj]
                if ma_i == ma_j:
                    continue  # already same meta-agent, shouldn't have internal conflict

                merged = ma_i | ma_j
                self.last_stats["merge_count"] = int(self.last_stats["merge_count"]) + 1
                self.last_stats["max_meta_agent_size"] = max(
                    int(self.last_stats["max_meta_agent_size"]),
                    len(merged)
                )

                new_meta = dict(meta_agents)
                for a in merged:
                    new_meta[a] = merged

                merged_ids = sorted(merged)
                merged_starts = [self.agents[a][0] for a in merged_ids]
                merged_goals = [self.agents[a][1] for a in merged_ids]
                merged_dms = [self._get_dist_map(self.agents[a][1]) for a in merged_ids]

                # Filter constraints for this meta-agent
                filtered = frozenset(c for c in constraints if c[1] in merged)

                self.last_stats["low_level_calls"] = int(self.last_stats["low_level_calls"]) + 1
                if len(merged_ids) > 3:
                    self.last_stats["prioritized_fallback_calls"] = int(self.last_stats["prioritized_fallback_calls"]) + 1
                    merged_sol = _plan_prioritized(
                        merged_ids, merged_starts, merged_goals,
                        self.grid, filtered, merged_dms, max_horizon, deadline,
                    )
                    if merged_sol is not None:
                        self.last_stats["prioritized_fallback_successes"] = int(self.last_stats["prioritized_fallback_successes"]) + 1
                else:
                    joint_max_t = min(max_horizon, 60)
                    merged_sol = _plan_joint(
                        merged_ids, merged_starts, merged_goals,
                        self.grid, filtered, merged_dms, joint_max_t, deadline,
                    )
                    if merged_sol is None:
                        self.last_stats["prioritized_fallback_calls"] = int(self.last_stats["prioritized_fallback_calls"]) + 1
                        merged_sol = _plan_prioritized(
                            merged_ids, merged_starts, merged_goals,
                            self.grid, filtered, merged_dms, max_horizon, deadline,
                        )
                        if merged_sol is not None:
                            self.last_stats["prioritized_fallback_successes"] = int(self.last_stats["prioritized_fallback_successes"]) + 1
                if merged_sol is None:
                    continue

                new_solution = dict(solution)
                for a, p in merged_sol.items():
                    new_solution[a] = p

                new_cm = dict(cm)
                new_cm[key] = 0

                merged_cost = self._soc(new_solution)
                merged_h = 0
                if use_cg_heuristic:
                    merged_h = _conflict_graph_heuristic(new_solution, self.grid, dist_maps, conflict_check_horizon)

                heapq.heappush(open_list, (
                    merged_cost + merged_h, node_id, merged_cost,
                    constraints, new_solution, new_cm, new_meta,
                ))
                node_id += 1

            else:
                # --- BRANCH ---
                parent_conflicts = _count_conflicts(
                    solution,
                    horizon=conflict_count_horizon,
                    limit=20,
                )
                branch_children = []
                bypass_child = None

                if conflict.ctype == "vertex":
                    c_i = ("vertex", ai, conflict.loc, None, conflict.time)
                    c_j = ("vertex", aj, conflict.loc, None, conflict.time)
                else:
                    c_i = ("edge", ai, conflict.loc, conflict.loc_to, conflict.time)
                    c_j = ("edge", aj, conflict.loc_to, conflict.loc, conflict.time)
                branches = [(ai, c_i), (aj, c_j)]

                for constrained_agent, new_c in branches:
                    new_constraints = constraints | frozenset([new_c])
                    meta_groups_to_replan = {meta_agents[constrained_agent]}

                    repaired_sol = {}
                    replan_failed = False
                    for ma in meta_groups_to_replan:
                        ma_ids = sorted(ma)
                        ma_constraints = frozenset(c for c in new_constraints if c[1] in ma)

                        if len(ma_ids) == 1:
                            aid = ma_ids[0]
                            start, goal = self.agents[aid]
                            dm = self._get_dist_map(goal)
                            self.last_stats["low_level_calls"] = int(self.last_stats["low_level_calls"]) + 1
                            repaired = _plan_single(aid, start, goal, self.grid, ma_constraints, dm, max_horizon, deadline)
                            if repaired is None:
                                replan_failed = True
                                break
                            repaired_sol[aid] = repaired
                        else:
                            ma_starts = [self.agents[a][0] for a in ma_ids]
                            ma_goals = [self.agents[a][1] for a in ma_ids]
                            ma_dms = [self._get_dist_map(self.agents[a][1]) for a in ma_ids]
                            self.last_stats["low_level_calls"] = int(self.last_stats["low_level_calls"]) + 1
                            if len(ma_ids) > 3:
                                self.last_stats["prioritized_fallback_calls"] = int(self.last_stats["prioritized_fallback_calls"]) + 1
                                sol = _plan_prioritized(
                                    ma_ids, ma_starts, ma_goals,
                                    self.grid, ma_constraints, ma_dms,
                                    max_horizon, deadline,
                                )
                                if sol is not None:
                                    self.last_stats["prioritized_fallback_successes"] = int(self.last_stats["prioritized_fallback_successes"]) + 1
                            else:
                                sol = _plan_joint(
                                    ma_ids, ma_starts, ma_goals,
                                    self.grid, ma_constraints, ma_dms,
                                    min(max_horizon, 60), deadline,
                                )
                                if sol is None:
                                    self.last_stats["prioritized_fallback_calls"] = int(self.last_stats["prioritized_fallback_calls"]) + 1
                                    sol = _plan_prioritized(
                                        ma_ids, ma_starts, ma_goals,
                                        self.grid, ma_constraints, ma_dms,
                                        max_horizon, deadline,
                                    )
                                    if sol is not None:
                                        self.last_stats["prioritized_fallback_successes"] = int(self.last_stats["prioritized_fallback_successes"]) + 1
                            if sol is None:
                                replan_failed = True
                                break
                            for a, p in sol.items():
                                repaired_sol[a] = p

                    if replan_failed:
                        continue

                    new_solution = dict(solution)
                    for a, p in repaired_sol.items():
                        new_solution[a] = p

                    new_cm = dict(cm)
                    new_cm[key] = cm_count
                    child_cost = self._soc(new_solution)

                    child_h = 0
                    if use_cg_heuristic:
                        child_h = _conflict_graph_heuristic(new_solution, self.grid, dist_maps, conflict_check_horizon)

                    child_node = (
                        child_cost + child_h,
                        node_id,
                        child_cost,
                        new_constraints,
                        new_solution,
                        new_cm,
                        dict(meta_agents),
                    )
                    node_id += 1
                    if use_bypass and child_cost <= cost:
                        child_conflicts = _count_conflicts(
                            new_solution,
                            horizon=conflict_count_horizon,
                            limit=20,
                        )
                        if child_conflicts < parent_conflicts and bypass_child is None:
                            bypass_child = child_node
                            continue
                    branch_children.append(child_node)

                if bypass_child is not None:
                    self.last_stats["bypass_count"] = int(self.last_stats["bypass_count"]) + 1
                    heapq.heappush(open_list, bypass_child)
                else:
                    for child_node in branch_children:
                        heapq.heappush(open_list, child_node)

        self.last_stats["timeout"] = time.time() >= deadline
        if allow_prefix_on_timeout and best_prefix_safe_solution is not None:
            self.last_stats["returned_prefix_safe"] = True
            self._finalize_stats(best_prefix_safe_solution)
            return best_prefix_safe_solution
        if allow_prefix_on_timeout and _is_prefix_safe(best_solution, safe_prefix):
            self.last_stats["returned_prefix_safe"] = True
            self._finalize_stats(best_solution)
            return best_solution
        return None
