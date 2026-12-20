"""
Clean, fair graph-search planners (A* Replanning & Pure D* Lite) and exact
Historical Snapshot Potential Shaping Engine for DRS-DQN and baselines.

Note on fairness:
- Both AStarPlanner and DStarLitePlanner are cleanly optimized in pure Python
  (using flat index arrays/dicts and heapq with lazy deletion), with zero artificial delays.
- PotentialEngine queries DStarLiteField (true incremental D* Lite) for dynamic_dstar and
  mismatched modes, and AStarPlanner for static_astar mode, caching only exact converged
  per-query distances (obs_key, subgoal, loaded, pos).
"""
from __future__ import annotations

import heapq
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from env import ACTIONS, Snapshot, SingleAGVRMFSEnv

INF = 1e9


def _buffered_obs_tuple(
    obs_tuple: Tuple[Tuple[int, int], ...],
    track_cells_set: Set[Tuple[int, int]],
    num_patrol: int = 1,
) -> Tuple[Tuple[int, int], ...]:
    """
    Non-oracle 1-cell conservative safety buffer on moving patrolling obstacle(s):
    treats moving O_t (first num_patrol entries) and their immediate 4-neighbors on
    obs_track(s) as temporarily unsafe, while keeping stationary window blockages exact.
    """
    buf: List[Tuple[int, int]] = list(obs_tuple)
    seen = set(obs_tuple)
    for o in obs_tuple[:num_patrol]:
        for dr, dc in ACTIONS:
            nb = (o[0] + dr, o[1] + dc)
            if nb in track_cells_set and nb not in seen:
                seen.add(nb)
                buf.append(nb)
    return tuple(buf)


def _action_from_delta(u: Tuple[int, int], v: Tuple[int, int]) -> int:
    dr, dc = v[0] - u[0], v[1] - u[1]
    for idx, (adr, adc) in enumerate(ACTIONS):
        if dr == adr and dc == adc:
            return idx
    raise ValueError(f"Non-adjacent step {u} -> {v}")


class AStarPlanner:
    """Standard 4-connected A* planner with Manhattan heuristic and online replanning."""

    def __init__(self, env: SingleAGVRMFSEnv, use_safety_buffer: bool = True):
        self.W = env.W
        self.H = env.H
        self.cell_type = env.cell_type
        self.use_safety_buffer = use_safety_buffer
        self.obs_track_cells: Set[Tuple[int, int]] = set(env.spec.obs_track) | set(env.spec.obs_track_2)
        self.cached_path: List[Tuple[int, int]] = []
        self.cached_subgoal: Optional[Tuple[int, int]] = None
        self.cached_loaded: Optional[bool] = None

    def reset(self) -> None:
        self.cached_path = []
        self.cached_subgoal = None
        self.cached_loaded = None

    def _passable(self, r: int, c: int, loaded: bool, goal: Tuple[int, int], obs_set: Set[Tuple[int, int]]) -> bool:
        if r < 1 or r > self.H or c < 1 or c > self.W:
            return False
        if (r, c) in obs_set:
            return False
        ct = self.cell_type[r, c]
        if ct == 0:
            return True
        if ct == 2:
            return (r, c) == goal
        if not loaded:
            return True
        return (r, c) == goal

    def plan_path(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        loaded: bool,
        obs_tuple: Tuple[Tuple[int, int], ...],
    ) -> List[Tuple[int, int]]:
        obs_set = set(obs_tuple)
        pq: List[Tuple[int, int, Tuple[int, int]]] = [
            (abs(start[0] - goal[0]) + abs(start[1] - goal[1]), 0, start)
        ]
        g_score: Dict[Tuple[int, int], int] = {start: 0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        W, H = self.W, self.H
        gr, gc = goal

        while pq:
            _, d, u = heapq.heappop(pq)
            if u == goal:
                path = [u]
                while u in parent:
                    u = parent[u]
                    path.append(u)
                path.reverse()
                return path
            if d > g_score.get(u, 10**9):
                continue
            r, c = u
            nd = d + 1
            for dr, dc in ACTIONS:
                nr, nc = r + dr, c + dc
                if 1 <= nr <= H and 1 <= nc <= W:
                    v = (nr, nc)
                    if not self._passable(nr, nc, loaded, goal, obs_set):
                        continue
                    if nd < g_score.get(v, 10**9):
                        g_score[v] = nd
                        parent[v] = u
                        heapq.heappush(pq, (nd + abs(nr - gr) + abs(nc - gc), nd, v))
        return []

    def select_action(self, env: SingleAGVRMFSEnv) -> Tuple[int, float, bool]:
        """
        Returns (action, decision_ms, replanned_event).
        Replans from scratch on subgoal/load change or if remaining cached path hits obstacle/buffer.
        """
        t0 = time.perf_counter()
        pos = env.pos
        goal = env.subgoal
        loaded = env.loaded
        raw_obs = env.obs_tuple
        obs_tuple = _buffered_obs_tuple(raw_obs, self.obs_track_cells, env.num_patrol) if self.use_safety_buffer else raw_obs
        obs_set = set(obs_tuple)
        raw_set = set(raw_obs)

        need_replan = (
            self.cached_subgoal != goal
            or self.cached_loaded != loaded
            or len(self.cached_path) < 2
            or self.cached_path[0] != pos
        )
        if not need_replan:
            # Check if next step hits safety buffer OR remaining path hits obstacle
            if self.cached_path[1] in obs_set:
                need_replan = True
            else:
                for cell in self.cached_path[1:]:
                    if cell in raw_set:
                        need_replan = True
                        break

        if need_replan:
            path = self.plan_path(pos, goal, loaded, obs_tuple)
            if len(path) < 2:
                # Safe wait/sidestep away from obs_set (prefer track cell not in obs_set)
                act = self._safe_fallback(env, pos, goal, loaded, obs_set, raw_set)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.cached_path = []
                return act, dt_ms, True
            self.cached_path = path
            self.cached_subgoal = goal
            self.cached_loaded = loaded

        nxt = self.cached_path[1]
        self.cached_path = self.cached_path[1:]
        act = _action_from_delta(pos, nxt)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return act, dt_ms, need_replan

    def _safe_fallback(
        self,
        env: SingleAGVRMFSEnv,
        pos: Tuple[int, int],
        goal: Tuple[int, int],
        loaded: bool,
        obs_set: Set[Tuple[int, int]],
        raw_set: Set[Tuple[int, int]],
    ) -> int:
        # Prefer any passable neighbor outside buffered obs_set; fallback to outside raw_set
        for avoid in (obs_set, raw_set):
            best_act = None
            best_dist = 10**9
            for idx, (dr, dc) in enumerate(ACTIONS):
                nr, nc = pos[0] + dr, pos[1] + dc
                if self._passable(nr, nc, loaded, goal, avoid):
                    d = abs(nr - goal[0]) + abs(nc - goal[1])
                    if d < best_dist:
                        best_dist = d
                        best_act = idx
            if best_act is not None:
                return best_act
        return 0


class DStarLiteField:
    """
    Exact reverse D* Lite incremental shortest-path solver (Koenig & Likhachev 2002).
    Searches backward from `goal` toward `start` so g(s) gives exact shortest-path cost.
    Supports incremental edge updates when dynamic obstacles move.
    """

    def __init__(
        self,
        W: int,
        H: int,
        cell_type: np.ndarray,
        goal: Tuple[int, int],
        loaded: bool,
        obs_tuple: Tuple[Tuple[int, int], ...],
        allow_start_in_obs: bool = True,
    ):
        self.W = W
        self.H = H
        self.cell_type = cell_type
        self.goal = goal
        self.loaded = loaded
        self.obs_set: Set[Tuple[int, int]] = set(obs_tuple)
        self.allow_start_in_obs = allow_start_in_obs
        self.start: Tuple[int, int] = goal

        self.g: Dict[Tuple[int, int], float] = {}
        self.rhs: Dict[Tuple[int, int], float] = {}
        self.km: float = 0.0
        self.U: List[Tuple[Tuple[float, float], Tuple[int, int]]] = []
        self.in_open: Dict[Tuple[int, int], Tuple[float, float]] = {}

        self._update_vertex(goal)

    def _get_g(self, u: Tuple[int, int]) -> float:
        return self.g.get(u, INF)

    def _get_rhs(self, u: Tuple[int, int]) -> float:
        return self.rhs.get(u, INF)

    def _h(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def _calc_key(self, u: Tuple[int, int]) -> Tuple[float, float]:
        m = min(self._get_g(u), self._get_rhs(u))
        return (m + self._h(self.start, u) + self.km, m)

    def is_traversable(self, r: int, c: int) -> bool:
        if r < 1 or r > self.H or c < 1 or c > self.W:
            return False
        if (r, c) in self.obs_set:
            return False
        ct = self.cell_type[r, c]
        if ct == 0:
            return True
        if ct == 2:
            return (r, c) == self.goal
        if not self.loaded:
            return True
        return (r, c) == self.goal

    def _can_exit(self, u: Tuple[int, int]) -> bool:
        if self.is_traversable(u[0], u[1]):
            return True
        if u == self.start:
            if self.allow_start_in_obs:
                return True
            r, c = u
            return (u not in self.obs_set) and (1 <= r <= self.H) and (1 <= c <= self.W)
        return False

    def _move_start(self, new_start: Tuple[int, int]) -> None:
        if new_start == self.start:
            return
        old_start = self.start
        self.km += self._h(old_start, new_start)
        self.start = new_start
        # Update old_start and new_start if they are storage stations when loaded=True
        if not self.is_traversable(old_start[0], old_start[1]):
            self._update_vertex(old_start)
        if not self.is_traversable(new_start[0], new_start[1]):
            self._update_vertex(new_start)

    def _neighbors(self, u: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = u
        res = []
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if 1 <= nr <= self.H and 1 <= nc <= self.W:
                res.append((nr, nc))
        return res

    def _update_vertex(self, u: Tuple[int, int]) -> None:
        if u == self.goal:
            self.rhs[u] = INF if (u in self.obs_set) else 0.0
        else:
            if not self._can_exit(u):
                self.rhs[u] = INF
            else:
                best = INF
                for s in self._neighbors(u):
                    if self.is_traversable(s[0], s[1]):
                        val = 1.0 + self._get_g(s)
                        if val < best:
                            best = val
                self.rhs[u] = best

        if u in self.in_open:
            del self.in_open[u]

        if abs(self._get_g(u) - self._get_rhs(u)) > 1e-9:
            k = self._calc_key(u)
            heapq.heappush(self.U, (k, u))
            self.in_open[u] = k

    def _top_key(self) -> Tuple[float, float]:
        while self.U:
            k, u = self.U[0]
            cur = self.in_open.get(u)
            if cur is None or cur != k:
                heapq.heappop(self.U)
            else:
                return k
        return (INF * 2.0, INF * 2.0)

    def _pop(self) -> Tuple[Tuple[float, float], Tuple[int, int]]:
        while self.U:
            k, u = heapq.heappop(self.U)
            cur = self.in_open.get(u)
            if cur is not None and cur == k:
                del self.in_open[u]
                return k, u
        return (INF * 2.0, INF * 2.0), self.goal

    def compute_shortest_path(self, start: Tuple[int, int]) -> float:
        self._move_start(start)

        while self.in_open:
            tk = self._top_key()
            sk = self._calc_key(self.start)
            if not (tk < sk or abs(self._get_rhs(self.start) - self._get_g(self.start)) > 1e-9):
                break
            k_old, u = self._pop()
            if k_old[0] >= INF * 1.9:
                break
            k_new = self._calc_key(u)
            if k_old < k_new:
                heapq.heappush(self.U, (k_new, u))
                self.in_open[u] = k_new
            elif self._get_g(u) > self._get_rhs(u):
                self.g[u] = self._get_rhs(u)
                for pred in self._neighbors(u):
                    self._update_vertex(pred)
            else:
                self.g[u] = INF
                self._update_vertex(u)
                for pred in self._neighbors(u):
                    self._update_vertex(pred)

        return self._get_g(self.start)

    def update_obstacles(self, new_obs_tuple: Tuple[Tuple[int, int], ...], cur_pos: Tuple[int, int]) -> bool:
        new_set = set(new_obs_tuple)
        if new_set == self.obs_set:
            if cur_pos != self.start:
                self.compute_shortest_path(cur_pos)
            return False
        self._move_start(cur_pos)

        changed = (self.obs_set - new_set) | (new_set - self.obs_set)
        self.obs_set = new_set
        affected: Set[Tuple[int, int]] = set()
        for cell in changed:
            affected.add(cell)
            for nb in self._neighbors(cell):
                affected.add(nb)
        for u in affected:
            self._update_vertex(u)
        self.compute_shortest_path(cur_pos)
        return True

    def is_converged(self, pos: Tuple[int, int]) -> bool:
        if pos != self.start:
            return False
        if abs(self._get_g(pos) - self._get_rhs(pos)) > 1e-9:
            return False
        if not self.in_open:
            return True
        return self._top_key() >= self._calc_key(pos)

    def next_step(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        best_v = None
        best_cost = INF
        for v in self._neighbors(pos):
            if self.is_traversable(v[0], v[1]):
                val = 1.0 + self._get_g(v)
                if val < best_cost:
                    best_cost = val
                    best_v = v
        return best_v if best_v is not None else pos


class DStarLitePlanner:
    """Online Pure D* Lite replanner preserving search tree across obstacle steps within each subgoal."""

    def __init__(self, env: SingleAGVRMFSEnv, use_safety_buffer: bool = True):
        self.W = env.W
        self.H = env.H
        self.cell_type = env.cell_type
        self.use_safety_buffer = use_safety_buffer
        self.obs_track_cells: Set[Tuple[int, int]] = set(env.spec.obs_track) | set(env.spec.obs_track_2)
        self.field: Optional[DStarLiteField] = None
        self.cur_goal: Optional[Tuple[int, int]] = None
        self.cur_loaded: Optional[bool] = None

    def reset(self) -> None:
        self.field = None
        self.cur_goal = None
        self.cur_loaded = None

    def select_action(self, env: SingleAGVRMFSEnv) -> Tuple[int, float, bool]:
        t0 = time.perf_counter()
        pos = env.pos
        goal = env.subgoal
        loaded = env.loaded
        raw_obs = env.obs_tuple
        obs_tuple = _buffered_obs_tuple(raw_obs, self.obs_track_cells, env.num_patrol) if self.use_safety_buffer else raw_obs
        replanned = False

        if self.field is None or self.cur_goal != goal or self.cur_loaded != loaded:
            self.field = DStarLiteField(self.W, self.H, self.cell_type, goal, loaded, obs_tuple)
            self.field.compute_shortest_path(pos)
            self.cur_goal = goal
            self.cur_loaded = loaded
            replanned = True
        else:
            if set(obs_tuple) != self.field.obs_set:
                self.field.update_obstacles(obs_tuple, pos)
                replanned = True
            elif pos != self.field.start:
                self.field.compute_shortest_path(pos)

        nxt = self.field.next_step(pos)
        if nxt == pos or self.field._get_g(nxt) >= INF * 0.5:
            # Safe sidestep outside buffered obs_set, fallback to outside raw_obs
            for avoid in (set(obs_tuple), set(raw_obs)):
                best_act = None
                best_d = 10**9
                for idx, (dr, dc) in enumerate(ACTIONS):
                    nr, nc = pos[0] + dr, pos[1] + dc
                    if env.is_passable(nr, nc, loaded, goal, tuple(avoid)):
                        d = abs(nr - goal[0]) + abs(nc - goal[1])
                        if d < best_d:
                            best_d = d
                            best_act = idx
                if best_act is not None:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    return best_act, dt_ms, replanned
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return 0, dt_ms, replanned

        act = _action_from_delta(pos, nxt)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return act, dt_ms, replanned


class PotentialEngine:
    """
    Exact Historical-Snapshot Potential Shaping Engine with per-query verified caching.
    Supports:
      - "dynamic_dstar": True incremental D* Lite solver (DStarLiteField) on historical snapshot
      - "static_astar": True A* shortest-path solver (AStarPlanner) ignoring dynamic obstacles
      - "mismatched": Uses live current obstacle position on the same D* Lite solver (ablation)
      - "apf": Local Artificial Potential Field (attractive + local obstacle repulsion)
    """

    def __init__(
        self,
        env: SingleAGVRMFSEnv,
        mode: str = "dynamic_dstar",
        omega: float = 2.0,
        gamma: float = 0.95,
        max_cache_size: int = 500000,
        max_solvers: int = 512,
    ):
        self.W = env.W
        self.H = env.H
        self.cell_type = env.cell_type
        self.mode = mode
        self.omega = omega
        self.gamma = gamma
        self.g_max = float(self.W + self.H)
        self.g_cap = 2.0 * self.g_max
        self.max_cache_size = max_cache_size
        self.max_solvers = max_solvers

        # Per-query exact verified cache: (obs_key, subgoal, loaded, pos) -> exact distance float
        self._dist_cache: Dict[Tuple, float] = {}
        # Persistent D* Lite solver pool keyed by (subgoal, loaded)
        self._dstar_solvers: Dict[Tuple[Tuple[int, int], bool], DStarLiteField] = {}
        # Real A* planner for static_astar mode
        self._astar_planner = AStarPlanner(env, use_safety_buffer=False)

        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.dstar_queries: int = 0
        self.dstar_cold_starts: int = 0
        self.dstar_incremental_repairs: int = 0
        self.dstar_same_obs_reuses: int = 0
        self.astar_queries: int = 0

    def _insert_cache(self, key: Tuple, dist: float) -> None:
        self._dist_cache[key] = dist
        if len(self._dist_cache) > self.max_cache_size:
            self._dist_cache.pop(next(iter(self._dist_cache)))

    def get_distance(
        self,
        pos: Tuple[int, int],
        obs_tuple: Tuple[Tuple[int, int], ...],
        subgoal: Tuple[int, int],
        loaded: bool,
    ) -> float:
        obs_key = tuple(sorted(set(obs_tuple))) if obs_tuple else ()
        key = (obs_key, subgoal, loaded, pos)
        cached = self._dist_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        if self.mode == "static_astar":
            self.astar_queries += 1
            if pos == subgoal and subgoal not in obs_key:
                d = 0.0
            elif pos in obs_key:
                d = INF
            else:
                path = self._astar_planner.plan_path(pos, subgoal, loaded, obs_key)
                d = float(len(path) - 1) if path else INF
        else:
            self.dstar_queries += 1
            skey = (subgoal, loaded)
            solver = self._dstar_solvers.get(skey)
            if solver is None or solver.km > 1e6:
                solver = DStarLiteField(
                    self.W,
                    self.H,
                    self.cell_type,
                    subgoal,
                    loaded,
                    obs_key,
                    allow_start_in_obs=False,
                )
                d = solver.compute_shortest_path(pos)
                self._dstar_solvers[skey] = solver
                if len(self._dstar_solvers) > self.max_solvers:
                    self._dstar_solvers.pop(next(iter(self._dstar_solvers)))
                self.dstar_cold_starts += 1
            elif solver.obs_set != set(obs_key):
                solver.update_obstacles(obs_key, pos)
                d = solver._get_g(pos)
                self.dstar_incremental_repairs += 1
            else:
                d = solver.compute_shortest_path(pos)
                self.dstar_same_obs_reuses += 1
            assert solver.is_converged(pos), f"D* Lite not converged at {pos} for {skey}"

        d_val = float(d)
        self._insert_cache(key, d_val)
        return d_val

    def get_stats(self) -> Dict[str, float | int]:
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "cache_entries": len(self._dist_cache),
            "dstar_queries": self.dstar_queries,
            "dstar_cold_starts": self.dstar_cold_starts,
            "dstar_incremental_repairs": self.dstar_incremental_repairs,
            "dstar_same_obs_reuses": self.dstar_same_obs_reuses,
            "astar_queries": self.astar_queries,
        }

    def _apf_potential(
        self,
        pos: Tuple[int, int],
        obs_tuple: Tuple[Tuple[int, int], ...],
        subgoal: Tuple[int, int],
        loaded: bool,
    ) -> float:
        # Attractive potential based on Euclidean distance (normalized by g_max)
        d_goal = ((pos[0] - subgoal[0]) ** 2 + (pos[1] - subgoal[1]) ** 2) ** 0.5
        phi_att = -self.omega * min(d_goal, self.g_cap) / self.g_max

        # Local repulsive potential within radius 2 around dynamic obstacles and forbidden neighbors
        rep = 0.0
        for orow, ocol in obs_tuple:
            d_obs = ((pos[0] - orow) ** 2 + (pos[1] - ocol) ** 2) ** 0.5
            if d_obs <= 2.2:
                rep += 0.35 * self.omega * ((1.0 / max(d_obs, 0.5) - 1.0 / 2.5) ** 2)
        return phi_att - min(rep, self.omega)

    def potential(
        self,
        snap: Snapshot,
        live_obs_tuple: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> float:
        if self.mode in ("dynamic_dstar", "dynamic_dstar_decoupled"):
            d = self.get_distance(snap.pos, snap.obs_tuple, snap.subgoal, snap.loaded)
            return -self.omega * min(d, self.g_cap) / self.g_max
        elif self.mode == "static_astar":
            d = self.get_distance(snap.pos, (), snap.subgoal, snap.loaded)
            return -self.omega * min(d, self.g_cap) / self.g_max
        elif self.mode == "mismatched":
            obs_use = live_obs_tuple if live_obs_tuple is not None else snap.obs_tuple
            d = self.get_distance(snap.pos, obs_use, snap.subgoal, snap.loaded)
            return -self.omega * min(d, self.g_cap) / self.g_max
        elif self.mode == "apf":
            return self._apf_potential(snap.pos, snap.obs_tuple, snap.subgoal, snap.loaded)
        raise ValueError(f"Unknown potential mode: {self.mode}")

    def shaping_reward(
        self,
        snap_t: Snapshot,
        snap_next: Snapshot,
        done: bool,
        live_obs_tuple: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> float:
        phi_t = self.potential(snap_t, live_obs_tuple=live_obs_tuple)
        if done:
            phi_next = 0.0
        elif self.mode == "dynamic_dstar_decoupled":
            # Evaluate s_{t+1} position on pre-transition topology (O_t, g_t, q_t) to eliminate
            # exogenous blockage-shift and subgoal-switch potential shocks.
            obs_tilde = tuple(o for o in snap_t.obs_tuple if o != snap_next.pos)
            d_next = self.get_distance(snap_next.pos, obs_tilde, snap_t.subgoal, snap_t.loaded)
            phi_next = -self.omega * min(d_next, self.g_cap) / self.g_max
        else:
            phi_next = self.potential(snap_next, live_obs_tuple=live_obs_tuple)
        return self.gamma * phi_next - phi_t

    def batch_shaping_rewards(
        self,
        snaps_t: List[Snapshot],
        snaps_next: List[Snapshot],
        dones: np.ndarray,
        live_obs_tuple: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> np.ndarray:
        n = len(snaps_t)
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            out[i] = self.shaping_reward(
                snaps_t[i],
                snaps_next[i],
                bool(dones[i] > 0.5),
                live_obs_tuple=live_obs_tuple,
            )
        return out

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return (100.0 * self.cache_hits / total) if total > 0 else 0.0
