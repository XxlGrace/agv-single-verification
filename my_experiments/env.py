"""
Single-AGV RMFS Discrete Grid Simulation Environment (Section 3.2.1 & Table 2).
Supports load-dependent traversability, Pickup->Delivery->Return task sequences,
6-channel spatial observation (VLM, FLM, CLM, TLM, CoordX, CoordY),
compact immutable snapshots for 12-tuple historical replay, and three dynamic obstacle modes:
  - "periodic_1": 1 obstacle patrolling obs_track periodically
  - "periodic_2": 2 obstacles patrolling obs_track and obs_track_2 simultaneously
  - "stochastic_1": 1 obstacle on obs_track with stochastic forward/pause/reverse dynamics
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from layouts import LayoutSpec, get_layout

# 4 discrete actions: Up, Down, Left, Right
ACTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES: Tuple[str, ...] = ("Up", "Down", "Left", "Right")


@dataclass(frozen=True)
class Snapshot:
    obs_tuple: Tuple[Tuple[int, int], ...]
    pos: Tuple[int, int]
    subgoal: Tuple[int, int]
    loaded: bool


class SingleAGVRMFSEnv:
    def __init__(
        self,
        layout_name: str = "Layout-2",
        obstacle_mode: str = "periodic_1",
        reward_subgoal: float = 10.0,
        reward_step: float = -0.1,
        reward_illegal: float = -10.0,
    ):
        self.spec: LayoutSpec = get_layout(layout_name)
        self.layout_name: str = self.spec.name
        self.W: int = self.spec.W
        self.H: int = self.spec.H
        self.obstacle_mode: str = obstacle_mode
        self.reward_subgoal: float = reward_subgoal
        self.reward_step: float = reward_step
        self.reward_illegal: float = reward_illegal

        self.stations = set(self.spec.stations)
        self.station_list = list(self.spec.stations)
        self.picks = list(self.spec.picks)
        self.pick_set = set(self.picks)
        self.tracks = [
            (r, c)
            for r in range(1, self.H + 1)
            for c in range(1, self.W + 1)
            if (r, c) not in self.stations and (r, c) not in self.pick_set
        ]
        self.track_set = set(self.tracks)

        # Static cell type array (1-indexed): 0=Track, 1=StorageStation, 2=PickingStation
        self.cell_type = np.zeros((self.H + 1, self.W + 1), dtype=np.int8)
        for r, c in self.stations:
            self.cell_type[r, c] = 1
        for r, c in self.picks:
            self.cell_type[r, c] = 2

        # Precompute CoordConv X, Y channels in [-1, 1], shape (H, W)
        xs = np.linspace(-1.0, 1.0, self.W, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, self.H, dtype=np.float32)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        self.coord_x = grid_x
        self.coord_y = grid_y

        # Precompute base static traversability masks for speed
        # Empty base mask: Track (0) or StorageStation (1) are 1, PickingStation (2) is 0
        self._base_empty = ((self.cell_type[1:, 1:] == 0) | (self.cell_type[1:, 1:] == 1)).astype(np.float32)
        # Loaded base mask: only Track (0) is 1
        self._base_loaded = (self.cell_type[1:, 1:] == 0).astype(np.float32)

        self.N_task: int = min(self.spec.num_stations, 50)
        self.max_subgoal_steps: int = 4 * (self.W + self.H)

        # Episode state
        self.rng = random.Random(0)
        self.tasks: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        self.task_idx: int = 0
        self.stage: int = 0  # 0=Pickup, 1=Delivery, 2=Return
        self.loaded: bool = False
        self.pos: Tuple[int, int] = (1, 1)
        self.subgoal: Tuple[int, int] = (1, 1)
        self.obs_states: List[List[int]] = []  # list of [track_idx, dir]
        self.obs_tracks: List[Tuple[Tuple[int, int], ...]] = []
        self.blockage_cells: Tuple[Tuple[int, int], ...] = ()
        self.num_patrol: int = 1
        self.blockage_shift_interval: int = 20
        self.blockage_k: int = 3
        self.bottleneck_per_band_k: int = 3
        self.obs_tuple: Tuple[Tuple[int, int], ...] = ()

        self.subgoals_done: int = 0
        self.episode_steps: int = 0
        self.subgoal_steps: int = 0
        self.done: bool = False
        self.collision_terminated: bool = False
        self.timeout_terminated: bool = False

    def _init_obstacles(self) -> None:
        self.obs_tracks = [self.spec.obs_track]
        if self.obstacle_mode == "periodic_2":
            if not self.spec.obs_track_2:
                raise ValueError(f"{self.layout_name} has no obs_track_2 defined.")
            self.obs_tracks.append(self.spec.obs_track_2)
        self.num_patrol = len(self.obs_tracks)

        self.obs_states = []
        for trk in self.obs_tracks:
            idx = self.rng.randrange(len(trk))
            if idx == 0:
                d = 1
            elif idx == len(trk) - 1:
                d = -1
            else:
                d = self.rng.choice([-1, 1])
            self.obs_states.append([idx, d])

        self.blockage_cells = ()
        if self.obstacle_mode == "dynamic_blockage":
            if not self.spec.blockage_slots:
                raise ValueError(f"{self.layout_name} has no blockage_slots defined.")
            self._resample_blockages(exclude=set())
        elif self.obstacle_mode == "bottleneck_blockage":
            if not self.spec.bottleneck_slots:
                raise ValueError(f"{self.layout_name} has no bottleneck_slots defined.")
            self._resample_bottleneck_blockages(exclude=set())
        self._sync_obs_tuple()

    def _is_fully_connected(self, blocked_set: set) -> bool:
        """Verify all unblocked tracks, storage stations, and picking stations stay connected under loaded=True."""
        start = next((t for t in self.tracks if t not in blocked_set), None)
        if start is None:
            return False
        vis = {start}
        q = deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in ACTIONS:
                nr, nc = r + dr, c + dc
                if (
                    1 <= nr <= self.H
                    and 1 <= nc <= self.W
                    and (nr, nc) not in blocked_set
                    and self.cell_type[nr, nc] == 0
                    and (nr, nc) not in vis
                ):
                    vis.add((nr, nc))
                    q.append((nr, nc))
        for t in self.tracks:
            if t not in blocked_set and t not in vis:
                return False
        for cell in self.station_list:
            if cell in blocked_set:
                return False
            if not any((cell[0] + dr, cell[1] + dc) in vis for dr, dc in ACTIONS):
                return False
        for pk in self.picks:
            if pk in blocked_set:
                return False
            if sum(1 for dr, dc in ACTIONS if (pk[0] + dr, pk[1] + dc) in vis) < 2:
                return False
        return True

    def _resample_bottleneck_blockages(self, exclude: set) -> None:
        # Group bottleneck_slots by starting row tier (4 vertical aisles per tier)
        tiers: Dict[int, List[Tuple[Tuple[int, int], ...]]] = {}
        for slot in self.spec.bottleneck_slots:
            tiers.setdefault(slot[0][0], []).append(slot)

        for _ in range(30):
            chosen: List[Tuple[Tuple[int, int], ...]] = []
            for row_key in sorted(tiers):
                tier_slots = tiers[row_key]
                valid = [sl for sl in tier_slots if not any(c in exclude for c in sl)]
                # Leave at least 1 aisle per tier open so every horizontal band remains connected
                max_block = min(self.bottleneck_per_band_k, max(0, len(tier_slots) - 1), len(valid))
                if max_block > 0:
                    chosen.extend(self.rng.sample(valid, max_block))
            cand = {cell for sl in chosen for cell in sl}
            if self._is_fully_connected(cand):
                self.blockage_cells = tuple(sorted(cand))
                return
        self.blockage_cells = ()

    def _resample_blockages(self, exclude: set) -> None:
        valid_slots = [
            slot for slot in self.spec.blockage_slots
            if not any(cell in exclude for cell in slot)
        ]
        if len(valid_slots) < self.blockage_k:
            chosen = valid_slots
        else:
            chosen = self.rng.sample(valid_slots, self.blockage_k)
        cells: List[Tuple[int, int]] = []
        for slot in chosen:
            cells.extend(slot)
        self.blockage_cells = tuple(sorted(cells))

    def _sync_obs_tuple(self) -> None:
        patrol = tuple(trk[st[0]] for trk, st in zip(self.obs_tracks, self.obs_states))
        self.obs_tuple = patrol + self.blockage_cells

    def _step_obstacles(self, pending_pos: Optional[Tuple[int, int]] = None) -> None:
        for i, trk in enumerate(self.obs_tracks):
            idx, d = self.obs_states[i]
            n = len(trk)
            if self.obstacle_mode == "stochastic_1":
                u = self.rng.random()
                if u < 0.15:
                    # pause
                    continue
                elif u < 0.25:
                    # reverse direction
                    d = -d
            nxt = idx + d
            if nxt < 0 or nxt >= n:
                d = -d
                nxt = idx + d
            self.obs_states[i][0] = nxt
            self.obs_states[i][1] = d
        if self.obstacle_mode in ("dynamic_blockage", "bottleneck_blockage") and (self.episode_steps % self.blockage_shift_interval == 0):
            # Never relocate blockages onto current/next AGV cell, current subgoal, or patrolling obstacle
            patrol_set = {trk[st[0]] for trk, st in zip(self.obs_tracks, self.obs_states)}
            exclude = {self.pos, self.subgoal} | patrol_set
            if pending_pos is not None:
                exclude.add(pending_pos)
            if self.obstacle_mode == "dynamic_blockage":
                self._resample_blockages(exclude=exclude)
            else:
                self._resample_bottleneck_blockages(exclude=exclude)
        self._sync_obs_tuple()

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng.seed(seed)

        self._init_obstacles()

        # Sample task sequence of length N_task (each storage station visited once)
        station_order = list(self.station_list)
        self.rng.shuffle(station_order)
        self.tasks = [(st, self.rng.choice(self.picks)) for st in station_order]
        self.task_idx = 0
        self.stage = 0
        self.loaded = False
        self.subgoal = self.tasks[0][0]

        # Sample start position on a track cell not occupied by dynamic obstacles
        obs_set = set(self.obs_tuple)
        valid_starts = [p for p in self.tracks if p not in obs_set]
        self.pos = self.rng.choice(valid_starts)

        self.subgoals_done = 0
        self.episode_steps = 0
        self.subgoal_steps = 0
        self.done = False
        self.collision_terminated = False
        self.timeout_terminated = False
        return self.get_obs()

    def is_passable(
        self,
        r: int,
        c: int,
        loaded: Optional[bool] = None,
        subgoal: Optional[Tuple[int, int]] = None,
        obs_tuple: Optional[Tuple[Tuple[int, int], ...]] = None,
    ) -> bool:
        if r < 1 or r > self.H or c < 1 or c > self.W:
            return False
        obs = self.obs_tuple if obs_tuple is None else obs_tuple
        if (r, c) in obs:
            return False
        ct = self.cell_type[r, c]
        if ct == 0:
            return True
        sg = self.subgoal if subgoal is None else subgoal
        if ct == 2:
            return (r, c) == sg
        ld = self.loaded if loaded is None else loaded
        if not ld:
            return True
        return (r, c) == sg

    def get_obs(self) -> np.ndarray:
        vlm = (self._base_loaded if self.loaded else self._base_empty).copy()
        sr, sc = self.subgoal
        vlm[sr - 1, sc - 1] = 1.0
        for orow, ocol in self.obs_tuple:
            vlm[orow - 1, ocol - 1] = 0.0
        flm = 1.0 - vlm

        clm = np.zeros((self.H, self.W), dtype=np.float32)
        clm[self.pos[0] - 1, self.pos[1] - 1] = 1.0

        tlm = np.zeros((self.H, self.W), dtype=np.float32)
        tlm[sr - 1, sc - 1] = 1.0

        return np.stack([vlm, flm, clm, tlm, self.coord_x, self.coord_y], axis=0)

    def get_snapshot(self) -> Snapshot:
        return Snapshot(
            obs_tuple=self.obs_tuple,
            pos=self.pos,
            subgoal=self.subgoal,
            loaded=self.loaded,
        )

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.done:
            raise RuntimeError("step() called after episode termination.")

        self.episode_steps += 1
        self.subgoal_steps += 1
        dr, dc = ACTIONS[action]
        old_pos = self.pos
        old_obs = self.obs_tuple
        nr, nc = old_pos[0] + dr, old_pos[1] + dc

        # Step 1 of Table 2: dynamic obstacles move to O_{t+1}
        self._step_obstacles(pending_pos=(nr, nc))

        # Step 2: Check bounds, static load-dependent legality, vertex collision, and edge-swap collision
        edge_swap = ((nr, nc) in old_obs) and (old_pos in self.obs_tuple)
        if edge_swap or (not self.is_passable(nr, nc)):
            self.done = True
            self.collision_terminated = True
            return self.get_obs(), self.reward_illegal, True, {
                "illegal": True,
                "timeout": False,
                "subgoals_done": self.subgoals_done,
                "completed_all": False,
            }

        self.pos = (nr, nc)

        # Step 3-5: Check subgoal completion & stage transition
        if self.pos != self.subgoal:
            if self.subgoal_steps >= self.max_subgoal_steps:
                self.done = True
                self.timeout_terminated = True
                return self.get_obs(), self.reward_step, True, {
                    "illegal": False,
                    "timeout": True,
                    "subgoals_done": self.subgoals_done,
                    "completed_all": False,
                }
            return self.get_obs(), self.reward_step, False, {
                "illegal": False,
                "timeout": False,
                "subgoals_done": self.subgoals_done,
                "completed_all": False,
            }

        # Reached current subgoal!
        self.subgoals_done += 1
        self.subgoal_steps = 0
        cur_st, cur_pk = self.tasks[self.task_idx]

        if self.stage == 0:  # Pickup -> Delivery
            self.loaded = True
            self.stage = 1
            self.subgoal = cur_pk
        elif self.stage == 1:  # Delivery -> Return
            self.loaded = True
            self.stage = 2
            self.subgoal = cur_st
        else:  # Return -> Next task or Done
            self.loaded = False
            self.task_idx += 1
            if self.task_idx >= self.N_task:
                self.done = True
                return self.get_obs(), self.reward_subgoal, True, {
                    "illegal": False,
                    "timeout": False,
                    "subgoals_done": self.subgoals_done,
                    "completed_all": True,
                }
            self.stage = 0
            self.subgoal = self.tasks[self.task_idx][0]

        return self.get_obs(), self.reward_subgoal, False, {
            "illegal": False,
            "timeout": False,
            "subgoals_done": self.subgoals_done,
            "completed_all": False,
        }
