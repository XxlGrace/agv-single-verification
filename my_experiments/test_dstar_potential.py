"""
Automated verification suite comparing PotentialEngine (DStarLiteField & AStarPlanner)
against an independent reference BFS under identical RMFS passability rules.

Covers:
1. Obstacle addition and removal across all 5 layouts (single patrol + blockage_slots).
2. Unreachable -> obstacle removed -> recoverable transitions (aisle sealing & subgoal blocking).
3. Load and subgoal transitions (Pickup loaded=False->True on storage station, Delivery on picking station, Return).
4. Terminal step d_t = 1 (F_t = -Phi(s_t) and collision terminal steps).
5. Out-of-order experience replay consistency across 5 random permutations of 500 real transitions.
6. Static-A* exact equivalence vs independent BFS with obs=().
7. Verification that D* Lite incremental repairs fire and cache contains only verified queried entries.
"""
from __future__ import annotations

import os
import random
import sys
from collections import deque
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from env import ACTIONS, Snapshot, SingleAGVRMFSEnv
from search_planners import INF, AStarPlanner, DStarLiteField, DStarLitePlanner, PotentialEngine


def ref_bfs_distance(
    W: int,
    H: int,
    cell_type: np.ndarray,
    pos: Tuple[int, int],
    obs_tuple: Tuple[Tuple[int, int], ...],
    subgoal: Tuple[int, int],
    loaded: bool,
) -> float:
    """Independent forward BFS from `pos` to `subgoal` matching env.py passability."""
    obs_set = set(obs_tuple)
    r0, c0 = pos
    if not (1 <= r0 <= H and 1 <= c0 <= W) or pos in obs_set:
        return INF
    if pos == subgoal:
        return 0.0
    if subgoal in obs_set:
        return INF

    dist: Dict[Tuple[int, int], int] = {pos: 0}
    q = deque([pos])
    while q:
        r, c = q.popleft()
        nd = dist[(r, c)] + 1
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if not (1 <= nr <= H and 1 <= nc <= W):
                continue
            nxt = (nr, nc)
            if nxt in dist or nxt in obs_set:
                continue
            ct = cell_type[nr, nc]
            # Static passability matching env.is_passable
            if ct == 0 or (ct == 1 and not loaded) or nxt == subgoal:
                if nxt == subgoal:
                    return float(nd)
                dist[nxt] = nd
                q.append(nxt)
    return INF


def ref_potential(env: SingleAGVRMFSEnv, snap: Snapshot, omega: float = 2.0, static: bool = False) -> float:
    obs = () if static else snap.obs_tuple
    d = ref_bfs_distance(env.W, env.H, env.cell_type, snap.pos, obs, snap.subgoal, snap.loaded)
    g_max = float(env.W + env.H)
    g_cap = 2.0 * g_max
    return -omega * min(d, g_cap) / g_max


def ref_shaping(
    env: SingleAGVRMFSEnv,
    st: Snapshot,
    sn: Snapshot,
    done: bool,
    omega: float = 2.0,
    gamma: float = 0.95,
    static: bool = False,
) -> float:
    phi_t = ref_potential(env, st, omega=omega, static=static)
    phi_n = 0.0 if done else ref_potential(env, sn, omega=omega, static=static)
    return gamma * phi_n - phi_t


def test_1_obstacle_add_remove_all_layouts() -> None:
    rng = random.Random(101)
    for layout_name in ("Layout-1", "Layout-2", "Layout-3", "Layout-4", "Layout-5"):
        mode = "dynamic_blockage" if layout_name in ("Layout-2", "Layout-5") else "periodic_1"
        env = SingleAGVRMFSEnv(layout_name, obstacle_mode=mode)
        pot = PotentialEngine(env, mode="dynamic_dstar", omega=4.0, gamma=0.95)

        # Build a sequence of obstacle add/remove snapshots on a shared (subgoal, loaded)
        # to directly exercise DStarLiteField incremental repair in both directions.
        for loaded in (False, True):
            goal = env.picks[0] if loaded else env.station_list[len(env.station_list) // 2]
            base_obs = (env.spec.obs_track[0],)
            obs_seq = [base_obs]
            obs_seq.append((env.spec.obs_track[2],))
            if env.spec.blockage_slots:
                b0 = env.spec.blockage_slots[0]
                b1 = env.spec.blockage_slots[1]
                obs_seq.append(base_obs + b0)            # add blockage
                obs_seq.append(base_obs + b0 + b1)       # add second blockage
                obs_seq.append(base_obs + b1)            # remove first blockage
                obs_seq.append(base_obs)                 # remove all blockages
            else:
                obs_seq.append(base_obs + (env.spec.obs_track[3],))  # add extra obs
                obs_seq.append((env.spec.obs_track[3],))             # remove first obs
                obs_seq.append(())                                   # remove all obs

            positions = rng.sample(env.tracks, min(15, len(env.tracks))) + [goal]
            for obs in obs_seq:
                for pos in positions:
                    d_pot = pot.get_distance(pos, obs, goal, loaded)
                    d_ref = ref_bfs_distance(env.W, env.H, env.cell_type, pos, obs, goal, loaded)
                    assert abs(d_pot - d_ref) == 0.0, (
                        f"{layout_name} loaded={loaded} pos={pos} goal={goal} obs={obs}: "
                        f"D*={d_pot} vs BFS={d_ref}"
                    )
                    snap = Snapshot(obs_tuple=obs, pos=pos, subgoal=goal, loaded=loaded)
                    p_pot = pot.potential(snap)
                    p_ref = ref_potential(env, snap, omega=4.0)
                    assert abs(p_pot - p_ref) < 1e-12
        assert pot.dstar_incremental_repairs > 0, f"{layout_name} had no incremental repairs!"
        assert len(pot._dist_cache) <= pot.cache_misses
    print("[PASS] Test 1: Obstacle add/remove across all 5 layouts (max_diff == 0.0)")


def test_2_unreachable_then_recoverable() -> None:
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage")
    pot = PotentialEngine(env, mode="dynamic_dstar", omega=2.0, gamma=0.95)

    # Case A: Surround pos=(1, 1) completely with obstacles, then remove one
    goal = (15, 5)
    pos = (1, 1)
    blocked_obs = ((1, 2), (2, 1))
    d1 = pot.get_distance(pos, blocked_obs, goal, loaded=True)
    r1 = ref_bfs_distance(env.W, env.H, env.cell_type, pos, blocked_obs, goal, loaded=True)
    assert d1 >= 1e8 and r1 >= 1e8

    # Remove (1, 2) -> becomes reachable!
    unblocked_obs = ((2, 1),)
    d2 = pot.get_distance(pos, unblocked_obs, goal, loaded=True)
    r2 = ref_bfs_distance(env.W, env.H, env.cell_type, pos, unblocked_obs, goal, loaded=True)
    assert d2 < 1e6 and d2 == r2, f"Expected recoverable path, got D*={d2}, BFS={r2}"

    # Re-add (1, 2) -> unreachable again (must bypass cache via new obs key)
    d3 = pot.get_distance(pos, blocked_obs, goal, loaded=True)
    assert d3 >= 1e8

    # Case B: Subgoal itself temporarily occupied by obstacle, then cleared
    obs_on_goal = (goal,)
    d4 = pot.get_distance((14, 5), obs_on_goal, goal, loaded=True)
    r4 = ref_bfs_distance(env.W, env.H, env.cell_type, (14, 5), obs_on_goal, goal, loaded=True)
    assert d4 >= 1e8 and r4 >= 1e8

    d5 = pot.get_distance((14, 5), ((14, 4),), goal, loaded=True)
    r5 = ref_bfs_distance(env.W, env.H, env.cell_type, (14, 5), ((14, 4),), goal, loaded=True)
    assert d5 == 1.0 and r5 == 1.0

    # Case C: Start position occupied by dynamic obstacle -> INF
    d6 = pot.get_distance((14, 5), ((14, 5),), goal, loaded=True)
    r6 = ref_bfs_distance(env.W, env.H, env.cell_type, (14, 5), ((14, 5),), goal, loaded=True)
    assert d6 >= 1e8 and r6 >= 1e8

    print("[PASS] Test 2: Unreachable -> obstacle removed -> recoverable (subgoal/aisle/start)")


def test_3_load_and_subgoal_switching() -> None:
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="periodic_1")
    pot = PotentialEngine(env, mode="dynamic_dstar", omega=2.0, gamma=0.95)

    # Pickup at storage station (2, 2), then loaded=True heading to picking station (15, 5)
    obs_t = ((14, 6),)
    obs_n = ((14, 7),)
    st_pickup = Snapshot(obs_tuple=obs_t, pos=(1, 2), subgoal=(2, 2), loaded=False)
    sn_pickup = Snapshot(obs_tuple=obs_n, pos=(2, 2), subgoal=(15, 5), loaded=True)

    f_pot = pot.shaping_reward(st_pickup, sn_pickup, done=False)
    f_ref = ref_shaping(env, st_pickup, sn_pickup, done=False, omega=2.0, gamma=0.95)
    assert abs(f_pot - f_ref) < 1e-12, f"Pickup transition mismatch: {f_pot} vs {f_ref}"

    # Verify exiting storage station (2, 2) when loaded=True works cleanly
    d_exit = pot.get_distance((2, 2), obs_n, (15, 5), loaded=True)
    r_exit = ref_bfs_distance(env.W, env.H, env.cell_type, (2, 2), obs_n, (15, 5), loaded=True)
    assert d_exit == r_exit and d_exit < 1e6

    # Delivery at picking station (15, 5), subgoal switches to (2, 2), loaded stays True
    st_deliv = Snapshot(obs_tuple=obs_t, pos=(14, 5), subgoal=(15, 5), loaded=True)
    sn_deliv = Snapshot(obs_tuple=obs_n, pos=(15, 5), subgoal=(2, 2), loaded=True)
    f_deliv_pot = pot.shaping_reward(st_deliv, sn_deliv, done=False)
    f_deliv_ref = ref_shaping(env, st_deliv, sn_deliv, done=False, omega=2.0, gamma=0.95)
    assert abs(f_deliv_pot - f_deliv_ref) < 1e-12

    # Return at storage station (2, 2) -> loaded switches True->False, subgoal switches to next station (5, 7)
    st_ret = Snapshot(obs_tuple=obs_t, pos=(1, 2), subgoal=(2, 2), loaded=True)
    sn_ret = Snapshot(obs_tuple=obs_n, pos=(2, 2), subgoal=(5, 7), loaded=False)
    f_ret_pot = pot.shaping_reward(st_ret, sn_ret, done=False)
    f_ret_ref = ref_shaping(env, st_ret, sn_ret, done=False, omega=2.0, gamma=0.95)
    assert abs(f_ret_pot - f_ret_ref) < 1e-12
    print("[PASS] Test 3: Load & subgoal switching (Pickup / Delivery / Return)")


def test_4_terminal_step_dt1() -> None:
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="periodic_1")
    omega, gamma = 2.0, 0.95
    pot = PotentialEngine(env, mode="dynamic_dstar", omega=omega, gamma=gamma)

    # Final Return subgoal at distance d_t = 1 -> done = True => Phi(s_{t+1}) = 0
    obs_t = ((14, 8),)
    obs_n = ((14, 9),)
    st = Snapshot(obs_tuple=obs_t, pos=(1, 2), subgoal=(2, 2), loaded=True)
    sn = Snapshot(obs_tuple=obs_n, pos=(2, 2), subgoal=(2, 2), loaded=False)
    d_t = pot.get_distance(st.pos, st.obs_tuple, st.subgoal, st.loaded)
    assert d_t == 1.0
    phi_t = pot.potential(st)
    f_term = pot.shaping_reward(st, sn, done=True)
    f_ref = ref_shaping(env, st, sn, done=True, omega=omega, gamma=gamma)
    assert abs(f_term - (-phi_t)) < 1e-12
    assert abs(f_term - f_ref) < 1e-12

    # Collision terminal step (sn.pos == obs_n[0], done=True) -> Phi_next must be 0
    sn_col = Snapshot(obs_tuple=obs_n, pos=(14, 9), subgoal=(2, 2), loaded=True)
    f_col = pot.shaping_reward(st, sn_col, done=True)
    assert abs(f_col - (-phi_t)) < 1e-12
    print("[PASS] Test 4: Terminal step (d_t=1 and collision termination)")


def test_5_out_of_order_replay_consistency() -> None:
    rng = random.Random(2026)
    transitions: List[Tuple[Snapshot, Snapshot, bool, Tuple[Tuple[int, int], ...]]] = []
    envs = {
        "periodic_1": SingleAGVRMFSEnv("Layout-2", obstacle_mode="periodic_1"),
        "dynamic_blockage": SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage"),
    }
    for mode, env in envs.items():
        env.reset(seed=12023)
        for _ in range(300):
            if env.done:
                env.reset(seed=rng.randint(1, 99999))
            st = env.get_snapshot()
            act = rng.randrange(4)
            _, _, done, _ = env.step(act)
            sn = env.get_snapshot()
            live_obs = envs[mode].obs_tuple
            transitions.append((st, sn, done, live_obs))

    # Reference values via independent BFS
    env_ref = SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage")
    ref_vals = np.array(
        [ref_shaping(env_ref, st, sn, done, omega=2.0, gamma=0.95) for st, sn, done, _ in transitions],
        dtype=np.float32,
    )

    # Evaluate across 5 distinct random permutations on fresh PotentialEngines (dynamic_dstar)
    for perm_seed in range(5):
        prng = random.Random(perm_seed + 77)
        order = list(range(len(transitions)))
        prng.shuffle(order)

        pot = PotentialEngine(env_ref, mode="dynamic_dstar", omega=2.0, gamma=0.95)
        st_perm = [transitions[i][0] for i in order]
        sn_perm = [transitions[i][1] for i in order]
        dn_perm = np.array([1.0 if transitions[i][2] else 0.0 for i in order], dtype=np.float32)

        f_perm = pot.batch_shaping_rewards(st_perm, sn_perm, dn_perm)
        f_unperm = np.empty_like(f_perm)
        for idx_pos, orig_i in enumerate(order):
            f_unperm[orig_i] = f_perm[idx_pos]

        max_err = float(np.max(np.abs(f_unperm - ref_vals)))
        assert max_err < 1e-6, f"Replay order {perm_seed} mismatch vs BFS: {max_err}"
        assert len(pot._dist_cache) <= pot.cache_misses
        if perm_seed == 0:
            stats = pot.get_stats()
            assert stats["dstar_incremental_repairs"] > 0

    # Also test mismatched mode order invariance given fixed live_obs_tuple
    fixed_live = transitions[-1][0].obs_tuple
    ref_mis = []
    for st, sn, done, _ in transitions:
        st_m = Snapshot(obs_tuple=fixed_live, pos=st.pos, subgoal=st.subgoal, loaded=st.loaded)
        sn_m = Snapshot(obs_tuple=fixed_live, pos=sn.pos, subgoal=sn.subgoal, loaded=sn.loaded)
        ref_mis.append(ref_shaping(env_ref, st_m, sn_m, done, omega=2.0, gamma=0.95))
    ref_mis_arr = np.array(ref_mis, dtype=np.float32)

    for perm_seed in range(3):
        prng = random.Random(perm_seed + 999)
        order = list(range(len(transitions)))
        prng.shuffle(order)
        pot_m = PotentialEngine(env_ref, mode="mismatched", omega=2.0, gamma=0.95)
        f_m = pot_m.batch_shaping_rewards(
            [transitions[i][0] for i in order],
            [transitions[i][1] for i in order],
            np.array([1.0 if transitions[i][2] else 0.0 for i in order], dtype=np.float32),
            live_obs_tuple=fixed_live,
        )
        f_unperm = np.empty_like(f_m)
        for idx_pos, orig_i in enumerate(order):
            f_unperm[orig_i] = f_m[idx_pos]
        assert float(np.max(np.abs(f_unperm - ref_mis_arr))) < 1e-6

    print(
        f"[PASS] Test 5: Out-of-order replay consistency (600 real transitions x 5 permutations, "
        f"max_err < 1e-6, D* queries={stats['dstar_queries']}, repairs={stats['dstar_incremental_repairs']}, "
        f"cache_entries={stats['cache_entries']})"
    )


def test_6_static_astar_vs_bfs() -> None:
    rng = random.Random(303)
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage")
    pot = PotentialEngine(env, mode="static_astar", omega=2.0, gamma=0.95)
    for _ in range(150):
        loaded = rng.choice([False, True])
        goal = rng.choice(env.picks if loaded else env.station_list)
        pos = rng.choice(env.tracks + ([goal] if rng.random() < 0.1 else []))
        obs = (rng.choice(env.spec.obs_track),)
        d_astar = pot.get_distance(pos, (), goal, loaded)
        d_bfs = ref_bfs_distance(env.W, env.H, env.cell_type, pos, (), goal, loaded)
        assert d_astar == d_bfs, f"Static A* mismatch at {pos}->{goal} loaded={loaded}: {d_astar} vs {d_bfs}"
        snap = Snapshot(obs_tuple=obs, pos=pos, subgoal=goal, loaded=loaded)
        assert abs(pot.potential(snap) - ref_potential(env, snap, omega=2.0, static=True)) < 1e-12
    assert pot.astar_queries > 0
    print(f"[PASS] Test 6: Static-A* exact equivalence vs BFS ({pot.astar_queries} queries)")


def _verify_legal_path(
    env: SingleAGVRMFSEnv,
    path: List[Tuple[int, int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    loaded: bool,
    obs_tuple: Tuple[Tuple[int, int], ...],
) -> None:
    assert len(path) >= 2 and path[0] == start and path[-1] == goal
    obs_set = set(obs_tuple)
    for i in range(1, len(path)):
        pr, pc = path[i - 1]
        r, c = path[i]
        assert abs(r - pr) + abs(c - pc) == 1, f"Non-adjacent step {path[i-1]} -> {path[i]}"
        assert (r, c) not in obs_set, f"Stepped on obstacle at {(r, c)}"
        assert env.is_passable(r, c, loaded=loaded, subgoal=goal, obs_tuple=obs_tuple), (
            f"Illegal intermediate/entry cell {(r, c)} (ct={env.cell_type[r, c]}, loaded={loaded}, goal={goal})"
        )


def test_7_start_exit_regressions_and_no_pollution() -> None:
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage")
    env.reset(seed=12023)
    obs0 = env.obs_tuple
    pot = PotentialEngine(env, mode="dynamic_dstar", omega=2.0, gamma=0.95)
    ap = AStarPlanner(env, use_safety_buffer=False)

    # Regression A: Pickup start-exit from storage station (9, 3) loaded=True -> picking station (15, 12)
    start_a, goal_a = (9, 3), (15, 12)
    d_bfs_a = ref_bfs_distance(env.W, env.H, env.cell_type, start_a, obs0, goal_a, loaded=True)
    d_pot_a = pot.get_distance(start_a, obs0, goal_a, loaded=True)
    path_a = ap.plan_path(start_a, goal_a, True, obs0)
    assert d_bfs_a == 15.0, f"Expected 15.0 from BFS, got {d_bfs_a}"
    assert d_pot_a == 15.0, f"Expected 15.0 from D* Lite, got {d_pot_a}"
    assert len(path_a) - 1 == 15
    _verify_legal_path(env, path_a, start_a, goal_a, True, obs0)
    # Also check DStarLiteField path trace
    ds_a = DStarLiteField(env.W, env.H, env.cell_type, goal_a, True, obs0, allow_start_in_obs=False)
    assert ds_a.compute_shortest_path(start_a) == 15.0
    ds_path_a = [start_a]
    cur = start_a
    while cur != goal_a:
        cur = ds_a.next_step(cur)
        ds_path_a.append(cur)
        assert len(ds_path_a) <= 20
    _verify_legal_path(env, ds_path_a, start_a, goal_a, True, obs0)

    # Regression B: Delivery start-exit from picking station (15, 12) loaded=True -> return station (9, 3)
    start_b, goal_b = (15, 12), (9, 3)
    d_bfs_b = ref_bfs_distance(env.W, env.H, env.cell_type, start_b, obs0, goal_b, loaded=True)
    d_pot_b = pot.get_distance(start_b, obs0, goal_b, loaded=True)
    path_b = ap.plan_path(start_b, goal_b, True, obs0)
    assert d_bfs_b == 15.0 and d_pot_b == 15.0 and len(path_b) - 1 == 15
    _verify_legal_path(env, path_b, start_b, goal_b, True, obs0)
    # Ensure non-goal storage stations remain impassable when NOT the starting cell
    assert not env.is_passable(9, 2, loaded=True, subgoal=goal_b, obs_tuple=obs0)
    assert not env.is_passable(15, 5, loaded=True, subgoal=goal_b, obs_tuple=obs0)

    # Regression C: Start exception must NOT pollute adjacent/non-start queries on the SAME solver
    for p in [(9, 3), (10, 3), (8, 3), (9, 2), (9, 4), (10, 2), (7, 3), (15, 12), (14, 12)]:
        dp = pot.get_distance(p, obs0, goal_a, loaded=True)
        db = ref_bfs_distance(env.W, env.H, env.cell_type, p, obs0, goal_a, loaded=True)
        assert dp == db, f"Pollution check failed at {p}: D*={dp} vs BFS={db}"

    # Verify DStarLitePlanner and AStarPlanner both handle starting on station/pick in live env
    for planner_cls in (AStarPlanner, DStarLitePlanner):
        e2 = SingleAGVRMFSEnv("Layout-2", obstacle_mode="dynamic_blockage")
        e2.reset(seed=12023)
        e2.pos = (9, 3)
        e2.subgoal = (15, 12)
        e2.loaded = True
        pl = planner_cls(e2, use_safety_buffer=False)
        act, _, _ = pl.select_action(e2)
        dr, dc = ACTIONS[act]
        nxt = (e2.pos[0] + dr, e2.pos[1] + dc)
        assert e2.is_passable(nxt[0], nxt[1], loaded=True, subgoal=(15, 12), obs_tuple=obs0)

    assert len(pot._dist_cache) <= pot.cache_misses
    print("[PASS] Test 7: Pickup (9,3)->(15,12) & Delivery (15,12)->(9,3) start-exit regressions + no-pollution check")


if __name__ == "__main__":
    test_1_obstacle_add_remove_all_layouts()
    test_2_unreachable_then_recoverable()
    test_3_load_and_subgoal_switching()
    test_4_terminal_step_dt1()
    test_5_out_of_order_replay_consistency()
    test_6_static_astar_vs_bfs()
    test_7_start_exit_regressions_and_no_pollution()
    print("ALL VERIFICATION TESTS PASSED!")
