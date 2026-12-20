import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY = os.path.join(ROOT, "my_experiments")
if MY not in sys.path:
    sys.path.insert(0, MY)

from env import SingleAGVRMFSEnv, ACTIONS  # noqa: E402
from layouts import get_layout  # noqa: E402
import trace_core  # noqa: E402


def fresh_env(mode="bottleneck_blockage"):
    e = SingleAGVRMFSEnv("Layout-2", obstacle_mode=mode)
    e.reset(seed=2023)
    return e


def detach_obstacles(e, obs_tuple=()):
    """Freeze obstacles for an artificial unit-test state (no-step obstacle function)."""
    e.obs_tuple = tuple(obs_tuple)
    e.blockage_cells = tuple(obs_tuple[1:]) if obs_tuple else ()
    e._step_obstacles = lambda pending_pos=None: None


def action_toward(src, dst):
    dr = dst[0] - src[0]
    dc = dst[1] - src[1]
    if abs(dr) + abs(dc) != 1:
        raise ValueError(f"{src} not adjacent to {dst}")
    return ACTIONS.index((dr, dc))


def prepare_arrival(e, target):
    """Place AGV adjacent to target with stage/subgoal already aligned."""
    for (dr, dc) in ACTIONS:
        src = (target[0] - dr, target[1] - dc)
        if 1 <= src[0] <= e.H and 1 <= src[1] <= e.W:
            e.pos = src
            return action_toward(src, target)
    raise RuntimeError("no adjacent source")


class TestResetAndObservation(unittest.TestCase):
    def test_same_seed_reset_identical(self):
        e1 = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        e2 = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        o1 = e1.reset(seed=777)
        o2 = e2.reset(seed=777)
        self.assertEqual(e1.pos, e2.pos)
        self.assertEqual(e1.subgoal, e2.subgoal)
        self.assertEqual(e1.tasks, e2.tasks)
        self.assertEqual(e1.obs_tuple, e2.obs_tuple)
        self.assertEqual(e1.task_idx, e2.task_idx)
        self.assertEqual(e1.stage, e2.stage)
        self.assertEqual(e1.loaded, e2.loaded)
        self.assertTrue(np.array_equal(o1, o2))
        # Layout-2 facts
        self.assertEqual((e1.H, e1.W), (16, 16))
        self.assertEqual(len(e1.tasks), 96)
        self.assertEqual(e1.N_task, 50)

    def test_observation_channels(self):
        e = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        obs = e.reset(seed=123)
        self.assertEqual(obs.shape, (6, 16, 16))
        vlm, flm, pos, tgt, cx, cy = obs
        self.assertTrue(np.allclose(vlm + flm, 1.0))
        self.assertEqual(int((vlm > 0.5).sum()) + int((vlm < 0.5).sum()), 256)
        self.assertEqual(int(pos.sum()), 1)
        self.assertEqual(np.argwhere(pos > 0)[0].tolist(), [e.pos[0] - 1, e.pos[1] - 1])
        self.assertEqual(int(tgt.sum()), 1)
        self.assertEqual(np.argwhere(tgt > 0)[0].tolist(), [e.subgoal[0] - 1, e.subgoal[1] - 1])
        # Coordinate channels: X varies along columns, Y varies along rows, range [-1, 1]
        self.assertTrue(np.allclose(cx[0], np.linspace(-1, 1, 16)))
        self.assertTrue(np.allclose(cy[:, 0], np.linspace(-1, 1, 16)))
        self.assertAlmostEqual(float(cx.min()), -1.0)
        self.assertAlmostEqual(float(cx.max()), 1.0)
        # Target cell is visible in VLM unless occupied by obstacle
        self.assertTrue(vlm[e.subgoal[0] - 1, e.subgoal[1] - 1] == 1.0)


class TestPassabilityRules(unittest.TestCase):
    def setUp(self):
        self.e = fresh_env()
        self.e.pos = (4, 4)
        self.e.stage = 0
        self.e.loaded = False
        self.e.subgoal = (2, 2)  # target shelf

    def test_passability_table(self):
        e = self.e
        normal_shelf = (2, 3)
        target_shelf = (2, 2)
        pick_a = (15, 5)
        pick_b = (15, 12)
        # ordinary track
        self.assertTrue(e.is_passable(4, 4, loaded=False, subgoal=target_shelf, obs_tuple=()))
        self.assertTrue(e.is_passable(4, 4, loaded=True, subgoal=target_shelf, obs_tuple=()))
        # shelf: empty allowed anywhere, loaded only target shelf
        self.assertTrue(e.is_passable(*normal_shelf, loaded=False, subgoal=target_shelf, obs_tuple=()))
        self.assertFalse(e.is_passable(*normal_shelf, loaded=True, subgoal=target_shelf, obs_tuple=()))
        self.assertTrue(e.is_passable(*target_shelf, loaded=True, subgoal=target_shelf, obs_tuple=()))
        # picking stations: only passable when it is the current subgoal
        self.assertFalse(e.is_passable(*pick_a, loaded=False, subgoal=target_shelf, obs_tuple=()))
        self.assertFalse(e.is_passable(*pick_a, loaded=True, subgoal=target_shelf, obs_tuple=()))
        self.assertTrue(e.is_passable(*pick_a, loaded=True, subgoal=pick_a, obs_tuple=()))
        self.assertTrue(e.is_passable(*pick_a, loaded=False, subgoal=pick_a, obs_tuple=()))
        self.assertFalse(e.is_passable(*pick_b, loaded=True, subgoal=pick_a, obs_tuple=()))
        # dynamic obstacle overrides target exception
        self.assertFalse(e.is_passable(*target_shelf, loaded=True, subgoal=target_shelf, obs_tuple=(target_shelf,)))
        self.assertFalse(e.is_passable(*pick_a, loaded=True, subgoal=pick_a, obs_tuple=(pick_a,)))


class TestTaskStateMachine(unittest.TestCase):
    def test_three_arrivals_and_completion(self):
        e = fresh_env()
        detach_obstacles(e, ())
        S0, P0 = (2, 2), (15, 5)
        S1, P1 = (2, 3), (15, 12)
        e.tasks = [(S0, P0), (S1, P1)]
        e.N_task = 2
        e.task_idx = 0
        e.stage = 0
        e.loaded = False
        e.subgoal = S0
        e.subgoals_done = 0
        e.episode_steps = 0
        e.subgoal_steps = 0
        e.done = False

        def arrive(target, pre_stage, pre_task, pre_loaded, exp_next_stage, exp_next_task,
                   exp_next_loaded, exp_next_subgoal, exp_done, exp_completed, exp_sgd):
            act = prepare_arrival(e, target)
            e.subgoals_done = exp_sgd - 1
            e.subgoal_steps = 7
            e.episode_steps = 10
            obs, r, done, info = e.step(act)
            self.assertEqual(e.subgoal_steps, 0)  # counter resets on arrival
            self.assertEqual(r, 10.0)
            self.assertEqual(done, exp_done)
            self.assertEqual(info["completed_all"], exp_completed)
            self.assertEqual(info["subgoals_done"], exp_sgd)
            self.assertEqual(e.task_idx, exp_next_task)
            self.assertEqual(e.stage, exp_next_stage)
            self.assertEqual(e.loaded, exp_next_loaded)
            self.assertEqual(e.subgoal, exp_next_subgoal)
            if not exp_done:
                self.assertEqual(e.subgoals_done, 3 * e.task_idx + e.stage)
            else:
                self.assertEqual(e.task_idx, e.N_task)
            return obs, r, done, info

        # Task 0 pickup -> delivery
        arrive(S0, 0, 0, False, 1, 0, True, P0, False, False, 1)
        # Task 0 delivery -> return
        arrive(P0, 1, 0, True, 2, 0, True, S0, False, False, 2)
        # Task 0 return -> task 1 pickup
        arrive(S0, 2, 0, True, 0, 1, False, S1, False, False, 3)
        # Task 1 pickup
        arrive(S1, 0, 1, False, 1, 1, True, P1, False, False, 4)
        # Task 1 delivery
        arrive(P1, 1, 1, True, 2, 1, True, S1, False, False, 5)
        # Task 1 final return -> completed; old stage retained (2), loaded False
        arrive(S1, 2, 1, True, 2, 2, False, S1, True, True, 6)
        self.assertTrue(e.done)
        self.assertTrue(e.completed_all if hasattr(e, "completed_all") else True)
        self.assertTrue(e._last_completed if hasattr(e, "_last_completed") else True)
        obs_after = e.get_obs()
        self.assertEqual(obs_after.shape, (6, 16, 16))
        with self.assertRaises(RuntimeError):
            e.step(0)

    def test_ordinary_step_waits_for_max_steps(self):
        e = fresh_env()
        detach_obstacles(e, ())
        e.tasks = [((2, 2), (15, 5))]
        e.N_task = 1
        e.task_idx = 0; e.stage = 0; e.loaded = False; e.subgoal = (2, 2)
        e.subgoals_done = 0; e.episode_steps = 0; e.subgoal_steps = 0; e.done = False
        e.pos = (4, 4)
        obs, r, done, info = e.step(3)  # Right to (4,5), ordinary track
        self.assertEqual(tuple(e.pos), (4, 5))
        self.assertEqual(r, -0.1)
        self.assertFalse(done)
        self.assertEqual(e.subgoal_steps, 1)
        self.assertEqual(e.episode_steps, 1)
        self.assertEqual(info, {"illegal": False, "timeout": False, "subgoals_done": 0, "completed_all": False})


class TestIllegalModes(unittest.TestCase):
    def _base(self):
        e = fresh_env()
        detach_obstacles(e, ())
        e.tasks = [((2, 2), (15, 5))]
        e.N_task = 1
        e.task_idx = 0; e.stage = 0; e.loaded = False; e.subgoal = (15, 5)
        e.subgoals_done = 0; e.episode_steps = 0; e.subgoal_steps = 0; e.done = False
        e.collision_terminated = False; e.timeout_terminated = False
        return e

    def _run_illegal_and_record(self, e, action):
        pre = trace_core.capture_pre(e)
        pos_before = tuple(e.pos)
        q = (pos_before[0] + ACTIONS[action][0], pos_before[1] + ACTIONS[action][1])
        obs, r, done, info = e.step(action)
        rec = trace_core.build_step_record(e, action, pre, e.obs_tuple, r, done, info)
        self.assertTrue(done)
        self.assertTrue(info["illegal"])
        self.assertFalse(info["timeout"])
        self.assertFalse(info["completed_all"])
        self.assertEqual(r, -10.0)
        self.assertEqual(tuple(e.pos), pos_before)  # position stays unchanged
        self.assertEqual(rec["candidate_pos"], [q[0], q[1]])
        self.assertEqual(rec["pos_next"], list(pos_before))
        self.assertEqual(rec["fine_reason"], "F1" if not (1 <= q[0] <= e.H and 1 <= q[1] <= e.W) else rec["fine_reason"])
        return rec

    def test_out_of_bounds(self):
        e = self._base()
        e.pos = (1, 1)
        rec = self._run_illegal_and_record(e, 0)  # Up -> (0,1)
        self.assertEqual(rec["candidate_pos"], [0, 1])
        self.assertEqual(rec["fine_reason"], "F1")
        self.assertTrue(rec["flags"]["out_of_bounds"])
        self.assertEqual(rec["author_reason"], "static_violation")

    def test_patrol_vertex_collision(self):
        e = self._base()
        e.pos = (4, 4)
        detach_obstacles(e, ((4, 5),))
        rec = self._run_illegal_and_record(e, 3)  # Right into patrol
        self.assertEqual(rec["fine_reason"], "F3")
        self.assertEqual(rec["author_reason"], "patrol_collision")
        self.assertTrue(rec["flags"]["patrol_hit_new"])
        self.assertFalse(rec["flags"]["blockage_hit_new"])

    def test_blockage_vertex_collision(self):
        e = self._base()
        e.pos = (4, 4)
        detach_obstacles(e, ((14, 4), (4, 5)))
        rec = self._run_illegal_and_record(e, 3)  # Right into blockage
        self.assertEqual(rec["fine_reason"], "F3")
        self.assertEqual(rec["author_reason"], "blockage_collision")
        self.assertTrue(rec["flags"]["blockage_hit_new"])
        self.assertFalse(rec["flags"]["patrol_hit_new"])

    def test_edge_swap(self):
        e = self._base()
        p = (4, 5)
        q = (4, 6)
        e.pos = p
        e.obs_tuple = (q,)  # old patrol at candidate q
        def fake_step(pending_pos=None):
            e.obs_tuple = (p,)  # new patrol at old AGV cell p
        e._step_obstacles = fake_step
        rec = self._run_illegal_and_record(e, 3)  # Right: p=(4,5) -> q=(4,6)
        self.assertEqual(rec["fine_reason"], "F4")
        self.assertTrue(rec["flags"]["edge_swap_set"])
        self.assertTrue(rec["flags"]["patrol_identity_swap"])
        self.assertEqual(rec["author_reason"], "patrol_collision")

    def test_static_violations(self):
        # Loaded entering a non-target shelf (2,2); current subgoal is picking station (15,5)
        e = self._base()
        e.loaded = True
        e.subgoal = (15, 5)
        e.pos = (2, 1)  # left of shelf (2,2)
        rec = self._run_illegal_and_record(e, 3)  # Right into non-target shelf
        self.assertEqual(rec["fine_reason"], "F2")
        self.assertEqual(rec["flags"]["static_subtype"], "loaded_non_target_shelf")
        self.assertEqual(rec["author_reason"], "static_violation")
        # Empty entering a non-target picking station (15,5); subgoal is shelf (2,2)
        e = self._base()
        e.loaded = False
        e.subgoal = (2, 2)
        e.pos = (14, 5)
        rec = self._run_illegal_and_record(e, 1)  # Down into picking station (15,5)
        self.assertEqual(rec["fine_reason"], "F2")
        self.assertEqual(rec["flags"]["static_subtype"], "non_target_picking_station")

    def test_legal_move_contrast(self):
        e = self._base()
        e.pos = (4, 4)
        obs, r, done, info = e.step(3)
        self.assertFalse(done)
        self.assertEqual(r, -0.1)
        self.assertEqual(tuple(e.pos), (4, 5))


class TestStep128AndResample(unittest.TestCase):
    def _base(self):
        e = fresh_env()
        detach_obstacles(e, ())
        e.tasks = [((2, 2), (15, 5)), ((2, 3), (15, 12))]
        e.N_task = 2
        e.task_idx = 0; e.stage = 0; e.loaded = False; e.subgoal = (2, 2)
        e.subgoals_done = 0; e.episode_steps = 127; e.subgoal_steps = 127; e.done = False
        e.collision_terminated = False; e.timeout_terminated = False
        return e

    def test_step128_arrival(self):
        e = self._base()
        act = prepare_arrival(e, (2, 2))
        obs, r, done, info = e.step(act)
        self.assertEqual(e.episode_steps, 128)
        self.assertEqual(r, 10.0)
        self.assertFalse(done)
        self.assertFalse(info["timeout"])
        self.assertFalse(info["illegal"])
        self.assertEqual(e.subgoals_done, 1)
        self.assertEqual(e.subgoal_steps, 0)
        self.assertEqual(e.stage, 1)

    def test_step128_not_arrived_timeout(self):
        e = self._base()
        e.pos = (10, 10)
        obs, r, done, info = e.step(3)  # Right to (10,11), not subgoal
        self.assertEqual(e.episode_steps, 128)
        self.assertEqual(tuple(e.pos), (10, 11))
        self.assertEqual(r, -0.1)
        self.assertTrue(done)
        self.assertTrue(info["timeout"])
        self.assertFalse(info["illegal"])
        self.assertTrue(e.timeout_terminated)
        self.assertEqual(e.subgoal_steps, 128)
        self.assertEqual(e.subgoals_done, 0)

    def test_step128_illegal_takes_precedence(self):
        e = self._base()
        e.pos = (1, 1)  # Up -> (0,1) out of bounds; subgoal (2,2)
        obs, r, done, info = e.step(0)
        self.assertEqual(e.episode_steps, 128)
        self.assertEqual(r, -10.0)
        self.assertTrue(done)
        self.assertTrue(info["illegal"])
        self.assertFalse(info["timeout"])
        self.assertTrue(e.collision_terminated)
        self.assertFalse(e.timeout_terminated)
        self.assertEqual(tuple(e.pos), (1, 1))

    def test_resample_excludes_positions_on_step20(self):
        e = fresh_env()
        detach_obstacles(e, ())
        e.tasks = [((2, 2), (15, 5))]
        e.N_task = 1
        e.task_idx = 0; e.stage = 0; e.loaded = False; e.subgoal = (2, 2)
        e.subgoals_done = 0; e.episode_steps = 19; e.subgoal_steps = 0; e.done = False
        e.pos = (4, 4)
        # restore real obstacle stepping for patrol movement + resample scheduling
        e_src = fresh_env()
        e.__class__ = SingleAGVRMFSEnv
        # manually reimplement bound method by assigning original function
        import env as env_mod
        e._step_obstacles = env_mod.SingleAGVRMFSEnv._step_obstacles.__get__(e, SingleAGVRMFSEnv)
        recorded = {}
        def fake_resample(exclude):
            recorded["exclude"] = set(exclude)
            e.blockage_cells = ()
        e._resample_bottleneck_blockages = fake_resample
        old_patrol = e.obs_states[0][0]
        # choose an action that does not collide; (4,4)->(4,5) track
        obs, r, done, info = e.step(3)
        self.assertEqual(e.episode_steps, 20)
        self.assertIn("exclude", recorded)
        patrol_after = {trk[st[0]] for trk, st in zip(e.obs_tracks, e.obs_states)}
        self.assertIn((4, 4), recorded["exclude"])
        self.assertIn((2, 2), recorded["exclude"])
        self.assertIn((4, 5), recorded["exclude"])  # pending_pos
        self.assertTrue(patrol_after.issubset(recorded["exclude"]))
        self.assertFalse(done)
        # On a non-multiple-of-20 step resampling is not called
        recorded.clear()
        e.episode_steps = 20  # next step is 21
        e.pos = (4, 5); e.subgoal = (2, 2); e.done = False
        # avoid collision with patrol by moving to a safe track cell: just directly call _step_obstacles? use step if passable
        # select any passable action
        for a in range(4):
            dr, dc = ACTIONS[a]
            q = (e.pos[0] + dr, e.pos[1] + dc)
            if e.is_passable(*q, loaded=False, subgoal=e.subgoal, obs_tuple=e.obs_tuple):
                e.step(a); break
        self.assertEqual(recorded, {})

    def test_resample_slots_respect_exclude(self):
        e = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        e.reset(seed=99)
        e.rng.seed(99)
        ex = {(2, 1)}
        for _ in range(20):
            e._resample_bottleneck_blockages(exclude=ex)
            cells = set(e.blockage_cells)
            self.assertFalse((2, 1) in cells or (3, 1) in cells)
            self.assertTrue(e._is_fully_connected(cells))


class TestTraceRecorderConsistency(unittest.TestCase):
    def _compare_sequences(self, seed, choose_action, max_steps=250):
        e_plain = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        e_rec = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        o_p = e_plain.reset(seed=seed)
        o_r = e_rec.reset(seed=seed)
        self.assertTrue(np.array_equal(o_p, o_r))
        recs = []
        for t in range(1, max_steps + 1):
            if e_plain.done:
                break
            act = int(choose_action(e_plain, t))
            # plain step
            obs_p, r_p, done_p, info_p = e_plain.step(act)
            # recorder step (same action, same pre state)
            pre = trace_core.capture_pre(e_rec)
            obs_r, r_r, done_r, info_r = e_rec.step(act)
            rec = trace_core.build_step_record(e_rec, act, pre, e_rec.obs_tuple, r_r, done_r, info_r)
            recs.append(rec)
            fields = [
                ("obs", np.array_equal(obs_p, obs_r)),
                ("reward", r_p == r_r),
                ("done", done_p == done_r),
                ("info", info_p == info_r),
                ("pos", tuple(e_plain.pos) == tuple(e_rec.pos)),
                ("stage", e_plain.stage == e_rec.stage),
                ("task_idx", e_plain.task_idx == e_rec.task_idx),
                ("loaded", e_plain.loaded == e_rec.loaded),
                ("subgoal", tuple(e_plain.subgoal) == tuple(e_rec.subgoal)),
                ("subgoals_done", e_plain.subgoals_done == e_rec.subgoals_done),
                ("subgoal_steps", e_plain.subgoal_steps == e_rec.subgoal_steps),
                ("episode_steps", e_plain.episode_steps == e_rec.episode_steps),
                ("obs_tuple", tuple(e_plain.obs_tuple) == tuple(e_rec.obs_tuple)),
            ]
            for name, ok in fields:
                if not ok:
                    self.fail(f"recorder mismatch seed={seed} t={t} field={name} "
                              f"plain={getattr(e_plain, name, None)} rec={getattr(e_rec, name, None)}")
            self.assertEqual(rec["t"], t)
            self.assertEqual(rec["pos"], [pre["pos"][0], pre["pos"][1]])
            self.assertEqual(rec["pos_next"], [e_rec.pos[0], e_rec.pos[1]])
            self.assertEqual(rec["raw_reward"], r_r)
            self.assertEqual(rec["done"], done_r)
        # record continuity
        for i in range(len(recs) - 1):
            a, b = recs[i], recs[i + 1]
            self.assertEqual(a["pos_next"], b["pos"])
            self.assertEqual(a["task_idx_next"], b["task_idx"])
            self.assertEqual(a["stage_next"], b["stage"])
            self.assertEqual(a["loaded_next"], b["loaded"])
            self.assertEqual(a["subgoal_next"], b["subgoal"])
            self.assertEqual(a["subgoals_done_next"], b["subgoals_done"])
            self.assertEqual(a["subgoal_steps_next"], b["subgoal_steps"])
            self.assertEqual(a["patrol_next"], b["patrol"])
            self.assertEqual(a["blockage_cells_next"], b["blockage_cells"])
            self.assertFalse(a["done"])
        if recs:
            self.assertTrue(recs[-1]["done"])

    def test_fixed_action_sequences(self):
        rnd_seqs = {}
        import random
        for seed in (2023, 2024, 12023):
            r = random.Random(seed)
            rnd_seqs[seed] = [r.randrange(4) for _ in range(300)]
            self._compare_sequences(seed, lambda env, t, seq=rnd_seqs[seed]: seq[(t - 1) % len(seq)])

    def test_greedy_action_sequences(self):
        def greedy(env, t):
            dr = env.subgoal[0] - env.pos[0]
            dc = env.subgoal[1] - env.pos[1]
            pref = []
            if abs(dr) >= abs(dc):
                pref = [1 if dr > 0 else 0, 3 if dc > 0 else 2]
            else:
                pref = [3 if dc > 0 else 2, 1 if dr > 0 else 0]
            for a in pref:
                d = ACTIONS[a]
                q = (env.pos[0] + d[0], env.pos[1] + d[1])
                if env.is_passable(q[0], q[1], loaded=env.loaded, subgoal=env.subgoal, obs_tuple=env.obs_tuple):
                    return a
            return 2
        for seed in (22023, 777):
            self._compare_sequences(seed, greedy)


if __name__ == "__main__":
    unittest.main()
