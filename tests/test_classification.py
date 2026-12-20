import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY = os.path.join(ROOT, "my_experiments")
if MY not in sys.path:
    sys.path.insert(0, MY)

from env import SingleAGVRMFSEnv, ACTIONS  # noqa: E402
import trace_core  # noqa: E402


def adj_action(target):
    for i, (dr, dc) in enumerate(ACTIONS):
        src = (target[0] - dr, target[1] - dc)
        if 1 <= src[0] <= 16 and 1 <= src[1] <= 16:
            return src, i
    raise RuntimeError


class TestTraceLabels(unittest.TestCase):
    def _env(self):
        e = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        e.reset(seed=1)
        e.obs_tuple = ()
        e.blockage_cells = ()
        e._step_obstacles = lambda pending_pos=None: None
        e.tasks = [((2, 2), (15, 5))]
        e.N_task = 1
        e.task_idx = 0; e.stage = 0; e.loaded = False; e.subgoal = (2, 2)
        e.subgoals_done = 0; e.episode_steps = 0; e.subgoal_steps = 0; e.done = False
        e.collision_terminated = False; e.timeout_terminated = False
        return e

    def test_success_sequence_labels(self):
        e = self._env()
        recs = []
        for target in [(2, 2), (15, 5), (2, 2)]:
            src, act = adj_action(target)
            e.pos = src
            pre = trace_core.capture_pre(e)
            obs, r, done, info = e.step(act)
            rec = trace_core.build_step_record(e, act, pre, e.obs_tuple, r, done, info)
            recs.append(rec)
        self.assertEqual([r["event"] for r in recs], ["pickup", "delivery", "return"])
        self.assertFalse(recs[0]["done"]); self.assertFalse(recs[1]["done"])
        self.assertTrue(recs[2]["done"]); self.assertTrue(recs[2]["completed_all"])
        self.assertEqual(recs[2]["fine_reason"], "S")
        self.assertEqual(recs[2]["author_reason"], "success")
        self.assertEqual(recs[2]["subgoals_done_next"], 3)
        self.assertEqual(recs[2]["task_idx_next"], 1)
        self.assertEqual(recs[2]["loaded_next"], False)
        self.assertEqual(recs[2]["raw_reward"], 10.0)
        self.assertEqual(e.episode_steps, 3)

    def test_timeout_label(self):
        e = self._env()
        e.pos = (10, 10)
        e.subgoal = (2, 2)
        e.episode_steps = 127
        e.subgoal_steps = 127
        pre = trace_core.capture_pre(e)
        obs, r, done, info = e.step(3)  # Right -> (10,11)
        rec = trace_core.build_step_record(e, 3, pre, e.obs_tuple, r, done, info)
        self.assertEqual(rec["fine_reason"], "F5")
        self.assertEqual(rec["author_reason"], "timeout")
        self.assertTrue(rec["timeout"])
        self.assertEqual(rec["pos_next"], [10, 11])
        self.assertEqual(rec["subgoal_steps_next"], 128)
        self.assertEqual(rec["raw_reward"], -0.1)


if __name__ == "__main__":
    unittest.main()
