#!/usr/bin/env python3
"""Shared recording/classification helpers for Experiments 8-9.

The recorder only reads environment state; it never calls step() or samples
random numbers itself. All transition logic remains in the upstream env.py.
"""
from __future__ import annotations

import gzip
import json
import os
from typing import Dict, List, Optional, Tuple

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("Up", "Down", "Left", "Right")
STAGE_NAMES = ("Pickup", "Delivery", "Return")
COORD_NOTE = "1-indexed (row, col); row 1 is top; col 1 is left"


def capture_pre(env) -> dict:
    """Copy all mutable pre-action state needed to describe the transition."""
    num_patrol = int(env.num_patrol)
    obs_tuple = tuple(env.obs_tuple)
    return {
        "t_before": int(env.episode_steps),
        "task_idx": int(env.task_idx),
        "stage": int(env.stage),
        "loaded": bool(env.loaded),
        "pos": tuple(env.pos),
        "subgoal": tuple(env.subgoal),
        "subgoals_done": int(env.subgoals_done),
        "subgoal_steps": int(env.subgoal_steps),
        "patrol": obs_tuple[:num_patrol],
        "blockage_cells": obs_tuple[num_patrol:],
        "obs_tuple": obs_tuple,
    }


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def classify_illegal(env, pre: dict, q: Tuple[int, int], pre_obs, post_obs) -> dict:
    H, W = env.H, env.W
    qr, qc = q
    p = pre["pos"]
    num_patrol = int(env.num_patrol)
    patrol_old = set(pre_obs[:num_patrol])
    patrol_new = set(post_obs[:num_patrol])
    blk_old = set(pre_obs[num_patrol:])
    blk_new = set(post_obs[num_patrol:])
    old_obs = set(pre_obs)
    new_obs = set(post_obs)
    in_bounds = (1 <= qr <= H) and (1 <= qc <= W)
    # identity of patrolling obstacle moving q -> p (list aligned by patrol index)
    patrol_identity_swap = False
    for i in range(num_patrol):
        old_cell = pre_obs[i] if i < len(pre_obs) else None
        new_cell = post_obs[i] if i < len(post_obs) else None
        if old_cell == q and new_cell == p:
            patrol_identity_swap = True
    flags = {
        "out_of_bounds": (not in_bounds),
        "in_bounds": in_bounds,
        "q_in_old_obs": q in old_obs,
        "p_in_new_obs": p in new_obs,
        "edge_swap_set": (q in old_obs) and (p in new_obs),
        "q_in_new_obs": in_bounds and (q in new_obs),
        "patrol_hit_old": q in patrol_old,
        "patrol_hit_new": q in patrol_new,
        "blockage_hit_old": q in blk_old,
        "blockage_hit_new": q in blk_new,
        "patrol_identity_swap": bool(patrol_identity_swap),
        "blockage_identity_swap": False,
        "is_swap_identity_verified": bool(patrol_identity_swap),
    }
    static_illegal = False
    static_subtype = None
    static_reason = None
    if in_bounds and not flags["edge_swap_set"] and not (q in new_obs):
        if not env.is_passable(qr, qc, loaded=pre["loaded"], subgoal=pre["subgoal"], obs_tuple=()):
            static_illegal = True
            ct = int(env.cell_type[qr, qc])
            if ct == 2:
                static_subtype = "non_target_picking_station"
                static_reason = "picking station is not the current subgoal"
            elif ct == 1:
                if pre["loaded"]:
                    static_subtype = "loaded_non_target_shelf"
                    static_reason = "loaded AGV may only enter its target shelf"
                else:
                    static_subtype = "other_static"
                    static_reason = "shelf illegal while empty (unexpected)"
            else:
                static_subtype = "other_static"
                static_reason = "track cell rejected statically (unexpected)"
    flags["static_illegal"] = bool(static_illegal)
    flags["static_subtype"] = static_subtype
    flags["static_reason"] = static_reason

    # fine label order: F1, F4, F3, F2, U
    if not in_bounds:
        fine = "F1"
    elif flags["edge_swap_set"]:
        fine = "F4"
    elif q in new_obs:
        fine = "F3"
    elif static_illegal:
        fine = "F2"
    else:
        fine = "U"
    # author label, mirroring generate_apin_extras.classify_failure_episodes
    if (q in patrol_new) or ((q in patrol_old) and (p in patrol_new)):
        author = "patrol_collision"
    elif (q in blk_new) or ((q in blk_old) and (p in blk_new)):
        author = "blockage_collision"
    else:
        author = "static_violation"
    return {"flags": flags, "fine_reason": fine, "author_reason": author}


def build_step_record(env, action_id: int, pre: dict, post_obs, raw_reward: float,
                      done: bool, info: Dict) -> dict:
    """Build one step record from copied pre-state and post-step env state."""
    t = int(env.episode_steps)
    dr, dc = ACTIONS[int(action_id)]
    p = pre["pos"]
    q = (p[0] + dr, p[1] + dc)
    post_obs = tuple(post_obs)
    num_patrol = int(env.num_patrol)
    illegal = bool(info.get("illegal", False))
    timeout = bool(info.get("timeout", False))
    completed_all = bool(info.get("completed_all", False))
    resample_interval = int(getattr(env, "blockage_shift_interval", 20))
    obstacle_mode = getattr(env, "obstacle_mode", "")
    scheduled_resample = bool(obstacle_mode in ("dynamic_blockage", "bottleneck_blockage")
                              and t % resample_interval == 0)
    post_blockage = post_obs[num_patrol:]
    pre_blockage = pre["blockage_cells"]
    pre_subgoals = pre["subgoals_done"]
    post_subgoals = int(env.subgoals_done)
    if illegal:
        event = "illegal"
    elif timeout:
        event = "timeout"
    elif post_subgoals > pre_subgoals:
        event = ("pickup", "delivery", "return")[pre["stage"]]
    else:
        event = "move"

    flags = {}
    fine_reason = None
    author_reason = None
    if done:
        if completed_all:
            fine_reason = "S"
            author_reason = "success"
        elif timeout:
            fine_reason = "F5"
            author_reason = "timeout"
        elif illegal:
            cls = classify_illegal(env, pre, q, pre["obs_tuple"], post_obs)
            flags = cls["flags"]
            fine_reason = cls["fine_reason"]
            author_reason = cls["author_reason"]
        else:
            fine_reason = "U"
            author_reason = "timeout"
            flags = {"unclassified_done": True}
    elif illegal or timeout or completed_all:
        # defensive: inconsistent info flags on a non-terminal step
        flags = {"inconsistent_terminal_flags": True}

    record = {
        "type": "step",
        "t": t,
        "task_idx": pre["task_idx"],
        "stage": pre["stage"],
        "stage_name": STAGE_NAMES[pre["stage"]],
        "loaded": pre["loaded"],
        "pos": list(p),
        "subgoal": list(pre["subgoal"]),
        "subgoals_done": pre_subgoals,
        "subgoal_steps": pre["subgoal_steps"],
        "patrol": [list(c) for c in pre["patrol"]],
        "blockage_cells": [list(c) for c in pre_blockage],
        "action_id": int(action_id),
        "action_name": ACTION_NAMES[int(action_id)],
        "candidate_pos": [q[0], q[1]],
        "scheduled_resample_step": scheduled_resample,
        "blockage_changed": bool(post_blockage != pre_blockage),
        "pos_next": list(env.pos),
        "stage_next": int(env.stage),
        "loaded_next": bool(env.loaded),
        "task_idx_next": int(env.task_idx),
        "subgoal_next": list(env.subgoal),
        "subgoals_done_next": post_subgoals,
        "subgoal_steps_next": int(env.subgoal_steps),
        "patrol_next": [list(c) for c in post_obs[:num_patrol]],
        "blockage_cells_next": [list(c) for c in post_blockage],
        "obs_tuple_next": [list(c) for c in post_obs],
        "raw_reward": _f(raw_reward),
        "done": bool(done),
        "illegal": illegal,
        "timeout": timeout,
        "completed_all": completed_all,
        "event": event,
        "author_reason": author_reason,
        "fine_reason": fine_reason,
        "flags": flags,
    }
    return record


def episode_metrics(env) -> dict:
    total_sub = 3 * int(env.N_task)
    done_sub = int(env.subgoals_done)
    success = done_sub == total_sub
    return {
        "steps": int(env.episode_steps),
        "subgoals_done": done_sub,
        "completed_all": bool(success),
        "tcr": 100.0 * done_sub / total_sub,
        "esr": 100.0 if success else 0.0,
        "len": (float(env.episode_steps) / int(env.N_task)) if success else None,
    }


def build_episode_meta(env, run_id: str, train_seed: int, test_seed: int,
                       checkpoint_sha256: str, upstream_commit: str) -> dict:
    tasks = [[[int(st[0]), int(st[1])], [int(pk[0]), int(pk[1])]] for st, pk in env.tasks[: int(env.N_task)]]
    return {
        "type": "meta",
        "run_id": run_id,
        "train_seed": int(train_seed),
        "test_seed": int(test_seed),
        "checkpoint_sha256": checkpoint_sha256,
        "layout": env.layout_name,
        "obstacle_mode": env.obstacle_mode,
        "H": int(env.H),
        "W": int(env.W),
        "N_task": int(env.N_task),
        "coordinate_convention": COORD_NOTE,
        "upstream_commit": upstream_commit,
        "initial_pos": [int(env.pos[0]), int(env.pos[1])],
        "initial_subgoal": [int(env.subgoal[0]), int(env.subgoal[1])],
        "initial_obstacles": [list(c) for c in env.obs_tuple],
        "num_patrol": int(env.num_patrol),
        "max_subgoal_steps": int(env.max_subgoal_steps),
        "blockage_resample_interval": int(env.blockage_shift_interval),
        "tasks": tasks,
    }


def build_episode_summary(record_last: Optional[dict], env=None) -> dict:
    """End-of-episode summary written to the trace and used for analysis."""
    out = {"type": "summary"}
    if env is not None:
        out.update(episode_metrics(env))
    if record_last is not None:
        out.update({
            "final_t": int(record_last["t"]),
            "final_subgoals_done": int(record_last["subgoals_done_next"]),
            "final_task_idx": int(record_last["task_idx_next"]),
            "final_stage": int(record_last["stage_next"]),
            "final_stage_name": STAGE_NAMES[int(record_last["stage_next"])],
            "final_loaded": bool(record_last["loaded_next"]),
            "final_pos": list(record_last["pos_next"]),
            "final_subgoal": list(record_last["subgoal_next"]),
            "final_pos_before": list(record_last["pos"]),
            "final_subgoal_before": list(record_last["subgoal"]),
            "final_stage_before": int(record_last["stage"]),
            "final_loaded_before": bool(record_last["loaded"]),
            "final_task_idx_before": int(record_last["task_idx"]),
            "final_candidate_pos": list(record_last["candidate_pos"]),
            "fine_reason": record_last.get("fine_reason"),
            "author_reason": record_last.get("author_reason"),
            "illegal": bool(record_last.get("illegal")),
            "timeout": bool(record_last.get("timeout")),
            "completed_all": bool(record_last.get("completed_all")),
            "completion_event": record_last.get("event"),
        })
    return out


def read_episode(path: str):
    meta = None
    steps = []
    summary = None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            typ = obj.get("type")
            if typ == "meta":
                meta = obj
            elif typ == "step":
                steps.append(obj)
            elif typ == "summary":
                summary = obj
    return meta, steps, summary


def list_trace_files(run_dir: str) -> List[str]:
    files = [f for f in os.listdir(run_dir) if f.startswith("test_") and f.endswith(".jsonl.gz")]
    files.sort(key=lambda f: int(f[len("test_"):-len(".jsonl.gz")]))
    return [os.path.join(run_dir, f) for f in files]
