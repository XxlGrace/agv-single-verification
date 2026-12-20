#!/usr/bin/env python3
"""Select representative trace cases for Experiment 8 (deterministic rule, real traces only)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from trace_core import list_trace_files, read_episode  # noqa: E402
from analyze_failures import compute_stage_groups, detect_loops  # noqa: E402


def load_one(traces, rid, seed):
    p = os.path.join(traces, rid, f"test_{seed}.jsonl.gz")
    meta, steps, summary = read_episode(p)
    return meta, steps, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-ids", nargs="+", default=["s2023_main", "s2024_main", "s2025_main"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "cases"), exist_ok=True)
    rows = []
    stats = {"normal_task": 0, "success_detour": 0, "illegal_termination": 0, "timeout_loop": 0}

    # ---------------- 1. normal complete task ----------------
    chosen = None
    for rid in args.run_ids:
        seeds = [int(os.path.basename(p)[len("test_"):-len(".jsonl.gz")]) for p in list_trace_files(os.path.join(args.traces, rid))]
        for seed in seeds:
            meta, steps, summary = load_one(args.traces, rid, seed)
            if not summary["completed_all"]:
                continue
            ev = [s for s in steps if s["task_idx"] == 0 and s["event"] in ("pickup", "delivery", "return")]
            if len(ev) < 3:
                continue
            pick, deliv, ret = ev[0], ev[1], ev[2]
            if not (pick["event"] == "pickup" and deliv["event"] == "delivery" and ret["event"] == "return"):
                continue
            # next task pickup if any
            next_ev = next((s for s in steps if s["task_idx"] == 1 and s["event"] == "pickup"), None)
            start = max(1, pick["t"] - 8)
            end = min(len(steps), (next_ev["t"] if next_ev else ret["t"] + 12) + 4)
            kf = [start, pick["t"], deliv["t"], ret["t"]]
            if next_ev:
                kf.append(next_ev["t"])
            kf = sorted(set(k for k in kf if start <= k <= end))
            chosen = {
                "case_id": "case1_normal_task", "case_type": "normal_complete_task",
                "selection_rule": "First success episode in run order/test seed order whose task_idx=0 has pickup, delivery, return events; window shows all three transitions plus next task start.",
                "run_id": rid, "train_seed": int(meta["train_seed"]), "test_seed": seed,
                "start_t": start, "end_t": end, "keyframes_t": ";".join(map(str, kf)),
                "t_termination": "", "fine_reason": "S", "author_reason": "success",
                "task_idx": 0, "stage": "Pickup/Delivery/Return",
                "description": (f"Success episode, task 1 (task_idx=0): pickup at t={pick['t']} (pos {pick['pos']}->{pick['pos_next']}, target {pick['subgoal']}), "
                                f"delivery at t={deliv['t']} (target {deliv['subgoal']}), return at t={ret['t']} (target {ret['subgoal']}); "
                                f"next task starts at t={next_ev['t'] if next_ev else 'NA'} with subgoal {next_ev['subgoal'] if next_ev else 'NA'}. "
                                f"Episode total {len(steps)} steps, success=True."),
                "replay_command": f"python my_experiments/replay_trace.py --traces $RUNS/traces --run-id {rid} --train-seed {meta['train_seed']} --test-seed {seed} --start {start} --end {end} --format html --output $RUNS/media/case1_normal_task_player.html",
            }
            stats["normal_task"] += 1
            break
        if chosen:
            break
    if chosen:
        rows.append(chosen)

    # ---------------- 2. success detour / blockage change ----------------
    detour = None
    for rid in args.run_ids:
        if detour:
            break
        files = list_trace_files(os.path.join(args.traces, rid))
        seeds = [int(os.path.basename(p)[len("test_"):-len(".jsonl.gz")]) for p in files]
        for seed in seeds:
            if detour:
                break
            meta, steps, summary = load_one(args.traces, rid, seed)
            if not summary["completed_all"]:
                continue
            for g in compute_stage_groups(steps):
                if not (25 <= len(g) <= 90):
                    continue
                goal = tuple(g[0]["subgoal"])
                changed = [s for s in g if s["blockage_changed"]]
                if not changed:
                    continue
                ch = changed[0]
                added = set(map(tuple, ch["blockage_cells_next"])) - set(map(tuple, ch["blockage_cells"]))
                if not added:
                    continue
                min_dist = min(abs(c[0] - ch["pos"][0]) + abs(c[1] - ch["pos"][1]) for c in added)
                away = 0
                for s in g:
                    if s["t"] >= ch["t"]:
                        d0 = abs(s["pos"][0] - goal[0]) + abs(s["pos"][1] - goal[1])
                        d1 = abs(s["pos_next"][0] - goal[0]) + abs(s["pos_next"][1] - goal[1])
                        if d1 > d0:
                            away += 1
                completes = (g[-1]["event"] in ("pickup", "delivery", "return")) and (g[-1]["subgoals_done_next"] > g[0]["subgoals_done"])
                if not (completes and away >= 8 and min_dist <= 3):
                    continue
                t0, t1 = g[0]["t"], g[-1]["t"]
                start = max(1, ch["t"] - 8)
                end = min(len(steps), t1 + 6)
                kf = sorted(set(k for k in [start, ch["t"] - 1, ch["t"], ch["t"] + (t1 - ch["t"]) // 2, t1] if start <= k <= end))
                detour = {
                    "case_id": "case2_success_detour", "case_type": "success_detour",
                    "selection_rule": "First success episode (run order, test seed order) with a phase (25-90 actions) where a scheduled blockage resample adds a cell within Manhattan distance <=3 of the AGV, the AGV makes >=8 moves away from the subgoal after the change, and still completes the phase.",
                    "run_id": rid, "train_seed": int(meta["train_seed"]), "test_seed": seed,
                    "start_t": start, "end_t": end, "keyframes_t": ";".join(map(str, kf)),
                    "t_termination": "", "fine_reason": "S", "author_reason": "success",
                    "task_idx": int(g[0]["task_idx"]), "stage": g[0]["stage_name"],
                    "description": (f"Success episode, task {g[0]['task_idx'] + 1} (task_idx={g[0]['task_idx']}) stage {g[0]['stage_name']}, target {list(goal)}. "
                                    f"At t={ch['t']} scheduled resample changed blockage; newly blocked cells {sorted(map(list, added))}, nearest new blocked cell Manhattan distance {min_dist} from AGV at {ch['pos']}. "
                                    f"After t={ch['t']} the AGV moved farther from the target on {away} actions before completing the stage at t={t1}. Window t={start}-{end}."),
                    "replay_command": f"python my_experiments/replay_trace.py --traces $RUNS/traces --run-id {rid} --train-seed {meta['train_seed']} --test-seed {seed} --start {start} --end {end} --format html --output $RUNS/media/case2_success_detour_player.html",
                }
                break
    if detour:
        stats["success_detour"] += 1
        rows.append(detour)

    # ---------------- 3. illegal termination ----------------
    illegal = None
    for prefer in ({"F3", "F4"}, {"F2"}, {"F1"}):
        for rid in args.run_ids:
            if illegal:
                break
            files = list_trace_files(os.path.join(args.traces, rid))
            seeds = [int(os.path.basename(p)[len("test_"):-len(".jsonl.gz")]) for p in files]
            for seed in seeds:
                meta, steps, summary = load_one(args.traces, rid, seed)
                last = steps[-1]
                if summary["completed_all"] or not last.get("illegal"):
                    continue
                if last.get("fine_reason") not in prefer:
                    continue
                t_term = last["t"]
                start = max(1, t_term - 25)
                end = t_term
                kf = sorted(set(k for k in [start, max(1, t_term - 1), t_term] if start <= k <= end))
                flags = last.get("flags", {})
                illegal = {
                    "case_id": "case3_illegal_termination", "case_type": "illegal_termination",
                    "selection_rule": "First illegal termination in run order/test seed order, preferring F3/F4 (explicit dynamic obstacle location) then F2, F1; window is the 25 actions before termination.",
                    "run_id": rid, "train_seed": int(meta["train_seed"]), "test_seed": seed,
                    "start_t": start, "end_t": end, "keyframes_t": ";".join(map(str, kf)),
                    "t_termination": t_term, "fine_reason": last.get("fine_reason"), "author_reason": last.get("author_reason"),
                    "task_idx": int(last["task_idx"]), "stage": last["stage_name"],
                    "description": (f"Episode fails at t={t_term} ({last['fine_reason']}/{last['author_reason']}) in task_idx={last['task_idx']} stage {last['stage_name']}, "
                                    f"loaded={last['loaded']}, pos={last['pos']}, action {last['action_name']} -> candidate {last['candidate_pos']}, final pos {last['pos_next']}. "
                                    f"flags: patrol_hit_new={flags.get('patrol_hit_new')}, blockage_hit_new={flags.get('blockage_hit_new')}, edge_swap_set={flags.get('edge_swap_set')}, static_subtype={flags.get('static_subtype')}. "
                                    f"Episode steps={len(steps)}, subgoals_done={summary['subgoals_done']}."),
                    "replay_command": f"python my_experiments/replay_trace.py --traces $RUNS/traces --run-id {rid} --train-seed {meta['train_seed']} --test-seed {seed} --start {start} --end {end} --format html --output $RUNS/media/case3_illegal_termination_player.html",
                }
                break
        if illegal:
            break
    if illegal:
        stats["illegal_termination"] += 1
        rows.append(illegal)

    # ---------------- 4. timeout with loop evidence ----------------
    timeout_case = None
    fallback = None
    for rid in args.run_ids:
        if timeout_case:
            break
        files = list_trace_files(os.path.join(args.traces, rid))
        seeds = [int(os.path.basename(p)[len("test_"):-len(".jsonl.gz")]) for p in files]
        for seed in seeds:
            if timeout_case:
                break
            meta, steps, summary = load_one(args.traces, rid, seed)
            last = steps[-1]
            if summary["completed_all"] or not last.get("timeout"):
                continue
            t_term = last["t"]
            wins = detect_loops(steps)
            near = [w for w in wins if w["end_t"] <= t_term and w["start_t"] >= t_term - 100]
            if fallback is None:
                st = max(1, t_term - 50)
                fallback = (rid, seed, meta, steps, summary, t_term, st, t_term, None)
            if not near:
                continue
            w = near[-1]
            start = max(1, w["start_t"] - 6)
            end = t_term
            kf = sorted(set(k for k in [start, w["start_t"], w["end_t"], t_term] if start <= k <= end))
            timeout_case = {
                "case_id": "case4_timeout_loop", "case_type": "timeout_loop",
                "selection_rule": "First timeout episode (run order, test seed order) having an ABAB6 or STAG20 window inside the same phase within the last 100 actions; window from 6 actions before that window to termination.",
                "run_id": rid, "train_seed": int(meta["train_seed"]), "test_seed": seed,
                "start_t": start, "end_t": end, "keyframes_t": ";".join(map(str, kf)),
                "t_termination": t_term, "fine_reason": last.get("fine_reason"), "author_reason": last.get("author_reason"),
                "task_idx": int(last["task_idx"]), "stage": last["stage_name"],
                "description": (f"Timeout F5 at t={t_term} in task_idx={last['task_idx']} stage {last['stage_name']}, target {last['subgoal']}, final pos {last['pos_next']}, "
                                f"subgoal_steps_next={last['subgoal_steps_next']}. Loop window {w['window_type']} t={w['start_t']}-{w['end_t']} ({w['duration_steps']} steps): {w['detail']}. "
                                f"Episode steps={len(steps)}, subgoals_done={summary['subgoals_done']}."),
                "replay_command": f"python my_experiments/replay_trace.py --traces $RUNS/traces --run-id {rid} --train-seed {meta['train_seed']} --test-seed {seed} --start {start} --end {end} --format html --output $RUNS/media/case4_timeout_loop_player.html",
            }
            break
    if timeout_case:
        stats["timeout_loop"] += 1
        rows.append(timeout_case)
    elif fallback:
        rid, seed, meta, steps, summary, t_term, start, end, w = fallback
        last = steps[-1]
        rows.append({
            "case_id": "case4_timeout_loop", "case_type": "timeout_fallback",
            "selection_rule": "First timeout in run order/test seed order (no timeout with loop window found).",
            "run_id": rid, "train_seed": int(meta["train_seed"]), "test_seed": seed,
            "start_t": start, "end_t": end, "keyframes_t": f"{start};{(start+end)//2};{end}",
            "t_termination": t_term, "fine_reason": "F5", "author_reason": "timeout",
            "task_idx": int(last["task_idx"]), "stage": last["stage_name"],
            "description": f"Timeout F5 at t={t_term}, final pos {last['pos_next']}, target {last['subgoal']}.",
            "replay_command": f"python my_experiments/replay_trace.py --traces $RUNS/traces --run-id {rid} --train-seed {meta['train_seed']} --test-seed {seed} --start {start} --end {end} --format html --output $RUNS/media/case4_timeout_loop_player.html",
        })
        stats["timeout_loop"] += 1

    for r in rows:
        cid = r["case_id"]
        r["keyframes_evidence"] = ";".join(
            f"figures/exp08/{cid}_t{int(t):04d}.png" for t in str(r["keyframes_t"]).split(";") if t.strip())
        r["evidence_gif"] = f"figures/exp08/{cid}.gif"
        r["evidence_player"] = f"results/exp08/cases/{cid}_player.html"
        r["evidence_window"] = f"results/exp08/cases/{cid}_window.json.gz"
    fields = ["case_id", "case_type", "selection_rule", "run_id", "train_seed", "test_seed", "start_t", "end_t",
              "keyframes_t", "t_termination", "fine_reason", "author_reason", "task_idx", "stage", "description",
              "replay_command", "keyframes_evidence", "evidence_gif", "evidence_player", "evidence_window"]
    with open(os.path.join(args.out, "case_index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(os.path.join(args.out, "case_selection_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({"n_cases": len(rows), "types": [r["case_type"] for r in rows], "stats": stats}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
