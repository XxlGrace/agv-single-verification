#!/usr/bin/env python3
"""Experiment 9: failure attribution, risk distributions, completeness checks."""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from trace_core import (STAGE_NAMES, list_trace_files, read_episode)  # noqa: E402

FINE_REASONS = ["S", "F1", "F2", "F3", "F4", "F5", "U"]
AUTHOR_REASONS = ["success", "patrol_collision", "blockage_collision", "static_violation", "timeout"]
ILLEGAL_FINE = {"F1", "F2", "F3", "F4"}
FINE_LONG = {
    "S": "S Success",
    "F1": "F1 Out of bounds",
    "F2": "F2 Static violation",
    "F3": "F3 Vertex conflict (dynamic)",
    "F4": "F4 Edge-swap (environment set rule)",
    "F5": "F5 Timeout",
    "U": "U Unclassified",
}
FINE_COLORS = {"S": "#2ca02c", "F1": "#9467bd", "F2": "#8c564b", "F3": "#d62728", "F4": "#ff7f0e",
               "F5": "#1f77b4", "U": "#7f7f7f"}


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def list_field(v):
    return f"{v[0]},{v[1]}" if v is not None else ""


def pct(num, den):
    if den == 0:
        return "NA"
    return round(100.0 * num / den, 6)


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            if fields:
                csv.DictWriter(f, fieldnames=fields).writeheader()
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def compute_stage_groups(steps):
    """Yield (stage, list_of_step_records) for contiguous phase instances."""
    groups = []
    cur = []
    cur_key = None
    for s in steps:
        key = (s["task_idx"], s["stage"])
        if cur_key is None or key == cur_key:
            cur.append(s)
            cur_key = key
        else:
            groups.append(cur)
            cur = [s]
            cur_key = key
    if cur:
        groups.append(cur)
    return groups


def detect_loops(steps):
    """Detect ABABAB windows and >=20-step non-improving Manhattan streaks per phase."""
    windows = []
    for g in compute_stage_groups(steps):
        t0 = g[0]["t"]
        stage = g[0]["stage"]
        task_idx = g[0]["task_idx"]
        subgoal = tuple(g[0]["subgoal"])
        positions = [tuple(g[0]["pos"])] + [tuple(s["pos_next"]) for s in g]
        # ABABAB on consecutive positions (length-6 windows)
        raw = []
        for i in range(0, len(positions) - 5):
            a, b = positions[i], positions[i + 1]
            if a == b:
                continue
            if positions[i] == positions[i + 2] == positions[i + 4] and positions[i + 1] == positions[i + 3] == positions[i + 5]:
                raw.append((i, i + 5, a, b))
        if raw:
            merged = []
            cs, ce, ca, cb = raw[0]
            for i, j, a, b in raw[1:]:
                if i <= ce + 1:
                    ce = j
                else:
                    merged.append((cs, ce, ca, cb))
                    cs, ce, ca, cb = i, j, a, b
            merged.append((cs, ce, ca, cb))
            for cs, ce, a, b in merged:
                st = t0 - 1 + cs
                en = t0 - 1 + ce
                windows.append({
                    "task_idx": task_idx, "stage": stage, "stage_name": STAGE_NAMES[stage],
                    "window_type": "ABAB6", "start_t": st, "end_t": en,
                    "duration_steps": en - st, "detail": f"A=({a[0]},{a[1]});B=({b[0]},{b[1]})",
                })
        # >=20 consecutive actions without refreshing stage Manhattan min
        min_d = manhattan(positions[0], subgoal)
        seg_start = None
        seg_prev = None
        for k in range(1, len(positions)):
            t = t0 + k - 1
            d = manhattan(positions[k], subgoal)
            if d < min_d:
                if seg_start is not None and (seg_prev - seg_start + 1) >= 20:
                    windows.append({
                        "task_idx": task_idx, "stage": stage, "stage_name": STAGE_NAMES[stage],
                        "window_type": "STAG20", "start_t": seg_start, "end_t": seg_prev,
                        "duration_steps": seg_prev - seg_start + 1,
                        "detail": f"min_dist={min_d};final_dist={manhattan(positions[k], subgoal)}",
                    })
                seg_start = None
                seg_prev = None
                min_d = d
            else:
                if seg_start is None:
                    seg_start = t
                seg_prev = t
        if seg_start is not None and (seg_prev - seg_start + 1) >= 20:
            windows.append({
                "task_idx": task_idx, "stage": stage, "stage_name": STAGE_NAMES[stage],
                "window_type": "STAG20", "start_t": seg_start, "end_t": seg_prev,
                "duration_steps": seg_prev - seg_start + 1,
                "detail": f"min_dist={min_d};end_dist={manhattan(positions[-1], subgoal)}",
            })
    return windows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--run-ids", nargs="+", default=["s2023_main", "s2024_main", "s2025_main"])
    ap.add_argument("--test-start", type=int, default=12023)
    ap.add_argument("--test-end", type=int, default=12122)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)
    seeds_expected = list(range(args.test_start, args.test_end + 1))

    manifest_runs = {}
    if args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            man = json.load(f)
        manifest_runs = {r["run_id"]: r for r in man.get("runs", [])}

    run_ids = args.run_ids
    all_ids = run_ids + ["ALL"]
    issues = []
    ep_rows = []
    seen = set()
    counts_fine = defaultdict(Counter)
    counts_author = defaultdict(Counter)
    crosswalk = defaultdict(Counter)
    stage_stats = defaultdict(lambda: {"instances": 0, "failures": 0, "actions": 0, "illegal": 0,
                                        "timeout": 0, "durations": []})
    load_stats = defaultdict(lambda: {"decisions": 0, "illegal": 0, "timeout": 0})
    spatial = {rid: {k: np.zeros((16, 16), dtype=int) for k in
                     ("visit", "illegal_from", "vertex_q", "swap_q", "timeout_final")}
               for rid in all_ids}
    oob_counter = defaultdict(Counter)
    K_by_run = defaultdict(list)
    loop_rows = []
    episode_by_run_seed = {}
    check_steps_t = True
    check_continuity = True
    check_initial = True
    check_last_done = True
    check_only_last_done = True
    check_success_150 = True
    check_completed_tasks = True
    check_steps_count = True
    check_termination = True
    step_counts = defaultdict(int)
    run_seeds = defaultdict(list)

    for rid in run_ids:
        run_dir = os.path.join(args.traces, rid)
        if not os.path.isdir(run_dir):
            issues.append(f"missing trace dir for {rid}: {run_dir}")
            continue
        files = list_trace_files(run_dir)
        seeds_found = [int(os.path.basename(p)[len("test_"):-len(".jsonl.gz")]) for p in files]
        run_seeds[rid] = seeds_found
        if seeds_found != seeds_expected:
            issues.append(f"{rid}: test seeds not exactly {seeds_expected[0]}..{seeds_expected[-1]} (n={len(seeds_found)})")
        for path in files:
            meta, steps, summary = read_episode(path)
            if meta is None or summary is None or not steps:
                issues.append(f"incomplete trace {path}")
                continue
            test_seed = int(meta["test_seed"])
            key = (rid, test_seed)
            if key in seen:
                issues.append(f"duplicate key {key}")
            seen.add(key)
            train_seed = int(meta["train_seed"])
            N_task = int(meta["N_task"])
            # ---------- integrity checks ----------
            if [s["t"] for s in steps] != list(range(1, len(steps) + 1)):
                check_steps_t = False
                issues.append(f"{rid}/{test_seed}: t not continuous")
            if len(steps) != int(summary["steps"]):
                check_steps_count = False
                issues.append(f"{rid}/{test_seed}: len(steps)!=summary steps")
            if tuple(steps[0]["pos"]) != tuple(meta["initial_pos"]):
                check_initial = False
                issues.append(f"{rid}/{test_seed}: first pre pos != initial_pos")
            done_flags = [bool(s["done"]) for s in steps]
            if not done_flags[-1]:
                check_last_done = False
                issues.append(f"{rid}/{test_seed}: last step not done")
            if any(done_flags[:-1]):
                check_only_last_done = False
                issues.append(f"{rid}/{test_seed}: done before last step")
            for i in range(len(steps) - 1):
                a, b = steps[i], steps[i + 1]
                if not (a["pos_next"] == b["pos"] and a["stage_next"] == b["stage"] and
                        a["loaded_next"] == b["loaded"] and a["task_idx_next"] == b["task_idx"] and
                        a["subgoal_next"] == b["subgoal"] and a["subgoals_done_next"] == b["subgoals_done"] and
                        a["subgoal_steps_next"] == b["subgoal_steps"] and
                        a["patrol_next"] == b["patrol"] and a["blockage_cells_next"] == b["blockage_cells"]):
                    check_continuity = False
                    issues.append(f"{rid}/{test_seed}: continuity break at t={b['t']}")
                    break
            last = steps[-1]
            success = bool(summary.get("completed_all"))
            subgoals_final = int(summary["subgoals_done"])
            if success != (subgoals_final == 3 * N_task):
                check_success_150 = False
                issues.append(f"{rid}/{test_seed}: success flag inconsistent with subgoals_done={subgoals_final}")
            return_events = sum(1 for s in steps if s["event"] == "return")
            completed_tasks = subgoals_final // 3
            if return_events != completed_tasks:
                check_completed_tasks = False
                issues.append(f"{rid}/{test_seed}: return events {return_events}!={completed_tasks}")
            term_flags = sum([bool(last["illegal"]), bool(last["timeout"]), bool(last["completed_all"])])
            if term_flags != 1:
                check_termination = False
                issues.append(f"{rid}/{test_seed}: terminal flags not mutually exclusive: {term_flags}")
            # recompute metrics
            steps_n = len(steps)
            tcr = 100.0 * subgoals_final / (3 * N_task)
            esr = 100.0 if success else 0.0
            len_task = (steps_n / N_task) if success else None
            for nm, v1, v2 in (("steps", steps_n, int(summary["steps"])),
                               ("subgoals_done", subgoals_final, int(summary["subgoals_done"])),
                               ("tcr", tcr, float(summary["tcr"])),
                               ("esr", esr, float(summary["esr"]))):
                if abs(float(v1) - float(v2)) > 1e-9:
                    issues.append(f"{rid}/{test_seed}: summary {nm} mismatch {v1} vs {v2}")
            if success and (summary.get("len") is None or abs(float(summary["len"]) - len_task) > 1e-9):
                issues.append(f"{rid}/{test_seed}: summary len mismatch")
            fine = "S" if success else (last.get("fine_reason") or "U")
            author = "success" if success else (last.get("author_reason") or "U")
            if fine not in FINE_REASONS or fine == "U":
                issues.append(f"{rid}/{test_seed}: unresolved fine_reason={fine}")
            # ---------- counts ----------
            counts_fine[rid][fine] += 1
            counts_fine["ALL"][fine] += 1
            counts_author[rid][author] += 1
            counts_author["ALL"][author] += 1
            crosswalk[rid][(author, fine)] += 1
            crosswalk["ALL"][(author, fine)] += 1
            K_by_run[rid].append(completed_tasks)
            K_by_run["ALL"].append(completed_tasks)
            step_counts[rid] += steps_n
            step_counts["ALL"] += steps_n
            # ---------- stage instances ----------
            groups = compute_stage_groups(steps)
            for g in groups:
                st = int(g[0]["stage"])
                st_name = STAGE_NAMES[st]
                dur = len(g)
                is_term_group = (g[-1] is last)
                for keyid in (rid, "ALL"):
                    ss = stage_stats[(keyid, st_name)]
                    ss["instances"] += 1
                    ss["actions"] += dur
                    ss["durations"].append(dur)
                    if is_term_group and not success:
                        ss["failures"] += 1
                        if fine in ILLEGAL_FINE:
                            ss["illegal"] += 1
                        if fine == "F5":
                            ss["timeout"] += 1
            # ---------- decision steps: load/stage/spatial ----------
            for s in steps:
                is_last = (s is last)
                lk = "loaded_true" if s["loaded"] else "loaded_false"
                sk = s["stage_name"]
                for keyid in (rid, "ALL"):
                    ls = load_stats[(keyid, "loaded", lk)]
                    ls["decisions"] += 1
                    ls2 = load_stats[(keyid, "stage", sk)]
                    ls2["decisions"] += 1
                    pr, pc = s["pos"][0] - 1, s["pos"][1] - 1
                    spatial[keyid]["visit"][pr, pc] += 1
                    if is_last and fine in ILLEGAL_FINE:
                        ls["illegal"] += 1
                        ls2["illegal"] += 1
                        spatial[keyid]["illegal_from"][pr, pc] += 1
                    if is_last and fine == "F5":
                        ls["timeout"] += 1
                        ls2["timeout"] += 1
                if is_last:
                    qr, qc = last["candidate_pos"]
                    if fine == "F1":
                        oob_counter[rid][(int(s["pos"][0]), int(s["pos"][1]), s["action_name"])] += 1
                        oob_counter["ALL"][(int(s["pos"][0]), int(s["pos"][1]), s["action_name"])] += 1
                    for keyid in (rid, "ALL"):
                        if fine == "F3" and 1 <= qr <= 16 and 1 <= qc <= 16:
                            spatial[keyid]["vertex_q"][qr - 1, qc - 1] += 1
                        if fine == "F4" and 1 <= qr <= 16 and 1 <= qc <= 16:
                            spatial[keyid]["swap_q"][qr - 1, qc - 1] += 1
                        if fine == "F5":
                            fr, fc = last["pos_next"]
                            spatial[keyid]["timeout_final"][fr - 1, fc - 1] += 1
            # ---------- loops ----------
            windows = detect_loops(steps)
            for w in windows:
                wrow = {"run_id": rid, "test_seed": test_seed, **w,
                        "episode_success": success, "author_reason": author, "fine_reason": fine}
                loop_rows.append(wrow)
            ep = {
                "run_id": rid, "train_seed": train_seed, "test_seed": test_seed,
                "steps": steps_n, "subgoals_done": subgoals_final, "completed_tasks": completed_tasks,
                "tcr_pct": round(tcr, 9), "success": success,
                "len_per_task": None if len_task is None else round(len_task, 9),
                "author_reason": author, "fine_reason": fine,
                "term_task_idx_pre": int(last["task_idx"]), "term_stage_name": STAGE_NAMES[int(last["stage"])],
                "term_stage_pre": int(last["stage"]), "term_loaded_pre": bool(last["loaded"]),
                "term_pos_pre": list_field(last["pos"]), "term_subgoal_pre": list_field(last["subgoal"]),
                "candidate_pos": list_field(last["candidate_pos"]), "pos_next": list_field(last["pos_next"]),
                "loop_flag": any(w["window_type"] in ("ABAB6", "STAG20") for w in windows),
                "abab6_flag": any(w["window_type"] == "ABAB6" for w in windows),
                "stagnation20_flag": any(w["window_type"] == "STAG20" for w in windows),
                "n_loop_windows": len(windows),
                "trace_relpath": f"{rid}/test_{test_seed}.jsonl.gz",
                "n_return_events": return_events,
            }
            ep_rows.append(ep)
            episode_by_run_seed[(rid, test_seed)] = ep

    # ---------- paired scenarios ----------
    paired_rows = []
    dist_failed = Counter()
    all_failed_details = []
    only_failed_details = []
    for seed in seeds_expected:
        r = {"test_seed": seed}
        failed_runs = []
        for rid in run_ids:
            ep = episode_by_run_seed.get((rid, seed))
            if ep is None:
                r[f"{rid}_success"] = ""
                r[f"{rid}_fine_reason"] = "MISSING"
                r[f"{rid}_author_reason"] = ""
                r[f"{rid}_failed_stage"] = ""
                r[f"{rid}_failed_task_idx"] = ""
                continue
            if not ep["success"]:
                failed_runs.append(rid)
            r[f"{rid}_success"] = ep["success"]
            r[f"{rid}_fine_reason"] = ep["fine_reason"]
            r[f"{rid}_author_reason"] = ep["author_reason"]
            r[f"{rid}_failed_stage"] = "" if ep["success"] else ep["term_stage_name"]
            r[f"{rid}_failed_task_idx"] = "" if ep["success"] else ep["term_task_idx_pre"]
        r["n_models_failed"] = len(failed_runs)
        r["models_failed"] = ";".join(failed_runs)
        r["all_three_failed"] = len(failed_runs) == len(run_ids)
        same_stage = False
        same_fine = False
        if len(failed_runs) == len(run_ids) and run_ids:
            stages = {episode_by_run_seed[(rid, seed)]["term_stage_name"] for rid in run_ids}
            fines = {episode_by_run_seed[(rid, seed)]["fine_reason"] for rid in run_ids}
            same_stage = len(stages) == 1
            same_fine = len(fines) == 1
            all_failed_details.append({"test_seed": seed, "same_stage": same_stage, "same_fine_reason": same_fine,
                                       "stages": {rid: episode_by_run_seed[(rid, seed)]["term_stage_name"] for rid in run_ids},
                                       "fine_reasons": {rid: episode_by_run_seed[(rid, seed)]["fine_reason"] for rid in run_ids},
                                       "failed_task_idx": {rid: episode_by_run_seed[(rid, seed)]["term_task_idx_pre"] for rid in run_ids}})
        all_three_failed = len(failed_runs) == len(run_ids)
        same_stage_cmp = same_stage if len(run_ids) > 1 else False
        same_fine_cmp = same_fine if len(run_ids) > 1 else False
        if len(run_ids) > 1:
            r["same_stage_all_failed"] = same_stage_cmp
            r["same_fine_reason_all_failed"] = same_fine_cmp
        else:
            r["same_stage_all_failed"] = ""
            r["same_fine_reason_all_failed"] = ""
        if len(failed_runs) == 1:
            rid = failed_runs[0]
            ep = episode_by_run_seed[(rid, seed)]
            r["only_one_failed_model"] = rid
            r["only_one_failed_stage"] = ep["term_stage_name"]
            r["only_one_failed_fine_reason"] = ep["fine_reason"]
            only_failed_details.append({"test_seed": seed, "model": rid, "stage": ep["term_stage_name"],
                                        "fine_reason": ep["fine_reason"], "task_idx": ep["term_task_idx_pre"]})
        else:
            r["only_one_failed_model"] = ""
            r["only_one_failed_stage"] = ""
            r["only_one_failed_fine_reason"] = ""
        dist_failed[len(failed_runs)] += 1
        paired_rows.append(r)

    # ---------- write episode summary ----------
    ep_fields = ["run_id", "train_seed", "test_seed", "steps", "subgoals_done", "completed_tasks", "tcr_pct",
                 "success", "len_per_task", "author_reason", "fine_reason", "term_task_idx_pre", "term_stage_name",
                 "term_stage_pre", "term_loaded_pre", "term_pos_pre", "term_subgoal_pre", "candidate_pos", "pos_next",
                 "loop_flag", "abab6_flag", "stagnation20_flag", "n_loop_windows", "n_return_events", "trace_relpath"]
    ep_rows_sorted = sorted(ep_rows, key=lambda r: (r["run_id"], r["test_seed"]))
    write_csv(os.path.join(args.out, "episode_summary.csv"), ep_rows_sorted, ep_fields)

    # failure_by_type.csv
    ft_rows = []
    for taxonomy, counts, reasons in (("fine", counts_fine, FINE_REASONS), ("author", counts_author, AUTHOR_REASONS)):
        for rid in all_ids:
            total = sum(counts[rid].values())  # should equal 100 or 300
            fails = total - counts[rid].get("S" if taxonomy == "fine" else "success", 0)
            for reason in reasons:
                c = int(counts[rid].get(reason, 0))
                ft_rows.append({
                    "taxonomy": taxonomy, "run_id": rid, "reason": reason, "count": c,
                    "total_episodes": total, "pct_of_all_episodes": pct(c, total),
                    "pct_of_failures": "NA" if (taxonomy == "fine" and reason == "S") or (taxonomy == "author" and reason == "success") else pct(c, fails),
                })
    write_csv(os.path.join(args.out, "failure_by_type.csv"), ft_rows)

    # reason crosswalk
    cw_rows = []
    for rid in all_ids:
        for a in AUTHOR_REASONS + ["U"]:
            for f in FINE_REASONS:
                c = int(crosswalk[rid].get((a, f), 0))
                if c:
                    cw_rows.append({"run_id": rid, "author_reason": a, "fine_reason": f, "count": c})
    write_csv(os.path.join(args.out, "reason_crosswalk.csv"), cw_rows)

    # stage_risk.csv
    sr_rows = []
    for rid in all_ids:
        for st_name in STAGE_NAMES:
            ss = stage_stats[(rid, st_name)]
            inst = ss["instances"]; act = ss["actions"]
            sr_rows.append({
                "run_id": rid, "stage": st_name, "stage_instances": inst,
                "failures_terminated": ss["failures"], "failure_rate_pct": pct(ss["failures"], inst),
                "actions": act, "illegal_terminations": ss["illegal"],
                "illegal_per_1000_steps": "NA" if act == 0 else round(1000.0 * ss["illegal"] / act, 6),
                "timeout_terminations": ss["timeout"],
                "timeout_per_1000_steps": "NA" if act == 0 else round(1000.0 * ss["timeout"] / act, 6),
                "timeout_pct_of_instances": pct(ss["timeout"], inst),
                "median_stage_steps": "NA" if not ss["durations"] else float(statistics.median(ss["durations"])),
            })
    write_csv(os.path.join(args.out, "stage_risk.csv"), sr_rows)

    # load_risk.csv
    lr_rows = []
    for rid in all_ids:
        for group_type, labels in (("loaded", ["loaded_true", "loaded_false"]),
                                   ("stage", ["Pickup", "Delivery", "Return"])):
            for label in labels:
                d = load_stats[(rid, group_type, label)]
                steps = d["decisions"]
                lr_rows.append({
                    "run_id": rid, "group_type": group_type, "group_label": label,
                    "decision_steps": steps, "illegal_F1_F4": d["illegal"],
                    "illegal_per_1000_steps": "NA" if steps == 0 else round(1000.0 * d["illegal"] / steps, 6),
                    "timeout_count": d["timeout"],
                    "timeout_per_1000_steps": "NA" if steps == 0 else round(1000.0 * d["timeout"] / steps, 6),
                    "share_of_steps_pct": pct(steps, step_counts[rid]),
                })
    write_csv(os.path.join(args.out, "load_risk.csv"), lr_rows)

    # spatial_counts.csv
    sp_rows = []
    for rid in all_ids:
        for r in range(16):
            for c in range(16):
                vis = int(spatial[rid]["visit"][r, c])
                ill = int(spatial[rid]["illegal_from"][r, c])
                sp_rows.append({
                    "run_id": rid, "row": r + 1, "col": c + 1, "visit_count": vis,
                    "illegal_from_count": ill,
                    "risk_per_1000": "NA" if vis == 0 else round(1000.0 * ill / vis, 6),
                    "low_sample_lt30": bool(vis < 30),
                    "vertex_conflict_q_count": int(spatial[rid]["vertex_q"][r, c]),
                    "swap_q_count": int(spatial[rid]["swap_q"][r, c]),
                    "timeout_final_count": int(spatial[rid]["timeout_final"][r, c]),
                })
    write_csv(os.path.join(args.out, "spatial_counts.csv"), sp_rows)
    oob_rows = []
    for rid in all_ids:
        for (r, c, an), cnt in sorted(oob_counter[rid].items()):
            oob_rows.append({"run_id": rid, "row_from": r, "col_from": c, "action": an, "count": cnt})
    write_csv(os.path.join(args.out, "spatial_oob.csv"), oob_rows,
              ["run_id", "row_from", "col_from", "action", "count"])

    # loops
    loop_rows_sorted = sorted(loop_rows, key=lambda w: (w["run_id"], w["test_seed"], w["start_t"], w["window_type"]))
    write_csv(os.path.join(args.out, "loop_windows.csv"), loop_rows_sorted)
    ls_rows = []
    for rid in all_ids:
        for wt in ("ABAB6", "STAG20"):
            for outcome_name, flag in (("success", True), ("failure", False)):
                if rid == "ALL":
                    wins = [w for w in loop_rows_sorted if w["window_type"] == wt and w["episode_success"] == flag]
                else:
                    wins = [w for w in loop_rows_sorted if w["run_id"] == rid and w["window_type"] == wt and w["episode_success"] == flag]
                eps = {(w["run_id"], w["test_seed"]) for w in wins}
                n_eps_group = sum(1 for e in ep_rows_sorted if (rid == "ALL" or e["run_id"] == rid) and e["success"] == flag)
                ls_rows.append({
                    "run_id": rid, "window_type": wt, "episode_outcome": outcome_name,
                    "episodes_in_group": n_eps_group, "episodes_with_window": len(eps),
                    "episodes_with_window_pct": pct(len(eps), n_eps_group),
                    "n_windows": len(wins), "total_duration_steps": sum(int(w["duration_steps"]) for w in wins),
                })
    write_csv(os.path.join(args.out, "loop_summary.csv"), ls_rows)

    # progress.csv
    pr_rows = []
    for rid in all_ids:
        Ks = np.array(K_by_run[rid], dtype=int)
        n_total = len(Ks)
        for k in range(0, 51):
            n_reached = int((Ks >= k).sum())
            if k >= 1:
                n_prev = int((Ks >= k - 1).sum())
                fail_at_k = int((Ks == k - 1).sum())
                cond = pct(fail_at_k, n_prev)
            else:
                n_prev = None; fail_at_k = None; cond = "NA"
            pr_rows.append({
                "run_id": rid, "k_completed_tasks": k, "n_total": n_total, "n_reached": n_reached,
                "pct_reached": round(100.0 * n_reached / n_total, 6) if n_total else "NA",
                "n_reached_prev": n_prev if n_prev is not None else "NA",
                "failed_at_k_before_completing_k": fail_at_k if fail_at_k is not None else "NA",
                "cond_fail_pct": cond,
            })
    write_csv(os.path.join(args.out, "progress.csv"), pr_rows)

    # paired scenarios
    write_csv(os.path.join(args.out, "paired_scenarios.csv"), paired_rows)
    paired_summary = {
        "n_test_scenarios": len(seeds_expected),
        "models": run_ids,
        "distribution_of_number_of_models_failing": {str(k): int(v) for k, v in sorted(dist_failed.items())},
        "all_three_failed_count": len(all_failed_details),
        "all_three_failed_same_stage_count": int(sum(1 for d in all_failed_details if d["same_stage"])),
        "all_three_failed_same_fine_reason_count": int(sum(1 for d in all_failed_details if d["same_fine_reason"])),
        "all_three_failed_details": all_failed_details,
        "only_one_model_failed_count": len(only_failed_details),
        "only_one_model_failed_details": only_failed_details,
    }
    with open(os.path.join(args.out, "paired_summary.json"), "w", encoding="utf-8") as f:
        json.dump(paired_summary, f, indent=2, ensure_ascii=False)

    # ---------- quality checks ----------
    def close_bool(name, b):
        if not b:
            issues.append(f"quality check failed: {name}")
        return bool(b)

    checks = {
        "expected_300_rows": len(ep_rows) == 300,
        "unique_run_test_keys_300": len(seen) == 300,
        "each_run_has_100_expected_seeds": all(run_seeds.get(rid) == seeds_expected for rid in run_ids),
        "t_continuous_from_1": check_steps_t,
        "steps_count_matches_summary": check_steps_count,
        "initial_pos_matches_meta": check_initial,
        "only_last_step_done_and_done_true": check_last_done and check_only_last_done,
        "state_continuity_between_steps": check_continuity,
        "success_iff_150_subgoals": check_success_150,
        "completed_tasks_equals_return_events": check_completed_tasks,
        "terminal_flags_mutually_exclusive": check_termination,
        "no_unclassified_U": sum(1 for r in ep_rows if r["fine_reason"] == "U") == 0,
    }
    # counts close
    counts_close_ok = True
    for rid in all_ids:
        if sum(counts_fine[rid].values()) != len(K_by_run[rid]):
            counts_close_ok = False
            issues.append(f"{rid}: fine counts do not close")
    checks["failure_counts_close"] = counts_close_ok
    # spatial/load sums
    load_sum_ok = True
    for rid in all_ids:
        total = step_counts[rid]
        if sum(int(v) for v in spatial[rid]["visit"].sum(axis=0)) != total:
            load_sum_ok = False; issues.append(f"{rid}: spatial visit sum != total steps")
        if sum(load_stats[(rid, "loaded", l)]["decisions"] for l in ("loaded_true", "loaded_false")) != total:
            load_sum_ok = False; issues.append(f"{rid}: loaded decision sum != total steps")
        if sum(load_stats[(rid, "stage", l)]["decisions"] for l in ("Pickup", "Delivery", "Return")) != total:
            load_sum_ok = False; issues.append(f"{rid}: stage decision sum != total steps")
    checks["decision_step_sums_equal"] = load_sum_ok
    # stage instance identity
    stage_inst_ok = True
    for rid in run_ids:
        sub_total = sum(r["subgoals_done"] for r in ep_rows if r["run_id"] == rid)
        fail_total = sum(1 for r in ep_rows if r["run_id"] == rid and not r["success"])
        inst_total = sum(stage_stats[(rid, s)]["instances"] for s in STAGE_NAMES)
        if inst_total != sub_total + fail_total:
            stage_inst_ok = False
            issues.append(f"{rid}: stage instances {inst_total} != subgoals_done {sub_total} + failures {fail_total}")
    checks["stage_instances_identity"] = stage_inst_ok
    # progress monotonic + endpoints
    progress_ok = True
    for rid in all_ids:
        seq = [float(r["pct_reached"]) for r in pr_rows if r["run_id"] == rid]
        if abs(seq[0] - 100.0) > 1e-9:
            progress_ok = False; issues.append(f"{rid}: P(K>=0) {seq[0]} != 100")
        if any(seq[i + 1] > seq[i] + 1e-9 for i in range(len(seq) - 1)):
            progress_ok = False; issues.append(f"{rid}: progress not monotone")
        esr_mean = float(np.mean([100.0 if r["success"] else 0.0 for r in ep_rows if rid == "ALL" or r["run_id"] == rid]))
        if abs(seq[-1] - esr_mean) > 1e-6:
            progress_ok = False; issues.append(f"{rid}: P(K>=50) {seq[-1]} != ESR {esr_mean}")
    checks["progress_monotonic_rate_endpoints"] = progress_ok
    # metrics match exp06 / manifest
    metrics_ok = True
    metrics_detail = {}
    for rid in run_ids:
        ers = [r for r in ep_rows if r["run_id"] == rid]
        rec = {"tcr": float(np.mean([r["tcr_pct"] for r in ers])),
               "esr": float(np.mean([100.0 if r["success"] else 0.0 for r in ers])),
               "len": None}
        lens = [r["len_per_task"] for r in ers if r["len_per_task"] is not None]
        rec["len"] = float(np.mean(lens)) if lens else None
        metrics_detail[rid] = rec
        if rid in manifest_runs:
            e = manifest_runs[rid]
            if os.path.exists(e["result_json"]):
                with open(e["result_json"], "r", encoding="utf-8") as f:
                    tj = json.load(f)["test"]
                diffs = {
                    "tcr": abs(rec["tcr"] - float(tj["tcr"])),
                    "esr": abs(rec["esr"] - float(tj["esr"])),
                    "len": abs(rec["len"] - float(tj["len"])) if (rec["len"] is not None and tj.get("len") is not None and not (isinstance(tj.get("len"), float) and math.isnan(tj["len"]))) else 0.0,
                }
                metrics_detail[rid]["diff_vs_training_json"] = diffs
                # per-episode compare
                ep_t = sorted(ers, key=lambda r: r["test_seed"])
                max_ep_t = max(abs(r["tcr_pct"] - float(tj["ep_tcrs"][i])) for i, r in enumerate(ep_t))
                max_ep_e = max(abs((100.0 if r["success"] else 0.0) - float(tj["ep_esrs"][i])) for i, r in enumerate(ep_t))
                max_ep_l = 0.0
                for i, r in enumerate(ep_t):
                    jl = tj["ep_lens"][i]
                    jl = None if (jl is None or (isinstance(jl, float) and math.isnan(jl))) else float(jl)
                    if r["len_per_task"] is not None and jl is not None:
                        max_ep_l = max(max_ep_l, abs(r["len_per_task"] - jl))
                    elif (r["len_per_task"] is None) != (jl is None):
                        max_ep_l = max(max_ep_l, 1e9)
                metrics_detail[rid]["max_episode_diffs_vs_training_json"] = {"tcr": max_ep_t, "esr": max_ep_e, "len": max_ep_l}
                if max(diffs["tcr"], diffs["esr"], diffs["len"]) > 1e-6 or max(max_ep_t, max_ep_e, max_ep_l) > 1e-6:
                    metrics_ok = False
                    issues.append(f"{rid}: metrics differ from training JSON: {diffs}")
    checks["recomputed_metrics_match_exp06_json"] = metrics_ok
    checks["all_pass"] = bool(all(v for v in checks.values() if isinstance(v, bool)))
    quality = {"checks": checks, "issues": issues, "n_episodes": len(ep_rows),
               "metrics_recomputed": metrics_detail,
               "step_counts": dict(step_counts),
               "counts_fine": {rid: dict(counts_fine[rid]) for rid in all_ids},
               "counts_author": {rid: dict(counts_author[rid]) for rid in all_ids}}
    with open(os.path.join(args.out, "quality_checks.json"), "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2, ensure_ascii=False)

    # ---------- figures ----------
    make_figures(args.figures, args.out, run_ids, ep_rows, counts_fine, counts_author, sr_rows, lr_rows,
                 spatial, pr_rows, paired_summary)

    print(json.dumps({"n_episodes": len(ep_rows), "all_checks_pass": checks["all_pass"],
                      "checks_failed": [k for k, v in checks.items() if isinstance(v, bool) and not v],
                      "issues": issues[:10],
                      "paired_summary": {"distribution": paired_summary["distribution_of_number_of_models_failing"],
                                         "all_failed": paired_summary["all_three_failed_count"],
                                         "only_one_failed": paired_summary["only_one_model_failed_count"]}},
                     indent=2, ensure_ascii=False))
    return 0 if checks["all_pass"] else 1


def _pf(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def savefig(fig, fig_dir, stem):
    fig.savefig(os.path.join(fig_dir, f"{stem}.png"), dpi=180, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figures(fig_dir, out_dir, run_ids, ep_rows, counts_fine, counts_author, sr_rows, lr_rows,
                 spatial, pr_rows, paired_summary):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    order_ids = run_ids + ["ALL"]
    # 1. failure type stacked bars
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    fine_present = [r for r in FINE_REASONS if any(counts_fine[rid].get(r, 0) > 0 for rid in order_ids)]
    x = np.arange(len(order_ids))
    bottom = np.zeros(len(order_ids))
    for reason in fine_present:
        vals = np.array([counts_fine[rid].get(reason, 0) for rid in order_ids], dtype=float)
        axes[0].bar(x, vals, bottom=bottom, color=FINE_COLORS[reason], label=FINE_LONG[reason], edgecolor="white", linewidth=0.4)
        bottom += vals
    axes[0].set_xticks(x); axes[0].set_xticklabels(order_ids, rotation=20)
    axes[0].set_ylabel("Episodes"); axes[0].set_title("Fine failure taxonomy (n=100 per model, 300 combined)")
    axes[0].set_ylim(0, 430)
    axes[0].legend(fontsize=6.5, loc="upper right", ncol=1)
    author_present = [a for a in AUTHOR_REASONS if any(counts_author[rid].get(a, 0) > 0 for rid in order_ids)]
    author_colors = {"success": "#2ca02c", "patrol_collision": "#d62728", "blockage_collision": "#ff7f0e",
                     "static_violation": "#8c564b", "timeout": "#1f77b4"}
    bottom = np.zeros(len(order_ids))
    for a in author_present:
        vals = np.array([counts_author[rid].get(a, 0) for rid in order_ids], dtype=float)
        axes[1].bar(x, vals, bottom=bottom, color=author_colors.get(a, "#999999"), label=a, edgecolor="white", linewidth=0.4)
        bottom += vals
    axes[1].set_xticks(x); axes[1].set_xticklabels(order_ids, rotation=20)
    axes[1].set_title("Author taxonomy (generate_apin_extras.py)"); axes[1].set_ylabel("Episodes")
    axes[1].set_ylim(0, 430)
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    savefig(fig, fig_dir, "fig_failure_types")

    # 2. stage risk
    stages = list(STAGE_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    width = 0.2
    for j, rid in enumerate(order_ids):
        vals = [_pf(next(r["failure_rate_pct"] for r in sr_rows if r["run_id"] == rid and r["stage"] == st)) for st in stages]
        axes[0].bar(np.arange(len(stages)) + (j - 1.5) * width, vals, width, label=rid)
    axes[0].set_xticks(np.arange(len(stages))); axes[0].set_xticklabels(stages)
    axes[0].set_ylabel("Terminated failures per entered phase (%)")
    axes[0].set_title("Stage failure rate = failures terminated in stage / phase instances")
    axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
    for j, rid in enumerate(order_ids):
        vals = [_pf(next(r["illegal_per_1000_steps"] for r in sr_rows if r["run_id"] == rid and r["stage"] == st)) for st in stages]
        axes[1].bar(np.arange(len(stages)) + (j - 1.5) * width, vals, width, label=rid)
    axes[1].set_xticks(np.arange(len(stages))); axes[1].set_xticklabels(stages)
    axes[1].set_ylabel("Illegal terminations per 1000 decisions")
    axes[1].set_title("Illegal termination rate by stage (denominator = stage actions)")
    axes[1].legend(fontsize=7); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, fig_dir, "fig_stage_risk")

    # 3. load risk
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    # plot combined ALL and each model by loaded/stage
    groups = [("loaded", "loaded_false", "Empty (Pickup)"), ("loaded", "loaded_true", "Loaded (Delivery/Return)"),
              ("stage", "Pickup", "Pickup"), ("stage", "Delivery", "Delivery"), ("stage", "Return", "Return")]
    x = np.arange(len(groups))
    w = 0.2
    for j, rid in enumerate(order_ids):
        vals = []
        for gt, lab, _ in groups:
            row = next(r for r in lr_rows if r["run_id"] == rid and r["group_type"] == gt and r["group_label"] == lab)
            vals.append(_pf(row["illegal_per_1000_steps"]))
        axes[0].bar(x + (j - 1.5) * w, vals, w, label=rid)
    axes[0].set_xticks(x); axes[0].set_xticklabels([g[2] for g in groups], rotation=15)
    axes[0].set_ylabel("Illegal terminations per 1000 decisions")
    axes[0].set_title("Violation risk by load state and stage"); axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
    # decision step shares
    for j, rid in enumerate(order_ids):
        rows = [next(r for r in lr_rows if r["run_id"] == rid and r["group_type"] == "loaded" and r["group_label"] == l)
                for l in ("loaded_false", "loaded_true")]
        vals = [_pf(r["share_of_steps_pct"]) for r in rows]
        axes[1].bar(x[:2] + (j - 1.5) * w, vals, w, label=rid)
    axes[1].set_xticks(x[:2]); axes[1].set_xticklabels(["Empty", "Loaded"])
    axes[1].set_ylabel("Share of decision steps (%)")
    axes[1].set_title("Share of decision steps by load state"); axes[1].legend(fontsize=7); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, fig_dir, "fig_load_risk")

    # 4. progress
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    for rid in run_ids + ["ALL"]:
        sub = sorted([r for r in pr_rows if r["run_id"] == rid], key=lambda r: int(r["k_completed_tasks"]))
        ax.plot([int(r["k_completed_tasks"]) for r in sub], [float(r["pct_reached"]) for r in sub],
                marker="o" if rid != "ALL" else None, ms=2.5, linewidth=2.0 if rid == "ALL" else 1.5,
                linestyle="-" if rid != "ALL" else "--", label=rid)
    ax.set_xlabel("Completed tasks K"); ax.set_ylabel("P(K >= k) (%)")
    ax.set_title("Long-horizon completion survival curve (K=floor(subgoals_done/3))")
    ax.set_xlim(0, 50); ax.set_ylim(-2, 102); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, fig_dir, "fig_progress")

    # 5. spatial figures
    cmap_visit = plt.cm.YlOrRd
    cmap_conf = plt.cm.Reds
    cmap_risk = plt.cm.magma_r
    # visit
    vmax_visit = max(int(spatial[rid]["visit"].max()) for rid in run_ids + ["ALL"])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    for ax, rid in zip(axes, order_ids):
        mat = spatial[rid]["visit"]
        im = ax.imshow(mat, origin="upper", cmap=cmap_visit, vmin=0, vmax=vmax_visit)
        ax.set_title(f"{rid} visits"); ax.set_xlabel("col"); ax.set_ylabel("row")
        ax.set_xticks(range(0, 16, 2)); ax.set_xticklabels(range(1, 17, 2))
        ax.set_yticks(range(0, 16, 2)); ax.set_yticklabels(range(1, 17, 2))
        ax.set_xticks(np.arange(-.5, 16, 1), minor=True); ax.set_yticks(np.arange(-.5, 16, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.3); ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pre-action position count")
    savefig(fig, fig_dir, "fig_spatial_visit")

    # conflicts F3/F4: per model rows, cols F3/F4 (and ALL maybe extra col)
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 13.0), constrained_layout=True)
    vmax_v = max(1, max(int(spatial[rid]["vertex_q"].max()) for rid in run_ids))
    vmax_s = max(1, max(int(spatial[rid]["swap_q"].max()) for rid in run_ids))
    for i, rid in enumerate(run_ids):
        for j, (key, title, vmax) in enumerate((("vertex_q", "F3 vertex conflicts at candidate q", vmax_v),
                                                ("swap_q", "F4 edge-swap flags at candidate q", vmax_s))):
            ax = axes[i, j]
            mat = spatial[rid][key]
            im = ax.imshow(mat, origin="upper", cmap=cmap_conf, vmin=0, vmax=vmax)
            for r in range(16):
                for c in range(16):
                    if mat[r, c] > 0:
                        ax.text(c, r, str(int(mat[r, c])), ha="center", va="center", fontsize=5.5, color="black")
            ax.set_title(f"{rid}: {title}")
            ax.set_xlabel("candidate col"); ax.set_ylabel("candidate row")
            ax.set_xticks(range(0, 16, 2)); ax.set_xticklabels(range(1, 17, 2))
            ax.set_yticks(range(0, 16, 2)); ax.set_yticklabels(range(1, 17, 2))
    fig.colorbar(im, ax=axes, shrink=0.4, label="Terminations")
    savefig(fig, fig_dir, "fig_spatial_conflicts")

    # timeout final positions
    vmax_t = max(1, max(int(spatial[rid]["timeout_final"].max()) for rid in run_ids))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    for ax, rid in zip(axes, order_ids):
        mat = spatial[rid]["timeout_final"]
        im = ax.imshow(mat, origin="upper", cmap="Blues", vmin=0, vmax=vmax_t)
        for r in range(16):
            for c in range(16):
                if mat[r, c] > 0:
                    ax.text(c, r, str(int(mat[r, c])), ha="center", va="center", fontsize=5.5, color="black")
        ax.set_title(f"{rid} timeouts (final pos)"); ax.set_xlabel("col"); ax.set_ylabel("row")
        ax.set_xticks(range(0, 16, 2)); ax.set_xticklabels(range(1, 17, 2))
        ax.set_yticks(range(0, 16, 2)); ax.set_yticklabels(range(1, 17, 2))
    fig.colorbar(im, ax=axes, shrink=0.8, label="F5 timeout terminations")
    savefig(fig, fig_dir, "fig_spatial_timeout")

    # normalized risk
    risk_mats = {}
    for rid in order_ids:
        vis = spatial[rid]["visit"].astype(float)
        ill = spatial[rid]["illegal_from"].astype(float)
        rm = np.full((16, 16), np.nan)
        mask = vis > 0
        rm[mask] = 1000.0 * ill[mask] / vis[mask]
        risk_mats[rid] = rm
    vmax_r = max(1.0, max(float(np.nanmax(risk_mats[rid])) for rid in run_ids))
    cmap = cmap_risk.copy(); cmap.set_bad("#d9d9d9")
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), constrained_layout=True)
    im = None
    for ax, rid in zip(axes, order_ids):
        rm = risk_mats[rid]
        im = ax.imshow(rm, origin="upper", cmap=cmap, vmin=0, vmax=vmax_r)
        vis = spatial[rid]["visit"]
        ill = spatial[rid]["illegal_from"]
        for r in range(16):
            for c in range(16):
                if vis[r, c] > 0 and ill[r, c] > 0:
                    ax.text(c, r, f"{int(ill[r,c])}/{int(vis[r,c])}", ha="center", va="center", fontsize=4.6, color="white" if rm[r, c] > vmax_r * 0.55 else "black")
                if vis[r, c] > 0 and vis[r, c] < 30:
                    ax.plot(c, r, marker=".", ms=1.3, color="#1f77b4")
        ax.set_title(f"{rid} normalized risk (illegal/attempts)")
        ax.set_xlabel("col (pre-action position p)"); ax.set_ylabel("row")
        ax.set_xticks(range(0, 16, 2)); ax.set_xticklabels(range(1, 17, 2))
        ax.set_yticks(range(0, 16, 2)); ax.set_yticklabels(range(1, 17, 2))
    fig.colorbar(im, ax=axes, shrink=0.8, label="Illegal terminations per 1000 attempts")
    savefig(fig, fig_dir, "fig_spatial_risk")

    # paired outcome heatmap + distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    mat = np.zeros((len(run_ids), len(paired_summary.get("all_three_failed_details", [])) or 0))
    # outcome matrix per test seed: S or failure code
    fmap = {r: i for i, r in enumerate(FINE_REASONS)}
    codes = np.full((len(run_ids), 100), np.nan)
    for j, seed in enumerate(range(12023, 12123)):
        for i, rid in enumerate(run_ids):
            row = next((r for r in ep_rows if r["run_id"] == rid and r["test_seed"] == seed), None)
            if row is not None:
                codes[i, j] = fmap[row["fine_reason"]]
    from matplotlib.colors import ListedColormap
    cmap2 = ListedColormap([FINE_COLORS[r] for r in FINE_REASONS])
    im = axes[0].imshow(codes, aspect="auto", cmap=cmap2, vmin=-0.5, vmax=len(FINE_REASONS) - 0.5, interpolation="nearest")
    axes[0].set_yticks(range(len(run_ids))); axes[0].set_yticklabels(run_ids)
    axes[0].set_xlabel("Test seed index (12023..12122)"); axes[0].set_title("Outcome by test seed and model")
    cb = fig.colorbar(im, ax=axes[0], ticks=range(len(FINE_REASONS)))
    cb.ax.set_yticklabels(FINE_REASONS, fontsize=7)
    dist = paired_summary["distribution_of_number_of_models_failing"]
    ks = list(range(0, len(run_ids) + 1))
    vals = [int(dist.get(str(k), 0)) for k in ks]
    axes[1].bar(ks, vals, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"][:len(ks)])
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.5, str(v), ha="center", fontsize=9)
    axes[1].set_xticks(ks); axes[1].set_xlabel("Number of models failing the same test seed")
    axes[1].set_ylabel("Test seeds (n=100)"); axes[1].set_title("Paired failure counts across 3 models")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, fig_dir, "fig_paired_outcomes")


if __name__ == "__main__":
    sys.exit(main())
