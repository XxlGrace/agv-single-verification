#!/usr/bin/env python3
"""Experiment 8: parity-check evaluation and stream traces for saved checkpoints.

For each requested run:
  A = training JSON test result (ep_tcrs/ep_esrs/ep_lens)
  B = upstream evaluate_rl_vectorized_detailed re-evaluation
  C = traced batch evaluation (same batch order, model mode, seeds, device)
Traces are stored as gzip JSONL, one file per test seed.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import json
import math
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from agent import DRSDQNAgent  # noqa: E402
from env import SingleAGVRMFSEnv  # noqa: E402
from run_bottleneck_suite import evaluate_rl_vectorized_detailed  # noqa: E402
from trace_core import (build_episode_meta, build_episode_summary, build_step_record,  # noqa: E402
                        capture_pre, episode_metrics)

UPSTREAM_COMMIT = "cb07284a5989e0aca40668a485a1ded41098844d"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_len(x):
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return float(x)


def json_clean(res: dict) -> dict:
    out = {}
    for k, v in res.items():
        if k == "ep_lens":
            out[k] = [norm_len(x) for x in v]
        elif isinstance(v, list):
            out[k] = [float(x) for x in v]
        elif isinstance(v, float) and math.isnan(v):
            out[k] = None
        else:
            out[k] = v
    return out


def compare_arrays(a: dict, b: dict, tol: float = 1e-6) -> dict:
    details = {}
    all_ok = True
    for k in ("ep_tcrs", "ep_esrs", "ep_lens"):
        va = a.get(k, [])
        vb = b.get(k, [])
        mism = []
        max_abs = 0.0
        n = min(len(va), len(vb))
        for i in range(n):
            x = norm_len(va[i]) if k == "ep_lens" else float(va[i])
            y = norm_len(vb[i]) if k == "ep_lens" else float(vb[i])
            if k == "ep_lens":
                ok = (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= tol)
                if x is not None and y is not None:
                    max_abs = max(max_abs, abs(x - y))
            else:
                ok = abs(x - y) <= tol
                max_abs = max(max_abs, abs(x - y))
            if not ok:
                mism.append({"index": i, "a": x, "b": y})
        if len(va) != 100 or len(vb) != 100:
            all_ok = False
        if mism:
            all_ok = False
        details[k] = {"n_mismatch": len(mism), "max_abs_diff": max_abs, "mismatches": mism[:10]}
    summary_ok = (abs(float(a["tcr"]) - float(b["tcr"])) <= tol
                  and abs(float(a["esr"]) - float(b["esr"])) <= tol
                  and ((norm_len(a.get("len")) is None and norm_len(b.get("len")) is None) or
                       (norm_len(a.get("len")) is not None and norm_len(b.get("len")) is not None and
                        abs(norm_len(a["len"]) - norm_len(b["len"])) <= tol)))
    return {"pass": bool(all_ok and summary_ok), "arrays_ok": bool(all_ok), "summary_ok": bool(summary_ok), "details": details}


def traced_eval(agent, run_id, train_seed, seeds, out_dir, ckpt_sha, commit):
    os.makedirs(out_dir, exist_ok=True)
    envs = [SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage") for _ in seeds]
    obs_list = [e.reset(seed=s) for e, s in zip(envs, seeds)]
    writers = []
    files = []
    for e, s in zip(envs, seeds):
        path = os.path.join(out_dir, f"test_{s}.jsonl.gz")
        w = gzip.open(path, "wt", encoding="utf-8", compresslevel=4)
        meta = build_episode_meta(e, run_id, train_seed, s, ckpt_sha, commit)
        w.write(json.dumps(meta, separators=(",", ":")) + "\n")
        writers.append(w)
        files.append(path)
    active = list(range(len(envs)))
    total_steps = 0
    t0 = time.perf_counter()
    while active:
        obs_batch = np.stack([obs_list[i] for i in active], axis=0)
        acts = agent.select_actions_batch(obs_batch, eps=0.0)
        next_active = []
        for idx, act in zip(active, acts):
            e = envs[idx]
            pre = capture_pre(e)
            nobs, r, done, info = e.step(int(act))
            rec = build_step_record(e, int(act), pre, e.obs_tuple, r, done, info)
            writers[idx].write(json.dumps(rec, separators=(",", ":")) + "\n")
            obs_list[idx] = nobs
            total_steps += 1
            if done:
                summ = build_episode_summary(rec, e)
                writers[idx].write(json.dumps(summ, separators=(",", ":")) + "\n")
                writers[idx].close()
            else:
                next_active.append(idx)
        active = next_active
    # safety close (should already be closed)
    for w in writers:
        try:
            if not w.closed:
                w.close()
        except Exception:
            pass
    tcrs = [100.0 * e.subgoals_done / (3 * e.N_task) for e in envs]
    esrs = [100.0 if e.subgoals_done == 3 * e.N_task else 0.0 for e in envs]
    lens = [float(e.episode_steps) / e.N_task if e.subgoals_done == 3 * e.N_task else None for e in envs]
    valid_lens = [x for x in lens if x is not None]
    res = {
        "tcr": float(np.mean(tcrs)),
        "esr": float(np.mean(esrs)),
        "len": float(np.mean(valid_lens)) if valid_lens else float("nan"),
        "ep_tcrs": tcrs,
        "ep_esrs": esrs,
        "ep_lens": lens,
    }
    n_success = int(sum(1 for x in esrs if x == 100.0))
    stats = {"run_id": run_id, "n_episodes": len(seeds), "total_steps": total_steps,
             "n_success": n_success, "wall_s": round(time.perf_counter() - t0, 2),
             "seeds": [int(s) for s in seeds],
             "trace_files": [os.path.basename(f) for f in files]}
    return json_clean(res), stats


def rebuild_merged_parity(out_root: str):
    rows = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d, "parity.csv")
        if os.path.isdir(os.path.join(out_root, d)) and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows.append(r)
    if rows:
        with open(os.path.join(out_root, "eval_parity.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run-ids", nargs="+", required=True)
    ap.add_argument("--test-start", type=int, default=12023)
    ap.add_argument("--test-end", type=int, default=12122)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-reference", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Explicitly allow replacing an existing run trace dir")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    runs = {r["run_id"]: r for r in manifest["runs"]}
    seeds = list(range(args.test_start, args.test_end + 1))
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device={device} seeds={seeds[0]}..{seeds[-1]} n={len(seeds)}", flush=True)

    for run_id in args.run_ids:
        if run_id not in runs:
            print(f"[ERROR] run_id not in manifest: {run_id}", file=sys.stderr)
            return 2
        entry = runs[run_id]
        run_out = os.path.join(args.out, run_id)
        if os.path.exists(run_out) and os.listdir(run_out) and not args.overwrite:
            print(f"[ERROR] trace output already exists for {run_id}: {run_out}. "
                  f"Refusing to overwrite (use --overwrite only when intentional).", file=sys.stderr)
            return 2
        os.makedirs(run_out, exist_ok=True)
        ckpt = entry["checkpoint"]
        ckpt_sha = sha256_file(ckpt)
        if entry.get("checkpoint_sha256") and ckpt_sha != entry["checkpoint_sha256"]:
            print(f"[ERROR] checkpoint sha mismatch for {run_id}", file=sys.stderr)
            return 3
        with open(entry["result_json"], "r", encoding="utf-8") as f:
            train_json = json.load(f)
        a_res = train_json["test"]

        # Load model; verify state dict strictness
        env0 = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        agent = DRSDQNAgent(env0.H, env0.W, device=device)
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        expected = set(agent.online_net.state_dict().keys())
        load_info = {"n_keys": len(sd), "missing_keys": sorted(expected - set(sd.keys())),
                     "unexpected_keys": sorted(set(sd.keys()) - expected)}
        agent.load(ckpt)
        agent.online_net.eval()
        agent.target_net.eval()

        # B: upstream reference evaluator
        t0 = time.perf_counter()
        with torch.inference_mode():
            b_raw = evaluate_rl_vectorized_detailed("Layout-2", agent, seeds,
                                                    obstacle_mode="bottleneck_blockage")
        b_res = json_clean(b_raw)
        b_wall = round(time.perf_counter() - t0, 2)
        with open(os.path.join(run_out, "reference_eval.json"), "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "result": b_res, "wall_s": b_wall, "load_info": load_info,
                       "checkpoint_sha256": ckpt_sha}, f, indent=2)
        print(f"[eval] {run_id}: reference B done in {b_wall}s tcr={b_res['tcr']:.6f} esr={b_res['esr']:.6f}", flush=True)

        # C: traced evaluator
        c_res, c_stats = traced_eval(agent, run_id, entry["train_seed"], seeds, run_out, ckpt_sha, UPSTREAM_COMMIT)
        with open(os.path.join(run_out, "traced_eval.json"), "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "result": c_res, "stats": c_stats,
                       "checkpoint_sha256": ckpt_sha}, f, indent=2)
        print(f"[eval] {run_id}: traced C done: steps={c_stats['total_steps']} wall={c_stats['wall_s']}s "
              f"tcr={c_res['tcr']:.6f} esr={c_res['esr']:.6f}", flush=True)

        cmp_ab = compare_arrays(a_res, b_res, args.tol) if args.compare_reference else None
        cmp_cb = compare_arrays(c_res, b_res, args.tol)
        # also compare C result summary to A
        cmp_ac = compare_arrays(a_res, c_res, args.tol) if args.compare_reference else None
        rows = []
        for i, s in enumerate(seeds):
            a_len = norm_len(a_res["ep_lens"][i]); b_len = norm_len(b_res["ep_lens"][i]); c_len = norm_len(c_res["ep_lens"][i])
            row = {
                "run_id": run_id, "train_seed": entry["train_seed"], "test_seed": s,
                "a_tcr": float(a_res["ep_tcrs"][i]), "b_tcr": float(b_res["ep_tcrs"][i]), "c_tcr": float(c_res["ep_tcrs"][i]),
                "a_esr": float(a_res["ep_esrs"][i]), "b_esr": float(b_res["ep_esrs"][i]), "c_esr": float(c_res["ep_esrs"][i]),
                "a_len": a_len, "b_len": b_len, "c_len": c_len,
                "diff_ab_tcr": float(a_res["ep_tcrs"][i]) - float(b_res["ep_tcrs"][i]),
                "diff_ab_esr": float(a_res["ep_esrs"][i]) - float(b_res["ep_esrs"][i]),
                "diff_ab_len": None if (a_len is None or b_len is None) else a_len - b_len,
                "diff_cb_tcr": float(c_res["ep_tcrs"][i]) - float(b_res["ep_tcrs"][i]),
                "diff_cb_esr": float(c_res["ep_esrs"][i]) - float(b_res["ep_esrs"][i]),
                "diff_cb_len": None if (c_len is None or b_len is None) else c_len - b_len,
                "pass_ab": bool(abs(float(a_res["ep_tcrs"][i]) - float(b_res["ep_tcrs"][i])) <= args.tol
                                 and abs(float(a_res["ep_esrs"][i]) - float(b_res["ep_esrs"][i])) <= args.tol
                                 and ((a_len is None and b_len is None) or (a_len is not None and b_len is not None and abs(a_len - b_len) <= args.tol))),
                "pass_cb": bool(abs(float(c_res["ep_tcrs"][i]) - float(b_res["ep_tcrs"][i])) <= args.tol
                                 and abs(float(c_res["ep_esrs"][i]) - float(b_res["ep_esrs"][i])) <= args.tol
                                 and ((c_len is None and b_len is None) or (c_len is not None and b_len is not None and abs(c_len - b_len) <= args.tol))),
                "success_a": bool(float(a_res["ep_esrs"][i]) == 100.0),
                "success_b": bool(float(b_res["ep_esrs"][i]) == 100.0),
                "success_c": bool(float(c_res["ep_esrs"][i]) == 100.0),
            }
            rows.append(row)
        with open(os.path.join(run_out, "parity.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        parity = {
            "run_id": run_id,
            "checkpoint_sha256": ckpt_sha,
            "load_info": load_info,
            "compare_A_json_vs_B_reference": cmp_ab,
            "compare_B_reference_vs_C_traced": cmp_cb,
            "compare_A_json_vs_C_traced": cmp_ac,
            "n_episodes": len(seeds),
            "n_pass_AB": int(sum(1 for r in rows if r["pass_ab"])),
            "n_pass_CB": int(sum(1 for r in rows if r["pass_cb"])),
            "totals": {
                "A": {"tcr": float(a_res["tcr"]), "esr": float(a_res["esr"]), "len": norm_len(a_res.get("len"))},
                "B": {"tcr": float(b_res["tcr"]), "esr": float(b_res["esr"]), "len": norm_len(b_res.get("len"))},
                "C": {"tcr": float(c_res["tcr"]), "esr": float(c_res["esr"]), "len": norm_len(c_res.get("len"))},
            },
            "stats_C": c_stats,
        }
        with open(os.path.join(run_out, "parity_summary.json"), "w", encoding="utf-8") as f:
            json.dump(parity, f, indent=2, ensure_ascii=False)
        rebuild_merged_parity(args.out)
        print(f"[eval] {run_id}: parity A-B pass={parity['n_pass_AB']}/100 pass={None if cmp_ab is None else cmp_ab['pass']} | "
              f"B-C pass={parity['n_pass_CB']}/100 pass={cmp_cb['pass']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
