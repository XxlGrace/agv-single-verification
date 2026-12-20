#!/usr/bin/env python3
"""Run one official DRS-DQN training+evaluation job in an isolated directory.

Each invocation is a fresh Python process. Module-level RES_DIR / CKPT_DIR of the
upstream runner are redirected to <root>/<run_id>/ before training starts.
The upstream training logic itself is not modified.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import glob
import hashlib
import json
import os
import platform
import sys
import time
import traceback

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class Tee:
    def __init__(self, stream, file_obj):
        self.stream = stream
        self.file_obj = file_obj

    def write(self, data):
        self.stream.write(data)
        self.file_obj.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.file_obj.flush()

    def isatty(self):
        return False


def load_runs_index(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"runs": []}
    data.setdefault("runs", [])
    return data


def upsert_run(index_path: str, entry: dict) -> None:
    data = load_runs_index(index_path)
    data["runs"] = [r for r in data["runs"] if r.get("run_id") != entry["run_id"]]
    data["runs"].append(entry)
    order = {"s2023_main": 0, "s2024_main": 1, "s2025_main": 2, "s2023_repeat1": 3}
    data["runs"].sort(key=lambda r: order.get(r.get("run_id"), 99))
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    tmp = index_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, index_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--root", required=True, help="Directory that stores isolated run folders")
    ap.add_argument("--config", default="drs_dqn_decoupled")
    ap.add_argument("--reuse-verified", action="store_true",
                    help="If run dir already exists and is verified complete, reuse it without retraining")
    args = ap.parse_args()

    run_dir = os.path.abspath(os.path.join(args.root, args.run_id))
    results_dir = os.path.join(run_dir, "results")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    logs_dir = os.path.join(run_dir, "logs")
    meta_path = os.path.join(run_dir, "run_meta.json")
    index_path = os.path.abspath(os.path.join(args.root, "runs.json"))

    if os.path.exists(run_dir):
        verified = False
        if args.reuse_verified and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            ok = (old.get("status") == "completed" and old.get("result_json")
                  and old.get("checkpoint")
                  and os.path.exists(old["result_json"]) and os.path.exists(old["checkpoint"])
                  and sha256_file(old["result_json"]) == old.get("result_sha256")
                  and sha256_file(old["checkpoint"]) == old.get("checkpoint_sha256"))
            if ok:
                print(f"[REUSE-VERIFIED] {args.run_id} already complete; no training performed.")
                verified = True
        if not verified:
            print(f"[ERROR] run directory already exists: {run_dir}. "
                  f"Refusing to overwrite. Use a new run_id or --reuse-verified.", file=sys.stderr)
            return 2
        return 0

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    import torch  # imported after logging setup below for version capture

    # Import upstream module AFTER redirect dirs are known; import has side effects
    # of creating my_experiments/results_bottleneck and checkpoints_bottleneck if absent.
    import run_bottleneck_suite as exp

    default_res = os.path.join(SCRIPT_DIR, "results_bottleneck")
    default_ckpt = os.path.join(SCRIPT_DIR, "checkpoints_bottleneck")
    side_effect = {
        "default_results_dir": default_res,
        "default_checkpoints_dir": default_ckpt,
        "default_results_dir_empty": (not os.path.isdir(default_res)) or len(os.listdir(default_res)) == 0,
        "default_checkpoints_dir_empty": (not os.path.isdir(default_ckpt)) or len(os.listdir(default_ckpt)) == 0,
    }
    exp.RES_DIR = results_dir
    exp.CKPT_DIR = ckpt_dir

    started = now_iso()
    t0 = time.perf_counter()
    status = "failed"
    err_trace = None
    exit_code = 1
    stdout_path = os.path.join(logs_dir, "stdout.log")
    stderr_path = os.path.join(logs_dir, "stderr.log")

    with open(stdout_path, "w", encoding="utf-8") as out_f, open(stderr_path, "w", encoding="utf-8") as err_f:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(old_out, out_f), Tee(old_err, err_f)
        try:
            print("=" * 60)
            print(f"DRS-DQN isolated training: run_id={args.run_id} seed={args.seed} config={args.config}")
            print(f"started_at={started}")
            print(f"RES_DIR={exp.RES_DIR}")
            print(f"CKPT_DIR={exp.CKPT_DIR}")
            print("=" * 60, flush=True)
            result = exp.train_and_eval_one(args.config, args.seed)
            status = "completed"
            exit_code = 0
        except Exception:
            err_trace = traceback.format_exc()
            print(err_trace, file=sys.stderr, flush=True)
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            sys.stdout, sys.stderr = old_out, old_err

    ended = now_iso()
    wall_s = round(time.perf_counter() - t0, 2)

    # Locate outputs (only one config/seed per isolated run directory)
    json_files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    ckpt_files = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    result_json = json_files[0] if len(json_files) == 1 else None
    checkpoint = ckpt_files[0] if len(ckpt_files) == 1 else None

    checks = {"json_exists": result_json is not None, "ckpt_exists": checkpoint is not None}
    test_summary = {}
    budget_steps = None
    num_updates = None
    if result_json and checkpoint and status == "completed":
        with open(result_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        budget_steps = data.get("budget_steps")
        num_updates = data.get("num_updates")
        test_summary = data.get("test", {})
        checks.update({
            "seed_matches": data.get("seed") == args.seed,
            "config_matches": data.get("config_key") == args.config,
            "budget_240000": budget_steps == 240000,
            "num_updates_positive": isinstance(num_updates, int) and num_updates > 0,
            "episode_arrays_100": all(len(test_summary.get(k, [])) == 100 for k in ("ep_tcrs", "ep_esrs", "ep_lens")),
        })
        if not all(checks.values()):
            status = "failed_checks"

    entry = {
        "run_id": args.run_id,
        "train_seed": args.seed,
        "config_key": args.config,
        "source": "trained_new",
        "status": status,
        "exit_code": exit_code,
        "started_at": started,
        "ended_at": ended,
        "wall_s": wall_s,
        "run_dir": run_dir,
        "result_json": result_json,
        "checkpoint": checkpoint,
        "stdout_log": stdout_path,
        "stderr_log": stderr_path,
        "train_log": stdout_path,
        "result_sha256": sha256_file(result_json) if result_json else None,
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
        "budget_steps": budget_steps,
        "num_updates": num_updates,
        "test_summary": {
            "tcr": test_summary.get("tcr"),
            "esr": test_summary.get("esr"),
            "len": test_summary.get("len"),
        },
        "checks": checks,
        "error_traceback": err_trace,
        "import_side_effect": side_effect,
        "env": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "torch_version_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "command": [sys.executable, os.path.abspath(__file__), "--seed", str(args.seed),
                    "--run-id", args.run_id, "--root", os.path.abspath(args.root),
                    "--config", args.config],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False)

    upsert_run(index_path, entry)
    # Keep author data directory reference in the index
    idx = load_runs_index(index_path)
    upstream_exp = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "DRS-DQN", "experiments", "results_bottleneck"))
    idx["author_json_dir"] = idx.get("author_json_dir") or upstream_exp
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2, ensure_ascii=False)
    print(f"[{args.run_id}] status={status} exit_code={exit_code} wall_s={wall_s} "
          f"json={result_json} ckpt={checkpoint}", flush=True)
    return exit_code if status == "completed" else (exit_code or 1)


if __name__ == "__main__":
    sys.exit(main())
