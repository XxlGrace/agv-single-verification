#!/usr/bin/env python3
"""Register and protect an already-finished training output (Exp 5, seed 2023).

The original files stay untouched. Copies are placed in <root>/<run_id>/ and made
read-only; hashes are verified; a run_meta.json and runs.json entry are written.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default="drs_dqn_decoupled")
    ap.add_argument("--source-json", required=True)
    ap.add_argument("--source-ckpt", required=True)
    ap.add_argument("--source-log", default=None)
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    run_dir = os.path.abspath(os.path.join(args.root, args.run_id))
    if os.path.exists(run_dir):
        print(f"[ERROR] run directory already exists: {run_dir}. Refusing to overwrite.", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)

    dst_json = os.path.join(run_dir, "results", os.path.basename(args.source_json))
    dst_ckpt = os.path.join(run_dir, "checkpoints", os.path.basename(args.source_ckpt))
    src_json_hash = sha256_file(args.source_json)
    src_ckpt_hash = sha256_file(args.source_ckpt)
    shutil.copy2(args.source_json, dst_json)
    shutil.copy2(args.source_ckpt, dst_ckpt)
    os.chmod(dst_json, 0o444)
    os.chmod(dst_ckpt, 0o444)
    assert sha256_file(dst_json) == src_json_hash
    assert sha256_file(dst_ckpt) == src_ckpt_hash

    stdout_log = os.path.join(run_dir, "logs", "stdout.log")
    if args.source_log and os.path.exists(args.source_log):
        shutil.copy2(args.source_log, stdout_log)
        os.chmod(stdout_log, 0o444)
        stderr_log = os.path.join(run_dir, "logs", "stderr.log")
        open(stderr_log, "w").close()
    else:
        stdout_log = None
        stderr_log = None

    with open(dst_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    test = data.get("test", {})
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    entry = {
        "run_id": args.run_id,
        "train_seed": args.seed,
        "config_key": args.config,
        "source": "exp05_existing",
        "status": "completed",
        "exit_code": 0,
        "registered_at": now,
        "started_at": None,
        "ended_at": None,
        "wall_s_reported_in_json": data.get("train_wall_s"),
        "run_dir": run_dir,
        "result_json": dst_json,
        "checkpoint": dst_ckpt,
        "stdout_log": stdout_log,
        "stderr_log": stderr_log,
        "train_log": stdout_log,
        "result_sha256": src_json_hash,
        "checkpoint_sha256": src_ckpt_hash,
        "source_result_path": os.path.abspath(args.source_json),
        "source_checkpoint_path": os.path.abspath(args.source_ckpt),
        "source_log_path": os.path.abspath(args.source_log) if args.source_log else None,
        "budget_steps": data.get("budget_steps"),
        "num_updates": data.get("num_updates"),
        "test_summary": {"tcr": test.get("tcr"), "esr": test.get("esr"), "len": test.get("len")},
        "checks": {"json_exists": True, "ckpt_exists": True, "hash_match_source": True},
        "note": "Copied read-only from Exp 5 first run; original files untouched.",
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False)

    index_path = os.path.abspath(os.path.join(args.root, "runs.json"))
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
    else:
        idx = {"runs": []}
    idx.setdefault("runs", [])
    idx["runs"] = [r for r in idx["runs"] if r.get("run_id") != args.run_id]
    idx["runs"].append(entry)
    order = {"s2023_main": 0, "s2024_main": 1, "s2025_main": 2, "s2023_repeat1": 3}
    idx["runs"].sort(key=lambda r: order.get(r.get("run_id"), 99))
    upstream_exp = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "DRS-DQN", "experiments", "results_bottleneck"))
    idx.setdefault("author_json_dir", upstream_exp)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2, ensure_ascii=False)
    print(f"[REGISTERED] {args.run_id}: json_sha256={src_json_hash} ckpt_sha256={src_ckpt_hash}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
