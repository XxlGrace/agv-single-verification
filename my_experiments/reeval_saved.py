#!/usr/bin/env python3
"""Re-evaluate a saved checkpoint with the upstream vectorized evaluator and compare to its JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import torch  # noqa: E402
from agent import DRSDQNAgent  # noqa: E402
from env import SingleAGVRMFSEnv  # noqa: E402
from run_bottleneck_suite import evaluate_rl_vectorized_detailed  # noqa: E402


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


def eq_val(a, b, tol=1e-6):
    a, b = norm_len(a), norm_len(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def compare_results(a: dict, b: dict, tol=1e-6) -> dict:
    fa = [[], [], []]
    keys = ("ep_tcrs", "ep_esrs", "ep_lens")
    details = {}
    for k in keys:
        va = [norm_len(x) if k == "ep_lens" else float(x) for x in a[k]]
        vb = [norm_len(x) if k == "ep_lens" else float(x) for x in b[k]]
        mism = []
        max_diff = 0.0
        for i, (x, y) in enumerate(zip(va, vb)):
            if k == "ep_lens":
                ok = (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= tol)
                if x is not None and y is not None:
                    max_diff = max(max_diff, abs(x - y))
            else:
                ok = abs(x - y) <= tol
                max_diff = max(max_diff, abs(x - y))
            if not ok:
                mism.append({"index": i, "a": x, "b": y})
        details[k] = {"n_mismatch": len(mism), "max_abs_diff": max_diff, "mismatches": mism[:20]}
    summary_ok = (eq_val(a.get("tcr"), b.get("tcr"), tol)
                  and eq_val(a.get("esr"), b.get("esr"), tol)
                  and eq_val(a.get("len"), b.get("len"), tol))
    arrays_ok = all(details[k]["n_mismatch"] == 0 for k in keys)
    return {"pass": bool(summary_ok and arrays_ok), "summary_ok": bool(summary_ok),
            "arrays_ok": bool(arrays_ok), "details": details}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    runs = {r["run_id"]: r for r in manifest["runs"]}
    if args.run_id not in runs:
        print(f"[ERROR] run_id not found: {args.run_id}", file=sys.stderr)
        return 2
    entry = runs[args.run_id]
    ckpt = entry["checkpoint"]
    json_path = entry["result_json"]
    ckpt_hash = sha256_file(ckpt)
    if entry.get("checkpoint_sha256") and ckpt_hash != entry["checkpoint_sha256"]:
        print(f"[ERROR] checkpoint hash mismatch: {ckpt_hash} vs {entry['checkpoint_sha256']}", file=sys.stderr)
        return 3
    with open(json_path, "r", encoding="utf-8") as f:
        training_json = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
    agent = DRSDQNAgent(env.H, env.W, device=device)
    # verify state dict keys before/after load
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    expected = set(agent.online_net.state_dict().keys())
    load_info = {"state_dict_keys": len(sd), "missing_keys": sorted(expected - set(sd.keys())),
                 "unexpected_keys": sorted(set(sd.keys()) - expected)}
    agent.load(ckpt)
    agent.online_net.eval()
    with torch.inference_mode():
        b_res = evaluate_rl_vectorized_detailed(
            "Layout-2", agent, list(range(12023, 12123)),
            obstacle_mode="bottleneck_blockage")

    # JSON-safe copy
    def clean(res):
        out = {}
        for k, v in res.items():
            if k == "ep_lens":
                out[k] = [None if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x) for x in v]
            elif isinstance(v, list):
                out[k] = [float(x) for x in v]
            elif isinstance(v, float) and math.isnan(v):
                out[k] = None
            else:
                out[k] = v
        return out

    b_clean = clean(b_res)
    cmp_ab = compare_results(training_json["test"], b_clean, tol=args.tol)
    out = {
        "run_id": args.run_id,
        "train_seed": entry["train_seed"],
        "checkpoint": os.path.basename(ckpt),
        "checkpoint_sha256": ckpt_hash,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "load_info": load_info,
        "reference_eval_B": b_clean,
        "compare_A_training_json_vs_B_reference": cmp_ab,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"run_id": args.run_id,
                      "A_tcr": training_json["test"]["tcr"], "B_tcr": b_clean["tcr"],
                      "A_esr": training_json["test"]["esr"], "B_esr": b_clean["esr"],
                      "A_len": norm_len(training_json["test"].get("len")), "B_len": b_clean.get("len"),
                      "pass": cmp_ab["pass"], "summary_ok": cmp_ab["summary_ok"], "arrays_ok": cmp_ab["arrays_ok"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
