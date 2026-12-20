#!/usr/bin/env python3
"""Summarize Experiment 6: three-seed reproduction + independent 2023 repeat."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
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


def recompute_from_arrays(test):
    tcrs = [float(x) for x in test["ep_tcrs"]]
    esrs = [float(x) for x in test["ep_esrs"]]
    lens_raw = test["ep_lens"]
    lens = [norm_len(x) for x in lens_raw]
    success_idx = [i for i, x in enumerate(esrs) if x == 100.0]
    len_success = [lens[i] for i in success_idx]
    return {
        "tcr": float(np.mean(tcrs)),
        "esr": float(np.mean(esrs)),
        "len": float(np.mean(len_success)) if len_success else None,
        "n_success": len(success_idx),
        "n_valid_len": len(len_success),
        "len_none_indices": [i for i, x in enumerate(lens) if x is None],
        "len_nonnull_indices": [i for i, x in enumerate(lens) if x is not None],
    }


def validate_run(entry):
    path = entry["result_json"]
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    test = d.get("test", {})
    rec = recompute_from_arrays(test)
    curve = d.get("curve", [])
    curve_steps = [c["step"] for c in curve]
    finite = True
    ranges_ok = True
    for c in curve:
        for k in ("tcr", "esr"):
            if k in c and c[k] is not None:
                finite &= math.isfinite(float(c[k]))
                ranges_ok &= (0.0 <= float(c[k]) <= 100.0)
    for k in ("ep_tcrs", "ep_esrs"):
        for x in test.get(k, []):
            finite &= math.isfinite(float(x))
            ranges_ok &= (0.0 <= float(x) <= 100.0)
    for x in test.get("ep_lens", []):
        if x is not None:
            finite &= math.isfinite(float(x)) and float(x) >= 0
    success_mask = [x == 100.0 for x in test.get("ep_esrs", [])]
    len_mask = [norm_len(x) is not None for x in test.get("ep_lens", [])]
    summary_match = {
        "tcr": abs(rec["tcr"] - float(test.get("tcr"))) <= 1e-9,
        "esr": abs(rec["esr"] - float(test.get("esr"))) <= 1e-9,
        "len": (rec["len"] is None and norm_len(test.get("len")) is None) or
               (rec["len"] is not None and norm_len(test.get("len")) is not None and abs(rec["len"] - norm_len(test.get("len"))) <= 1e-9),
    }
    expected_steps = [0] + list(range(24000, 240001, 24000))
    checks = {
        "seed_matches": d.get("seed") == entry["train_seed"],
        "config_matches": d.get("config_key") == entry["config_key"],
        "layout_Layout-2": d.get("layout") == "Layout-2",
        "obstacle_mode_matches": d.get("obstacle_mode") == "bottleneck_blockage",
        "budget_steps_240000": d.get("budget_steps") == 240000,
        "num_updates_expected_29876": d.get("num_updates") == 29876,
        "omega_2": abs(float(d.get("omega", -1)) - 2.0) < 1e-12,
        "use_per_true": d.get("use_per") is True,
        "curve_steps_exact": curve_steps == expected_steps,
        "test_arrays_len_100": all(len(test.get(k, [])) == 100 for k in ("ep_tcrs", "ep_esrs", "ep_lens")),
        "success_mask_matches_len_nonnull": success_mask == len_mask,
        "finite_values": bool(finite),
        "percentage_range_0_100": bool(ranges_ok),
        "recomputed_tcr_matches": summary_match["tcr"],
        "recomputed_esr_matches": summary_match["esr"],
        "recomputed_len_matches": summary_match["len"],
    }
    rec["checks"] = checks
    rec["all_checks_pass"] = all(checks.values())
    rec["curve"] = curve
    rec["data"] = d
    return rec


def best_step_from_curve(curve):
    best_score = (-1.0, -1.0, -1e9)
    best_step = None
    for c in curve:
        if c["step"] == 0:
            continue
        ln = c.get("len")
        lv = float(ln) if ln is not None else 1e6
        sc = (float(c["tcr"]), float(c["esr"]), -lv)
        if sc >= best_score:
            best_score = sc
            best_step = c["step"]
    return best_step


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--author-dir", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    runs = {r["run_id"]: r for r in manifest["runs"]}
    main_ids = ["s2023_main", "s2024_main", "s2025_main"]
    repeat_id = "s2023_repeat1"
    author_dir = args.author_dir or manifest.get("author_json_dir")
    if not author_dir or not os.path.isdir(author_dir):
        # fallback relative to this repo on server
        cand = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "DRS-DQN", "experiments", "results_bottleneck"))
        if os.path.isdir(cand):
            author_dir = cand

    analysis = {}
    for rid in main_ids + [repeat_id]:
        if rid not in runs:
            print(f"[WARN] missing run in manifest: {rid}", flush=True)
            continue
        entry = runs[rid]
        if not os.path.exists(entry["result_json"]):
            print(f"[WARN] missing result_json for {rid}: {entry['result_json']}", flush=True)
            continue
        rec = validate_run(entry)
        rec["entry"] = entry
        analysis[rid] = rec

    main_recs = [analysis[r] for r in main_ids if r in analysis]
    if len(main_recs) != 3:
        print(f"[ERROR] need 3 main runs, found {len(main_recs)}", file=sys.stderr)
        return 2

    def stats(vals):
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            return None, None
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        return mean, sd

    tcr_mean, tcr_sd = stats([r["tcr"] for r in main_recs])
    esr_mean, esr_sd = stats([r["esr"] for r in main_recs])
    len_mean, len_sd = stats([r["len"] for r in main_recs])
    len_valid_seeds = sum(1 for r in main_recs if r["len"] is not None)
    n_success_total = sum(r["n_success"] for r in main_recs)

    # reproduction_summary.csv
    rows = []
    for i, rid in enumerate(main_ids):
        r = analysis[rid]
        e = r["entry"]
        rows.append({
            "row_type": "seed", "seed": e["train_seed"], "run_id": rid,
            "tcr_pct": round(r["tcr"], 6), "esr_pct": round(r["esr"], 6),
            "len_mean": None if r["len"] is None else round(r["len"], 6),
            "len_valid_seeds": 1 if r["len"] is not None else 0,
            "n_success": r["n_success"], "n_episodes": 100,
            "num_updates": r["data"].get("num_updates"), "budget_steps": r["data"].get("budget_steps"),
            "train_wall_s": r["data"].get("train_wall_s"),
            "result_sha256": e.get("result_sha256") or sha256_file(e["result_json"]),
            "all_checks_pass": r["all_checks_pass"],
        })
    rows.append({
        "row_type": "main_mean", "seed": None, "run_id": "MAIN_3SEEDS_MEAN",
        "tcr_pct": round(tcr_mean, 6), "esr_pct": round(esr_mean, 6),
        "len_mean": None if len_mean is None else round(len_mean, 6),
        "len_valid_seeds": len_valid_seeds,
        "n_success": n_success_total, "n_episodes": 300,
        "num_updates": None, "budget_steps": None, "train_wall_s": None, "result_sha256": None,
        "all_checks_pass": True,
    })
    rows.append({
        "row_type": "main_sd", "seed": None, "run_id": "MAIN_3SEEDS_SD_DDOF1",
        "tcr_pct": None if tcr_sd is None else round(tcr_sd, 6),
        "esr_pct": None if esr_sd is None else round(esr_sd, 6),
        "len_mean": None if len_sd is None else round(len_sd, 6),
        "len_valid_seeds": len_valid_seeds,
        "n_success": None, "n_episodes": None, "num_updates": None, "budget_steps": None,
        "train_wall_s": None, "result_sha256": None, "all_checks_pass": True,
    })
    fields = ["row_type", "seed", "run_id", "tcr_pct", "esr_pct", "len_mean", "len_valid_seeds",
              "n_success", "n_episodes", "num_updates", "budget_steps", "train_wall_s",
              "result_sha256", "all_checks_pass"]
    with open(os.path.join(args.out, "reproduction_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    # author_vs_local.csv
    author_rows = []
    author_recs = {}
    for seed in (2023, 2024, 2025):
        rid = f"s{seed}_main"
        if rid not in analysis or not author_dir:
            continue
        apath = os.path.join(author_dir, f"BN240k_Layout-2_drs_dqn_decoupled_s{seed}.json")
        if not os.path.exists(apath):
            print(f"[WARN] author json missing: {apath}", flush=True)
            continue
        with open(apath, "r", encoding="utf-8") as f:
            a = json.load(f)
        at = a["test"]
        author_recs[seed] = a
        r = analysis[rid]
        l_len = r["len"]
        a_len = norm_len(at.get("len"))
        author_rows.append({
            "train_seed": seed, "local_run_id": rid,
            "local_tcr_pct": round(r["tcr"], 6), "author_tcr_pct": round(float(at["tcr"]), 6),
            "delta_tcr_pp": round(r["tcr"] - float(at["tcr"]), 6),
            "local_esr_pct": round(r["esr"], 6), "author_esr_pct": round(float(at["esr"]), 6),
            "delta_esr_pp": round(r["esr"] - float(at["esr"]), 6),
            "local_len": None if l_len is None else round(l_len, 6),
            "author_len": None if a_len is None else round(a_len, 6),
            "delta_len": None if (l_len is None or a_len is None) else round(l_len - a_len, 6),
            "local_n_success": r["n_success"],
            "author_n_success": sum(1 for x in at["ep_esrs"] if x == 100.0),
            "local_num_updates": r["data"].get("num_updates"),
            "author_num_updates": a.get("num_updates"),
            "local_wall_s": r["data"].get("train_wall_s"),
            "author_file": f"experiments/results_bottleneck/BN240k_Layout-2_drs_dqn_decoupled_s{seed}.json",
        })
    if author_rows:
        with open(os.path.join(args.out, "author_vs_local.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(author_rows[0].keys()))
            w.writeheader(); w.writerows(author_rows)

    # repeat_2023.csv + json
    repeat_rows = []
    repeat_detail = {}
    if "s2023_main" in analysis and "s2023_repeat1" in analysis:
        m = analysis["s2023_main"]; rp = analysis["s2023_repeat1"]
        em = m["entry"]; er = rp["entry"]
        repeat_rows.append({"section": "summary", "key": "tcr_pct", "main": m["tcr"], "repeat": rp["tcr"],
                            "diff": rp["tcr"] - m["tcr"], "equal": abs(rp["tcr"] - m["tcr"]) <= 1e-6})
        repeat_rows.append({"section": "summary", "key": "esr_pct", "main": m["esr"], "repeat": rp["esr"],
                            "diff": rp["esr"] - m["esr"], "equal": abs(rp["esr"] - m["esr"]) <= 1e-6})
        repeat_rows.append({"section": "summary", "key": "len", "main": m["len"], "repeat": rp["len"],
                            "diff": None if (m["len"] is None or rp["len"] is None) else rp["len"] - m["len"],
                            "equal": (m["len"] is None and rp["len"] is None) or (m["len"] is not None and rp["len"] is not None and abs(rp["len"] - m["len"]) <= 1e-6)})
        repeat_rows.append({"section": "summary", "key": "num_updates", "main": m["data"].get("num_updates"),
                            "repeat": rp["data"].get("num_updates"),
                            "diff": (rp["data"].get("num_updates") or 0) - (m["data"].get("num_updates") or 0),
                            "equal": rp["data"].get("num_updates") == m["data"].get("num_updates")})
        # curve comparison
        cm = {c["step"]: c for c in m["curve"]}; cr = {c["step"]: c for c in rp["curve"]}
        common_steps = sorted(set(cm) & set(cr))
        first_div = None
        max_abs_tcr = 0.0; max_abs_esr = 0.0
        for st in common_steps:
            dt = abs(float(cm[st]["tcr"]) - float(cr[st]["tcr"]))
            de = abs(float(cm[st]["esr"]) - float(cr[st]["esr"]))
            max_abs_tcr = max(max_abs_tcr, dt); max_abs_esr = max(max_abs_esr, de)
            same = dt <= 1e-9 and de <= 1e-9
            lm = norm_len(cm[st].get("len")); lr = norm_len(cr[st].get("len"))
            same_len = (lm is None and lr is None) or (lm is not None and lr is not None and abs(lm - lr) <= 1e-9)
            repeat_rows.append({"section": "val_curve", "key": f"step_{st}", "main": f"{cm[st]['tcr']:.6f}/{cm[st]['esr']:.6f}",
                                "repeat": f"{cr[st]['tcr']:.6f}/{cr[st]['esr']:.6f}",
                                "diff": f"{dt:.6f}/{de:.6f}", "equal": bool(same and same_len)})
            if not (same and same_len) and first_div is None:
                first_div = st
        # per-episode arrays
        ma = m["data"]["test"]; ra = rp["data"]["test"]
        perm = [i for i in range(100) if (norm_len(ma["ep_tcrs"][i]) != norm_len(ra["ep_tcrs"][i])
                                           or norm_len(ma["ep_esrs"][i]) != norm_len(ra["ep_esrs"][i])
                                           or norm_len(ma["ep_lens"][i]) != norm_len(ra["ep_lens"][i]))]
        max_ep_tcr = max(abs(float(x) - float(y)) for x, y in zip(ma["ep_tcrs"], ra["ep_tcrs"]))
        max_ep_len = 0.0
        for x, y in zip(ma["ep_lens"], ra["ep_lens"]):
            if norm_len(x) is not None and norm_len(y) is not None:
                max_ep_len = max(max_ep_len, abs(norm_len(x) - norm_len(y)))
        success_set_same = ([i for i, x in enumerate(ma["ep_esrs"]) if x == 100.0]
                            == [i for i, x in enumerate(ra["ep_esrs"]) if x == 100.0])
        # checkpoint comparison
        ckpt_m = em["checkpoint"]; ckpt_r = er["checkpoint"]
        hm = sha256_file(ckpt_m); hr = sha256_file(ckpt_r)
        ckpt_cmp = {"hash_main": hm, "hash_repeat": hr, "binary_identical": hm == hr}
        try:
            import torch
            sd_m = torch.load(ckpt_m, map_location="cpu", weights_only=True)
            sd_r = torch.load(ckpt_r, map_location="cpu", weights_only=True)
            keys_m = set(sd_m.keys()); keys_r = set(sd_r.keys())
            max_abs = 0.0
            all_close = keys_m == keys_r
            for k in sorted(keys_m & keys_r):
                if sd_m[k].shape != sd_r[k].shape:
                    all_close = False; continue
                diff = (sd_m[k].float() - sd_r[k].float()).abs().max().item() if sd_m[k].numel() else 0.0
                max_abs = max(max_abs, diff)
                if not torch.allclose(sd_m[k], sd_r[k], atol=0.0, rtol=0.0):
                    all_close = False
            ckpt_cmp.update({"keys_equal": keys_m == keys_r, "missing_in_repeat": sorted(keys_m - keys_r),
                             "unexpected_in_repeat": sorted(keys_r - keys_m), "n_tensors": len(keys_m),
                             "max_abs_diff": max_abs, "all_tensors_bitwise_equal": bool(all_close)})
            repeat_rows.append({"section": "checkpoint", "key": "max_abs_tensor_diff", "main": None, "repeat": None,
                                "diff": max_abs, "equal": bool(all_close)})
            repeat_rows.append({"section": "checkpoint", "key": "binary_identical", "main": hm[:16], "repeat": hr[:16],
                                "diff": None, "equal": hm == hr})
        except Exception as ex:
            ckpt_cmp["error"] = repr(ex)
        repeat_rows.append({"section": "test_episodes", "key": "differing_indices_count", "main": None, "repeat": None,
                            "diff": len(perm), "equal": len(perm) == 0})
        repeat_rows.append({"section": "test_episodes", "key": "success_set_identical", "main": None, "repeat": None,
                            "diff": None, "equal": success_set_same})
        repeat_rows.append({"section": "test_episodes", "key": "max_abs_ep_tcr_diff", "main": None, "repeat": None,
                            "diff": max_ep_tcr, "equal": max_ep_tcr <= 1e-6})
        repeat_rows.append({"section": "test_episodes", "key": "max_abs_ep_len_diff", "main": None, "repeat": None,
                            "diff": max_ep_len, "equal": max_ep_len <= 1e-6})
        repeat_detail = {
            "s2023_main": {"tcr": m["tcr"], "esr": m["esr"], "len": m["len"], "num_updates": m["data"].get("num_updates"),
                           "train_wall_s": m["data"].get("train_wall_s"), "best_val_step": best_step_from_curve(m["curve"]),
                           "validation_checks": m["checks"]},
            "s2023_repeat1": {"tcr": rp["tcr"], "esr": rp["esr"], "len": rp["len"], "num_updates": rp["data"].get("num_updates"),
                              "train_wall_s": rp["data"].get("train_wall_s"), "best_val_step": best_step_from_curve(rp["curve"]),
                              "validation_checks": rp["checks"]},
            "first_validation_divergence_step": first_div,
            "max_abs_validation_tcr_diff": max_abs_tcr,
            "max_abs_validation_esr_diff": max_abs_esr,
            "differing_test_episode_indices": perm,
            "success_set_identical": success_set_same,
            "max_abs_episode_tcr_diff": max_ep_tcr,
            "max_abs_episode_len_diff": max_ep_len,
            "checkpoint_comparison": ckpt_cmp,
        }
    if repeat_rows:
        with open(os.path.join(args.out, "repeat_2023.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["section", "key", "main", "repeat", "diff", "equal"])
            w.writeheader(); w.writerows(repeat_rows)
    with open(os.path.join(args.out, "repeat_2023.json"), "w", encoding="utf-8") as f:
        json.dump(repeat_detail, f, indent=2, ensure_ascii=False)

    # validation_curves.csv
    curve_rows = []
    for rid in main_ids + [repeat_id]:
        if rid not in analysis:
            continue
        e = analysis[rid]["entry"]
        for c in analysis[rid]["curve"]:
            curve_rows.append({
                "run_id": rid, "train_seed": e["train_seed"],
                "is_repeat": rid == repeat_id, "in_main_mean": rid in main_ids,
                "step": c["step"], "tcr_pct": c["tcr"], "esr_pct": c["esr"],
                "len": norm_len(c.get("len")),
            })
    with open(os.path.join(args.out, "validation_curves.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "train_seed", "is_repeat", "in_main_mean", "step", "tcr_pct", "esr_pct", "len"])
        w.writeheader(); w.writerows(curve_rows)

    # mean curve (main 3)
    steps_all = sorted({int(r["step"]) for row in curve_rows if row["in_main_mean"] for r in [row]})
    mean_curve = []
    for st in steps_all:
        vals_t = [float(row["tcr_pct"]) for row in curve_rows if row["in_main_mean"] and int(row["step"]) == st]
        vals_e = [float(row["esr_pct"]) for row in curve_rows if row["in_main_mean"] and int(row["step"]) == st]
        mean_curve.append({"step": st, "tcr": float(np.mean(vals_t)), "esr": float(np.mean(vals_e)),
                           "tcr_sd": float(np.std(vals_t, ddof=1)) if len(vals_t) > 1 else None,
                           "esr_sd": float(np.std(vals_e, ddof=1)) if len(vals_e) > 1 else None})
    with open(os.path.join(args.out, "validation_curve_mean.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "tcr", "esr", "tcr_sd", "esr_sd"])
        w.writeheader(); w.writerows(mean_curve)

    # plots
    colors = {2023: "#1f77b4", 2024: "#2ca02c", 2025: "#d62728"}
    for metric, ylabel, fname in (("tcr", "Validation TCR (%)", "validation_tcr.png"),
                                  ("esr", "Validation ESR (%)", "validation_esr.png")):
        fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
        for rid in main_ids:
            sub = [r for r in curve_rows if r["run_id"] == rid]
            seed = sub[0]["train_seed"]
            ax.plot([r["step"] for r in sub], [r[f"{metric}_pct"] for r in sub], marker="o", ms=4,
                    color=colors[seed], label=f"main s{seed}", linewidth=1.8)
        sub = [r for r in curve_rows if r["run_id"] == repeat_id]
        if sub:
            ax.plot([r["step"] for r in sub], [r[f"{metric}_pct"] for r in sub], marker="x", ms=5,
                    color=colors[2023], linestyle="--", linewidth=1.4, label="repeat s2023 (diagnostic, not in mean)")
        ax.plot([r["step"] for r in mean_curve], [r[metric] for r in mean_curve], color="black", linestyle=":",
                linewidth=2.0, label="mean of 3 main seeds")
        ax.set_xlabel("Total environment steps")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-4000, 244000)
        ax.set_ylim(-2, 102)
        ax.set_xticks([0, 24000, 48000, 96000, 144000, 192000, 240000])
        ax.set_xticklabels(["0", "24k", "48k", "96k", "144k", "192k", "240k"])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)
        ax.set_title(f"Experiment 6: validation {metric.upper()} (Layout-2, bottleneck_blockage)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.figures, fname if ext == "png" else fname.replace(".png", ".pdf")), bbox_inches="tight")
        plt.close(fig)

    # checks json
    checks_out = {rid: {"checks": analysis[rid]["checks"], "all_checks_pass": analysis[rid]["all_checks_pass"],
                         "tcr": analysis[rid]["tcr"], "esr": analysis[rid]["esr"], "len": analysis[rid]["len"],
                         "n_success": analysis[rid]["n_success"]}
                  for rid in analysis}
    checks_out["main_mean_sd"] = {"tcr_mean": tcr_mean, "tcr_sd": tcr_sd, "esr_mean": esr_mean, "esr_sd": esr_sd,
                                   "len_mean": len_mean, "len_sd": len_sd, "len_valid_seeds": len_valid_seeds,
                                   "n_success_total": n_success_total, "n_seeds": 3,
                                   "sd_convention": "sample standard deviation ddof=1 across 3 main seeds"}
    with open(os.path.join(args.out, "reproduction_checks.json"), "w", encoding="utf-8") as f:
        json.dump(checks_out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"main_mean_sd": checks_out["main_mean_sd"],
                      "all_runs_checks_pass": all(checks_out[r]["all_checks_pass"] for r in analysis)},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
