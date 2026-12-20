"""
Bottleneck Dynamic Blockage Experiment Runner (`Layout-2`, `bottleneck_blockage`, 240k steps).
All 6 RL methods (drs_dqn, no_per, mismatched, static_astar, apf_dueling, base_dueling) plus
buffered A* and D* Lite search baselines are evaluated on identical seeds (train: 2023-2025,
val: 22023-22042, test: 12023-12122) with identical hyperparameters to run_dstar_v2_240k.py.

Outputs are strictly isolated in:
  - experiments/results_bottleneck/
  - experiments/checkpoints_bottleneck/
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.stats import wilcoxon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from agent import DRSDQNAgent
from env import SingleAGVRMFSEnv
from search_planners import AStarPlanner, DStarLitePlanner, PotentialEngine

RES_DIR = os.path.join(BASE_DIR, "results_bottleneck")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints_bottleneck")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

TRAIN_SEEDS = [2023, 2024, 2025]
VAL_SEEDS = list(range(22023, 22043))
TEST_SEEDS = list(range(12023, 12123))

ALL_CONFIGS = [
    "drs_dqn_decoupled",
    "drs_dqn",
    "no_per",
    "mismatched",
    "static_astar",
    "apf_dueling",
    "base_dueling",
]

CONFIG_SPECS = {
    "drs_dqn_decoupled": ("dynamic_dstar_decoupled", True,  "DRS-DQN (Shock-Decoupled)"),
    "drs_dqn":           ("dynamic_dstar",           True,  "DRS-DQN w/o Shock-Decoupling"),
    "no_per":            ("dynamic_dstar_decoupled", False, "DRS-DQN w/o PER"),
    "mismatched":        ("mismatched",              True,  "Mismatched-PBRS"),
    "static_astar":      ("static_astar",            True,  "Static-A* Guided DQN"),
    "apf_dueling":       ("apf",                     True,  "APF-Dueling DQN"),
    "base_dueling":      (None,                      False, "Base Dueling DQN"),
}

BUDGET_240K = 240000
KWARGS_240K = dict(
    omega=2.0,
    num_envs=16,
    updates_per_step=2,
    buffer_capacity=50000,
    target_sync_updates=250,
    eps_min=0.01,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_rl_vectorized_detailed(
    layout_name: str,
    agent: DRSDQNAgent,
    seeds: List[int],
    obstacle_mode: str = "bottleneck_blockage",
) -> Dict:
    agent.online_net.eval()
    envs = [SingleAGVRMFSEnv(layout_name, obstacle_mode=obstacle_mode) for _ in seeds]
    obs_list = [e.reset(seed=s) for e, s in zip(envs, seeds)]
    active = list(range(len(envs)))

    while active:
        obs_batch = np.stack([obs_list[i] for i in active], axis=0)
        acts = agent.select_actions_batch(obs_batch, eps=0.0)
        next_active = []
        for idx, act in zip(active, acts):
            nobs, _, done, _ = envs[idx].step(int(act))
            obs_list[idx] = nobs
            if not done:
                next_active.append(idx)
        active = next_active

    tcrs = [100.0 * e.subgoals_done / (3 * e.N_task) for e in envs]
    esrs = [100.0 if e.subgoals_done == 3 * e.N_task else 0.0 for e in envs]
    lens = [float(e.episode_steps) / e.N_task if e.subgoals_done == 3 * e.N_task else None for e in envs]
    valid_lens = [x for x in lens if x is not None]
    return {
        "tcr": float(np.mean(tcrs)),
        "esr": float(np.mean(esrs)),
        "len": float(np.mean(valid_lens)) if valid_lens else float("nan"),
        "ep_tcrs": tcrs,
        "ep_esrs": esrs,
        "ep_lens": lens,
    }


def eval_search_baselines() -> Dict:
    out_path = os.path.join(RES_DIR, "search_baselines_bottleneck.json")
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[SKIP] search_baselines_bottleneck.json exists.", flush=True)
        return data

    print("=== Evaluating Buffered A* & D* Lite on Layout-2 bottleneck_blockage ===", flush=True)
    res: Dict[str, Dict] = {}
    for pname, cls in (("astar", AStarPlanner), ("dstar_lite", DStarLitePlanner)):
        env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        planner = cls(env, use_safety_buffer=True)
        tcrs, esrs, ep_lens, all_step_ms, replan_ms = [], [], [], [], []
        t0 = time.perf_counter()
        for seed in TEST_SEEDS:
            env.reset(seed=seed)
            planner.reset()
            while not env.done:
                act, dt_ms, replanned = planner.select_action(env)
                all_step_ms.append(dt_ms)
                if replanned:
                    replan_ms.append(dt_ms)
                env.step(act)
            tcrs.append(100.0 * env.subgoals_done / (3 * env.N_task))
            esrs.append(100.0 if env.subgoals_done == 3 * env.N_task else 0.0)
            ep_lens.append(float(env.episode_steps) / env.N_task if env.subgoals_done == 3 * env.N_task else None)
        valid_lens = [x for x in ep_lens if x is not None]
        res[pname] = {
            "tcr": float(np.mean(tcrs)),
            "esr": float(np.mean(esrs)),
            "len": float(np.mean(valid_lens)) if valid_lens else float("nan"),
            "len_sd": float(np.std(valid_lens, ddof=1)) if len(valid_lens) > 1 else 0.0,
            "ep_tcrs": tcrs,
            "ep_esrs": esrs,
            "ep_lens": ep_lens,
            "step_ms_mean": float(np.mean(all_step_ms)),
            "step_ms_p99": float(np.percentile(all_step_ms, 99)),
            "replan_ms_mean": float(np.mean(replan_ms)) if replan_ms else 0.0,
            "replan_ms_p99": float(np.percentile(replan_ms, 99)) if replan_ms else 0.0,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [{pname}] TCR={res[pname]['tcr']:.1f}% | ESR={res[pname]['esr']:.1f}% | "
            f"Len={res[pname]['len']:.2f}±{res[pname]['len_sd']:.2f} | step_mean={res[pname]['step_ms_mean']:.4f}ms",
            flush=True,
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def train_and_eval_one(config_key: str, seed: int) -> Dict:
    run_id = f"BN240k_Layout-2_{config_key}_s{seed}"
    out_json = os.path.join(RES_DIR, f"{run_id}.json")
    out_ckpt = os.path.join(CKPT_DIR, f"{run_id}.pt")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"[SKIP] {run_id} already exists (TCR={data['test']['tcr']:.1f}%, ESR={data['test']['esr']:.1f}%)", flush=True)
        return data

    pmode, use_per, display_name = CONFIG_SPECS[config_key]
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_envs = KWARGS_240K["num_envs"]
    updates_per_step = KWARGS_240K["updates_per_step"]
    buffer_capacity = KWARGS_240K["buffer_capacity"]
    target_sync_updates = KWARGS_240K["target_sync_updates"]
    eps_min = KWARGS_240K["eps_min"]
    omega = KWARGS_240K["omega"]

    envs = [SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage") for _ in range(num_envs)]
    pot = PotentialEngine(envs[0], mode=pmode, omega=omega, gamma=0.95) if pmode else None
    agent = DRSDQNAgent(
        envs[0].H, envs[0].W, device=device,
        potential_engine=pot, use_per=use_per,
        gamma=0.95, lr=3.0e-4, batch_size=128,
        buffer_capacity=buffer_capacity, target_sync_updates=target_sync_updates, seed=seed,
    )

    ep_counts = [0] * num_envs
    obs_list = [e.reset(seed=seed * 100000 + i * 1000) for i, e in enumerate(envs)]
    t0 = time.perf_counter()

    eval_interval = max(10000, (BUDGET_240K // 10) // num_envs * num_envs)  # 24,000 steps
    next_eval = eval_interval
    curve: List[Dict] = []

    best_score = (-1.0, -1.0, -1e9)
    best_sd = {k: v.detach().cpu().clone() for k, v in agent.online_net.state_dict().items()}

    vr0 = evaluate_rl_vectorized_detailed("Layout-2", agent, VAL_SEEDS, obstacle_mode="bottleneck_blockage")
    curve.append({"step": 0, "tcr": vr0["tcr"], "esr": vr0["esr"], "len": vr0["len"] if not np.isnan(vr0["len"]) else None})

    total_steps = 0
    while total_steps < BUDGET_240K:
        frac = total_steps / float(BUDGET_240K)
        if frac < 0.30:
            eps = 1.0 - (1.0 - eps_min) * (frac / 0.30)
        elif frac < 0.80:
            eps = eps_min
        else:
            eps = 0.0
        beta = 0.4 + 0.6 * frac

        if total_steps >= int(BUDGET_240K * 0.60) and agent.optimizer.param_groups[0]["lr"] > 1.5e-4:
            agent.set_lr(1.0e-4)
        elif total_steps >= int(BUDGET_240K * 0.85) and agent.optimizer.param_groups[0]["lr"] > 5e-5:
            agent.set_lr(3.0e-5)

        obs_batch = np.stack(obs_list, axis=0)
        acts = agent.select_actions_batch(obs_batch, eps=eps)

        for i, e in enumerate(envs):
            st = e.get_snapshot()
            nobs, r_raw, done, _ = e.step(int(acts[i]))
            sn = e.get_snapshot()
            agent.store(obs_list[i], int(acts[i]), r_raw, nobs, done, st, sn)
            if done:
                ep_counts[i] += 1
                obs_list[i] = e.reset(seed=seed * 100000 + i * 1000 + ep_counts[i])
            else:
                obs_list[i] = nobs

        total_steps += num_envs
        if len(agent.buffer) >= 1000:
            for _ in range(updates_per_step):
                agent.update(beta=beta, live_obs_tuple=envs[0].obs_tuple)

        if total_steps >= next_eval or total_steps >= BUDGET_240K:
            vr = evaluate_rl_vectorized_detailed("Layout-2", agent, VAL_SEEDS, obstacle_mode="bottleneck_blockage")
            len_val = vr["len"] if not np.isnan(vr["len"]) else 1e6
            curve.append({
                "step": total_steps,
                "tcr": vr["tcr"],
                "esr": vr["esr"],
                "len": vr["len"] if not np.isnan(vr["len"]) else None,
            })
            sc = (vr["tcr"], vr["esr"], -len_val)
            if sc >= best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in agent.online_net.state_dict().items()}
            sps = total_steps / max(time.perf_counter() - t0, 1e-6)
            print(
                f"  [{run_id}] step={total_steps:6d}/{BUDGET_240K} | val_TCR={vr['tcr']:5.1f}% | "
                f"val_ESR={vr['esr']:5.1f}% | {sps:.0f} steps/s | t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            next_eval += eval_interval

    train_wall_s = time.perf_counter() - t0
    torch.save(best_sd, out_ckpt)
    agent.online_net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    test_res = evaluate_rl_vectorized_detailed("Layout-2", agent, TEST_SEEDS, obstacle_mode="bottleneck_blockage")
    pot_stats = pot.get_stats() if pot else {
        "cache_hits": 0, "cache_misses": 0, "cache_hit_rate": 0.0, "cache_entries": 0,
        "dstar_queries": 0, "dstar_cold_starts": 0, "dstar_incremental_repairs": 0,
        "dstar_same_obs_reuses": 0, "astar_queries": 0,
    }

    payload = {
        "run_id": run_id,
        "suite_version": "bottleneck_240k",
        "layout": "Layout-2",
        "obstacle_mode": "bottleneck_blockage",
        "config_key": config_key,
        "display_name": display_name,
        "seed": seed,
        "budget_steps": BUDGET_240K,
        "omega": omega if pmode else 0.0,
        "use_per": use_per,
        "train_wall_s": round(train_wall_s, 2),
        "num_updates": agent.num_updates,
        "cache_hit_rate": pot_stats["cache_hit_rate"],
        "cache_hits": pot_stats["cache_hits"],
        "cache_misses": pot_stats["cache_misses"],
        "potential_stats": pot_stats,
        "curve": curve,
        "test": test_res,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"==> DONE {run_id}: TEST TCR={test_res['tcr']:.1f}% | ESR={test_res['esr']:.1f}% | "
        f"Len={test_res['len']:.2f} | Wall={train_wall_s:.1f}s | CacheHR={pot_stats['cache_hit_rate']:.2f}% | "
        f"D*Q={pot_stats['dstar_queries']} | IncRep={pot_stats['dstar_incremental_repairs']}",
        flush=True,
    )
    return payload


def aggregate_bottleneck() -> None:
    print("=== Aggregating Bottleneck Blockage Suite ===", flush=True)
    search_data = eval_search_baselines()
    ref_dstar_lens = search_data["dstar_lite"]["ep_lens"]

    def paired_len_vs_ep_lens(runs: List[Dict], ref_ep_lens: List[Optional[float]]) -> Dict:
        seed_means_a, seed_means_ref, n_paired_list = [], [], []
        for r in runs:
            pa, pb = [], []
            for la, lb in zip(r["test"]["ep_lens"], ref_ep_lens):
                if la is not None and lb is not None and not np.isnan(la) and not np.isnan(lb):
                    pa.append(float(la))
                    pb.append(float(lb))
            n_paired_list.append(len(pa))
            if pa:
                seed_means_a.append(float(np.mean(pa)))
                seed_means_ref.append(float(np.mean(pb)))
        return {
            "n_paired_per_seed": n_paired_list,
            "n_paired_mean": float(np.mean(n_paired_list)),
            "len_paired_mean": float(np.mean(seed_means_a)) if seed_means_a else None,
            "len_paired_sd": float(np.std(seed_means_a, ddof=1)) if len(seed_means_a) > 1 else 0.0,
            "ref_paired_mean": float(np.mean(seed_means_ref)) if seed_means_ref else None,
            "ref_paired_sd": float(np.std(seed_means_ref, ddof=1)) if len(seed_means_ref) > 1 else 0.0,
        }

    def paired_wilcoxon(a_vec: List[float], b_vec: List[float]) -> float:
        a = np.asarray(a_vec, dtype=float)
        b = np.asarray(b_vec, dtype=float)
        if np.allclose(a - b, 0.0):
            return 1.0
        _, pval = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(pval)

    runs_by_cfg: Dict[str, List[Dict]] = {}
    out: Dict[str, Dict] = {}
    for cfg in ALL_CONFIGS:
        runs = []
        for s in TRAIN_SEEDS:
            p = os.path.join(RES_DIR, f"BN240k_Layout-2_{cfg}_s{s}.json")
            with open(p, "r", encoding="utf-8") as f:
                runs.append(json.load(f))
        runs_by_cfg[cfg] = runs
        tcrs = [r["test"]["tcr"] for r in runs]
        esrs = [r["test"]["esr"] for r in runs]
        lens = [r["test"]["len"] for r in runs if r["test"]["len"] is not None and not np.isnan(r["test"]["len"])]
        n_succ = [sum(1 for x in r["test"]["ep_lens"] if x is not None) for r in runs]
        walls = [r["train_wall_s"] for r in runs]
        chrs = [r["cache_hit_rate"] for r in runs]
        pstats = [r.get("potential_stats", {}) for r in runs]
        ep_tcr = np.mean([r["test"]["ep_tcrs"] for r in runs], axis=0).tolist()
        out[cfg] = {
            "n_seeds": len(runs),
            "seeds": TRAIN_SEEDS,
            "per_seed": [
                {
                    "seed": r["seed"],
                    "tcr": r["test"]["tcr"],
                    "esr": r["test"]["esr"],
                    "len": r["test"]["len"],
                    "n_success": sum(1 for x in r["test"]["ep_lens"] if x is not None),
                    "wall_s": r["train_wall_s"],
                    "cache_hit_rate": r["cache_hit_rate"],
                    "dstar_queries": r.get("potential_stats", {}).get("dstar_queries", 0),
                    "dstar_incremental_repairs": r.get("potential_stats", {}).get("dstar_incremental_repairs", 0),
                    "astar_queries": r.get("potential_stats", {}).get("astar_queries", 0),
                }
                for r in runs
            ],
            "tcr_mean": float(np.mean(tcrs)),
            "tcr_sd": float(np.std(tcrs, ddof=1)),
            "esr_mean": float(np.mean(esrs)),
            "esr_sd": float(np.std(esrs, ddof=1)),
            "len_mean": float(np.mean(lens)) if lens else None,
            "len_sd": float(np.std(lens, ddof=1)) if len(lens) > 1 else 0.0,
            "n_success_per_seed": n_succ,
            "n_success_mean": float(np.mean(n_succ)),
            "wall_s_mean": float(np.mean(walls)),
            "wall_s_sd": float(np.std(walls, ddof=1)),
            "cache_hr_mean": float(np.mean(chrs)),
            "dstar_queries_mean": float(np.mean([p.get("dstar_queries", 0) for p in pstats])),
            "dstar_repairs_mean": float(np.mean([p.get("dstar_incremental_repairs", 0) for p in pstats])),
            "astar_queries_mean": float(np.mean([p.get("astar_queries", 0) for p in pstats])),
            "paired_vs_dstar_ref": paired_len_vs_ep_lens(runs, ref_dstar_lens),
            "ep_tcr_avg": ep_tcr,
        }

    drs_ep = out["drs_dqn_decoupled"]["ep_tcr_avg"]
    out["wilcoxon_p_vs_drs"] = {
        cfg: paired_wilcoxon(drs_ep, out[cfg]["ep_tcr_avg"])
        for cfg in ALL_CONFIGS if cfg != "drs_dqn_decoupled"
    }
    out["tcr_diff_pp_vs_drs"] = {
        cfg: float(out["drs_dqn_decoupled"]["tcr_mean"] - out[cfg]["tcr_mean"])
        for cfg in ALL_CONFIGS if cfg != "drs_dqn_decoupled"
    }
    out["esr_diff_pp_vs_drs"] = {
        cfg: float(out["drs_dqn_decoupled"]["esr_mean"] - out[cfg]["esr_mean"])
        for cfg in ALL_CONFIGS if cfg != "drs_dqn_decoupled"
    }
    out["search_baselines"] = {
        k: {
            "tcr": v["tcr"],
            "esr": v["esr"],
            "len": v["len"],
            "len_sd": v["len_sd"],
            "step_ms_mean": v["step_ms_mean"],
            "step_ms_p99": v["step_ms_p99"],
        }
        for k, v in search_data.items()
    }

    out_path = os.path.join(RES_DIR, "summary_bottleneck.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["search", "train", "aggregate", "all"])
    parser.add_argument("--configs", nargs="+", default=ALL_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAIN_SEEDS)
    args = parser.parse_args()

    if args.stage in ("search", "all"):
        eval_search_baselines()
    if args.stage in ("train", "all"):
        for cfg in args.configs:
            for seed in args.seeds:
                train_and_eval_one(cfg, seed)
    if args.stage in ("aggregate", "all"):
        aggregate_bottleneck()


if __name__ == "__main__":
    main()
