"""
Generate APIN extra analyses and publication-grade figures:
  1. Failure mode breakdown across all checkpoints (periodic_1, k=3 240k, bottleneck 240k)
     -> experiments/results_bottleneck/failure_modes.json
  2. Qualitative trajectory comparison + D* Lite dynamic potential field heatmap
     -> figures/fig8_trajectory_potential.{png,pdf}
  3. Network architecture diagram matching agent.py DuelingCNNQNet
     -> figures/fig_net_arch.{png,pdf}
  4. Updated 3-panel Figure 6 covering k=3 (180k), k=3 (240k), and Bottleneck (240k)
     -> figures/fig6_ablation_baselines.{png,pdf}
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from agent import DRSDQNAgent
from env import ACTIONS, SingleAGVRMFSEnv
from search_planners import PotentialEngine

RES_V2 = os.path.join(BASE_DIR, "results_dstar_v2")
CKPT_V2 = os.path.join(BASE_DIR, "checkpoints_dstar_v2")
RES_240K = os.path.join(BASE_DIR, "results_dstar_v2_240k")
CKPT_240K = os.path.join(BASE_DIR, "checkpoints_dstar_v2_240k")
RES_BN = os.path.join(BASE_DIR, "results_bottleneck")
CKPT_BN = os.path.join(BASE_DIR, "checkpoints_bottleneck")
RES_OLD = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

TEST_SEEDS = list(range(12023, 12123))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.3,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
})

PALETTE = {
    "navy": "#264653",
    "teal": "#2a9d8f",
    "gold": "#d4a34a",
    "purple": "#7b6d9e",
    "slate": "#8d99ae",
    "coral": "#c95b48",
    "light_blue": "#dbe4ee",
    "mid_blue": "#457b9d",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.png & {stem}.pdf", flush=True)


def classify_failure_episodes(
    layout_name: str,
    obstacle_mode: str,
    ckpt_path: str,
    device: torch.device,
) -> Dict:
    env_probe = SingleAGVRMFSEnv(layout_name, obstacle_mode=obstacle_mode)
    agent = DRSDQNAgent(env_probe.H, env_probe.W, device=device)
    agent.load(ckpt_path)
    agent.online_net.eval()

    envs = [SingleAGVRMFSEnv(layout_name, obstacle_mode=obstacle_mode) for _ in TEST_SEEDS]
    obs_list = [e.reset(seed=s) for e, s in zip(envs, TEST_SEEDS)]
    active = list(range(len(envs)))

    counts = {
        "success": 0,
        "patrol_collision": 0,
        "blockage_collision": 0,
        "static_violation": 0,
        "timeout": 0,
    }
    ep_steps = []
    fail_subgoals = []

    while active:
        obs_batch = np.stack([obs_list[i] for i in active], axis=0)
        acts = agent.select_actions_batch(obs_batch, eps=0.0)
        next_active = []
        for idx, act in zip(active, acts):
            e = envs[idx]
            old_pos = e.pos
            old_obs = e.obs_tuple
            dr, dc = ACTIONS[int(act)]
            nr, nc = old_pos[0] + dr, old_pos[1] + dc

            nobs, _, done, info = e.step(int(act))
            obs_list[idx] = nobs
            if done:
                ep_steps.append(e.episode_steps)
                if info["completed_all"]:
                    counts["success"] += 1
                elif info["timeout"]:
                    counts["timeout"] += 1
                    fail_subgoals.append(e.subgoals_done)
                elif info["illegal"]:
                    fail_subgoals.append(e.subgoals_done)
                    patrol_now = set(e.obs_tuple[:e.num_patrol])
                    patrol_old = set(old_obs[:e.num_patrol])
                    blk_now = set(e.blockage_cells)
                    blk_old = set(old_obs[e.num_patrol:])
                    if ((nr, nc) in patrol_now) or (((nr, nc) in patrol_old) and (old_pos in patrol_now)):
                        counts["patrol_collision"] += 1
                    elif ((nr, nc) in blk_now) or (((nr, nc) in blk_old) and (old_pos in blk_now)):
                        counts["blockage_collision"] += 1
                    else:
                        counts["static_violation"] += 1
                else:
                    counts["timeout"] += 1
            else:
                next_active.append(idx)
        active = next_active

    n_fail = len(TEST_SEEDS) - counts["success"]
    return {
        "episodes": len(TEST_SEEDS),
        "counts": counts,
        "fail_total": n_fail,
        "fail_pct_of_failures": {
            k: round(100.0 * counts[k] / n_fail, 2) if n_fail > 0 else 0.0
            for k in ("patrol_collision", "blockage_collision", "static_violation", "timeout")
        },
        "mean_ep_steps": round(float(np.mean(ep_steps)), 1),
        "mean_subgoals_on_fail": round(float(np.mean(fail_subgoals)), 1) if fail_subgoals else None,
    }


def compute_all_failure_modes() -> Dict:
    print("=== Computing Failure Mode Breakdowns ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Dict] = {
        "suite_A_periodic_1": {},
        "layout2_k3_240k": {},
        "layout2_bottleneck_240k": {},
    }

    # Suite A: 5 layouts periodic_1
    for lname, seeds in [
        ("Layout-1", [2023]),
        ("Layout-2", [2023, 2024, 2025]),
        ("Layout-3", [2023]),
        ("Layout-4", [2023]),
        ("Layout-5", [2023]),
    ]:
        per_seed = []
        for s in seeds:
            ckpt = os.path.join(CKPT_V2, f"A_{lname}_drs_dqn_s{s}.pt")
            per_seed.append(classify_failure_episodes(lname, "periodic_1", ckpt, device))
        agg_counts = {
            k: int(sum(x["counts"][k] for x in per_seed))
            for k in ("success", "patrol_collision", "blockage_collision", "static_violation", "timeout")
        }
        tot_fail = sum(x["fail_total"] for x in per_seed)
        report["suite_A_periodic_1"][lname] = {
            "seeds": seeds,
            "total_episodes": 100 * len(seeds),
            "counts": agg_counts,
            "fail_total": tot_fail,
            "fail_pct_of_failures": {
                k: round(100.0 * agg_counts[k] / tot_fail, 2) if tot_fail > 0 else 0.0
                for k in ("patrol_collision", "blockage_collision", "static_violation", "timeout")
            },
            "mean_ep_steps": round(float(np.mean([x["mean_ep_steps"] for x in per_seed])), 1),
        }
        print(f"  [periodic_1 {lname}] fail={tot_fail}/{100*len(seeds)} | {report['suite_A_periodic_1'][lname]['fail_pct_of_failures']}", flush=True)

    # Layout-2 k=3 240k
    for cfg in ("drs_dqn_decoupled", "drs_dqn", "static_astar", "mismatched"):
        per_seed = []
        for s in (2023, 2024, 2025):
            ckpt = os.path.join(CKPT_240K, f"B240k_Layout-2_{cfg}_s{s}.pt")
            per_seed.append(classify_failure_episodes("Layout-2", "dynamic_blockage", ckpt, device))
        agg_counts = {
            k: int(sum(x["counts"][k] for x in per_seed))
            for k in ("success", "patrol_collision", "blockage_collision", "static_violation", "timeout")
        }
        tot_fail = sum(x["fail_total"] for x in per_seed)
        report["layout2_k3_240k"][cfg] = {
            "total_episodes": 300,
            "counts": agg_counts,
            "fail_total": tot_fail,
            "fail_pct_of_failures": {
                k: round(100.0 * agg_counts[k] / tot_fail, 2) if tot_fail > 0 else 0.0
                for k in ("patrol_collision", "blockage_collision", "static_violation", "timeout")
            },
            "mean_ep_steps": round(float(np.mean([x["mean_ep_steps"] for x in per_seed])), 1),
        }
        print(f"  [k=3 240k {cfg}] fail={tot_fail}/300 | {report['layout2_k3_240k'][cfg]['fail_pct_of_failures']}", flush=True)

    # Layout-2 bottleneck 240k (all 7 configs)
    for cfg in ("drs_dqn_decoupled", "no_per", "apf_dueling", "drs_dqn", "static_astar", "base_dueling", "mismatched"):
        per_seed = []
        for s in (2023, 2024, 2025):
            ckpt = os.path.join(CKPT_BN, f"BN240k_Layout-2_{cfg}_s{s}.pt")
            per_seed.append(classify_failure_episodes("Layout-2", "bottleneck_blockage", ckpt, device))
        agg_counts = {
            k: int(sum(x["counts"][k] for x in per_seed))
            for k in ("success", "patrol_collision", "blockage_collision", "static_violation", "timeout")
        }
        tot_fail = sum(x["fail_total"] for x in per_seed)
        report["layout2_bottleneck_240k"][cfg] = {
            "total_episodes": 300,
            "counts": agg_counts,
            "fail_total": tot_fail,
            "fail_pct_of_failures": {
                k: round(100.0 * agg_counts[k] / tot_fail, 2) if tot_fail > 0 else 0.0
                for k in ("patrol_collision", "blockage_collision", "static_violation", "timeout")
            },
            "mean_ep_steps": round(float(np.mean([x["mean_ep_steps"] for x in per_seed])), 1),
        }
        print(f"  [bottleneck {cfg}] fail={tot_fail}/300 | {report['layout2_bottleneck_240k'][cfg]['fail_pct_of_failures']}", flush=True)

    out_path = os.path.join(RES_BN, "failure_modes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_path}", flush=True)
    return report


def _rollout_single_agent_trace(
    ckpt_path: str,
    seed: int,
    device: torch.device,
    max_steps: int = 120,
) -> Tuple[List[Dict], Dict]:
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
    agent = DRSDQNAgent(env.H, env.W, device=device)
    agent.load(ckpt_path)
    agent.online_net.eval()

    obs = env.reset(seed=seed)
    trace = []
    for _ in range(max_steps):
        trace.append({
            "step": env.episode_steps,
            "pos": env.pos,
            "subgoal": env.subgoal,
            "loaded": env.loaded,
            "stage": env.stage,
            "subgoals_done": env.subgoals_done,
            "obs_tuple": env.obs_tuple,
            "blockage_cells": env.blockage_cells,
        })
        if env.done:
            break
        act = agent.select_action(obs, eps=0.0)
        obs, _, done, info = env.step(act)
        if done:
            trace.append({
                "step": env.episode_steps,
                "pos": env.pos,
                "subgoal": env.subgoal,
                "loaded": env.loaded,
                "stage": env.stage,
                "subgoals_done": env.subgoals_done,
                "obs_tuple": env.obs_tuple,
                "blockage_cells": env.blockage_cells,
                "done_info": info,
            })
            break
    return trace, {"final_subgoals": env.subgoals_done, "done": env.done, "illegal": env.collision_terminated, "timeout": env.timeout_terminated}


def find_and_plot_fig8() -> None:
    """Regenerate the approved Fig.8 via the canonical deterministic script.

    A temporary output folder ensures this legacy entry point updates Fig.8 only.
    The old search/rollout implementation is retained below for provenance.
    """
    import subprocess
    import tempfile
    import shutil
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix="rmfs_fig8_") as folder:
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "unify_figures_4_8.py"),
                        "--project", ROOT_DIR, "--out", folder], check=True)
        for ext in ("png", "pdf", "svg"):
            name = "fig8_trajectory_potential." + ext
            shutil.copy2(Path(folder) / name, Path(FIG_DIR) / name)


def _legacy_find_and_plot_fig8() -> None:
    import copy
    print("=== Finding representative qualitative case for Fig. 8 ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_drs = os.path.join(CKPT_BN, "BN240k_Layout-2_drs_dqn_decoupled_s2025.pt")
    ckpt_stat = os.path.join(CKPT_BN, "BN240k_Layout-2_static_astar_s2025.pt")

    env_probe = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
    agent_drs = DRSDQNAgent(env_probe.H, env_probe.W, device=device)
    agent_drs.load(ckpt_drs)
    agent_drs.online_net.eval()
    agent_stat = DRSDQNAgent(env_probe.H, env_probe.W, device=device)
    agent_stat.load(ckpt_stat)
    agent_stat.online_net.eval()

    best_case = None
    best_score = -1.0

    for seed in TEST_SEEDS[:50]:
        env_s = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
        obs_s = env_s.reset(seed=seed)

        # Track start-of-subtask snapshot for each subtask Static-A* enters
        subtask_start_env = copy.deepcopy(env_s)
        subtask_start_obs = obs_s.copy()
        stat_trace = [
            {
                "pos": env_s.pos,
                "subgoal": env_s.subgoal,
                "loaded": env_s.loaded,
                "obs_tuple": env_s.obs_tuple,
                "blockage_cells": env_s.blockage_cells,
            }
        ]
        prev_sg_done = env_s.subgoals_done
        fail_outcome = None

        while not env_s.done:
            act = agent_stat.select_action(obs_s, eps=0.0)
            obs_s, _, done, info = env_s.step(act)
            stat_trace.append({
                "pos": env_s.pos,
                "subgoal": env_s.subgoal,
                "loaded": env_s.loaded,
                "obs_tuple": env_s.obs_tuple,
                "blockage_cells": env_s.blockage_cells,
            })
            if done:
                if info.get("illegal"):
                    fail_outcome = "collision"
                elif info.get("timeout"):
                    fail_outcome = "timeout"
                break
            if env_s.subgoals_done > prev_sg_done:
                prev_sg_done = env_s.subgoals_done
                subtask_start_env = copy.deepcopy(env_s)
                subtask_start_obs = obs_s.copy()
                stat_trace = [
                    {
                        "pos": env_s.pos,
                        "subgoal": env_s.subgoal,
                        "loaded": env_s.loaded,
                        "obs_tuple": env_s.obs_tuple,
                        "blockage_cells": env_s.blockage_cells,
                    }
                ]

        if fail_outcome is None or not subtask_start_env.loaded:
            continue

        # Run DRS-DQN from the exact identical subtask-start state `subtask_start_env`
        env_d = copy.deepcopy(subtask_start_env)
        obs_d = subtask_start_obs.copy()
        drs_trace = [
            {
                "pos": env_d.pos,
                "subgoal": env_d.subgoal,
                "loaded": env_d.loaded,
                "obs_tuple": env_d.obs_tuple,
                "blockage_cells": env_d.blockage_cells,
            }
        ]
        drs_success = False
        target_sg_done = env_d.subgoals_done + 1
        for _ in range(40):
            act_d = agent_drs.select_action(obs_d, eps=0.0)
            obs_d, _, done_d, _ = env_d.step(act_d)
            drs_trace.append({
                "pos": env_d.pos,
                "subgoal": env_d.subgoal,
                "loaded": env_d.loaded,
                "obs_tuple": env_d.obs_tuple,
                "blockage_cells": env_d.blockage_cells,
            })
            if env_d.subgoals_done >= target_sg_done:
                drs_success = True
                break
            if done_d:
                break

        if not drs_success:
            continue

        drs_len = len(drs_trace) - 1
        stat_len = len(stat_trace) - 1
        if not (8 <= drs_len <= 20):
            continue

        st0 = drs_trace[0]
        # Ensure blockage layout remains invariant across DRS-DQN's trajectory (zero visual confusion!)
        if not all(x["blockage_cells"] == st0["blockage_cells"] for x in drs_trace):
            continue
        if not all(x["blockage_cells"] == st0["blockage_cells"] for x in stat_trace[:min(len(stat_trace), drs_len + 1)]):
            continue
        # Check that at least one blockage lies near the naive Manhattan bounding box (visual clarity)
        r_lo, r_hi = min(st0["pos"][0], st0["subgoal"][0]), max(st0["pos"][0], st0["subgoal"][0])
        c_lo, c_hi = min(st0["pos"][1], st0["subgoal"][1]), max(st0["pos"][1], st0["subgoal"][1])
        blk_in_box = sum(1 for (br, bc) in st0["blockage_cells"] if r_lo <= br <= r_hi and c_lo <= bc <= c_hi)

        drs_set = {x["pos"] for x in drs_trace}
        vis_stat_end = min(len(stat_trace), max(drs_len + 6, 26))
        stat_set = {x["pos"] for x in stat_trace[:vis_stat_end]}
        div_count = len(drs_set ^ stat_set)
        if len(drs_set - stat_set) < 4 or stat_len < 6:
            continue

        bonus = 200.0 if (fail_outcome == "collision" and stat_len <= 30) else 150.0
        score = bonus + 12.0 * blk_in_box + 8.0 * div_count + drs_len - (0.3 * stat_len if fail_outcome == "collision" else 0.0)
        if score > best_score:
            best_score = score
            best_case = (seed, subtask_start_env.episode_steps, drs_trace, stat_trace, fail_outcome)

    assert best_case is not None, "Could not find a clean qualitative divergence case!"
    seed, t0, drs_trace, stat_trace, stat_outcome = best_case
    st0 = drs_trace[0]
    drs_len = len(drs_trace) - 1
    stat_len = len(stat_trace) - 1
    print(
        f"  Selected case: seed={seed}, t0={t0}, pos={st0['pos']} -> subgoal={st0['subgoal']} (loaded={st0['loaded']}), "
        f"DRS finished in {drs_len} steps, Static-A* {stat_outcome} at +{stat_len} steps",
        flush=True,
    )
    with open(os.path.join(RES_BN, "fig8_case.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": seed, "t0": t0, "start_pos": list(st0["pos"]), "subgoal": list(st0["subgoal"]),
            "loaded": st0["loaded"], "drs_steps": drs_len, "static_outcome": stat_outcome,
            "static_steps": stat_len, "drs_path": [list(x["pos"]) for x in drs_trace],
            "static_path": [list(x["pos"]) for x in stat_trace[:min(len(stat_trace), max(drs_len + 6, 26))]],
        }, f, indent=2)

    # Compute D* Lite bounded potential field Phi(s, t0) across all passable cells at snapshot t0
    env = SingleAGVRMFSEnv("Layout-2", obstacle_mode="bottleneck_blockage")
    pot_engine = PotentialEngine(env, mode="dynamic_dstar_decoupled", omega=2.0, gamma=0.95)
    phi_grid = np.full((env.H, env.W), np.nan, dtype=float)
    for r in range(1, env.H + 1):
        for c in range(1, env.W + 1):
            if env.is_passable(r, c, loaded=st0["loaded"], subgoal=st0["subgoal"], obs_tuple=st0["obs_tuple"]):
                d = pot_engine.get_distance((r, c), st0["obs_tuple"], st0["subgoal"], st0["loaded"])
                if d < 1e8:
                    phi_grid[r - 1, c - 1] = -pot_engine.omega * min(d, pot_engine.g_cap) / pot_engine.g_max

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Helper to draw Layout-2 base map
    def draw_grid_base(ax: plt.Axes, obs_tuple: Tuple[Tuple[int, int], ...], blk_cells: Tuple[Tuple[int, int], ...]) -> None:
        blk_set = set(blk_cells)
        patrol_set = set(obs_tuple) - blk_set
        for r in range(1, env.H + 1):
            for c in range(1, env.W + 1):
                ct = env.cell_type[r, c]
                x0, y0 = c - 0.5, r - 0.5
                if (r, c) == st0["subgoal"]:
                    ax.add_patch(patches.Rectangle((x0, y0), 1, 1, facecolor="#2a9d8f", edgecolor="#1b6b61", lw=0.8, zorder=2))
                elif ct == 1:
                    fc = "#cbd5e1" if st0["loaded"] else "#e2e8f0"
                    ax.add_patch(patches.Rectangle((x0, y0), 1, 1, facecolor=fc, edgecolor="#94a3b8", lw=0.45, zorder=1))
                elif ct == 2:
                    ax.add_patch(patches.Rectangle((x0, y0), 1, 1, facecolor="#475569", edgecolor="#334155", lw=0.5, zorder=1))
                if (r, c) in blk_set:
                    ax.add_patch(patches.Rectangle((x0, y0), 1, 1, facecolor="#fee2e2", edgecolor="#dc2626", hatch="///", lw=0.8, zorder=3))
                elif (r, c) in patrol_set:
                    ax.add_patch(patches.Rectangle((x0, y0), 1, 1, facecolor="#ffedd5", edgecolor="#ea580c", lw=1.0, zorder=3))
                    ax.text(c, r, "O", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#c2410c", zorder=4)
        ax.set_xlim(0.5, env.W + 0.5)
        ax.set_ylim(env.H + 0.5, 0.5)
        ax.set_xticks(range(1, env.W + 1))
        ax.set_yticks(range(1, env.H + 1))
        ax.tick_params(labelsize=7.0)
        ax.set_aspect("equal")
        ax.grid(True, which="major", color="#e5e7eb", linewidth=0.35, zorder=0)

    # Panel (a): D* Lite potential field heatmap
    cmap = LinearSegmentedColormap.from_list("dstar_phi", ["#1d3557", "#457b9d", "#a8dadc", "#f1faee"])
    masked = np.ma.masked_invalid(phi_grid)
    im = ax1.imshow(masked, cmap=cmap, extent=(0.5, env.W + 0.5, env.H + 0.5, 0.5), vmin=-4.0, vmax=0.0, zorder=1, alpha=0.88)
    draw_grid_base(ax1, st0["obs_tuple"], st0["blockage_cells"])
    ax1.scatter([st0["pos"][1]], [st0["pos"][0]], s=110, c="#f59e0b", edgecolors="#1f2937", linewidths=1.2, marker="o", zorder=6, label="AGV Start ($t_0$)")
    ax1.scatter([st0["subgoal"][1]], [st0["subgoal"][0]], s=120, c="#10b981", edgecolors="#064e3b", linewidths=1.2, marker="*", zorder=6, label="Current Subgoal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.set_label(r"Bounded D* Lite Potential $\Phi(s, t_0)$", fontsize=8.8)
    ax1.set_title(f"(a) D* Lite dynamic potential field at $t_0={t0}$ (seed {seed})", fontweight="bold")
    ax1.set_xlabel("Grid Column $x$")
    ax1.set_ylabel("Grid Row $y$")

    # Panel (b): Trajectory comparison
    draw_grid_base(ax2, st0["obs_tuple"], st0["blockage_cells"])
    drs_pts = [x["pos"] for x in drs_trace]
    vis_stat_end = len(stat_trace) if (stat_outcome == "collision" and stat_len <= 30) else min(len(stat_trace), max(drs_len + 8, 28))
    stat_pts = [x["pos"] for x in stat_trace[:vis_stat_end]]

    dx_pts = [p[1] - 0.12 for p in drs_pts]
    dy_pts = [p[0] - 0.12 for p in drs_pts]
    sx_pts = [p[1] + 0.12 for p in stat_pts]
    sy_pts = [p[0] + 0.12 for p in stat_pts]

    stat_label = "Collision" if stat_outcome == "collision" else f"Timeout ({stat_len} steps, first {len(stat_pts)-1} shown)"
    ax2.plot(dx_pts, dy_pts, color="#0f766e", linewidth=2.3, marker="o", markersize=3.5, zorder=5, label=f"DRS-DQN (Detour, {drs_len} steps, Success)")
    ax2.plot(sx_pts, sy_pts, color="#b91c1c", linewidth=2.1, linestyle="--", marker="s", markersize=3.5, zorder=5, label=f"Static-A* Guided ({stat_label})")
    ax2.scatter([st0["pos"][1]], [st0["pos"][0]], s=110, c="#f59e0b", edgecolors="#1f2937", linewidths=1.2, marker="o", zorder=7, label="Shared Start ($t_0$)")
    ax2.scatter([st0["subgoal"][1]], [st0["subgoal"][0]], s=130, c="#10b981", edgecolors="#064e3b", linewidths=1.2, marker="*", zorder=7, label="Subgoal")
    ax2.scatter([sx_pts[-1]], [sy_pts[-1]], s=120, c="#dc2626", linewidths=2.2, marker="X", zorder=8, label="Static-A* Failure / Trap")

    blk_patch = patches.Patch(facecolor="#fee2e2", edgecolor="#dc2626", hatch="///", label="Aisle Blockage")
    st_patch = patches.Patch(facecolor="#cbd5e1", edgecolor="#94a3b8", label="Forbidden Station (Loaded)")
    handles, labels = ax2.get_legend_handles_labels()
    handles.extend([blk_patch, st_patch])
    ax2.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        fontsize=7.3,
        frameon=True,
        framealpha=0.96,
        ncol=2,
    )
    ax2.set_title("(b) Trajectory comparison under bottleneck aisle blockages", fontweight="bold")
    ax2.set_xlabel("Grid Column $x$")
    ax2.set_ylabel("Grid Row $y$")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig8_trajectory_potential")


def plot_net_arch() -> None:
    print("=== Plotting Network Architecture Diagram ===", flush=True)
    fig, ax = plt.subplots(figsize=(12.4, 4.4))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#f8fafc", ec="#264653", tc="#0f172a", lw=1.2):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=tc, zorder=4)
        if sub:
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.1, color="#334155", zorder=4)

    def arrow(x1, y1, x2, y2, col="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.3", color=col, lw=1.25), zorder=2)

    # Backbone row (y=2.25)
    box(0.15, 1.85, 1.45, 1.15, "6-Channel Input", "(B, 6, H, W)\nVLM, FLM, CLM,\nTLM, CoordX/Y", fc="#eef2f7", ec="#457b9d")
    box(1.90, 1.95, 1.45, 0.95, "Conv1 Block", "3×3, 6→32, s=1\nGN(4) + ReLU\n(B, 32, H, W)", fc="#e6f4f1", ec="#2a9d8f")
    box(3.65, 1.95, 1.50, 0.95, "Dilated Conv2", "3×3, 32→64, d=2\nGN(8) + ReLU\n(B, 64, H, W)", fc="#e6f4f1", ec="#2a9d8f")
    box(5.45, 1.95, 1.45, 0.95, "ResBlock 1", "2×(3×3, 64, d=1)\nGN(8) + Skip\n(B, 64, H, W)", fc="#e6f4f1", ec="#2a9d8f")
    box(7.20, 1.95, 1.45, 0.95, "ResBlock 2", "2×(3×3, 64, d=2)\nGN(8) + Skip\n(B, 64, H, W)", fc="#e6f4f1", ec="#2a9d8f")

    arrow(1.66, 2.42, 1.84, 2.42)
    arrow(3.41, 2.42, 3.59, 2.42)
    arrow(5.21, 2.42, 5.39, 2.42)
    arrow(6.96, 2.42, 7.14, 2.42)

    # Readout branches (x=9.05)
    box(9.05, 3.25, 1.55, 0.85, "Ego Mask Readout", "sum(Feat $\\odot$ CLM)\n→ f_ego (B, 64)", fc="#fef3c7", ec="#d97706")
    box(9.05, 2.00, 1.55, 0.85, "Goal Mask Readout", "sum(Feat $\\odot$ TLM)\n→ f_goal (B, 64)", fc="#fef3c7", ec="#d97706")
    box(9.05, 0.55, 1.55, 1.05, "Coarse Global Pool", "1×1 Conv(64→8)+ReLU\nAdapAvgPool(4×4)\n→ f_coarse (B, 128)", fc="#fef3c7", ec="#d97706")

    arrow(8.71, 2.65, 8.99, 3.65)
    arrow(8.71, 2.42, 8.99, 2.42)
    arrow(8.71, 2.18, 8.99, 1.08)

    # Skip dashed cues from Input CLM/TLM
    ax.annotate("", xy=(9.05, 3.92), xytext=(0.88, 3.06),
                arrowprops=dict(arrowstyle="-|>,head_width=0.15", color="#94a3b8", lw=0.9, ls="--", connectionstyle="arc3,rad=-0.12"), zorder=1)
    ax.text(4.85, 3.92, "Spatial Mask Routing (CLM & TLM, Layout-Agnostic)", fontsize=7.6, color="#64748b", ha="center", style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=2)

    # Concat + FC + Dueling Head
    box(10.88, 2.85, 1.35, 0.90, "Concat + FC", "[f_ego; f_goal; f_coarse]\n256 → 128 + ReLU", fc="#ede9fe", ec="#7b6d9e")
    box(10.88, 1.55, 1.35, 0.95, "Dueling Head", "V(s): 128 → 1\nA(s,a): 128 → 4", fc="#fee2e2", ec="#c95b48")
    box(10.88, 0.30, 1.35, 0.90, "Q(s, a) Output", "V + (A − mean A)\n4 Discrete Actions", fc="#264653", ec="#1a313a", tc="white")
    # Override sub text color inside dark box
    ax.texts[-1].set_color("#e2e8f0")

    arrow(10.66, 3.65, 10.84, 3.40)
    arrow(10.66, 2.42, 10.84, 3.20)
    arrow(10.66, 1.08, 10.84, 3.00)
    arrow(11.55, 2.79, 11.55, 2.56)
    arrow(11.55, 1.49, 11.55, 1.26)

    ax.set_title("Layout-Agnostic Multi-Scale Dilated ResNet + Dueling Q-Network Architecture", fontsize=11.0, fontweight="bold", pad=8)
    save_fig(fig, "fig_net_arch")


def plot_updated_fig6() -> None:
    print("=== Updating 3-panel Fig. 6 ===", flush=True)
    with open(os.path.join(RES_V2, "summary_report.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(RES_240K, "summary_240k.json"), "r", encoding="utf-8") as f:
        summary_240k = json.load(f)
    with open(os.path.join(RES_240K, "summary_240k_decoupled.json"), "r", encoding="utf-8") as f:
        summary_240k_dec = json.load(f)
    with open(os.path.join(RES_BN, "summary_bottleneck.json"), "r", encoding="utf-8") as f:
        summary_bn = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.65))

    def load_run(run_id: str, folder: str) -> Dict:
        with open(os.path.join(folder, f"{run_id}.json"), "r", encoding="utf-8") as f:
            return json.load(f)

    def draw_panel(ax, title, order, stats_dict, pvals, ref_key, prefix, folder_fn, note_text, ymax=136):
        x = np.arange(len(order))
        w = 0.34
        tcr_means = [stats_dict[c]["tcr_mean"] for c, _ in order]
        tcr_sds = [stats_dict[c]["tcr_sd"] for c, _ in order]
        esr_means = [stats_dict[c]["esr_mean"] for c, _ in order]
        esr_sds = [stats_dict[c]["esr_sd"] for c, _ in order]

        ax.bar(x - w / 2, tcr_means, yerr=tcr_sds, capsize=3.0, width=w, color=PALETTE["navy"], edgecolor="#1a313a", linewidth=0.8, error_kw={"lw": 0.95}, label="Test TCR (%)")
        ax.bar(x + w / 2, esr_means, yerr=esr_sds, capsize=3.0, width=w, color=PALETTE["teal"], edgecolor="#1e756a", linewidth=0.8, error_kw={"lw": 0.95}, label="Test ESR (%)")

        offsets = [-0.06, 0.0, 0.06]
        for i, (cfg, _) in enumerate(order):
            seed_tcrs = [load_run(f"{prefix}_{cfg}_s{s}", folder_fn(cfg))["test"]["tcr"] for s in (2023, 2024, 2025)]
            for dx, yv in zip(offsets, seed_tcrs):
                lbl = "Seed TCR" if (i == 0 and dx == 0.0) else None
                ax.scatter(i - w / 2 + dx, yv, s=20, facecolor="white", edgecolor="#1a313a", linewidth=1.0, zorder=5, label=lbl)

            top_y = min(ymax - 16, max(tcr_means[i] + tcr_sds[i], max(seed_tcrs)) + 2.0)
            if cfg == ref_key:
                txt = f"{tcr_means[i]:.1f}±{tcr_sds[i]:.1f}"
            else:
                p = pvals[cfg]
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
                txt = f"{tcr_means[i]:.1f}±{tcr_sds[i]:.1f}\n({sig})"
            ax.text(i - w / 2, top_y, txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#222222")

        ax.text(
            0.5, 0.96, note_text,
            transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color="#7f1d1d",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e2b4b4", linewidth=0.7),
        )
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, ymax)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)

    order_6 = [
        ("drs_dqn",      "DRS-DQN\n(Coupled)"),
        ("no_per",       "DRS-DQN\nw/o PER"),
        ("static_astar", "Static-A*\nGuided"),
        ("apf_dueling",  "APF-\nDueling"),
        ("base_dueling", "Base\nDueling"),
        ("mismatched",   "Mismatched\nPBRS"),
    ]
    sb180 = summary["layout2_dynamic_blockage_3seed"]
    draw_panel(
        ax1,
        "(a) Mild k=3 blockage (180k steps, 7.11% conflict)",
        order_6, sb180, sb180["wilcoxon_p_vs_drs"], "drs_dqn", "B_Layout-2",
        lambda c: RES_OLD if c in ("apf_dueling", "base_dueling") else RES_V2,
        "vs Coupled: w/o PER p=0.015*, APF p=0.0028**, Base p=1.1e-7***",
    )

    stats_240 = dict(summary_240k)
    stats_240["drs_dqn_decoupled"] = summary_240k_dec["drs_dqn_decoupled"]
    order_240_7 = [
        ("drs_dqn_decoupled", "DRS-DQN\n(Ours)"),
        ("drs_dqn",           "w/o\nDecoupl."),
        ("no_per",            "w/o\nPER"),
        ("static_astar",      "Static-A*\nGuided"),
        ("apf_dueling",       "APF-\nDueling"),
        ("base_dueling",      "Base\nDueling"),
        ("mismatched",        "Mismatch\nPBRS"),
    ]
    draw_panel(
        ax2,
        "(b) Mild k=3 blockage (240k steps, 7.11% conflict)",
        order_240_7, stats_240, summary_240k_dec["wilcoxon_p_vs_decoupled"], "drs_dqn_decoupled", "B240k_Layout-2",
        lambda c: RES_240K,
        "vs Ours: Mismatch p=1.4e-9***, w/o PER p=2.7e-9***, APF/Base p≤5.1e-5***",
    )

    draw_panel(
        ax3,
        "(c) High-conflict bottleneck (240k steps, 20.10% conflict)",
        order_240_7, summary_bn, summary_bn["wilcoxon_p_vs_drs"], "drs_dqn_decoupled", "BN240k_Layout-2",
        lambda c: RES_BN,
        "vs Ours: Static-A* p=2.4e-5***, w/o Decoupl. p=3.2e-6***, Mismatch p=4.9e-17***",
        ymax=86,
    )

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig6_ablation_baselines")


if __name__ == "__main__":
    fm_path = os.path.join(RES_BN, "failure_modes.json")
    if not os.path.exists(fm_path):
        compute_all_failure_modes()
    else:
        print(f"[SKIP] {fm_path} already exists.", flush=True)
    find_and_plot_fig8()
    plot_net_arch()
    plot_updated_fig6()
    print("All APIN extras generated successfully.")
