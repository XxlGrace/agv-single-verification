#!/usr/bin/env python3
"""Offline replay of recorded traces: PNG keyframes, GIF/MP4 animation, HTML player.

The player reads trace data only; it never runs policy inference again.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import sys
from collections import defaultdict
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from layouts import get_layout  # noqa: E402
from trace_core import STAGE_NAMES, read_episode  # noqa: E402

ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_VEC = ((-1, 0), (1, 0), (0, -1), (0, 1))

COLORS = {
    "track": "#f5f5f5", "shelf": "#cfe2f3", "pick": "#f9cb9c",
    "blockage": "#4d4d4d", "patrol": "#d62728", "subgoal": "#f1c40f",
    "empty": "#1f77b4", "loaded": "#8e44ad", "trail": "#2b8cbe",
}


def find_run_dir(traces_root, train_seed, run_id=None):
    if run_id:
        p = os.path.join(traces_root, run_id)
        if os.path.isdir(p):
            return p
    for d in sorted(os.listdir(traces_root)):
        p = os.path.join(traces_root, d)
        if not os.path.isdir(p):
            continue
        files = [f for f in os.listdir(p) if f.startswith("test_") and f.endswith(".jsonl.gz")]
        if not files:
            continue
        files.sort()
        meta, _, _ = read_episode(os.path.join(p, files[0]))
        if meta and int(meta.get("train_seed", -1)) == int(train_seed):
            return p
    raise FileNotFoundError(f"no run folder for train_seed={train_seed} under {traces_root}")


def load_window(traces_root, train_seed, test_seed, start, end, run_id=None):
    run_dir = find_run_dir(traces_root, train_seed, run_id)
    path = os.path.join(run_dir, f"test_{test_seed}.jsonl.gz")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    meta, steps, summary = read_episode(path)
    n = len(steps)
    start = max(1, int(start))
    end = min(n, int(end))
    if start > end:
        raise ValueError(f"empty window {start}..{end} (episode length {n})")
    # include one pre-window frame is represented by first step's pre-state
    window = steps[start - 1:end]
    return meta, window, summary, run_dir, n


def layout_info(layout_name="Layout-2"):
    spec = get_layout(layout_name)
    cell = [[0] * spec.W for _ in range(spec.H)]
    for r, c in spec.stations:
        cell[r - 1][c - 1] = 1
    for r, c in spec.picks:
        cell[r - 1][c - 1] = 2
    return {"H": spec.H, "W": spec.W, "cell_type": cell,
            "stations": [list(x) for x in spec.stations],
            "picks": [list(x) for x in spec.picks],
            "obs_track": [list(x) for x in spec.obs_track]}


def frame_state(meta, window, idx):
    """idx=0 initial (pre-state of first record); idx>=1 post-state of record idx-1."""
    if idx == 0:
        s = window[0]
        return {
            "t": int(s["t"]) - 1, "pos": s["pos"], "subgoal": s["subgoal"], "loaded": s["loaded"],
            "patrol": s["patrol"], "blockage": s["blockage_cells"], "task_idx": s["task_idx"],
            "stage": s["stage"], "subgoals_done": s["subgoals_done"], "action": None,
            "pre_pos": None, "candidate": None, "done": False, "illegal": False, "timeout": False,
            "completed_all": False, "fine_reason": None, "author_reason": None, "event": "start",
            "trail": [s["pos"]], "raw_reward": None, "flags": {},
        }
    s = window[idx - 1]
    trail = [window[0]["pos"]] + [x["pos_next"] for x in window[:idx]]
    return {
        "t": int(s["t"]), "pos": s["pos_next"], "subgoal": s["subgoal_next"], "loaded": s["loaded_next"],
        "patrol": s["patrol_next"], "blockage": s["blockage_cells_next"], "task_idx": s["task_idx_next"],
        "stage": s["stage_next"], "subgoals_done": s["subgoals_done_next"], "action": s["action_name"],
        "action_id": s["action_id"], "pre_pos": s["pos"], "candidate": s["candidate_pos"],
        "pre_stage": s["stage"], "pre_loaded": s["loaded"], "pre_subgoal": s["subgoal"],
        "pre_task_idx": s["task_idx"], "pre_subgoals_done": s["subgoals_done"],
        "done": s["done"], "illegal": s["illegal"], "timeout": s["timeout"],
        "completed_all": s["completed_all"], "fine_reason": s["fine_reason"],
        "author_reason": s["author_reason"], "event": s["event"],
        "raw_reward": s["raw_reward"], "flags": s.get("flags", {}),
        "scheduled_resample_step": s.get("scheduled_resample_step", False),
        "blockage_changed": s.get("blockage_changed", False),
        "trail": trail, "final_t": n_steps_total(meta, window, idx),
    }


def n_steps_total(meta, window, idx):
    return int(window[-1]["t"])


def reason_text(st):
    if not st["done"]:
        return "running"
    if st["completed_all"]:
        return "success (completed_all=True, 150/150 subgoals)"
    if st["timeout"]:
        return f"F5 timeout (subgoal_steps=128) | author={st['author_reason']}"
    if st["illegal"]:
        flags = st["flags"]
        extra = ""
        if st["fine_reason"] == "F2" and flags.get("static_subtype"):
            extra = f" [{flags['static_subtype']}]"
        return f"{st['fine_reason']} illegal{extra} | author={st['author_reason']}"
    return f"{st['fine_reason']} | author={st['author_reason']}"


def draw_frame_on_ax(ax_info, ax_map, meta, window, layout, idx):
    st = frame_state(meta, window, idx)
    H, W = layout["H"], layout["W"]
    ax_map.clear()
    ax_map.set_xlim(-0.6, W + 0.6); ax_map.set_ylim(H + 0.6, -0.6)
    ax_map.set_aspect("equal"); ax_map.set_xticks([]); ax_map.set_yticks([])
    for r in range(H):
        for c in range(W):
            ct = layout["cell_type"][r][c]
            fc = COLORS["track"] if ct == 0 else (COLORS["shelf"] if ct == 1 else COLORS["pick"])
            ax_map.add_patch(Rectangle((c + 0.5, r + 0.5), 1, 1, facecolor=fc, edgecolor="#c8c8c8", linewidth=0.35, zorder=1))
    # row/col labels
    for c in range(W):
        ax_map.text(c + 1, 0.25, str(c + 1), ha="center", va="center", fontsize=5.5, color="#555555")
    for r in range(H):
        ax_map.text(0.25, r + 1, str(r + 1), ha="center", va="center", fontsize=5.5, color="#555555")
    # blockage cells
    for (br, bc) in st["blockage"]:
        ax_map.add_patch(Rectangle((bc - 0.5, br - 0.5), 1, 1, facecolor=COLORS["blockage"], edgecolor="#222222",
                                   linewidth=0.5, alpha=0.88, zorder=3))
        ax_map.plot([bc - 0.25, bc + 0.25], [br - 0.25, br + 0.25], color="white", lw=0.6, zorder=4)
        ax_map.plot([bc - 0.25, bc + 0.25], [br + 0.25, br - 0.25], color="white", lw=0.6, zorder=4)
    # patrol triangle
    for (pr, pc) in st["patrol"]:
        ax_map.plot(pc, pr, marker="^", markersize=11, color=COLORS["patrol"], markeredgecolor="black",
                    markeredgewidth=0.7, zorder=6)
    # subgoal star
    sr, sc = st["subgoal"]
    ax_map.plot(sc, sr, marker="*", markersize=17, color=COLORS["subgoal"], markeredgecolor="#7f6000",
                markeredgewidth=0.8, zorder=5)
    # trail
    tr = st["trail"]
    if len(tr) > 1:
        ax_map.plot([p[1] for p in tr], [p[0] for p in tr], color=COLORS["trail"], alpha=0.45, lw=1.6, zorder=4)
    # AGV
    pr, pc = st["pos"]
    agv_color = COLORS["loaded"] if st["loaded"] else COLORS["empty"]
    ax_map.plot(pc, pr, marker="o", markersize=15, color=agv_color, markeredgecolor="black",
                markeredgewidth=1.1, zorder=8)
    ax_map.text(pc, pr, "L" if st["loaded"] else "E", ha="center", va="center", color="white", fontsize=6.5,
                fontweight="bold", zorder=9)
    # action arrow / illegal marker
    if st["action"] is not None:
        p = st["pre_pos"]
        if st["illegal"]:
            q = st["candidate"]
            ax_map.annotate("", xy=(q[1], q[0]), xytext=(p[1], p[0]),
                            arrowprops=dict(arrowstyle="->", color="red", lw=1.6, linestyle="--"), zorder=9)
            ax_map.plot(q[1], q[0], marker="X", markersize=13, color="#ffd400", markeredgecolor="black",
                        markeredgewidth=0.9, zorder=12, clip_on=False)
            if st["fine_reason"] == "F4":
                ax_map.annotate("", xy=(p[1], p[0]), xytext=(q[1], q[0]),
                                arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.4, linestyle=":"), zorder=9)
        else:
            q = st["pos"]
            ax_map.annotate("", xy=(q[1], q[0]), xytext=(p[1], p[0]),
                            arrowprops=dict(arrowstyle="->", color="#1f3864", lw=1.5), zorder=10)
    # legend below map
    handles = [Patch(facecolor=COLORS["track"], edgecolor="#999999", label="Track"),
               Patch(facecolor=COLORS["shelf"], edgecolor="#999999", label="Shelf"),
               Patch(facecolor=COLORS["pick"], edgecolor="#999999", label="Picking"),
               Patch(facecolor=COLORS["blockage"], label="Blockage (dynamic)"),
               plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=COLORS["patrol"], markersize=8, label="Patrol"),
               plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=COLORS["subgoal"], markersize=11, label="Subgoal"),
               plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["empty"], markersize=8, label="AGV empty"),
               plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["loaded"], markersize=8, label="AGV loaded")]
    ax_map.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=5.6,
                  frameon=False, handlelength=1.2, columnspacing=0.8)
    ax_map.set_title(f"Layout-2 (16x16) | {meta['run_id']} | test seed {meta['test_seed']} | t={st['t']}",
                     fontsize=9.5, pad=5)
    # info panel
    ax_info.clear(); ax_info.axis("off")
    total_sub = 3 * int(meta["N_task"])
    tcr = 100.0 * st["subgoals_done"] / total_sub
    stage_pre = STAGE_NAMES[st["pre_stage"]] if "pre_stage" in st else STAGE_NAMES[st["stage"]]
    stage_post = STAGE_NAMES[st["stage"]]
    lines = [
        f"run_id            : {meta['run_id']}  (train seed {meta['train_seed']})",
        f"test seed         : {meta['test_seed']}",
        f"time step t       : {st['t']} / {int(meta.get('N_task', 50)) * 0 + int(window[-1]['t'])}",
        f"task_idx (0-based): {st['task_idx']}  (display task {min(st['task_idx'] + 1, int(meta['N_task']))}/{meta['N_task']})",
        f"stage             : {stage_pre} -> {stage_post}",
        f"loaded            : {st.get('pre_loaded', st['loaded'])} -> {st['loaded']}",
        f"position          : {st.get('pre_pos', st['pos'])} -> {st['pos']}",
        f"action            : {st['action'] if st['action'] else '(initial frame)'}"
        + (f"  candidate={st['candidate']}" if st['candidate'] else ""),
        f"subgoal           : {st.get('pre_subgoal', st['subgoal'])} -> {st['subgoal']}",
        f"subgoals_done     : {st['subgoals_done']} / {total_sub}  (TCR = {tcr:.2f}%)",
        f"event             : {st['event']}",
        f"raw reward        : {st['raw_reward']}",
        f"done              : {st['done']}",
        f"termination       : {reason_text(st)}",
        f"blockage cells    : {len(st['blockage'])}  changed={st.get('blockage_changed', False)}  resample={st.get('scheduled_resample_step', False)}",
        f"patrol            : {st['patrol']}",
    ]
    ax_info.text(0.0, 0.99, "\n".join(lines), va="top", ha="left", fontsize=8.3,
                 family="DejaVu Sans Mono", transform=ax_info.transAxes, linespacing=1.45)
    return st


def render_png(meta, window, idx, out_path):
    layout = layout_info(meta.get("layout", "Layout-2"))
    fig = plt.figure(figsize=(9.8, 7.6), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.08)
    ax_map = fig.add_subplot(gs[0, 0]); ax_info = fig.add_subplot(gs[0, 1])
    draw_frame_on_ax(ax_info, ax_map, meta, window, layout, idx)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.12)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_animation(meta, window, out_path, fps=2.0, fmt="gif"):
    layout = layout_info(meta.get("layout", "Layout-2"))
    fig = plt.figure(figsize=(9.8, 6.9), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.06)
    ax_map = fig.add_subplot(gs[0, 0]); ax_info = fig.add_subplot(gs[0, 1])
    nframes = len(window) + 1
    def update(i):
        draw_frame_on_ax(ax_info, ax_map, meta, window, layout, i)
        return []
    anim = FuncAnimation(fig, update, frames=nframes, interval=1000.0 / max(fps, 0.1), blit=False, repeat=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if fmt == "mp4":
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found; use --format gif or png")
        from matplotlib.animation import FFMpegWriter
        anim.save(out_path, writer=FFMpegWriter(fps=fps), dpi=130)
    else:
        anim.save(out_path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:16px;color:#222;background:#fff}
.wrap{display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start}
canvas{background:#fff;border:1px solid #ccc}
.panel{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;line-height:1.55;min-width:330px}
.controls{display:flex;gap:8px;align-items:center;margin:10px 0;flex-wrap:wrap}
button{padding:5px 11px;cursor:pointer}
h2{font-size:17px;margin:0 0 8px 0}
.small{font-size:12px;color:#555}
</style></head><body>
<h2>__TITLE__</h2>
<div class="small">Trace window steps __START__–__END__ (episode length __EPLEN__). Frames are read directly from recorded JSONL.GZ; no policy inference.</div>
<div class="wrap">
<div>
<canvas id="cv" width="620" height="620"></canvas>
<div class="controls">
<button id="btnPrev">◀ Prev</button>
<button id="btnPlay">Play</button>
<button id="btnNext">Next ▶</button>
<input id="slider" type="range" min="0" max="__MAXIDX__" value="0" style="width:220px">
<select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
<span id="frameLabel"></span>
</div>
<div id="info" class="panel"></div>
</div>
</div>
<script>
const DATA = __DATA_JSON__;
const STAGES = ["Pickup","Delivery","Return"];
const ANAME = ["Up","Down","Left","Right"];
const COLORS = {track:"#f5f5f5",shelf:"#cfe2f3",pick:"#f9cb9c",blockage:"#4d4d4d",patrol:"#d62728",subgoal:"#f1c40f",empty:"#1f77b4",loaded:"#8e44ad",trail:"#2b8cbe"};
const META = DATA.meta, LAYOUT = DATA.layout, WIN = DATA.window;
const W = LAYOUT.W, H = LAYOUT.H;
const nSteps = WIN.length + 1;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const cell = 34, ox = 34, oy = 30;
function stateAt(idx){
  if(idx===0){
    const s=WIN[0];
    return {t:s.t-1,pos:s.pos,subgoal:s.subgoal,loaded:s.loaded,patrol:s.patrol,blockage:s.blockage_cells,stage:s.stage,task_idx:s.task_idx,subgoals_done:s.subgoals_done,action:null,pre_pos:null,candidate:null,done:false,illegal:false,timeout:false,completed_all:false,fine_reason:null,author_reason:null,event:"start",raw_reward:null,flags:{},trail:[s.pos],pre_stage:s.stage,pre_loaded:s.loaded,pre_subgoal:s.subgoal,blockage_changed:false,scheduled_resample_step:false};
  }
  const s=WIN[idx-1];
  const trail=[WIN[0].pos].concat(WIN.slice(0,idx).map(x=>x.pos_next));
  return {t:s.t,pos:s.pos_next,subgoal:s.subgoal_next,loaded:s.loaded_next,patrol:s.patrol_next,blockage:s.blockage_cells_next,stage:s.stage_next,task_idx:s.task_idx_next,subgoals_done:s.subgoals_done_next,action:s.action_name,action_id:s.action_id,pre_pos:s.pos,candidate:s.candidate_pos,pre_stage:s.stage,pre_loaded:s.loaded,pre_subgoal:s.subgoal,pre_task_idx:s.task_idx,pre_subgoals_done:s.subgoals_done,done:s.done,illegal:s.illegal,timeout:s.timeout,completed_all:s.completed_all,fine_reason:s.fine_reason,author_reason:s.author_reason,event:s.event,raw_reward:s.raw_reward,flags:s.flags||{},trail:trail,blockage_changed:s.blockage_changed,scheduled_resample_step:s.scheduled_resample_step};
}
function gx(c){return ox+(c-1)*cell+cell/2;}
function gy(r){return oy+(r-1)*cell+cell/2;}
function arrow(x1,y1,x2,y2,color,dash){
  ctx.save(); ctx.strokeStyle=color; ctx.fillStyle=color; ctx.lineWidth=2.2; if(dash) ctx.setLineDash([5,4]);
  ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke(); ctx.setLineDash([]);
  const ang=Math.atan2(y2-y1,x2-x1); const hl=9;
  ctx.beginPath(); ctx.moveTo(x2,y2);
  ctx.lineTo(x2-hl*Math.cos(ang-0.45), y2-hl*Math.sin(ang-0.45));
  ctx.lineTo(x2-hl*Math.cos(ang+0.45), y2-hl*Math.sin(ang+0.45));
  ctx.closePath(); ctx.fill(); ctx.restore();
}
function star(cx,cy,outer,inner,fill,stroke){
  ctx.save(); ctx.beginPath();
  for(let i=0;i<10;i++){ const r=i%2===0?outer:inner; const a=-Math.PI/2+i*Math.PI/5; const x=cx+r*Math.cos(a), y=cy+r*Math.sin(a); if(i===0)ctx.moveTo(x,y); else ctx.lineTo(x,y);}
  ctx.closePath(); ctx.fillStyle=fill; ctx.fill(); ctx.strokeStyle=stroke; ctx.lineWidth=1; ctx.stroke(); ctx.restore();
}
function draw(idx){
  const st=stateAt(idx);
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.fillStyle="#ffffff"; ctx.fillRect(0,0,cv.width,cv.height);
  ctx.font="11px sans-serif"; ctx.textAlign="center"; ctx.textBaseline="middle"; ctx.fillStyle="#555";
  for(let c=1;c<=W;c++) ctx.fillText(c, gx(c), oy-13);
  for(let r=1;r<=H;r++) ctx.fillText(r, ox-15, gy(r));
  for(let r=0;r<H;r++) for(let c=0;c<W;c++){
    const ct=LAYOUT.cell_type[r][c];
    ctx.fillStyle = ct===0?COLORS.track:(ct===1?COLORS.shelf:COLORS.pick);
    ctx.fillRect(ox+c*cell,oy+r*cell,cell,cell);
    ctx.strokeStyle="#c8c8c8"; ctx.lineWidth=0.7; ctx.strokeRect(ox+c*cell,oy+r*cell,cell,cell);
  }
  // trail
  if(st.trail.length>1){
    ctx.save(); ctx.strokeStyle=COLORS.trail; ctx.globalAlpha=0.55; ctx.lineWidth=3; ctx.beginPath();
    st.trail.forEach((p,i)=>{ const x=gx(p[1]),y=gy(p[0]); if(i===0)ctx.moveTo(x,y); else ctx.lineTo(x,y);});
    ctx.stroke(); ctx.restore();
  }
  // blockage
  st.blockage.forEach(p=>{
    const x=ox+(p[1]-1)*cell, y=oy+(p[0]-1)*cell;
    ctx.fillStyle=COLORS.blockage; ctx.fillRect(x+2,y+2,cell-4,cell-4);
    ctx.strokeStyle="#fff"; ctx.lineWidth=1.2; ctx.beginPath(); ctx.moveTo(x+8,y+8); ctx.lineTo(x+cell-8,y+cell-8); ctx.moveTo(x+cell-8,y+8); ctx.lineTo(x+8,y+cell-8); ctx.stroke();
  });
  // patrol
  st.patrol.forEach(p=>{
    const x=gx(p[1]), y=gy(p[0]);
    ctx.save(); ctx.fillStyle=COLORS.patrol; ctx.strokeStyle="#000"; ctx.lineWidth=1; ctx.beginPath();
    ctx.moveTo(x, y-12); ctx.lineTo(x+11, y+9); ctx.lineTo(x-11, y+9); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
  });
  // subgoal star
  star(gx(st.subgoal[1]), gy(st.subgoal[0]), 12, 5, COLORS.subgoal, "#7f6000");
  // action arrow / illegal X
  if(st.action!==null){
    const p=st.pre_pos;
    if(st.illegal){
      const q=st.candidate;
      arrow(gx(p[1]),gy(p[0]),gx(q[1]),gy(q[0]),"#e00000",true);
      ctx.save(); const x=gx(q[1]),y=gy(q[0]);
      ctx.strokeStyle="#000"; ctx.lineWidth=6; ctx.beginPath(); ctx.moveTo(x-9,y-9); ctx.lineTo(x+9,y+9); ctx.moveTo(x+9,y-9); ctx.lineTo(x-9,y+9); ctx.stroke();
      ctx.strokeStyle="#ffd400"; ctx.lineWidth=3; ctx.beginPath(); ctx.moveTo(x-9,y-9); ctx.lineTo(x+9,y+9); ctx.moveTo(x+9,y-9); ctx.lineTo(x-9,y+9); ctx.stroke(); ctx.restore();
      if(st.fine_reason==="F4") arrow(gx(q[1]),gy(q[0]),gx(p[1]),gy(p[0]),"#ff7f0e",false);
    } else {
      arrow(gx(p[1]),gy(p[0]),gx(st.pos[1]),gy(st.pos[0]),"#1f3864",false);
    }
  }
  // AGV
  const x=gx(st.pos[1]), y=gy(st.pos[0]);
  ctx.beginPath(); ctx.arc(x,y,13,0,2*Math.PI); ctx.fillStyle=st.loaded?COLORS.loaded:COLORS.empty; ctx.fill();
  ctx.strokeStyle="#000"; ctx.lineWidth=1.5; ctx.stroke();
  ctx.fillStyle="#fff"; ctx.font="bold 11px sans-serif"; ctx.fillText(st.loaded?"L":"E",x,y+0.5);
  // legend
  ctx.font="11px sans-serif"; ctx.textAlign="left"; ctx.textBaseline="middle";
  let lx=ox, ly=oy+H*cell+16; const items=[["track","Track"],["shelf","Shelf"],["pick","Picking"],["blockage","Blockage"],["patrol","Patrol"],["subgoal","Subgoal"],["empty","AGV empty"],["loaded","AGV loaded"]];
  items.forEach(it=>{
    ctx.fillStyle=COLORS[it[0]]; ctx.fillRect(lx,ly-6,11,11); ctx.strokeStyle="#666"; ctx.lineWidth=0.6; ctx.strokeRect(lx,ly-6,11,11);
    ctx.fillStyle="#222"; ctx.fillText(it[1], lx+15, ly); lx+=ctx.measureText(it[1]).width+30;
  });
  // info
  const totalSub=3*META.N_task; const tcr=100*st.subgoals_done/totalSub;
  const reason = !st.done ? "running" : (st.completed_all ? "success (completed_all=True, 150/150 subgoals)" : (st.timeout ? "F5 timeout (subgoal_steps=128) | author="+st.author_reason : (st.illegal ? st.fine_reason+" illegal"+(st.flags.static_subtype?" ["+st.flags.static_subtype+"]":"")+" | author="+st.author_reason : st.fine_reason+" | author="+st.author_reason)));
  const lines=[
    "run_id: "+META.run_id+"  (train seed "+META.train_seed+")",
    "test seed: "+META.test_seed,
    "t = "+st.t+" (window "+DATA.start+".."+DATA.end+"; episode length "+DATA.eplen+")",
    "task_idx (0-based): "+st.task_idx+"  (display task "+Math.min(st.task_idx+1,META.N_task)+"/"+META.N_task+")",
    "stage: "+STAGES[st.pre_stage]+" -> "+STAGES[st.stage],
    "loaded: "+st.pre_loaded+" -> "+st.loaded,
    "position: "+JSON.stringify(st.pre_pos||st.pos)+" -> "+JSON.stringify(st.pos),
    "action: "+(st.action? st.action+" ("+st.action_id+")  candidate="+JSON.stringify(st.candidate):"(initial frame)"),
    "subgoal: "+JSON.stringify(st.pre_subgoal||st.subgoal)+" -> "+JSON.stringify(st.subgoal),
    "subgoals_done: "+st.subgoals_done+"/"+totalSub+"  (TCR="+tcr.toFixed(2)+"%)",
    "event: "+st.event+"   raw_reward: "+st.raw_reward,
    "termination: "+reason,
    "blockage cells: "+st.blockage.length+"  changed="+st.blockage_changed+"  resample="+st.scheduled_resample_step,
    "patrol: "+JSON.stringify(st.patrol)
  ];
  document.getElementById("info").innerText=lines.join("\n");
  document.getElementById("frameLabel").innerText="frame "+(idx)+" / "+(nSteps-1);
  document.getElementById("slider").value=idx;
}
let cur=0, timer=null;
const slider=document.getElementById("slider");
slider.max=nSteps-1;
function render(i){ cur=Math.max(0,Math.min(nSteps-1,i)); draw(cur); }
document.getElementById("btnPrev").onclick=()=>render(cur-1);
document.getElementById("btnNext").onclick=()=>render(cur+1);
function stopPlay(){ if(timer){clearInterval(timer); timer=null; document.getElementById("btnPlay").innerText="Play";} }
document.getElementById("btnPlay").onclick=()=>{
  if(timer){ stopPlay(); return; }
  document.getElementById("btnPlay").innerText="Pause";
  const sp=parseFloat(document.getElementById("speed").value);
  timer=setInterval(()=>{ if(cur>=nSteps-1){stopPlay(); return;} render(cur+1); }, 900/sp);
};
document.getElementById("speed").onchange=()=>{ if(timer){ stopPlay(); document.getElementById("btnPlay").click(); } };
slider.oninput=()=>{ stopPlay(); render(parseInt(slider.value)); };
render(0);
</script></body></html>
"""


def write_html(meta, window, summary, start, end, eplen, out_path):
    data = {
        "meta": {k: meta[k] for k in ("run_id", "train_seed", "test_seed", "N_task", "layout", "checkpoint_sha256")},
        "layout": layout_info(meta.get("layout", "Layout-2")),
        "window": window,
        "start": start, "end": end, "eplen": eplen,
    }
    # compact but safe JSON inside script: escape </script>
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    title = f"Trace replay: {meta['run_id']} / test seed {meta['test_seed']} / steps {start}-{end}"
    html = HTML_TEMPLATE.replace("__TITLE__", escape(title)).replace("__DATA_JSON__", blob)
    html = html.replace("__MAXIDX__", str(len(window))).replace("__START__", str(start)).replace("__END__", str(end)).replace("__EPLEN__", str(eplen))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def save_trim_window(meta, window, summary, start, end, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(meta, separators=(",", ":")) + "\n")
        for s in window:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
        sm = dict(summary); sm["window_start"] = start; sm["window_end"] = end
        f.write(json.dumps(sm, separators=(",", ":")) + "\n")


def export_selected(args):
    cases = []
    with open(args.case_index, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cases.append(row)
    os.makedirs(args.out, exist_ok=True)
    exported = []
    for row in cases:
        cid = row["case_id"]
        train_seed = int(row["train_seed"]); test_seed = int(row["test_seed"])
        start = int(row["start_t"]); end = int(row["end_t"])
        run_id = row.get("run_id") or None
        meta, window, summary, run_dir, eplen = load_window(args.traces, train_seed, test_seed, start, end, run_id)
        # keyframes: comma/semicolon-separated times
        kf = []
        for tok in str(row.get("keyframes_t", "")).replace(",", ";").split(";"):
            tok = tok.strip()
            if tok:
                kf.append(int(tok))
        if not kf:
            kf = [start, (start + end) // 2, end]
        # PNG key frames
        for t in kf:
            idx = max(0, min(len(window), t - window[0]["t"] + 1))
            render_png(meta, window, idx, os.path.join(args.out, f"{cid}_t{t:04d}.png"))
        # GIF full window (cap fps for very long windows)
        fps = float(args.fps) if args.fps else 2.0
        if len(window) > 160:
            fps = max(fps, len(window) / 60.0)
        render_animation(meta, window, os.path.join(args.out, f"{cid}.gif"), fps=fps, fmt="gif")
        write_html(meta, window, summary, start, end, eplen, os.path.join(args.out, f"{cid}_player.html"))
        save_trim_window(meta, window, summary, start, end, os.path.join(args.out, f"{cid}_window.json.gz"))
        exported.append({"case_id": cid, "train_seed": train_seed, "test_seed": test_seed,
                         "start_t": start, "end_t": end, "files": [f"{cid}.gif", f"{cid}_player.html", f"{cid}_window.json.gz"]})
        print(f"[export] {cid}: t={start}-{end} frames={len(window)+1} fps={fps:.2f}", flush=True)
    with open(os.path.join(args.out, "media_index.json"), "w", encoding="utf-8") as f:
        json.dump(exported, f, indent=2, ensure_ascii=False)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--case-index", default=None)
    ap.add_argument("--export-selected", action="store_true")
    ap.add_argument("--out", default=None, help="Media/output directory (required for --export-selected)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--train-seed", type=int, default=None)
    ap.add_argument("--test-seed", type=int, default=None)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--format", choices=["png", "gif", "mp4", "html"], default="png")
    ap.add_argument("--frame-step", type=int, default=None, help="For PNG: time step t to render (default window end)")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    if args.export_selected:
        if not args.case_index or not args.out:
            print("--export-selected requires --case-index and --out", file=sys.stderr)
            return 2
        return export_selected(args)
    if args.out is None:
        args.out = "."
    if args.train_seed is None or args.test_seed is None:
        print("Direct replay requires --train-seed and --test-seed (or use --export-selected)", file=sys.stderr)
        return 2
    meta, _, summary, _, eplen = load_window(args.traces, args.train_seed, args.test_seed, 1, 1, args.run_id)
    end = args.end if args.end is not None else eplen
    meta, window, summary, run_dir, eplen = load_window(args.traces, args.train_seed, args.test_seed, args.start, end, args.run_id)
    if args.format == "html":
        out = args.output or os.path.join(args.out, f"{meta['run_id']}_s{args.test_seed}_t{args.start}-{end}.html")
        write_html(meta, window, summary, args.start, end, eplen, out)
        print(f"[html] {out}")
    elif args.format == "gif":
        out = args.output or os.path.join(args.out, f"{meta['run_id']}_s{args.test_seed}_t{args.start}-{end}.gif")
        fps = args.fps
        if len(window) > 160:
            fps = max(fps, len(window) / 60.0)
        render_animation(meta, window, out, fps=fps, fmt="gif")
        print(f"[gif] {out}")
    elif args.format == "mp4":
        out = args.output or os.path.join(args.out, f"{meta['run_id']}_s{args.test_seed}_t{args.start}-{end}.mp4")
        render_animation(meta, window, out, fps=args.fps, fmt="mp4")
        print(f"[mp4] {out}")
    else:
        t = args.frame_step if args.frame_step is not None else end
        idx = max(0, min(len(window), t - window[0]["t"] + 1))
        out = args.output or os.path.join(args.out, f"{meta['run_id']}_s{args.test_seed}_t{t:04d}.png")
        render_png(meta, window, idx, out)
        print(f"[png] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
