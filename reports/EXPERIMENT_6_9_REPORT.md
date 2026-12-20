# DRS-DQN 单机仓储实验 6–9：复现、可回放验证与失效归因报告

- 日期：2026-12-20
- 仓库：<https://github.com/XxlGrace/agv-single-verification>（public，分支 `main`；本地独立 Git 仓库同源）
- 实验对象：上游 `2047789253/DRS-DQN`，提交 `cb07284a5989e0aca40668a485a1ded41098844d`
- 范围：Layout-2，`bottleneck_blockage`，`drs_dqn_decoupled`（PER 开启，ω=2.0），240000 步 / 16 并行环境 / batch 128。**未修改上游算法与环境机制，未加入 LLM、LTLf 或动态任务修改。**

## 结论摘要

1. **三种子复现**：本地三个主运行（seed 2023/2024/2025）TCR = 65.77% / 57.81% / 24.25%，ESR = 45.0% / 35.0% / 5.0%，Len(成功回合每任务步数) = 68.49 / 69.44 / 73.37；主均值为 **TCR 49.27 ± 22.04%、ESR 28.33 ± 20.82%、Len 70.43 ± 2.59（3 seeds，ddof=1）**。与作者报告的 52.1±4.4 / 23.3±3.1 相比，均值差异不大但**种子方差极大**，逐种子差值从 +16.36pp 到 −32.83pp，不能把差异简单归因为硬件或种子波动。
2. **同机 2023 独立重跑不复现原 2023 运行**：`s2023_repeat1` 得 TCR 31.48%、ESR 5.0%，与 `s2023_main`（65.77%、45.0%）相差 −34.29pp / −40pp；两个运行脚本、配置、PyTorch/依赖版本与权重文件哈希均不同但来源一致，首次验证分歧出现在 24000 步（0.733% vs 0.600%），最终测试 100 个场景中 95 个不一致。**本环境下 GPU 训练不可逐位重复**（`cudnn.deterministic=False`；新运行期间同卡有另一用户约 20GB/97% 负载），具体原因未完全隔离，但足以说明“同 seed 即完全可复现”的假设不成立。
3. **评估链路可信**：3 个主模型 × 100 测试场景，A（训练 JSON）vs B（上游原评估重评）与 B vs C（带记录器评估）均 **300/300 通过**，三个逐回合数组最大绝对差均为 **0.0**（精确一致）。正式轨迹共 300 条（530475 步决策），无缺失、无重复、无未分类 `U`，全部完整性检查通过。
4. **失败归因（300 回合：85 成功 / 88 非法 / 127 超时 / 0 未解释）**：主要失败是 **F5 超时 127（42.33% 全部，59.07% 失败回合）** 与 **F3 动态顶点冲突 77（25.67% / 35.81%）**，F2 静态违规 11（3.67% / 5.12%），F1 越界 0，F4 交换判定 0。按阶段看 **Return 阶段失败率最高（142/7415 = 1.92%）且集中了 111/127 次超时**；Delivery 的每千步非法终止率最高（0.249/千步，54 次）。按位置看，F3 集中在第 14 行巡逻轨道；超时终点集中在上方第 1/4 行与第 10 行等通道位置。
5. **可复查案例**：`results/exp08/case_index.csv` 给出 4 类真实案例（正常完整一单、成功绕行/阻塞变化、非法终止、超时），含两 seed、时间窗、关键帧、GIF/HTML 播放器与精简轨迹窗口（见第 6 节）。

重点图：`figures/exp06/validation_tcr.png`、`figures/exp06/validation_esr.png`、`figures/exp09/fig_failure_types.png`、`figures/exp09/fig_stage_risk.png`、`figures/exp09/fig_spatial_risk.png`、`figures/exp08/case3_illegal_termination.gif`。

---

## 1. 实验设置与来源

| 项目 | 内容 |
|---|---|
| 上游仓库/提交 | `https://github.com/2047789253/DRS-DQN` @ `cb07284a5989e0aca40668a485a1ded41098844d` |
| 本仓库核心源文件 | `my_experiments/{env,layouts,agent,search_planners,run_bottleneck_suite,generate_apin_extras,test_dstar_potential}.py` 与上游逐字节一致（SHA-256 见 `results/exp06/baseline_manifest.json` 与 `UPSTREAM.md`） |
| 上游差异 | 无。新增的 `run_one.py`/`evaluate_traces.py`/`replay_trace.py`/`analyze_failures.py` 等仅记录、评估、汇总，不改 reward/动作/转移/更新/终止逻辑 |
| 服务器与设备 | 单卡 NVIDIA GeForce RTX 4090 24GB，驱动 555.42.06；Linux 6.8.0-149；Python 3.10.22（独立 conda 环境 `envs/drs_dqn`） |
| 关键版本 | torch 2.9.1+cu128（torch.version.cuda=12.8），cuDNN 91002，numpy 2.2.6，scipy 1.15.3，matplotlib 3.10.9，pillow 12.3.0，reportlab 5.1.0；`PYTHONNOUSERSITE=1` |
| 确定性设置 | `cudnn.deterministic=False`，`cudnn.benchmark=False`，`cuda.matmul.allow_tf32=False`，`cudnn.allow_tf32=True`，`float32_matmul_precision=highest`（运行时清单见服务器 `$RUNS/runtime_env.json`，脱敏摘要见 `baseline_manifest.json`） |
| 配置 | Layout-2/16×16，bottleneck_blockage，drs_dqn_decoupled（`dynamic_dstar_decoupled`, PER=True, ω=2.0, γ=0.95, lr 3e-4→1e-4(≥60%)→3e-5(≥85%), batch 128, buffer 50000, target sync 250, 16 envs, 每轮 buffer≥1000 后更新 2 次，预算 240000，ε 前30% 1→0.01、30–80% 0.01、80–100% 0） |
| 数据划分 | 训练 seeds 2023/2024/2025（复跑 2023 仅诊断）；验证 22023–22042（20 个）；测试 12023–12122（100 个），测试集仅用于最终评估/诊断，未用于选权重或改超参 |
| 选模 | 每 24000 步验证，`(TCR, ESR, −Len)` 最大化，`>=` 同分取较晚检查点；保存验证最优 `online_net.state_dict()`；step 0 只记录曲线 |
| 首次本地 2023 来源 | 实 验 5 首次运行，原文件保留在 `DRS-DQN/my_experiments` 未改动；只读副本登记于 `$RUNS/s2023_main`，JSON SHA-256 `88833d96…`，权重 SHA-256 `1baa342e…`，与 `run_meta.json`、`results/exp06/runs_index.json` 一致；“训练时版本未独立存证”，仅能确认当前文件哈希与该提交一致 |
| 作者数据 | 取自上游 `experiments/results_bottleneck/BN240k_Layout-2_drs_dqn_decoupled_s{2023,2024,2025}.json`（只读，哈希见 `baseline_manifest.json`），不计入本地均值 |
| 训练命令 | `python -u my_experiments/run_one.py --seed <seed> --run-id <id> --root $RUNS`（单进程隔离目录）；原 2023 用上游原命令 `--stage train --configs drs_dqn_decoupled --seeds 2023` |

**环境异常记录**：服务器镜像源默认安装的 torch 2.14.1 需要 CUDA 13 运行库而本机驱动 555 仅支持到 CUDA 12.x，首次导入失败；已固定为 `torch==2.9.1+cu128` 并验证 GPU 矩阵乘与全部依赖导入。未升级系统驱动或改动其他项目环境。新训练（2024/2025/复跑）期间同卡存在其他用户任务（CARLA/VAD 进程占用约 20–21GB 显存、GPU 利用率约 97%），训练速度由首次 694 steps/s 降至约 347–390 steps/s；**训练墙钟时间不能作为可比性能指标**，本文只报告数值结果与耗时记录。

---

## 2. 复现结果（实验 6）

### 2.1 三种子主表（仅三个主运行）

| run_id | 训练 seed | TCR (%) | ESR (%) | Len（成功回合） | 成功数/100 | num_updates | 训练耗时 s（JSON） |
|---|---:|---:|---:|---:|---:|---:|---:|
| s2023_main | 2023 | 65.7667 | 45.0 | 68.4871 | 45 | 29876 | 345.73 |
| s2024_main | 2024 | 57.8067 | 35.0 | 69.4354 | 35 | 29876 | 697.20 |
| s2025_main | 2025 | 24.2467 | 5.0 | 73.3720 | 5 | 29876 | 693.09 |
| **均值 ± 样本标准差 (ddof=1)** | — | **49.2733 ± 22.0361** | **28.3333 ± 20.8167** | **70.4315 ± 2.5903** | 85/300 | — | — |

- Len 口径：仅完整成功回合计算 `episode_steps/N_task`，失败回合 `null`；`Len 68.49` 不是整回合总步数。三个主种子有效 Len 均存在（有效种子数 3）。
- 三条主运行全部通过 `reproduction_checks.json` 检查：seed/config/layout/mode/budget=240000/num_updates=29876/ω=2.0/PER=True、验证曲线步点 0..240000 共 11 个、测试三数组长度各 100、有限值、百分比范围、成功掩码与 Len 非空一致、汇总值由逐回合重算一致。
- 文件输出：`results/exp06/reproduction_summary.csv`、`reproduction_checks.json`、`validation_curves.csv`、`validation_curve_mean.csv`、`figures/exp06/validation_tcr.png`、`validation_esr.png`。

### 2.2 本地 vs 作者（按相同 seed 配对，描述性）

| seed | 本地 TCR | 作者 TCR | ΔTCR (pp) | 本地 ESR | 作者 ESR | ΔESR (pp) | 本地 Len | 作者 Len | ΔLen | 本地成功/作者成功 | 更新数（本/作） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 65.7667 | 49.4067 | +16.36 | 45.0 | 20.0 | +25.0 | 68.4871 | 70.9840 | −2.4969 | 45 / 20 | 29876 / 29876 |
| 2024 | 57.8067 | 49.6867 | +8.12 | 35.0 | 24.0 | +11.0 | 69.4354 | 69.3508 | +0.0846 | 35 / 24 | 29876 / 29876 |
| 2025 | 24.2467 | 57.0800 | −32.83 | 5.0 | 26.0 | −21.0 | 73.3720 | 69.0308 | +4.3412 | 5 / 26 | 29876 / 29876 |

- 作者按三种子均值报告的 52.1±4.4% / 23.3±3.1% 与本地均值 49.27±22.04% / 28.33±20.82% 接近，但分布形状完全不同：本地 2023/2024 高、2025 很低；作者三者较集中。**差异不能仅凭这组结果归因为硬件、算法改进或正常种子波动**；没有作者轨迹，无法比较其逐回合失败动作。
- 详见 `results/exp06/author_vs_local.csv`。

### 2.3 独立重跑 2023 诊断

| 指标 | s2023_main | s2023_repeat1 | 差值（repeat − main） |
|---|---:|---:|---:|
| TCR (%) | 65.7667 | 31.4800 | −34.2867 pp |
| ESR (%) | 45.0 | 5.0 | −40.0 pp |
| Len | 68.4871 | 69.2880 | +0.8009 |
| num_updates | 29876 | 29876 | 0 |
| train_wall_s | 345.73 | 691.81 | 不可比（GPU 共享负载不同） |
| 验证最优步 | 240000 | 240000 | 相同 |
| 验证曲线首次分歧 | — | — | **step 24000**：TCR 0.7333% vs 0.6000% |
| 验证曲线最大绝对差 | — | — | TCR 30.80 pp（step 216000），ESR 40.0 pp（step 216000） |
| 逐测试回合差异 | — | — | 100 个中 **95 个**在 ep_tcrs/ep_esrs/ep_lens 上不同；最大单回合 TCR 差 97.33 pp；成功集合不同；最大 Len 差 4.0 |
| 权重文件 SHA-256 不同 | `1baa342e…` | `05e016ee…` | 二进制不同；state_dict 键集合一致（32 张量），逐张量最大绝对差 **0.463813**，非全等 |

**异常排查记录**：核对两次运行均调用同一个 `run_one.py`/核心脚本（哈希一致）、同一配置/seed、同一 GPU 与 Python/PyTorch 版本、`num_updates=29876` 一致；`cudnn.deterministic=False`、`cudnn.benchmark=False`；训练期间同卡有其他用户任务（约 20GB 显存、97% 利用率），而原 2023 运行时 GPU 基本空闲。**结论：同机同 seed 独立重跑在当前配置下不可逐位复现，原因尚未能完全隔离**（GPU 非确定性浮点归约/卷积反向与共享负载皆可能参与）；未为了追平而修改配置或挑选结果。复跑不进入主表均值。详见 `results/exp06/repeat_2023.csv`、`repeat_2023.json`。

---

## 3. 环境机制（实验 7）

完整源码说明、行号引用、调用顺序、测试矩阵与待验证问题见 **[docs/ENVIRONMENT_ANALYSIS.md](../docs/ENVIRONMENT_ANALYSIS.md)**；静态地图见 `figures/exp07/layout2_static_map.png` 与 `results/exp07/layout2_static_map.csv`。

三条经源码与边界测试确认的关键规则：

1. **坐标、地图与任务**：坐标从 1 开始 `(row,col)`，第 1 行在最上方；Layout-2 有 96 个货架、2 个拣选站 `(15,5)/(15,12)`、第 14 行列 4–13 的巡逻轨道和 16 个竖直瓶颈槽。`reset` 生成 96 项任务列表但 `N_task=min(96,50)=50`，实际执行前 50 个任务、150 个子目标。观测 `(6,16,16)` 通道为 `[vlm, flm, 位置, 目标, 归一化X, 归一化Y]`；`loaded/stage/task_idx/未来订单/巡逻方向/步数计数`不直接输入网络；`Snapshot` 只含障碍/位置/目标/负载，不能单独恢复完整状态。
2. **合法性与 `step` 优先级**：动作 0–3=上/下/左/右，无等待/无动作过滤。顺序为：计数+1 → 巡逻移动（第 20 倍步重采样阻塞，按层最多封 3 槽且每层至少留 1 槽，排除旧位置/目标/新巡逻/候选下一位置，并做静态连通性检查）→ 判 `edge_swap=(q∈O0 且 p∈O1)` 与 `is_passable`（越界/动态障碍优先；track 可走；shelf 空载可走、负载仅当前目标；拣选站仅当前目标可进）→ 非法即终止（−10，位置不变）→ 合法移动后若未到达则第 128 步超时（−0.1）→ 若到达则 `+10` 并按 Pickup→Delivery（空→载）→Return（载→载→下一单空载）切换；最后 Return 使 `task_idx=N_task=50`、`done=True, completed_all=True`，旧 `stage=2` 保留。非终止状态恒有 `subgoals_done==3*task_idx+stage`。
3. **训练与塑形**：主配置 `drs_dqn_decoupled` 的目标网络按 Double DQN 评估 online 选出的动作，每 250 次 update 同步；塑形为 `γΦ′−Φ`，终止步 `Φ′=0`；非终止时用**动作前**的地图/目标/负载计算下一位置势（旧障碍中移除落点），因此阶段切换/障碍移动不产生一次性势函数冲击。每 16 环境轮更新 2 次，15000 轮共 `(15000−62)×2=29876` 次更新，与四条 JSON 一致。

**真实任务示例**（正式轨迹 `s2023_main / test_seed 12023`，初始位置 `(7,6)`，任务 0 货架 `(12,5)`、拣选站 `(15,12)`）：

| t | 动作 | 位置前→后 | 动作前阶段/负载/目标 | 事件 | 到达后阶段/负载/新目标 | task_idx | subgoals_done | raw reward |
|---:|---|---|---|---|---|---:|---:|---:|
| 6 | Down | (11,5)→(12,5) | Pickup/False/(12,5) | pickup | Delivery/True/(15,12) | 0 | 1 | +10.0 |
| 16 | Down | (14,12)→(15,12) | Delivery/True/(15,12) | delivery | Return/True/(12,5) | 0 | 2 | +10.0 |
| 26 | Up | (13,5)→(12,5) | Return/True/(12,5) | return | Pickup/False/(9,4) | 1 | 3 | +10.0 |
| 27 | Up | (12,5)→(11,5) | Pickup/False/(9,4) | move | Pickup/False/(9,4) | 1 | 3 | −0.1 |
| 30 | Up | (10,4)→(9,4) | Pickup/False/(9,4) | pickup | Delivery/True/(15,5) | 1 | 4 | +10.0 |

要判断“哪次取货对应哪张订单”，轨迹必须同时保留 `task_idx` 与 `meta.tasks` 订单列表（以及 `stage/loaded`）；仅靠 `Snapshot` 不够。

**测试**：原始 7 项上游测试 7/7 通过（`results/exp07/upstream_test_output.txt`）；新增 `tests/test_env_boundaries.py` + `tests/test_classification.py` 共 **20/20** 通过（`python -m unittest discover -s tests -v`，`results/exp07/unittest_output.txt`）。覆盖同 seed reset 一致性/6 通道、空载/负载×货架/拣选站通行表、三次到达与最终完成/计数器清零/终止后 step、越界/巡逻占格/阻塞占格/交换/静态违规与位置保持、第 128 步到达/未到达/非法优先级、第 20 步重采样排除集合、记录器开/关逐字段一致性（5 组固定动作序列无首次不一致）。

---

## 4. 轨迹可信度与回放（实验 8）

### 4.1 A/B/C 三方对照

| run_id | A vs B 通过 | B vs C 通过 | 逐回合数组最大绝对差（A-B / B-C，tcr/esr/len） | 权重加载 | traced 总步数 |
|---|---:|---:|---|---|---:|
| s2023_main | **100/100** | **100/100** | 0.0 / 0.0 | 32 keys，missing 0，unexpected 0 | 229817 |
| s2024_main | **100/100** | **100/100** | 0.0 / 0.0 | 32 keys，missing 0，unexpected 0 | 205624 |
| s2025_main | **100/100** | **100/100** | 0.0 / 0.0 | 32 keys，missing 0，unexpected 0 | 95034 |
| 合计 | **300/300** | **300/300** | 0.0 / 0.0 | — | **530475** |

A=训练 JSON 的 `test`，B=上游 `evaluate_rl_vectorized_detailed` 重评，C=同顺序批量带记录器评估。ESR/成功掩码精确一致，浮点容差 1e-6 下全部一致且实际最大差为 0.0。输出：`results/exp08/eval_parity.csv`（300 行逐场景）、`eval_parity_summary.json`、`parity_summary_*.json`。**无未解决差异**。

### 4.2 轨迹与回放产物

- 服务器完整轨迹：`$RUNS/traces/<run_id>/test_<test_seed>.jsonl.gz`（每回合一个 gzip JSONL：meta/step/summary；字段含动作前/后位置、阶段、负载、任务、目标、完成数、子目标步数、巡逻与阻塞集合、动作/候选位置、raw_reward、done/illegal/timeout/completed_all、event、author_reason、fine_reason、冲突 flags；`t` 从 1 连续，动作前数据均复制）。总计 300 条正式轨迹（复跑 2023 不放入正式轨迹集）。
- 离线播放器 `my_experiments/replay_trace.py`：直接读取轨迹，不重新推理；支持 PNG 静态帧、GIF/MP4（有 ffmpeg 时）与自包含 HTML（暂停/继续、前后单步、滑块、0.5×–4× 倍速、图例、实时信息面板；canvas 显示地图/货架/拣选站/巡逻三角/阻塞X/目标星/空载E-负载L AGV/轨迹/动作箭头/非法候选黄X/交换双箭头）。HTML JS 已通过 `node --check` 语法检查，并在无桌面环境生成成功。
- 案例索引：`results/exp08/case_index.csv`；导出物已复制到仓库 `figures/exp08/`（GIF + 关键帧 PNG）与 `results/exp08/cases/`（HTML 播放器 + 精简窗口 `*_window.json.gz`）。服务器 media 位于 `$RUNS/media/`。
- 复跑命令示例（实测通过）：

```bash
export PYTHONNOUSERSITE=1
PY=~/Work/xxl/envs/drs_dqn/bin/python
cd ~/Work/xxl/agv-single-verification
$PY my_experiments/replay_trace.py --traces ~/Work/xxl/agv-runs/traces \
  --case-index results/exp08/case_index.csv --export-selected --out ~/Work/xxl/agv-runs/media
# 单案例交互式 HTML（例如非法终止案例）
$PY my_experiments/replay_trace.py --traces ~/Work/xxl/agv-runs/traces \
  --run-id s2023_main --train-seed 2023 --test-seed 12023 --start 1667 --end 1692 \
  --format html --output /tmp/case3.html
```

---

## 5. 失效统计（实验 9）

数据范围：3 个主模型 `s2023_main/s2024_main/s2025_main` × 相同 100 个测试 seed（12023–12122）= **300 个模型×场景组合**，对应 100 个场景。所有分母在表头/列名标明。合并计数仅作描述性汇总（同一 test_seed 的 3 个模型相关，非 300 个独立场景）。输出在 `results/exp09/`，图在 `figures/exp09/`。

### Q1 主要失败类型

细分类互斥主标签严格按 `S > F5 > F1 > F4 > F3 > F2 > U` 判定，同时保留全部布尔 flags：

| run_id | S 成功 | F1 越界 | F2 静态违规 | F3 动态顶点冲突 | F4 交换判定 | F5 超时 | U | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2023_main | 45 | 0 | 2 | 23 | 0 | 30 | 0 | 100 |
| s2024_main | 35 | 0 | 0 | 31 | 0 | 34 | 0 | 100 |
| s2025_main | 5 | 0 | 9 | 23 | 0 | 63 | 0 | 100 |
| **ALL** | **85** | **0** | **11** | **77** | **0** | **127** | **0** | **300** |

- ALL 口径：F5 127/300 = 42.33% 全部回合、127/215 = 59.07% 失败回合；F3 77/300 = 25.67%、77/215 = 35.81%；F2 11/300 = 3.67%、11/215 = 5.12%；成功 85/300 = 28.33%。各模型失败分母分别为 55/65/95。
- 分类闭合：每模型及 ALL 均满足 `S+F1+F2+F3+F4+F5+U=总回合`，无 `U`。
- 作者口径（`generate_apin_extras.classify_failure_episodes` 重建）| ALL：success 85、patrol_collision 74、blockage_collision 3、static_violation 11、timeout 127。交叉表（`reason_crosswalk.csv`）：74 个 patrol_collision 与 3 个 blockage_collision 在细分类均为 F3（动态障碍顶点冲突）；11 个 static_violation→F2；127 timeout→F5；45/35/5 success→S。**不一致仅 3 个 blockage_collision 场景**：作者口径将“撞阻塞格（含交换集合判定）”单列为 blockage_collision，而细分类 F3 专门表示“顶点位置 q 在动作后障碍集合 O1 中（巡逻或阻塞均计入）”；因本轮无 F4 交换、也无巡逻交换，故 3 个碰撞阻塞格的场景作者为 blockage_collision、细分为 F3（flags `blockage_hit_new=True`，位置见 Q4）。作者 `failure_modes.json` 中同设置三种子为 success 70、patrol_collision 58、blockage_collision 1、static_violation 8、timeout 163（对应作者模型权重，不是本地模型；仅作口径参考）。图：`figures/exp09/fig_failure_types.png`。

### Q2 阶段风险

阶段实例按 `(run_id,test_seed,task_idx,stage_pre)` 计数（进入并执行至少一步）；失败记入终止动作前阶段。合并 ALL：

| stage | 进入实例数 | 终止失败数 | 阶段失败率 (%) | 动作数 | 非法终止数 | 非法/千步 | 超时数 | 超时/千步 | 超时/百实例 | 中位阶段步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pickup | 7488 | 3 | 0.0401 | 69973 | 3 | 0.0429 | 0 | 0.0 | 0.0 | 9.0 |
| Delivery | 7485 | 70 | 0.9352 | 216906 | 54 | 0.2490 | 16 | 0.0738 | 0.214 | 26.0 |
| Return | 7415 | 142 | 1.9150 | 243596 | 31 | 0.1273 | 111 | 0.4557 | 1.497 | 26.0 |

- 阶段进入总数恒等式校验通过：每模型 `阶段实例总和 = Σ subgoals_done + 失败回合数`（s2023 9920=9865+55；s2024 8736=8671+65；s2025 3732=3637+95）。
- 各模型：Return 失败率 s2023 1.093%、s2024 1.313%、s2025 **5.542%** 均高于同模型 Delivery（0.573%/0.924%/1.918%）与 Pickup（0%/0%/0.239%）；s2025 的 Return 超时占实例 4.40%。Delivery 的每千步非法终止率在 s2024/s2025 高于 Return（0.246/0.401 vs 0.107/0.305）。图：`figures/exp09/fig_stage_risk.png`，数据 `stage_risk.csv`。

### Q3 负载状态与违规

分母为该组全部决策步（含终止动作）；非法率=1000×F1–F4 终止数/决策步。合并 ALL（阶段组恰好与负载状态对应：Pickup=空载，Delivery/Return=负载）：

| 分组 | 决策步 | 占比 (%) | 非法 F1–F4 | 非法/千步 | 超时数 | 超时/千步 |
|---|---:|---:|---:|---:|---:|---:|
| 空载 loaded=False | 69973 | 13.19 | 3 | 0.0429 | 0 | 0.0 |
| 负载 loaded=True | 460502 | 86.81 | 85 | 0.1846 | 127 | 0.2758 |
| Pickup | 69973 | 13.19 | 3 | 0.0429 | 0 | 0.0 |
| Delivery | 216906 | 40.89 | 54 | 0.2490 | 16 | 0.0738 |
| Return | 243596 | 45.92 | 31 | 0.1273 | 111 | 0.4557 |

- 每模型汇总见 `load_risk.csv`（s2025 负载组非法率 0.348/千步，空载组 0.255/千步；s2023/s2024 空载组非法为 0）。**注意**：Delivery/Return 与负载完全共线，阶段本身（目标类型、路径长度、超时压力）不同，不能把组间差异解释为负载的独立因果效应；决策步合计与总步数（530475）以及访问矩阵总和均校验相等。图：`figures/exp09/fig_load_risk.png`。

### Q4 风险位置分布

四类矩阵完整 16×16×4 见 `results/exp09/spatial_counts.csv`（`risk_per_1000` 在无访问格为 NA；`low_sample_lt30` 标记访问<30 步；本轮合并 ALL 所有 256 格访问均 ≥110 步、无低样本格；分模型低样本格 s2023 11 个、s2024 1 个、s2025 5 个）。图：`fig_spatial_visit.png`、`fig_spatial_conflicts.png`、`fig_spatial_timeout.png`、`fig_spatial_risk.png`。

1. **访问热图**：高访问通道集中在第 10/7/13 行与第 6/11 列附近（ALL 最高：`(10,6)` 12121 步、`(10,11)` 11320、`(10,7)` 9319、`(13,11)` 8903、`(7,6)` 8882）。
2. **顶点/交换冲突（候选位置 q）**：F4 交换判定为 0；F3 绝大多数落在第 14 行巡逻轨道：`(14,6)` 20 次、`(14,11)` 17 次、`(14,4)` 10 次、`(14,13)` 10 次、`(14,7)` 7 次、`(14,12)` 7 次；另有 `(8,11)`、`(11,6)`、`(11,11)` 各 1 次对应 3 个阻塞格碰撞（author blockage_collision），以及 `(14,8)/(14,9)/(14,10)` 各 1 次。F1 越界在 300 回合中为 0（`spatial_oob.csv` 为空）。
3. **超时终点位置**：按合法动作后的最终位置统计，TOP 为 `(10,6)` 7 次、`(1,15)` 6 次、`(4,6)` 5 次、`(1,10)/(4,11)/(7,5)/(7,16)` 各 4 次，其余分散于上方和左侧通道。
4. **归一化风险（出发格 p）**：同一出发格 `非法终止数/全部动作尝试数`（all）：`(11,8)` 4/531=7.53/千步、`(15,13)` 5/874=5.72、`(11,3)` 2/427=4.68、`(5,3)` 2/439=4.56、`(14,14)` 5/1479=3.38、`(13,4)` 10/3507=2.85、`(13,6)` 13/8150=1.60。**分子很小（2–13 次）**，只作探索性定位，不能作为稳定性证明；分模型最高风险格例如 s2024 `(13,4)` 10/1264=7.91、s2025 `(11,8)` 3/74=40.54（分母仅 74，属于小样本需谨慎）。

### Q5 长程完成率下降

K=⌊subgoals_done/3⌋，P(K≥k) 单调不增，k=0 为 100%，k=50 等于 ESR（校验通过）：

| k | s2023_main | s2024_main | s2025_main | ALL |
|---:|---:|---:|---:|---:|
| 0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1 | 99.0 | 96.0 | 92.0 | 95.67 |
| 5 | 91.0 | 84.0 | 66.0 | 80.33 |
| 10 | 80.0 | 73.0 | 39.0 | 64.00 |
| 20 | 66.0 | 60.0 | 19.0 | 48.33 |
| 30 | 56.0 | 51.0 | 12.0 | 39.67 |
| 40 | 51.0 | 43.0 | 6.0 | 33.33 |
| 50 | 45.0 | 35.0 | 5.0 | 28.33 |

- 第 k 单的条件失败比例（到达 k−1 单的回合中未完成第 k 单的比例）：ALL 在 k=1..10 为 4.33%、…、3.03%，k=20 为 0%，k=30/40/50 为 1.65%/2.91%/1.16%；s2025 在 k=1 为 8.0%、k=10 为 7.14%、k=30 为 7.69%。**曲线下降主要来自逐单累积失败，而非后期单风险单调升高**；前期（第 1 单）条件失败比例反而最高，但样本量随 k 减少。图：`figures/exp09/fig_progress.png`，完整数据 `progress.csv`（含每 k 分子/分母）。

### Q6 超时前行为与跨模型重现

- **ABAB6 往返窗口**（同任务同阶段目标不变窗口内连续 6 个位置 A,B,A,B,A,B 且 A≠B，相邻重叠合并）：

| 模型 | 成功回合中有窗口（/85 或对应成功数） | 成功窗口数 / 总持续步 | 失败回合中有窗口 | 失败窗口数 / 总持续步 |
|---|---:|---:|---:|---:|
| s2023_main | 45/45 (100%) | 1241 / 16781 | 52/55 (94.5%) | 679 / 9678 |
| s2024_main | 35/35 (100%) | 1201 / 16532 | 61/65 (93.8%) | 854 / 12325 |
| s2025_main | 5/5 (100%) | 226 / 3105 | 89/95 (93.7%) | 1052 / 15567 |
| **ALL** | **85/85 (100%)** | **2668 / 36418** | **202/215 (93.95%)** | **2585 / 37570** |

- **连续 ≥20 动作未刷新阶段曼哈顿距离最小值的窗口**：ALL 成功 85/85（100%）回合出现，2282 窗/67304 步；失败 201/215（93.49%），1937 窗/64915 步；分模型见 `loop_summary.csv`，逐窗口明细见 `loop_windows.csv`（含 run_id/test_seed/task_idx/stage/起止 t/持续步/结局/原因）。
- **解释**：两类启发式窗口在成功阶段同样几乎普遍存在（100% 成功回合至少出现一次），**不能单独用“出现往返/20 步不降距”判定病态循环或失败原因**；距离暂不下降可能是合理绕行或正常往返。必须结合障碍变化、目标与轨迹窗口人工核查（见案例 4 与案例 2）。
- **跨模型配对**（100 个 test_seed，`paired_scenarios.csv` / `paired_summary.json`）：同一场景失败模型数分布 0 个=3、1 个=22、2 个=32、3 个=43。三模型均失败 43 个场景中，11 个失败阶段相同、18 个细分类相同，10 个两者同时相同（如 seed 12073/12077/12080/12089/12091/12108/12110/12115 均为 Return+F5；12075 为 Return+F3；12122 为 Delivery+F3）。仅一个模型失败的 22 个反例中：`s2025_main` 20 个、`s2023_main` 2 个；类型为 F5 18 个、F2 3 个、F3 1 个；阶段 Return 15、Delivery 6、Pickup 1（例如 seed 12024 仅 s2025_main 在 Return/F5 失败而 2023/2024 成功；12121 仅 s2025_main 在 Pickup/F3 失败；12038 仅 s2023_main 在 Delivery/F2 失败）。图：`figures/exp09/fig_paired_outcomes.png`。

---

## 6. 案例复盘（实验 8/9 共用正式轨迹）

所有案例均来自 `s2023_main` 正式轨迹，筛选规则与索引见 `results/exp08/case_index.csv`；关键帧图、GIF 在 `figures/exp08/`，HTML 播放器与精简轨迹窗口在 `results/exp08/cases/`。**人工抽检了每例起始/关键/结束帧**；案例是真实轨迹，不含合成样本。

### 案例 1：正常完整一单（`case1_normal_task`，train_seed 2023 / test_seed 12024）
- 时间窗 t=1–53；任务 1（task_idx=0）货架 `(12,14)`、拣选站 `(15,5)`；回合成功（总 3396 步）。
- 关键动作：t=6 在 `(11,14)→(12,14)` Down 后 pickup，负载 False→True，新目标 `(15,5)`；t=18 在 `(14,5)→(15,5)` 后 delivery，负载 True，新目标 `(12,14)`；t=30 Return 到达 `(12,14)`，负载 True→False，task_idx=1，新目标 `(9,4)`；t=49 下一单在 `(10,4)→(9,4)` 取货。
- 关键帧：`figures/exp08/case1_normal_task_t0001.png`、`_t0006.png`、`_t0018.png`、`_t0030.png`、`_t0049.png`；GIF `case1_normal_task.gif`；HTML `results/exp08/cases/case1_normal_task_player.html`。

### 案例 2：成功绕行/阻塞变化（`case2_success_detour`，train_seed 2023 / test_seed 12024）
- 时间窗 t=92–159；任务 2（task_idx=1）Return 阶段，目标货架 `(3,4)`；回合最终成功。
- 观察事实：t=100 为第 20 倍步，瓶颈阻塞按规则重采样，新阻塞集合相对 t=99 新增 `(5,6),(6,6),(8,16),(9,16),(11,11),(12,11)`；此时 AGV 在 `(10,11)`，最近新增阻塞格 `(11,11)` 与其曼哈顿距离为 1；t=100 之后至阶段在 t=153 完成前，AGV 有 20 个动作使到 `(3,4)` 的曼哈顿距离增大，之后仍完成该 Return 并继续后续任务。
- 可能机制：旧路线被新阻塞影响，策略选择绕行；仍缺少反事实证据（未比较“若 t=100 不重采样”的同一动作轨迹），因此只陈述“阻塞变化附近发生绕行并最终完成”，不证明因果。关键帧：`_t0099.png`（重采样前）、`_t0100.png`（重采样后新阻塞出现）、`_t0126.png`、`_t0153.png`（完成）；GIF `case2_success_detour.gif`。

### 案例 3：非法终止（`case3_illegal_termination`，train_seed 2023 / test_seed 12023）
- 终止于 t=1692（回合总长 1692），task_idx=24 第 25 单 Delivery 阶段，负载 True，位置 `(13,7)`，目标拣选站 `(15,5)`，动作 `Down` → 候选格 `q=(14,7)`。
- 观测：动作前位置 `(13,7)`，动作前巡逻障碍在 `(14,6)`，本步巡逻移动到 `(14,7)`；`flags.patrol_hit_new=True`、`blockage_hit_new=False`、`edge_swap_set=False`；环境判定 `illegal=True`，reward −10.0，done=True，`pos_next=(13,7)` 保持原位；细分类 **F3**（顶点与动态障碍重合），作者口径 **patrol_collision**。回合结束 `subgoals_done=73`（TCR 48.67%），任务未完成。
- 机制：策略选择向巡逻障碍移动后所在格移动（网络输入不直接包含巡逻方向/下一位置），环境按动态障碍优先判非法；这是策略决策失败而非环境误判。关键帧：`figures/exp08/case3_illegal_termination_t1691.png`（终止前一帧）、`_t1692.png`（终止帧，AGV 在 `(13,7)`，候选 `(14,7)` 黄 X 与巡逻三角）；GIF `case3_illegal_termination.gif`；HTML `results/exp08/cases/case3_illegal_termination_player.html`。

### 案例 4：超时（`case4_timeout_loop`，train_seed 2023 / test_seed 12030）
- 终止于 t=604（回合总长 604），task_idx=6 第 7 单 Return 阶段，目标货架 `(2,13)`，终止前 `subgoal_steps_next=128`，最终位置 `(7,16)`；细分类 **F5**，作者口径 timeout；`subgoals_done=20`（6 单完成，第 7 单 Return 超时）。
- 行为观察：同阶段目标不变窗口 t=567–604 共 38 个动作满足“连续未刷新曼哈顿距离历史最小值”（`STAG20`，窗口起始最小距离 8，结束时到目标距离仍为 8，位置在 `(7,16)` 附近）。注意该窗口仅说明距离未改善，**不能单独证明无效循环**；需结合地图阻挡与轨迹判断。关键帧：`_t0561.png`、`_t0567.png`、`_t0604.png`；GIF `case4_timeout_loop.gif`；HTML 播放器与精简窗口同目录。

---

## 7. 后续选题建议

**方向 A：单机安全与时序验证（基于当前证据更直接）**
- 现有证据：300 回合中 215 失败：F3 动态顶点冲突 77、F5 超时 127、F2 静态违规 11；Return 阶段失败率 1.92% 且 111/127 超时发生在 Return；2025 模型 Return 阶段失败率 5.54%；ABAB6/STAG20 启发式在成功/失败中均普遍存在，说明简单轨迹规则特异性不足，需要带时序语义的监督（如安全自动机/监控器结合障碍与目标状态）。
- 不足：本实验是固定任务的描述性诊断，无动作屏蔽/安全层/时序约束对照；风险热图分子小且 300 组合非独立；固定测试集已被用于诊断，后续新方法不能再用它当未见测试集。
- 下一项可证伪小实验：仅在评估期加入**独立的合法动作/安全监控器**（不重训、不改原策略权重），在**新的未使用测试 seed 集**上预注册“非法终止率/超时率/成功率”变化；若监控器不能降低非法率或带来不可接受超时/成功率代价，则假设被否定。进一步可把静态规格（如“负载状态禁止进入非目标拣选站/非目标货架，且避免进入巡逻下一步可达格”）写成 LTLf/自动机监控，与仅动作掩码比较。

**方向 B：任务变更后的进度继承（更贴合原 LLM+LTL 研究，但当前证据不足）**
- 现有证据：已确认 `env.py` 状态机、`tasks/task_idx/stage/loaded/subgoal/subgoals_done/subgoal_steps` 与不可变 `Snapshot` 语义；真实轨迹显示取货/配送/归还按 3×N_task 子目标推进，负载与目标在到达时原子切换。
- 不足：固定任务轨迹不能直接证明订单变更场景存在问题；缺少业务语义（改拣选站/已取货后取消/插入检查点的合法状态与指标分母定义）以及带事件历史的评测；本轮严格未加入任何动态任务修改。
- 下一项可证伪小实验：先实现**纯仿真接口层**（不接 LLM）：事件日志记录 `(t, order_id, event_type, old/new target)`，对“已取货后替换拣选站”与“插入检查点”分别写状态转移单测与不变量（`subgoals_done` 定义、负载合法性、历史事件重放一致性），并在独立新评估集比较“进度继承”与“重置任务”的成功率/TCR/额外步数；若继承规则无法在保持合法性的同时减少重做步数，则方向需调整。

**优先建议**：若近期目标是尽快形成可发表增量，优先做方向 A 的“安全/时序监控器 + 新未见测试集 + 预注册对照”，因为失败统计已直接给出高风险阶段与位置；若目标是延续 LLM+LTL 主线，则先做方向 B 的接口与小规模可证伪重放实验，再引入 LLM 解析。

---

## 8. 限制、异常与未完成项

1. **GitHub 远端**：已按用户提供的 GitHub 账号 `XxlGrace`（453032541@qq.com）及“创建 public 仓库”的指示，创建并推送 public 仓库 <https://github.com/XxlGrace/agv-single-verification>（分支 `main`），推送后已核对远端 `refs/heads/main` 与本地 HEAD 一致；仓库可见性为 public（原任务书默认建议 private，以用户最新指示为准）。服务器默认 SSH key 所属账号 `2047789253` 未被使用。推送记录见 `PUSH_INSTRUCTIONS.md`。
2. **同 seed 复跑不可复现原因未完全隔离**：已排除脚本/配置/版本不一致；GPU 确定性开关未开启且服务器为共享卡（新训练期间其他用户占 GPU 约 20GB）。未修改原配置追平论文。
3. **共享 GPU 负载**：新训练速度慢约一半且墙钟不可比；测试集指标不受墙钟影响，但复跑轨迹差异原因仍是未解问题。
4. **环境差异**：作者训练时使用的 PyTorch/CUDA/硬件未在仓库中记录，无法确认；本地使用 torch 2.9.1+cu128 驱动 555.42.06。
5. **无作者轨迹**：无法比较作者每个测试场景的失败动作，作者数据只用于汇总统计对照。
6. **未做实验十及之后**：未引入 LLM、LTLf、动态任务修改、动作过滤、等待或安全干预；实验 7 的 3 个待验证问题仅做接口分析未实现。
7. **案例选择**：四类案例按预定义确定性规则在 `s2023_main` 选取（详见 `case_index.csv` 的 selection_rule），非随机抽样；未出现 F4/F1 真实案例（计数为 0），未合成填充。
8. **数据保留**：服务器保留全部权重、原始 JSON、完整轨迹（`$RUNS/traces`）、日志（`$RUNS/<run_id>/logs`）与 media；GitHub 本地仓库只提交脚本、配置、汇总 CSV、图、案例窗口与报告（`.pt`、`*.log`、`*.jsonl.gz` 按 `.gitignore` 不提交）。

---

## 9. 复跑命令

```bash
source ~/Work/xxl/env.sh   # 设置 PYTHONNOUSERSITE=1 并把 envs/drs_dqn/bin 放到 PATH
PY=~/Work/xxl/envs/drs_dqn/bin/python
PROJ=~/Work/xxl/agv-single-verification
RUNS=~/Work/xxl/agv-runs
cd "$PROJ"

# 单测（20 个新增边界/分类/记录器测试；上游 7 项测试在 my_experiments/test_dstar_potential.py）
$PY -m unittest discover -s tests -v

# 实验 6：训练其余种子/复跑（每个独立进程；已有目录不会覆盖）
$PY -u my_experiments/run_one.py --seed 2024 --run-id s2024_main --root "$RUNS"
$PY -u my_experiments/run_one.py --seed 2025 --run-id s2025_main --root "$RUNS"
$PY -u my_experiments/run_one.py --seed 2023 --run-id s2023_repeat1 --root "$RUNS"
$PY my_experiments/summarize_reproduction.py --manifest "$RUNS/runs.json" --out results/exp06 --figures figures/exp06

# 实验 8：A/B/C 对照 + 正式轨迹（首个 run 核对通过后再扩到其余）
$PY my_experiments/evaluate_traces.py --manifest "$RUNS/runs.json" --run-ids s2023_main --test-start 12023 --test-end 12122 --out "$RUNS/traces" --compare-reference
$PY my_experiments/evaluate_traces.py --manifest "$RUNS/runs.json" --run-ids s2024_main s2025_main --test-start 12023 --test-end 12122 --out "$RUNS/traces" --compare-reference
$PY my_experiments/select_cases.py --traces "$RUNS/traces" --out results/exp08
$PY my_experiments/replay_trace.py --traces "$RUNS/traces" --case-index results/exp08/case_index.csv --export-selected --out "$RUNS/media"

# 实验 9：失效归因、风险矩阵、图与完整性检查
$PY my_experiments/analyze_failures.py --traces "$RUNS/traces" --manifest "$RUNS/runs.json" --out results/exp09 --figures figures/exp09
```

产物核对：`results/exp06/*`、`results/exp07/*`、`results/exp08/*`、`results/exp09/*`、`figures/exp06|07|08|09/*`、`docs/ENVIRONMENT_ANALYSIS.md`。完整性检查 `results/exp09/quality_checks.json` 的 `all_pass=true`。
