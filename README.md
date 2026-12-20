# agv-single-verification

DRS-DQN 单机仓储实验 6–9 的独立验证仓库：三种子复现与同机重复性、源码/状态机/边界测试、可回放评估轨迹、以及 300 个模型×场景组合的失败归因与风险分布。

- GitHub 仓库：<https://github.com/XxlGrace/agv-single-verification>（public，分支 `main`）
- 上游基线：`2047789253/DRS-DQN` @ `cb07284a5989e0aca40668a485a1ded41098844d`（逐字节复制于 `my_experiments/`，见 [UPSTREAM.md](UPSTREAM.md)）
- 完整实验报告：[reports/EXPERIMENT_6_9_REPORT.md](reports/EXPERIMENT_6_9_REPORT.md)
- 环境机制分析：[docs/ENVIRONMENT_ANALYSIS.md](docs/ENVIRONMENT_ANALYSIS.md)
- 进度与阻塞项：[STATUS.md](STATUS.md)
- 远端推送说明：[PUSH_INSTRUCTIONS.md](PUSH_INSTRUCTIONS.md)

## 最新结果一览

| 实验 | 结果 |
|---|---|
| 6 三种子主表（s2023/s2024/s2025） | TCR 65.7667 / 57.8067 / 24.2467%，ESR 45 / 35 / 5%，Len 68.4871 / 69.4354 / 73.3720；主均值 **TCR 49.27 ± 22.04%，ESR 28.33 ± 20.82%，Len 70.43 ± 2.59**（ddof=1，n=3） |
| 6 同机 2023 重跑 | `s2023_repeat1` TCR 31.48%、ESR 5.0%，与 `s2023_main` 相差 −34.29pp/−40pp；首次验证分歧在 step 24000，95/100 测试回合不同；同 seed 在当前 GPU 配置下不可逐位复现 |
| 7 源码/测试 | 上游 7 项测试 7/7 通过；新增边界/分类/记录器测试 **20/20** 通过（`results/exp07/unittest_output.txt`） |
| 8 轨迹可信度 | A/B/C 对照 **300/300 通过**（A-B 300/300，B-C 300/300），逐回合数组最大差 0.0；3 个主模型各 100 条正式轨迹（530475 步） |
| 8 案例 | 4 类真实案例（正常一单、成功绕行、非法终止、超时），索引 `results/exp08/case_index.csv`，GIF/PNG 在 `figures/exp08/`，HTML 在 `results/exp08/cases/` |
| 9 失败归因（300 回合） | 成功 85、非法 88（F3 77、F2 11、F1 0、F4 0）、超时 F5 127、未分类 U 0；Return 失败率最高 142/7415=1.92%；完整性检查全通过（`results/exp09/quality_checks.json`） |

关键图：

![validation TCR](figures/exp06/validation_tcr.png)
![failure types](figures/exp09/fig_failure_types.png)
![spatial risk](figures/exp09/fig_spatial_risk.png)

## 目录结构

```text
configs/exp06_09.json         冻结实验协议
my_experiments/               上游核心源码（逐字节一致）+ 新增入口
  run_one.py                  隔离目录运行单次训练
  register_existing.py        登记/保护实验 5 产物（只读副本）
  reeval_saved.py             权重原评估器重评
  summarize_reproduction.py   实验 6 汇总、曲线、重跑对比
  trace_core.py               轨迹字段与失败分类核心
  evaluate_traces.py          实验 8 A/B/C 对照 + gzip JSONL 轨迹
  replay_trace.py             离线 PNG/GIF/MP4/HTML 播放器
  analyze_failures.py         实验 9 失效统计、空间矩阵、图、完整性检查
  select_cases.py             确定性代表案例筛选
tests/                        新增 unittest（边界、分类、记录器一致性）
docs/ENVIRONMENT_ANALYSIS.md  实验 7 源码/状态机/测试/待验证问题
results/exp06..exp09/         精简 CSV、JSON、案例窗口与 HTML
figures/exp06..exp09/         静态图（PNG/PDF）、GIF、关键帧
reports/EXPERIMENT_6_9_REPORT.md
```

## 环境（服务器实测）

- 工作目录：`~/Work/xxl/agv-single-verification`；运行数据：`~/Work/xxl/agv-runs`（`$RUNS`）
- Python：`~/Work/xxl/envs/drs_dqn/bin/python`（Python 3.10.22），运行前 `source ~/Work/xxl/env.sh`（设置 `PYTHONNOUSERSITE=1`）
- torch 2.9.1+cu128（CUDA 12.8 编译，驱动 555.42.06），cuDNN 91002，numpy 2.2.6，scipy 1.15.3，matplotlib 3.10.9，pillow 12.3.0，reportlab 5.1.0
- 完整依赖与运行时清单：`results/exp06/baseline_manifest.json`、服务器 `$RUNS/runtime_env.json`

## 复跑命令（均在服务器实测通过）

```bash
source ~/Work/xxl/env.sh
PY=~/Work/xxl/envs/drs_dqn/bin/python
PROJ=~/Work/xxl/agv-single-verification
RUNS=~/Work/xxl/agv-runs
cd "$PROJ"

# 测试
$PY -m unittest discover -s tests -v
( cd my_experiments && $PY test_dstar_potential.py )

# 训练单次运行（独立目录，拒绝覆盖已有目录）
$PY -u my_experiments/run_one.py --seed 2024 --run-id s2024_main --root "$RUNS"
$PY -u my_experiments/run_one.py --seed 2025 --run-id s2025_main --root "$RUNS"
$PY -u my_experiments/run_one.py --seed 2023 --run-id s2023_repeat1 --root "$RUNS"

# 实验 6 汇总
$PY my_experiments/summarize_reproduction.py --manifest "$RUNS/runs.json" --out results/exp06 --figures figures/exp06

# 实验 8：A/B/C 对照与正式轨迹
$PY my_experiments/evaluate_traces.py --manifest "$RUNS/runs.json" --run-ids s2023_main --test-start 12023 --test-end 12122 --out "$RUNS/traces" --compare-reference
$PY my_experiments/evaluate_traces.py --manifest "$RUNS/runs.json" --run-ids s2024_main s2025_main --test-start 12023 --test-end 12122 --out "$RUNS/traces" --compare-reference
$PY my_experiments/select_cases.py --traces "$RUNS/traces" --out results/exp08
$PY my_experiments/replay_trace.py --traces "$RUNS/traces" --case-index results/exp08/case_index.csv --export-selected --out "$RUNS/media"

# 实验 9：失效统计与图
$PY my_experiments/analyze_failures.py --traces "$RUNS/traces" --manifest "$RUNS/runs.json" --out results/exp09 --figures figures/exp09
```

数据分层：权重、原始 JSON、完整日志、完整轨迹（`*.jsonl.gz`）与长视频保存在服务器 `$RUNS`；本仓库保留脚本、配置、精简统计表、公开可查看的图/案例窗口与报告。`.gitignore` 已排除 `*.pt`、`*.log`、`*.jsonl.gz` 等大文件。

## 说明

- 所有指标来自真实运行/轨迹；未修改上游算法、环境机制或奖励，未加入 LLM/LTLf/动态任务修改。
- 远端 GitHub 仓库已创建并推送：<https://github.com/XxlGrace/agv-single-verification>（public，`main` 分支，最新提交与本地 HEAD 一致；推送记录见 [PUSH_INSTRUCTIONS.md](PUSH_INSTRUCTIONS.md)）。
