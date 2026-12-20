# STATUS

更新时间：2026-12-20（服务器本地时间）

## 总体状态

| 阶段 | 状态 | 证据/产物 |
|---|---|---|
| 项目管理/基线保护 | 完成（已推送远端） | `results/exp06/baseline_manifest.json`、`runs_index.json`、`UPSTREAM.md`、`$RUNS/s2023_main` 只读副本；GitHub <https://github.com/XxlGrace/agv-single-verification> |
| 实验 6 三种子 + 2023 复跑 | 完成 | 4 个运行完成：s2023_main / s2024_main / s2025_main / s2023_repeat1；`results/exp06/*`、`figures/exp06/*` |
| 实验 7 源码/状态机/测试 | 完成 | `docs/ENVIRONMENT_ANALYSIS.md`、`results/exp07/*`（20/20 新增测试 + 7/7 上游测试）、`figures/exp07/layout2_static_map.png` |
| 实验 8 轨迹与回放 | 完成 | `results/exp08/eval_parity.csv` 300/300 通过；4 个案例；`results/exp08/case_index.csv`、`figures/exp08/*`、`results/exp08/cases/*` |
| 实验 9 失效归因 | 完成 | `results/exp09/*`（`quality_checks.json` 全部通过，300 回合无 U/无缺失）、`figures/exp09/*` |
| 最终报告 | 完成 | `reports/EXPERIMENT_6_9_REPORT.md` |
| GitHub 远端 | **完成（public）** | <https://github.com/XxlGrace/agv-single-verification>，分支 `main`，已推送并核对远端 SHA |

## 关键结果

- 实验 6：主均值 TCR 49.27 ± 22.04%、ESR 28.33 ± 20.82%、Len 70.43 ± 2.59（n=3，ddof=1）；s2023_repeat1 TCR 31.48%、ESR 5.0%，与 s2023_main（65.77%/45.0%）不复现；首次验证分歧 step 24000，权重最大张量差 0.463813。
- 实验 8：A-B 300/300 通过，B-C 300/300 通过，数组最大绝对差 0.0。
- 实验 9：300 回合 = 成功 85 / 非法 88（F3 77, F2 11, F1 0, F4 0）/ 超时 127 / U 0；Return 阶段失败率 1.92%（142/7415），Delivery 非法率 0.249/千步；风险位置与循环窗口见报告与 `results/exp09/`。

## 异常与已处理

1. 镜像默认 torch 2.14.1 需要 CUDA 13、本机驱动 555 不支持 → 固定 torch 2.9.1+cu128，并清理 pip 缓存；实验 6 的运行时清单存服务器 `$RUNS/runtime_env.json`。
2. 新训练期间同卡存在其他用户 CARLA/VAD 任务（约 20GB 显存、97% 利用率），训练速度由 694 降到约 347–390 steps/s；墙钟时间不可比，已在报告注明。
3. 同 seed 2023 独立重跑显著不同；已核对源文件/配置/版本一致，GPU 非严格确定性与共享负载是可能因素，具体原因未完全隔离；未修改配置追平。
4. 已按用户提供的 GitHub 账号 `XxlGrace`（453032541@qq.com）授权与“创建 public 仓库”的指示，创建 public 仓库 <https://github.com/XxlGrace/agv-single-verification> 并推送 `main`；远端 `refs/heads/main` 与本地 HEAD 一致。

## 下一步

- 可选：补跑作者其余配置的对照、或进入实验十及以后（本轮按任务书未开展）。
- 若之后要按原任务书改为私有仓库，可在 GitHub 仓库设置中调整可见性。
