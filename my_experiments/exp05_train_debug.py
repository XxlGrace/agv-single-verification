import os
import torch
import run_bottleneck_suite as exp

# 独立保存本次实验结果
exp.RES_DIR = "results_debug"
exp.CKPT_DIR = "checkpoints_debug"

os.makedirs(exp.RES_DIR, exist_ok=True)
os.makedirs(exp.CKPT_DIR, exist_ok=True)

# 缩小训练规模
exp.BUDGET_240K = 5000

# 减少验证和测试场景数量
exp.VAL_SEEDS = list(range(22023, 22028))
exp.TEST_SEEDS = list(range(12023, 12033))

print("=" * 50)
print("DRS-DQN 初步训练实验")
print("训练步数:", exp.BUDGET_240K)
print("训练设备:", "CUDA" if torch.cuda.is_available() else "CPU")
print("=" * 50, flush=True)

result = exp.train_and_eval_one(
    config_key="drs_dqn_decoupled",
    seed=2023
)

print("\n训练完成")
print("实际训练步数:", result["budget_steps"])
print("网络更新次数:", result["num_updates"])
print("测试TCR:", result["test"]["tcr"])
print("测试ESR:", result["test"]["esr"])
print("训练耗时:", result["train_wall_s"])
