# 实验七｜DRS-DQN 源码、状态机与行为边界分析

> 分析对象：上游提交 `cb07284a5989e0aca40668a485a1ded41098844d`（`main`）。
> 所有行号对应本仓库 `my_experiments/` 中逐字节复制的同名文件（SHA-256 见 `UPSTREAM.md`）。
> 标记说明：**【代码规则】**=直接读源码可得；**【运行观察】**=本次在服务器上实际运行/轨迹中看到；**【尚未验证的解释】**=合理推断但尚无独立实验证明。

---

## 1. 一次完整调用的顺序

```text
训练（run_bottleneck_suite.py::train_and_eval_one, L168-307）
  set_all_seeds(seed)                                      L179
  envs = [SingleAGVRMFSEnv("Layout-2","bottleneck_blockage") x16]  L189
  pot = PotentialEngine(envs[0], mode="dynamic_dstar_decoupled", omega=2.0, gamma=0.95) L190
  agent = DRSDQNAgent(..., gamma=0.95, lr=3e-4, batch_size=128, ...) L191-196
  for i, env: obs = env.reset(seed = seed*100000 + i*1000 + ep_count)  L199, L238
  外层循环（每轮 16 个环境各走 1 步）:
    acts = agent.select_actions_batch(np.stack(active obs), eps)
      -> agent.py L306-317: torch.from_numpy(obs).to(device) -> online_net -> argmax(1)（eps>0 时随机扰动）
    for each env:
      st = env.get_snapshot(); nobs, r_raw, done, _ = env.step(act); sn = env.get_snapshot()
      agent.store(obs, act, r_raw, nobs, done, st, sn)       L231-235
      if done: env.reset(next seed = base + ep_counts[i])     L236-238
    if len(replay_buffer) >= 1000: 更新 2 次 agent.update(beta)  L243-245
      -> agent.py L337-376: PER 采样 -> PotentialEngine.batch_shaping_rewards
         (search_planners.py L643-659 -> shaping_reward L623-641)
         -> Double DQN loss -> optimizer.step -> update_priorities
    每 24000 步 / 末步: evaluate_rl_vectorized_detailed(...) L247-266
  torch.save(best_sd) ; 加载 best_sd 到 online_net                     L268-270
  test_res = evaluate_rl_vectorized_detailed(Test seeds 12023..12122) L272
  json 落盘                                                             L279-300
```

评估（`run_bottleneck_suite.py::evaluate_rl_vectorized_detailed`, L80-113）：

1. `agent.online_net.eval()`（L86）；创建与 seed 一一对应的环境列表（L87），按 `seeds` 给定顺序 `reset(seed=s)`（L88）。
2. `active` 为仍在运行的索引列表（初始升序，L89）；每轮把 `active` 的当前 `obs` 按该顺序 `np.stack`（L92），一次批量 `select_actions_batch(obs_batch, eps=0.0)`（L93）。
3. 对每个 `idx, act` 调用一次 `env.step(act)`（L95-99），done 的环境下一轮移出 `active`，**不再 step**；未结束的环境保留在当前顺序中。
4. 回合结束后按环境状态计算 TCR/ESR/Len（L102-105）：`TCR=100*subgoals_done/(3*N_task)`，`ESR=100 当 subgoals_done==3*N_task 否则 0`，`Len=episode_steps/N_task 仅当成功否则 None`；Len 均值只在成功回合上取（L104, L109）。
5. 评估循环不调用优化器、不写 replay、不重置策略 RNG；`select_actions_batch` 带 `@torch.inference_mode()`，无额外随机数消耗（除非 eps>0 但评估 eps=0）。**【代码规则】**

训练/验证/测试 seed 隔离（`run_bottleneck_suite.py` L37-39, L199, L238, L248, L272）：训练环境 seed 为 `seed*100000 + i*1000 + 回合计数`；验证集固定 22023–22042；测试集固定 12023–12122。三组互不重叠。选模只用验证集（L247-259），测试集只用于最终评估（L272）。

---

## 2. 静态地图：`layouts.py::_build_layout2` (L56-93)

- 地图 16×16（W=16, H=16），坐标从 1 开始 `(row, col)`，第 1 行在最上方，列 1 在最左；数组访问减 1。
- 96 个货架位置：`r0 in (2,5,8,11)`, `dr in (0,1)`, `c0 in (2,7,12)`, `dc in range(4)`，即每块 2 行 ×4 列，共 4×3 块（L59-65）。
- 2 个拣选站：`(15,5)` 与 `(15,12)`（L66）。
- 巡逻轨道 `obs_track`：第 14 行、列 4–13，共 10 格（L67）；第二轨道 `obs_track_2` 在第 7 行列 2–15（L68），本轮 `bottleneck_blockage` 模式只使用 `obs_track`（`env.py::_init_obstacles` L112-117 仅在 `periodic_2` 追加第二条）。
- 瓶颈候选阻塞槽 `bottleneck_slots`：起点行 `r in (2,5,8,11)`、列 `c in (1,6,11,16)` 的竖直两格 `((r,c),(r+1,c))`，共 16 个槽、32 个候选格（L77-81）。**这些槽全部落在通道/走廊格上，不覆盖货架和拣选站**。
- 普通通道（track）允许双向通行；按 `get_obs` 的静态可通行掩码，空载时 track 与 shelf 均为可通行 (1)，拣选站为 0（L79-82）。

带行列标号的静态地图（`S`=货架，`P`=拣选站，`.`=普通通道，`~`=巡逻轨道，`*`=瓶颈候选阻塞槽位所在格；注意候选槽位于通道格）：

```text
      1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16
 1 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
 2 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
 3 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
 4 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
 5 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
 6 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
 7 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
 8 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
 9 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
10 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
11 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
12 |  *  S  S  S  S  *  S  S  S  S  *  S  S  S  S  *
13 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
14 |  .  .  .  ~  ~  ~  ~  ~  ~  ~  ~  ~  ~  .  .  .
15 |  .  .  .  .  P  .  .  .  .  .  .  P  .  .  .  .
16 |  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
```

同表机器可读版本见 `results/exp07/layout2_static_map.csv`，图见 `figures/exp07/layout2_static_map.png`。

---

## 3. `env.py::reset / _init_obstacles` (L111-139, L245-271)

- `self.rng = random.Random(0)`（L88）；`reset(seed)` 若传 seed 则 `self.rng.seed(seed)`（L246-247），因此**同一 seed 的整条随机流可复现**：初始障碍方向/位置 → 瓶颈阻塞重采样 → 货架顺序打乱 → 每个货架分配拣选站 → 起点选择，之后所有障碍重采样也从同一 rng 继续抽取。**【代码规则】** 实验轨迹中同 seed 重评 100/100 逐回合一致也验证了这一点（见实验八）。
- `_init_obstacles`：`obs_tracks=[spec.obs_track]`（L112）；`periodic_2` 才加第二轨道；`bottleneck_blockage` 不启用 `blockage_slots`，调用 `_resample_bottleneck_blockages(exclude=set())`（L135-138）。
- 巡逻障碍初始状态 `obs_states`：在轨道长度内 `randrange` 选下标；端点处方向只能朝内（1 或 -1），内部随机 ±1（L119-128）。
- 巡逻每步移动一格，到端点反向（L215-232）；`bottleneck_blockage` 下**每 20 步**（`episode_steps % 20 == 0`，在 `step` 先自增 episode_steps 后调用，见 L325-333、L233）重采样阻塞：先移动巡逻障碍，再用排除集合 `{self.pos, self.subgoal} ∪ patrol_set ∪ {pending_pos}`（L234-238）调用 `_resample_bottleneck_blockages`。重采样按起始行分层（`tier` 按槽首格行号 2/5/8/11 分组），每层候选槽先排除任何含 exclude 格的槽（L186），`max_block=min(3, 该层槽数−1, 有效槽数)` 即**每层最多封 3 个槽，至少留 1 条竖直通道**（L188），用 `rng.sample(valid, max_block)` 选取（L190），把槽内两格并入阻塞集合（L191），再做**负载静态连通性** `_is_fully_connected`（L141-174：只走 track 格，要求所有未阻塞 track 连通、所有未被封的货架至少邻接一个可见 track、每个拣选站至少有两个可见 track 邻居）作为整体接受条件；若 30 次尝试都不满足，最终 `self.blockage_cells=()`（L182-195）。**【代码规则】**
- 任务生成：`station_order = list(self.station_list)`（96 个货架全部），`rng.shuffle`（L252-253），`self.tasks = [(st, rng.choice(self.picks)) for st in station_order]`（L254）。因此 `len(tasks)` 在 Layout-2 为 **96**，但 `N_task = min(spec.num_stations, 50) = 50`（L84），训练/评估**只执行前 50 个任务**（`task_idx>=N_task` 时结束，L382-390）。**【代码规则；运行观察：实验三 `my_test_env.py` 输出任务总数 50，实际栈/轨迹 `meta.tasks` 长度也为 50。】**
- 起点：`valid_starts = [p for p in self.tracks if p not in obs_set]`（L261-263），其中 `obs_set=set(self.obs_tuple)` 包含初始巡逻和初始阻塞格（`_sync_obs_tuple` L211-213；初始阻塞在 L138 重采样后同步），保证机器人初始在未占用通道上。**【代码规则】**
- 初始状态：`task_idx=0, stage=0, loaded=False, subgoal=tasks[0][0], subgoals_done=0, episode_steps=0, subgoal_steps=0, done=False`（L255-270）。**【代码规则】**

---

## 4. `env.py::get_obs / get_snapshot` (L297-319)

观测形状 `(6, 16, 16)` float32（`np.stack` L311），通道顺序：

| 通道 | 变量 | 含义 |
|---:|---|---|
| 0 | `vlm` | 当前可通行掩码：空载取 `_base_empty`（track+shelf=1，pick=0），负载取 `_base_loaded`（仅 track=1）；把当前 `subgoal` 位置置 1；再把 `obs_tuple`（巡逻+阻塞）位置置 0（L298-302）。动态障碍覆盖目标例外：**障碍优先**。 |
| 1 | `flm` | `1 - vlm` 的补掩码（L303） |
| 2 | `clm` | 当前 AGV 位置 one-hot（L305-306） |
| 3 | `tlm` | 当前 `subgoal` one-hot（L308-309） |
| 4 | `coord_x` | 归一化列坐标，`np.linspace(-1,1,W)` 广播到每行（L72, L74-75） |
| 5 | `coord_y` | 归一化行坐标，`np.linspace(-1,1,H)` 广播到每列（L73-75） |

- 形状检查：`coord_x[0,:]` 从 −1 到 1 步长 2/15；`coord_y[:,0]` 从 −1 到 1；第 1 行在上（`indexing="ij"` + `meshgrid`）对应数组 `[row-1, col-1]`。**【代码规则；单测 `TestResetAndObservation.test_observation_channels` 通过】**
- **网络看不到的信息（直接通道）**：`loaded` 没有单独通道（只通过 vlm 静态掩码变化间接体现）、`stage`、`task_idx`、订单列表/未来订单、`subgoals_done`、`subgoal_steps`、`episode_steps`、巡逻方向 `d`、障碍下一时刻位置/是否即将重采样、步数是否接近 128 上限。**【代码规则】**
- `get_snapshot` 只返回不可变 `Snapshot(obs_tuple, pos, subgoal, loaded)`（L26-31, L313-319）。它**不足以单独恢复完整环境状态**：缺 `tasks`、`task_idx`、`stage`、`subgoals_done`、`episode_steps`、`subgoal_steps`、`done`、`obs_tracks`/`obs_states`（巡逻方向）、`rng` 状态、障碍模式参数。要精确回放还需轨迹记录的环境状态或完整状态转储。**【代码规则】**

---

## 5. `env.py::is_passable / step`：规则与优先级

### 5.1 `is_passable(r,c,loaded,subgoal,obs_tuple)` (L273-295)

按顺序：
1. 越界 `r<1 or r>H or c<1 or c>W` → False（L281-282）。
2. `(r,c)` 在 `obs_tuple`（实际 `self.obs_tuple` 当前巡逻+阻塞）→ False（L283-285）。**动态障碍优先于所有目标例外**。
3. `cell_type==0` track → True（L286-288）。
4. `cell_type==2` picking station → 仅当 `(r,c)==subgoal` 才 True（L289-291），无论空载/负载。
5. `cell_type==1` shelf：空载（`loaded=False`）→ True；负载 → 仅 `(r,c)==subgoal` 才 True（L292-295）。

### 5.2 `step(action)` 判定顺序 (L321-399)

1. 若 `self.done` 已 True → 抛 `RuntimeError("step() called after episode termination.")`（L322-323）。**【代码规则；单测已验证】**
2. `episode_steps += 1`，`subgoal_steps += 1`（L325-326）；`action∈{0,1,2,3}` 对应 `Up,Down,Left,Right`，增量 `(-1,0),(1,0),(0,-1),(0,1)`（L22-23, L327）。**没有等待动作**。
3. 计算候选格 `q=(nr,nc)`，并先保存 `old_pos=self.pos`、`old_obs=self.obs_tuple`（L329-330）。
4. **先更新动态障碍** `_step_obstacles(pending_pos=q)`（L333）：巡逻移动；若是第 20 倍数步则重采样阻塞并排除 `{old_pos, subgoal, patrol_new, q}`。注意此时 `self.pos` 仍是动作前位置 `old_pos`。
5. 冲突判定（L336）：`edge_swap = (q in old_obs) and (old_pos in self.obs_tuple)`，其中 `self.obs_tuple` 是更新后的 O1；`if edge_swap or (not self.is_passable(nr,nc)):` → 非法终止：`self.done=True, self.collision_terminated=True`，返回 `get_obs(), -10.0, True, {illegal:True, timeout:False, subgoals_done, completed_all:False}`（L337-345）。非法时**不移动**，`pos` 保持原值，且 `episode_steps/subgoal_steps` 已自增。**【代码规则】**
6. 合法则 `self.pos=(nr,nc)`（L347）。
7. 若 `self.pos != self.subgoal`（L350）：
   - 若 `self.subgoal_steps >= max_subgoal_steps`（=4×(16+16)=128，L85）→ 超时终止：`done=True, timeout_terminated=True`，返回 `get_obs(), -0.1, True, {illegal:False, timeout:True, subgoals_done, completed_all:False}`（L351-359）。
   - 否则普通步：返回 `-0.1, done=False`（L360-365）。
8. 若到达子目标（L367-392）：`subgoals_done += 1`；`subgoal_steps=0`（L368-369）；读取当前任务 `cur_st, cur_pk = self.tasks[self.task_idx]`（L370）；按 stage 切换：

| 动作前 stage | 动作前 subgoal | 合法到达后 stage | 负载变化 | 新 subgoal | task_idx | 返回 reward / done |
|---|---|---|---|---|---|---|
| 0 Pickup | 当前任务货架 `cur_st` | 1 Delivery | 空 `False`→载 `True` | 指定拣选站 `cur_pk`（L372-375） | 不变 | +10.0 / False |
| 1 Delivery | 指定拣选站 `cur_pk` | 2 Return | 载→载（再次置 True，L377） | 原货架 `cur_st`（L376-379） | 不变 | +10.0 / False |
| 2 Return | 原货架 `cur_st` | `task_idx+=1`；若 `<N_task` → 0 Pickup，否则保持 2 | 载→空 `False`（L381） | 若还有任务：`tasks[task_idx][0]`（L391-392）；若全部完成：**保留旧 subgoal**（未再赋值） | 若 `<N_task` 加 1（L382）；完成时 `task_idx==N_task` | 未全部完成 +10.0 / False；全部完成 +10.0 / True, `completed_all=True`（L383-390） |

- 非终止状态恒有 `subgoals_done == 3*task_idx + stage`（0-2 阶段）。成功终止时 `subgoals_done==3*N_task==150`，`task_idx==N_task==50`，`stage` 保留旧值 2，`loaded=False`，`done=True`，`completed_all=True`。**【代码规则；单测 `test_three_arrivals_and_completion` 检查了每一步】**
- 单个子目标上限 128 步。第 128 步**合法到达按到达处理**（到达分支在前，且先 `subgoal_steps=0`）；第 128 步合法但未到达按超时；第 128 步非法则按非法终止（非法检查在移动/到达之前）。**【代码规则；三个单测分别覆盖】**
- 原始奖励：普通步及未到达超时 −0.1；到达子目标 +10.0；非法 −10.0（`reward_step/reward_subgoal/reward_illegal` 默认值 L39-41，使用 L340, L354, L360, L385, L394）。评估轨迹中记录的 `raw_reward` 是环境原始奖励，不是加上塑形后的训练总奖励。**【代码规则】**

### 5.3 状态机图

```text
            reset(seed)
                │ stage=0, loaded=False, subgoal=S(task[0])
                ▼
       ┌──► [0 Pickup] ──到达货架 S──► [1 Delivery] ──到达拣选站 P──► [2 Return]
       │      loaded=False              loaded=True                    loaded=True
       │      target=S                  target=P                       target=S
       │                                                               │
       │                 到达货架 S 且 task_idx+1 < N_task             │
       └──────────────────── stage=0, loaded=False, target=下一货架 ◄──┤
                                                                       │
                          到达货架 S 且 task_idx+1 == N_task            │
                           DONE, completed_all=True, task_idx=N_task ◄─┘
  任意合法/非法动作: 候选格越界/在 O1/静态违规/edge_swap → 非法终止 (F1/F4/F3/F2)
  任意合法未到达: subgoal_steps>=128 → 超时终止 (F5)
```

---

## 6. `agent.py::select_actions_batch / update`

- `select_actions_batch`（L306-317）：`obs` 转 float 后整批送 `online_net`，`q.argmax(dim=1)` 取贪心动作；eps>0 时用 `self.rng.random(n)<eps` 掩码替换为 `self.rng.integers(0,4)`（仅训练）。**动作空间固定 4 个方向，没有合法动作掩码/动作过滤/等待动作**；网络可能输出撞障碍、越界、违规动作，环境会按规则判非法终止。评估时 eps=0，因此纯 argmax。**【代码规则】**
- 原始奖励与塑形奖励：`agent.update` 中若 `potential_engine is not None` 调用 `batch_shaping_rewards(st_list, sn_list, dones, live_obs_tuple)` 得 `f_shaping`，总奖励 `rewards_tot = r_raw + f_shaping`；否则总奖励即 `r_raw`（agent.py L342-348）。`st_list/sn_list` 来自 replay 保存的 `Snapshot`（`store` 时 `st=get_snapshot()` 在 step 前、`sn=get_snapshot()` 在 step 后，run_bottleneck_suite L232-235）。**【代码规则】**
- 目标网络与 Double DQN（L357-361）：`q_pred = online_net(obs).gather(action)`；`next_acts = online_net(next_obs).argmax(dim=1)`（在线网络选动作）；`next_q = target_net(next_obs).gather(next_acts)`（目标网络评估）；`target = rew_t + (1-done_t)*gamma*next_q`。终止步 `done_t=1` 时目标仅为 `rew_t`。损失为 PER 权重加权 smooth-L1（L363），梯度裁剪 10.0（L367），Adam lr 由外部调度（L290, L294-296, run_bottleneck_suite L223-226）。目标网络每 `target_sync_updates=250` 次 update 从 online 复制（L373-374）。**【代码规则】**
- PER：replay `alpha=0.5, eps_per=1e-6`（L291）；优先级 `abs(td)+eps` 裁剪 max 2.0（L245-251）；beta 从 0.4 线性到 1.0（run_bottleneck_suite L221），`weights=(N*probs)^(-beta)` 再归一化（agent.py L227 附近）。**【代码规则】**
- 训练循环：每轮 16 个环境各 step 一次，`total_steps += 16`（L242）；buffer 长度（转移条数）达到 1000 后每轮更新 `updates_per_step=2` 次（L243-245）。首轮达到 1000 条是第 63 轮（第 62 轮后 992 条，第 63 轮后 1008 条），故更新次数 `(15000−62)×2 = 29876`，与 JSON 的 `num_updates` 一致。**【代码规则；运行观察：四条训练 JSON 均为 29876。】** 注意：`num_updates` 不是按单步 2 次计算，而是按 16 环境向量步 2 次，因此 240000/16=15000 轮。

---

## 7. `search_planners.py::PotentialEngine.shaping_reward` (L466-664)

- 势函数（`potential`, L604-621）：主配置 `dynamic_dstar_decoupled` 属于 `dynamic_dstar*` 分支，`phi(s) = -omega * min(d(s,obs), g_cap) / g_max`，其中 `g_max=W+H=32`（L491），`g_cap=2*g_max=64`（L492），`omega=2.0`。`d` 由带缓存的 D* Lite（或 static_astar 模式的 A*）在给定 `Snapshot` 的 `pos/obs_tuple/subgoal/loaded` 上计算。缓存 key 是 `(obs_key, subgoal, loaded, pos)`（L523-524）。
- 塑形回报（L623-641）：`phi_t = potential(snap_t, live_obs_tuple)`；若 `done` 则 `phi_next = 0.0`（L631-632），终止步塑形项为 `−phi_t`；非终止且模式为 `dynamic_dstar_decoupled` 时：
  - 使用**动作前快照 `snap_t` 的地图、负载和目标**：`obs_tilde = tuple(o for o in snap_t.obs_tuple if o != snap_next.pos)`（L636），从旧障碍集合中移除落点 `snap_next.pos`；
  - `d_next = get_distance(snap_next.pos, obs_tilde, snap_t.subgoal, snap_t.loaded)`，即下一位置在旧拓扑、旧目标、旧负载下的距离（L637）；
  - `phi_next = -omega * min(d_next, g_cap) / g_max`（L638）；
  - 返回 `gamma * phi_next − phi_t`（L641）。
  - 其他模式（如 `dynamic_dstar`、`mismatched`、`apf`）使用 `potential(snap_next)` 或 live obs。**【代码规则】**
- 含义：到达子目标导致 stage/load/subgoal 切换时，`dynamic_dstar_decoupled` 仍用旧目标/旧负载计算下一状态势，因此不会因阶段切换产生一次性势函数“冲击”；但**终止步无论到达还是失败都令 Φ′=0**，会带来终止塑形项（这是 PBRS 终止约定，不是原始奖励）。回放时使用哪个时刻地图/负载/目标必须按上述区分。**【代码规则】**
- `batch_shaping_rewards` 逐条调用同一 `shaping_reward`（L643-659），训练时 `live_obs_tuple=envs[0].obs_tuple` 仅对 mismatched 模式使用（agent.py L344；search_planners L615-618），主配置不使用 live obs。**【代码规则】**

---

## 8. `run_bottleneck_suite.py`：训练、验证、测试与选模

- 配置（L37-62, L168-196）：训练种子 `[2023,2024,2025]`；验证 `VAL_SEEDS=list(range(22023,22043))` 共 20 个；测试 `TEST_SEEDS=list(range(12023,12123))` 共 100 个；`BUDGET_240K=240000`；`KWARGS_240K`: omega 2.0, num_envs 16, updates_per_step 2, buffer_capacity 50000, target_sync_updates 250, eps_min 0.01（L63-70）；`CONFIG_SPECS["drs_dqn_decoupled"] = ("dynamic_dstar_decoupled", True, "DRS-DQN (Shock-Decoupled)")`（L47-55）。**【代码规则】**
- 调度（L213-226）：`frac=total_steps/240000`；eps 在 frac<0.30 从 1.0 线性降到 0.01，0.30≤frac<0.80 保持 0.01，frac≥0.80 为 0；beta=0.4+0.6*frac；当 total_steps≥0.60*240000=144000 且当前 lr>1.5e-4 时 `set_lr(1e-4)`；`elif total_steps>=0.85*240000=204000 且 lr>5e-5 时 set_lr(3e-5)`（注意这两个判断共用 if/elif，且 144000 之后 lr 已是 1e-4，到 204000 时 `elif` 条件的前一 `if` 为 `lr>1.5e-4` 为 False，故可进入 elif 降为 3e-5；与配置描述一致）。**【代码规则】**
- 验证与选模（L202, L206-210, L247-259, L268-270）：`eval_interval=max(10000,(240000//10)//16*16)=24000`；在 step 0 先验证并记录 `curve[0]`（不参与 best 更新，`best_score` 初始 `(-1,-1,-1e9)`，`best_sd` 初始为初始网络权重）；每 24000 步及末步验证，`len_val = vr["len"] 若不为 NaN 否则 1e6`，`sc=(TCR,ESR,-len_val)`，`if sc>=best_score:` 更新 best_sd（**同分取较晚检查点**，因为 `>=`）；训练结束后 `torch.save(best_sd, out_ckpt)` 并加载 best_sd 做测试（L269-272）。**【代码规则】** 因此保存的 `.pt` 是验证集最优权重的 `online_net.state_dict()`。
- Len 处理：`evaluate_rl_vectorized_detailed` 中失败回合 `ep_lens` 为 `None`，汇总 `len` 仅对成功回合求均值，无成功回合时为 `NaN`（L102-110）；训练循环把验证曲线中的 `NaN` 写成 `None`（L249, L254）；JSON 写入时 Python `json.dump` 默认允许 NaN（L299-300），本次四条训练 JSON 的 `len` 均有限；实验八统一将失败 Len 归一为 `null` 比较。**【代码规则；运行观察】**
- 注意当前代码与 `--stage aggregate` 会读取 7 种配置及搜索基线（L310-345），本轮按任务书**不调用 aggregate**，只运行 `--stage train --configs drs_dqn_decoupled --seeds ...` 或隔离的 `run_one.py`。**【代码规则】**

---

## 9. 真实任务执行示例（取自正式轨迹 `s2023_main / test_seed 12023`）

来源：`$RUNS/traces/s2023_main/test_12023.jsonl.gz`（`s2023_main` 实验五权重；该回合最终失败，但前几单完整）。初始：`pos=(7,6)`，任务列表第 0 项 `station=(12,5) -> picking=(15,12)`，第 1 项 `station=(9,4) -> picking=(15,5)`；`N_task=50`，本回合共 1692 步。

| 时刻 t | 动作 | 动作前位置→后位置 | 动作前阶段/负载/目标 | 事件 | 到达后阶段/负载/新目标 | task_idx | subgoals_done | raw reward |
|---:|---|---|---|---|---|---:|---:|---:|
| 6 | Down | `(11,5)→(12,5)` | Pickup / False / `(12,5)` | `pickup` | Delivery / True / `(15,12)` | 0 | 1 | +10.0 |
| 16 | Down | `(14,12)→(15,12)` | Delivery / True / `(15,12)` | `delivery` | Return / True / `(12,5)` | 0 | 2 | +10.0 |
| 26 | Up | `(13,5)→(12,5)` | Return / True / `(12,5)` | `return` | Pickup / False / `(9,4)` | 1 | 3 | +10.0 |
| 27 | Up | `(12,5)→(11,5)`（普通移动） | Pickup / False / `(9,4)` | `move` | Pickup / False / `(9,4)` | 1 | 3 | −0.1 |
| 30 | Up | `(10,4)→(9,4)` | Pickup / False / `(9,4)` | `pickup`（任务 2 取货） | Delivery / True / `(15,5)` | 1 | 4 | +10.0 |

- 由表可见：任务编号 `task_idx` 只在 Return 到达原货架后加 1；Pickup/Delivery 期间不变；负载只在 Pickup 到达后由 False→True、Return 到达后由 True→False。**【运行观察】**
- 判断“某次取货属于哪张订单”：在轨迹中需同时记录 `task_idx` 与 `tasks` 列表（本轨迹 `meta.tasks` 给出完整 50 个任务），仅看 `pos/subgoal/loaded` 快照无法区分同一货架在不同订单或同一状态的语义；`meta.tasks[task_idx]` 给出订单 ID（0 起始，界面显示 +1）、货架与指定拣选站。**【代码规则+运行观察】**

---

## 10. 最小测试集与结果（实验七新增）

新增 `tests/test_env_boundaries.py`（unittest，人工构造状态只用于单测，不进入统计/代表案例）。执行命令：

```bash
source ~/Work/xxl/env.sh   # 或 export PYTHONNOUSERSITE=1 并把 envs/drs_dqn/bin 放 PATH
cd ~/Work/xxl/agv-single-verification
python -m unittest discover -s tests -v
```

测试覆盖与实测结果（20/20 通过，含 18 项边界/记录器测试与 2 项轨迹标签测试，详见 `results/exp07/unittest_output.txt`；原始 7 项上游测试另存 `results/exp07/upstream_test_output.txt`，7/7 通过）：

| # | 测试 | 初始条件/动作 | 期望 | 实测 |
|---:|---|---|---|---|
| 1 | `test_same_seed_reset_identical` / `test_observation_channels` | 同 seed=777 两次 reset；seed=123 obs 通道 | 起点/任务/初始障碍一致；通道 0+1=1、位置/目标各一个标记、坐标通道范围 [-1,1] | 通过 |
| 2 | `test_passability_table` | 空载/负载 × 普通货架、目标货架、非目标/目标拣选站、动态障碍覆盖目标 | 空载货架可走；负载仅目标货架/目标拣选站；拣选站仅当前目标可进；动态障碍优先 | 通过 |
| 3 | `test_three_arrivals_and_completion` / `test_ordinary_step_waits_for_max_steps` | N_task=2 人工任务序列依次到达 6 次；普通移动 | 阶段、负载、task_idx、subgoal、subgoals_done、subgoal_steps=0、reward=+10/-0.1、完成 done/complete_all；终止后 step 抛错 | 通过 |
| 4 | `TestIllegalModes` 5 个用例 | 越界、巡逻占格、阻塞占格、对向交换、负载进非目标货架、空载进非目标拣选站、合法移动对照 | 非法位置不变、候选位置保存、reward −10、done/illegal 标志、fine/author 标签；合法移动 −0.1 且位置更新 | 通过 |
| 5 | `TestStep128AndResample` 5 个用例 | 第 128 步合法到达/合法未到达/非法；第 20 步重采样排除集合；直接重采样排除槽 | 到达优先按到达（+10, subgoal_steps 清零）；未到达超时（−0.1, subgoal_steps=128）；非法优先（−10）；exclude 含旧位置、目标、候选下一位置、新巡逻位置；连通性保持 | 通过 |
| 6 | `TestTraceRecorderConsistency` 2 个用例 | 3 个 seed 固定随机动作序列 + 2 个 seed 贪心动作序列，最长 250 步 | 开启/关闭记录器的 obs、reward、done、pos、stage、task_idx、loaded、subgoal、subgoals_done、subgoal_steps、episode_steps、obs_tuple 逐字段一致；记录字段与前后帧连续 | 通过（首处分歧逻辑：失败时打印 seed 与 t 及字段） |

**【运行观察】** 全部 20 项通过，未出现记录器导致的首次不一致。

---

## 11. 三个待验证问题与可能改动的函数位置（仅接口分析，本轮不实现）

1. **执行中替换拣选站（如 Delivery 途中将任务 0 的 `cur_pk` 从 `(15,12)` 改为 `(15,5)`）**
   - 可沿用的字段：`env.tasks`（列表内为 `(station, pick)` 元组）、`task_idx`、`stage`、`subgoal`、`loaded`；轨迹中的 `task_idx/stage/subgoal/loaded/pos` 与 `event`。
   - 缺少的业务语义：任务书/订单事件日志（谁在何时把哪个订单的拣选站改为哪）、是否需要取消已走过的路径/重新规划目标、改单生效的时点（动作前/动作后/到达后）、旧目标作废是否计失败/重试；当前环境没有“任务版本/中断事件”字段。
   - 可能失效的历史事件：`subgoal` 直接覆盖为目标新拣选站后，旧 `Snapshot.subgoal` 的势函数 PBRS 塑形在回放时使用的旧目标与新目标不一致；`subgoals_done` 分子仍是 3×N_task 的比例，但 “Delivery 到达” 必须按新目标判定；历史轨迹中的 `event=delivery` 若按旧目标记录将无法区分改单前/后；需要修改`env.step` 的到达判定/`subgoal` 切换及评估指标定义，并新增事件日志。**本轮未实现。**
2. **已取货后取消订单（例如任务 0 在 stage=1 Delivery 或 stage=2 Return 时订单取消）**
   - 可沿用的字段：`stage`、`loaded`、`task_idx`、`subgoal`、`subgoals_done`、`tasks`。
   - 缺少的业务语义：取消时已取货物如何处置（返架/原地卸货/仍配送再返架）、此时 `loaded=True` 的合法动作集合是否改变、取消是否算已完成子目标、对 TCR 分母（固定 3×N_task 还是按有效任务重算）的影响、后续任务是否前移。
   - 可能失效的历史事件：若取消发生在已取货后并把 `loaded` 强制设 False，则与 `Snapshot(loaded)`/势函数拓扑及 `stage` 不变量 `subgoals_done==3*task_idx+stage` 冲突；若直接 `task_idx+=1` 跳过 Return，则 `subgoals_done` 会落后/超前，`Return` 事件计数与 `completed_tasks` 校验失效；需要修改 `env.step`/`reset` 任务表示和 `evaluate_rl_vectorized_detailed` 的 TCR/ESR/Len 分母定义。**本轮未实现。**
3. **插入检查点（在任务序列中插入额外检查点/必经点）**
   - 可沿用的字段：`tasks`（可扩展为多阶段目标）、`stage`、`subgoal`、`subgoals_done`、`subgoal_steps`、`max_subgoal_steps=128`。
   - 缺少的业务语义：检查点的次序与类型（取货前/配送后/返还前）、插入后每个任务阶段数是否仍为 3、是否影响货架/拣选站合法性例外（当前 `is_passable` 仅对货架/拣选站按 `subgoal` 放行，普通通道无需例外）、检查点是否参与 `subgoals_done/(3*N_task)` 分母。
   - 可能失效的历史事件：`subgoals_done == 3*task_idx + stage` 只在每任务 3 阶段时成立；插入检查点后历史轨迹的 `event` 三元组、`return_events == completed_tasks` 校验、PBRS 的 `subgoal` 切换冲击处理（`dynamic_dstar_decoupled` 仍用旧 `snap_t.subgoal`）都需重验；需修改 `env.reset` 的任务生成、`env.step` 的到达/切阶段逻辑以及评估指标定义。**本轮未实现。**
