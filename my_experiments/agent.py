"""
Dueling CNN Q-Network, SumTree Prioritized Experience Replay (PER) with 12-tuple
historical snapshots, and Double Dueling DQN learner (DRS-DQN & RL baselines).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import Snapshot
from search_planners import PotentialEngine


class DuelingCNNQNet(nn.Module):
    """
    Layout-agnostic Multi-Scale Dilated ResNet + Ego/Target/Coarse-Global Dueling Q-Network:
      - Conv(6 -> 32, k=3, p=1) + GN(4, 32) + ReLU
      - Conv(32 -> 64, k=3, d=2, p=2) + GN(8, 64) + ReLU
      - ResBlock1(64 -> 64, k=3, d=1, p=1, GN(8, 64))
      - ResBlock2(64 -> 64, k=3, d=4, p=4, GN(8, 64))
      - Readout: [f_ego (64), f_goal (64), f_coarse (8*4*4=128)] -> 256 -> Linear(256, 128) + ReLU
      - Dueling V(s) -> 1, A(s,a) -> 4
    """

    def __init__(self, H: int = 16, W: int = 16, in_channels: int = 6, num_actions: int = 4):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
        )
        self.res1_conv1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.res1_gn1 = nn.GroupNorm(8, 64)
        self.res1_conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.res1_gn2 = nn.GroupNorm(8, 64)

        self.res2_conv1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2)
        self.res2_gn1 = nn.GroupNorm(8, 64)
        self.res2_conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2)
        self.res2_gn2 = nn.GroupNorm(8, 64)

        self.relu = nn.ReLU(inplace=True)

        self.coarse_proj = nn.Sequential(
            nn.Conv2d(64, 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 + 64 + 128, 128),
            nn.ReLU(inplace=True),
        )
        self.val_head = nn.Linear(128, 1)
        self.adv_head = nn.Linear(128, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        clm = x[:, 2:3]  # (B, 1, H, W)
        tlm = x[:, 3:4]  # (B, 1, H, W)

        feat = self.conv1(x)
        feat = self.conv2(feat)

        r1 = self.relu(self.res1_gn1(self.res1_conv1(feat)))
        r1 = self.res1_gn2(self.res1_conv2(r1))
        feat = self.relu(feat + r1)

        r2 = self.relu(self.res2_gn1(self.res2_conv1(feat)))
        r2 = self.res2_gn2(self.res2_conv2(r2))
        feat = self.relu(feat + r2)

        f_ego = (feat * clm).sum(dim=(2, 3))    # (B, 64)
        f_goal = (feat * tlm).sum(dim=(2, 3))   # (B, 64)
        f_coarse = self.coarse_proj(feat).flatten(1)  # (B, 128)

        h = self.fc(torch.cat([f_ego, f_goal, f_coarse], dim=1))
        v = self.val_head(h)
        a = self.adv_head(h)
        return v + (a - a.mean(dim=1, keepdim=True))


class SumTree:
    """Fast array-based binary SumTree for O(log N) prioritized sampling."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.write_idx = 0
        self.size = 0

    def total(self) -> float:
        return float(self.tree[0])

    def add(self, priority: float) -> int:
        data_idx = self.write_idx
        tree_idx = data_idx + self.capacity - 1
        self.update(tree_idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1
        return data_idx

    def update(self, tree_idx: int, priority: float) -> None:
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def get(self, s: float) -> Tuple[int, float, int]:
        idx = 0
        cap_minus_1 = self.capacity - 1
        while idx < cap_minus_1:
            left = 2 * idx + 1
            right = left + 1
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - cap_minus_1
        return idx, float(self.tree[idx]), data_idx


class ReplayBuffer12Tuple:
    """
    Experience replay storing 6-channel observations, actions, raw rewards, terminal flags,
    and historical snapshots (obs_tuple, pos, subgoal, loaded) at both endpoints.
    Supports both SumTree PER and uniform sampling.
    """

    def __init__(
        self,
        capacity: int,
        H: int,
        W: int,
        use_per: bool = True,
        alpha: float = 0.5,
        eps_per: float = 1e-6,
    ):
        self.capacity = capacity
        self.use_per = use_per
        self.alpha = alpha
        self.eps_per = eps_per

        self.obs = np.zeros((capacity, 4, H, W), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, 4, H, W), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.snaps_t: List[Optional[Snapshot]] = [None] * capacity
        self.snaps_next: List[Optional[Snapshot]] = [None] * capacity

        self.tree = SumTree(capacity) if use_per else None
        self.max_priority = 1.0
        self.write_idx = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(
        self,
        s: np.ndarray,
        a: int,
        r_raw: float,
        s_next: np.ndarray,
        done: bool,
        snap_t: Snapshot,
        snap_next: Snapshot,
    ) -> None:
        if self.use_per:
            p = self.max_priority ** self.alpha
            idx = self.tree.add(p)
            self.size = self.tree.size
        else:
            idx = self.write_idx
            self.write_idx = (self.write_idx + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

        self.obs[idx] = s[:4].astype(np.uint8, copy=False)
        self.next_obs[idx] = s_next[:4].astype(np.uint8, copy=False)
        self.actions[idx] = a
        self.rewards[idx] = r_raw
        self.dones[idx] = 1.0 if done else 0.0
        self.snaps_t[idx] = snap_t
        self.snaps_next[idx] = snap_next

    def sample(
        self,
        batch_size: int,
        beta: float,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Snapshot], List[Snapshot], np.ndarray, np.ndarray]:
        if not self.use_per:
            idxs = rng.integers(0, self.size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)
            tree_idxs = idxs
        else:
            total = self.tree.total()
            seg = total / batch_size
            tree_idxs = np.empty(batch_size, dtype=np.int64)
            data_idxs = np.empty(batch_size, dtype=np.int64)
            priorities = np.empty(batch_size, dtype=np.float64)
            for i in range(batch_size):
                lo = seg * i
                hi = seg * (i + 1)
                v = float(rng.uniform(lo, hi))
                t_idx, prio, d_idx = self.tree.get(min(v, total - 1e-12))
                if d_idx >= self.size:
                    d_idx = int(rng.integers(0, self.size))
                    t_idx = d_idx + self.capacity - 1
                    prio = max(self.tree.tree[t_idx], 1e-8)
                tree_idxs[i] = t_idx
                data_idxs[i] = d_idx
                priorities[i] = max(prio, 1e-12)
            probs = priorities / max(total, 1e-12)
            weights = (self.size * probs) ** (-beta)
            weights = (weights / max(weights.max(), 1e-8)).astype(np.float32)
            idxs = data_idxs

        st_list = [self.snaps_t[int(i)] for i in idxs]
        sn_list = [self.snaps_next[int(i)] for i in idxs]
        return (
            self.obs[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_obs[idxs],
            self.dones[idxs],
            st_list,
            sn_list,
            weights,
            tree_idxs,
        )

    def update_priorities(self, tree_idxs: np.ndarray, td_errors: np.ndarray) -> None:
        if not self.use_per:
            return
        abs_td = np.clip(np.abs(td_errors), 0.0, 5.0) + self.eps_per
        self.max_priority = min(2.0, 0.95 * self.max_priority + 0.05 * float(abs_td.max()))
        for t_idx, err in zip(tree_idxs, abs_td):
            self.tree.update(int(t_idx), float(err) ** self.alpha)


class DRSDQNAgent:
    def __init__(
        self,
        H: int,
        W: int,
        device: torch.device,
        potential_engine: Optional[PotentialEngine] = None,
        use_per: bool = True,
        gamma: float = 0.95,
        lr: float = 2e-4,
        batch_size: int = 64,
        buffer_capacity: int = 30000,
        target_sync_updates: int = 200,
        seed: int = 2023,
    ):
        self.H = H
        self.W = W
        self.device = device
        self.potential_engine = potential_engine
        self.use_per = use_per
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_sync_updates = target_sync_updates
        self.rng = np.random.default_rng(seed)

        self.online_net = DuelingCNNQNet(H, W).to(device)
        self.target_net = DuelingCNNQNet(H, W).to(device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        # Precompute CoordConv X, Y channels on target device for compact uint8 replay reconstruction
        xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        self.coords_t = torch.from_numpy(np.stack([gx, gy], axis=0)).unsqueeze(0).to(device)

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
        self.buffer = ReplayBuffer12Tuple(buffer_capacity, H, W, use_per=use_per, alpha=0.5, eps_per=1e-6)
        self.num_updates = 0

    def set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @torch.inference_mode()
    def select_action(self, obs: np.ndarray, eps: float = 0.0) -> int:
        if eps > 0.0 and self.rng.random() < eps:
            return int(self.rng.integers(0, 4))
        x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        q = self.online_net(x)
        return int(q.argmax(dim=1).item())

    @torch.inference_mode()
    def select_actions_batch(self, obs_batch: np.ndarray, eps: float = 0.0) -> np.ndarray:
        """Vectorized batch action selection for N parallel single-AGV environments."""
        n = obs_batch.shape[0]
        x = torch.from_numpy(obs_batch).to(self.device)
        q = self.online_net(x)
        acts = q.argmax(dim=1).cpu().numpy()
        if eps > 0.0:
            rand_mask = self.rng.random(n) < eps
            if rand_mask.any():
                acts[rand_mask] = self.rng.integers(0, 4, size=int(rand_mask.sum()))
        return acts

    def store(
        self,
        s: np.ndarray,
        a: int,
        r_raw: float,
        s_next: np.ndarray,
        done: bool,
        snap_t: Snapshot,
        snap_next: Snapshot,
    ) -> None:
        self.buffer.push(s, a, r_raw, s_next, done, snap_t, snap_next)

    def _expand_obs(self, obs_u8: np.ndarray) -> torch.Tensor:
        b = obs_u8.shape[0]
        x4 = torch.from_numpy(obs_u8).to(self.device, non_blocking=True).float()
        coords = self.coords_t.expand(b, -1, -1, -1)
        return torch.cat([x4, coords], dim=1)

    def update(self, beta: float = 0.4, live_obs_tuple: Optional[Tuple[Tuple[int, int], ...]] = None) -> float:
        obs, act, r_raw, next_obs, dones, st_list, sn_list, weights, tree_idxs = self.buffer.sample(
            self.batch_size, beta, self.rng
        )

        if self.potential_engine is not None:
            f_shaping = self.potential_engine.batch_shaping_rewards(
                st_list, sn_list, dones, live_obs_tuple=live_obs_tuple
            )
            rewards_tot = r_raw + f_shaping
        else:
            rewards_tot = r_raw

        obs_t = self._expand_obs(obs)
        next_obs_t = self._expand_obs(next_obs)
        act_t = torch.from_numpy(act).to(self.device)
        rew_t = torch.from_numpy(rewards_tot).to(self.device)
        done_t = torch.from_numpy(dones).to(self.device)
        w_t = torch.from_numpy(weights).to(self.device)

        q_pred = self.online_net(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_acts = self.online_net(next_obs_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs_t).gather(1, next_acts).squeeze(1)
            target = rew_t + (1.0 - done_t) * self.gamma * next_q
        td_err = target - q_pred
        loss = (w_t * F.smooth_l1_loss(q_pred, target, reduction="none")).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        self.optimizer.step()

        self.buffer.update_priorities(tree_idxs, td_err.detach().cpu().numpy())

        self.num_updates += 1
        if self.num_updates % self.target_sync_updates == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save(self.online_net.state_dict(), path)

    def load(self, path: str) -> None:
        sd = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(sd)
        self.target_net.load_state_dict(sd)
