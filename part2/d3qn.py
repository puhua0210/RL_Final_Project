#!/usr/bin/env python3
"""
d3qn.py
-------
Dueling Double DQN (D3QN) 實作，基於 Stable-Baselines3 DQN 擴充。

說明:
- Stable-Baselines3 內建 DQN 為原始 DQN (無 Double、無 Dueling)。
- DuelingQNetwork: 共享特徵層後分為 V(s) 與 A(s, a) 兩支，
  Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)。
- DuelingDoubleDQN.train(): 以線上網路選擇下一步動作 (argmax)，
  再以目標網路評估該動作的 Q 值 (Double DQN target)，降低 Q 值高估。

train.py 與 test.py 皆由此模組匯入，確保模型儲存與載入時類別路徑一致。
"""

from typing import Optional

import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F

from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class DuelingHead(nn.Module):
    """Dueling 架構輸出頭: 共享隱藏層 -> 狀態價值 V(s) 與動作優勢 A(s, a)。"""

    def __init__(
        self,
        features_dim: int,
        action_dim: int,
        net_arch: list[int],
        activation_fn: type[nn.Module],
    ):
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = features_dim
        for hidden_dim in net_arch:
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(activation_fn())
            last_dim = hidden_dim
        self.shared = nn.Sequential(*layers)
        self.value_stream = nn.Linear(last_dim, 1)
        self.advantage_stream = nn.Linear(last_dim, action_dim)

    def forward(self, features: th.Tensor) -> th.Tensor:
        hidden = self.shared(features)
        value = self.value_stream(hidden)
        advantage = self.advantage_stream(hidden)
        # 減去優勢平均值以確保 V 與 A 可辨識 (identifiability)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingQNetwork(QNetwork):
    """將 SB3 QNetwork 的 q_net 替換為 Dueling 輸出頭，其餘行為 (forward / predict) 不變。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        net_arch = list(self.net_arch) if self.net_arch is not None else [256, 256]
        action_dim = int(self.action_space.n)
        self.q_net = DuelingHead(
            features_dim=self.features_dim,
            action_dim=action_dim,
            net_arch=net_arch,
            activation_fn=self.activation_fn,
        )


class DuelingDQNPolicy(DQNPolicy):
    """線上網路與目標網路皆使用 DuelingQNetwork 的 DQN Policy。"""

    def make_q_net(self) -> DuelingQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


class DuelingDoubleDQN(DQN):
    """以 Double DQN target 取代原始 DQN target 的 D3QN 演算法。"""

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            # 部分 SB3 版本支援 n-step discounts，未提供時使用固定 gamma
            discounts: Optional[th.Tensor] = getattr(replay_data, 'discounts', None)
            gamma = discounts if discounts is not None else self.gamma

            with th.no_grad():
                # Double DQN: 線上網路選動作，目標網路評估
                next_q_online = self.q_net(replay_data.next_observations)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q_target = self.q_net_target(replay_data.next_observations)
                next_q_values = th.gather(next_q_target, dim=1, index=next_actions)
                target_q_values = (
                    replay_data.rewards + (1 - replay_data.dones) * gamma * next_q_values
                )

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(
                current_q_values, dim=1, index=replay_data.actions.long()
            )

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/loss', float(np.mean(losses)))


# 載入模型時使用，避免反序列化舊 lambda schedule 造成版本相容問題
LOAD_CUSTOM_OBJECTS = {
    'policy_class': DuelingDQNPolicy,
    'lr_schedule': lambda _: 0.0,
    'exploration_schedule': lambda _: 0.0,
}
