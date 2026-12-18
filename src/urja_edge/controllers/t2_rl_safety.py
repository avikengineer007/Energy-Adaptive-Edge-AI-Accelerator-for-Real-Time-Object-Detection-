"""T2: Small RL (DQN) policy with a Safety Governor falling back to T0 on SLA violations."""

from __future__ import annotations

from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from urja_edge.pipeline import DetectorAction
from .base import BaseController, ControllerState, build_action_catalog
from .t0_governor import T0RuleGovernor


class _QNetwork(nn.Module):
    def __init__(self, state_dim: int, num_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class T2RLSafetyController(BaseController):
    """Lightweight DQN policy guarded by a deterministic T0 safety governor."""

    name = "t2_rl_safety"

    def __init__(
        self,
        learning_rate: float = 0.005,
        gamma: float = 0.95,
        epsilon_start: float = 0.25,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        safety_fallback: bool = True,
        deadline_miss_window: int = 10,
        max_window_miss_rate: float = 0.15,
        ap_drift_tolerance: float = 0.06,
        seed: int = 42,
    ) -> None:
        self._lr = learning_rate
        self._gamma = gamma
        self._eps_start = epsilon_start
        self._eps = epsilon_start
        self._eps_end = epsilon_end
        self._eps_decay = epsilon_decay
        self._safety_fallback = safety_fallback
        self._max_miss_rate = max_window_miss_rate
        self._ap_tol = ap_drift_tolerance
        self._seed = seed

        self._rng = random.Random(seed)
        self._t0 = T0RuleGovernor()
        self._miss_history: deque[int] = deque(maxlen=deadline_miss_window)
        self._fallback_cooldown = 0
        self.fallback_events = 0

        self._catalog_key: tuple | None = None
        self._catalog: list[DetectorAction] = []
        self._qnet: _QNetwork | None = None
        self._optimizer: optim.Adam | None = None
        self._replay: deque[tuple[np.ndarray, int, float, np.ndarray]] = deque(maxlen=256)
        self._last_state_vec: np.ndarray | None = None
        self._last_action_idx: int = 0

    def _ensure_model(self, state: ControllerState) -> None:
        key = tuple(state.supported_processors)
        if key != self._catalog_key:
            torch.manual_seed(self._seed)
            self._catalog = build_action_catalog(state.supported_processors)
            self._catalog_key = key
            self._qnet = _QNetwork(state_dim=9, num_actions=len(self._catalog))
            self._optimizer = optim.Adam(self._qnet.parameters(), lr=self._lr)

    def _should_fallback(self, state: ControllerState) -> bool:
        if not self._safety_fallback:
            return False
        if self._fallback_cooldown > 0:
            return True
        miss_rate = (
            sum(self._miss_history) / len(self._miss_history) if self._miss_history else 0.0
        )
        if len(self._miss_history) >= 4 and miss_rate > self._max_miss_rate:
            self._fallback_cooldown = 5
            self.fallback_events += 1
            return True
        if state.ap_drift_estimate > self._ap_tol:
            self._fallback_cooldown = 5
            self.fallback_events += 1
            return True
        return False

    def select_action(self, state: ControllerState) -> DetectorAction:
        self._ensure_model(state)
        vec = state.to_feature_vector()
        self._last_state_vec = vec

        if self._should_fallback(state):
            self._fallback_cooldown = max(0, self._fallback_cooldown - 1)
            return self._t0.select_action(state)

        assert self._qnet is not None
        if self._rng.random() < self._eps:
            idx = self._rng.randrange(len(self._catalog))
        else:
            with torch.no_grad():
                q_vals = self._qnet(torch.from_numpy(vec).unsqueeze(0))
                idx = int(torch.argmax(q_vals, dim=1).item())
        self._last_action_idx = idx
        return self._catalog[idx]

    def observe(
        self,
        state: ControllerState,
        action: DetectorAction,
        latency_ms: float,
        energy_mj: float,
        missed_deadline: bool,
        quality_score: float,
    ) -> None:
        self._miss_history.append(1 if missed_deadline else 0)
        if self._qnet is None or self._optimizer is None or self._last_state_vec is None:
            return

        next_vec = state.to_feature_vector()
        norm_energy = min(energy_mj / 1500.0, 2.0)
        sla_penalty = 2.0 if missed_deadline else 0.0
        reward = 1.1 * quality_score - 0.70 * norm_energy - sla_penalty

        self._replay.append((self._last_state_vec, self._last_action_idx, reward, next_vec))
        self._eps = max(self._eps_end, self._eps * self._eps_decay)

        if len(self._replay) >= 16:
            batch = self._rng.sample(list(self._replay), 16)
            s_b = torch.from_numpy(np.stack([b[0] for b in batch]))
            a_b = torch.tensor([b[1] for b in batch], dtype=torch.long)
            r_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            ns_b = torch.from_numpy(np.stack([b[3] for b in batch]))

            q_pred = self._qnet(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                q_next = self._qnet(ns_b).max(dim=1).values
                target = r_b + self._gamma * q_next

            loss = nn.functional.mse_loss(q_pred, target)
            self._optimizer.zero_grad()
            loss.backward()
            self._optimizer.step()

    def reset(self) -> None:
        self._rng = random.Random(self._seed)
        self._eps = self._eps_start
        self._miss_history.clear()
        self._fallback_cooldown = 0
        self.fallback_events = 0
        self._replay.clear()
        self._last_state_vec = None
        self._catalog_key = None
        self._qnet = None
        self._optimizer = None
        self._t0.reset()
