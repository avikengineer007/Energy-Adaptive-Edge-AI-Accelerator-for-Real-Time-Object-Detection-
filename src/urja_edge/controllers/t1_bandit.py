"""T1: LinUCB contextual bandit controller."""

from __future__ import annotations

import numpy as np

from urja_edge.pipeline import DetectorAction
from .base import BaseController, ControllerState, build_action_catalog


class T1ContextualBandit(BaseController):
    """Disjoint LinUCB contextual bandit over the discrete DetectorAction catalog."""

    name = "t1_linucb_bandit"

    def __init__(self, alpha: float = 0.35, l2_reg: float = 1.0, seed: int = 42) -> None:
        self._alpha = alpha
        self._l2_reg = l2_reg
        self._seed = seed
        self._dim = 9
        self._A: list[np.ndarray] = []
        self._b: list[np.ndarray] = []
        self._last_action_idx: int = 0
        self._catalog_key: tuple | None = None
        self._catalog: list[DetectorAction] = []

    def _ensure_arms(self, state: ControllerState) -> None:
        key = tuple(state.supported_processors)
        if key != self._catalog_key:
            self._catalog = build_action_catalog(state.supported_processors)
            self._catalog_key = key
            self._A = [np.eye(self._dim, dtype=np.float64) * self._l2_reg for _ in self._catalog]
            self._b = [np.zeros(self._dim, dtype=np.float64) for _ in self._catalog]

    def select_action(self, state: ControllerState) -> DetectorAction:
        self._ensure_arms(state)
        x = state.to_feature_vector().astype(np.float64)

        best_idx = 0
        best_ucb = -float("inf")
        for idx, (A, b) in enumerate(zip(self._A, self._b)):
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            mean = float(theta @ x)
            conf = self._alpha * float(np.sqrt(max(0.0, x @ A_inv @ x)))
            ucb = mean + conf
            if ucb > best_ucb:
                best_ucb = ucb
                best_idx = idx

        self._last_action_idx = best_idx
        return self._catalog[best_idx]

    def observe(
        self,
        state: ControllerState,
        action: DetectorAction,
        latency_ms: float,
        energy_mj: float,
        missed_deadline: bool,
        quality_score: float,
    ) -> None:
        self._ensure_arms(state)
        x = state.to_feature_vector().astype(np.float64)
        idx = self._last_action_idx

        # Reward balances low energy-delay product, SLA compliance, and detection quality
        norm_energy = min(energy_mj / 1500.0, 2.0)
        sla_penalty = 1.5 if missed_deadline else 0.0
        reward = 1.0 * quality_score - 0.65 * norm_energy - sla_penalty

        self._A[idx] += np.outer(x, x)
        self._b[idx] += reward * x

    def reset(self) -> None:
        self._catalog_key = None
        self._A.clear()
        self._b.clear()
        self._last_action_idx = 0
