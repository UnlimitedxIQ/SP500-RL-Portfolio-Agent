"""Numpy-backed circular replay buffer with Prioritized Experience Replay.

Supports both uniform and proportional PER sampling. When PER is enabled,
transitions are sampled proportional to priority^alpha, with importance
sampling weights for bias correction.

~16 KB per transition, so 200K capacity ≈ 3.2 GB RAM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    """A single environment transition."""
    snap_idx: int
    w_state: np.ndarray       # (N, 4)
    action_indices: np.ndarray  # (K,) selected asset indices
    action_weights: np.ndarray  # (N,) portfolio weight per asset
    reward: float
    next_snap_idx: int
    next_w_state: np.ndarray   # (N, 4)
    done: bool
    regime: int = 0  # 0=low_vol, 1=mid_vol, 2=high_vol (default: low)


class ReplayBuffer:
    """Fixed-capacity circular replay buffer with optional PER."""

    def __init__(
        self,
        capacity: int,
        n_assets: int,
        k_select: int,
        *,
        per_alpha: float = 0.0,
        per_beta_start: float = 0.4,
    ):
        self.capacity = capacity
        self.n_assets = n_assets
        self.k_select = k_select
        self._size = 0
        self._pos = 0

        # PER config (alpha=0 means uniform sampling)
        self.per_alpha = per_alpha
        self.per_enabled = per_alpha > 0.0
        self.per_beta_start = per_beta_start

        # Pre-allocate arrays
        self.snap_idx = np.zeros(capacity, dtype=np.int32)
        self.w_state = np.zeros((capacity, n_assets, 4), dtype=np.float32)
        self.action_indices = np.full((capacity, k_select), -1, dtype=np.int32)
        self.action_weights = np.zeros((capacity, n_assets), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_snap_idx = np.zeros(capacity, dtype=np.int32)
        self.next_w_state = np.zeros((capacity, n_assets, 4), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.regimes = np.zeros(capacity, dtype=np.int32)

        # PER: priority storage
        if self.per_enabled:
            self.priorities = np.zeros(capacity, dtype=np.float32)
            self._max_priority = 1.0
        else:
            self.priorities = None
            self._max_priority = 1.0

    def add(self, transition: Transition) -> None:
        """Add a single transition to the buffer."""
        i = self._pos
        self.snap_idx[i] = transition.snap_idx
        self.w_state[i] = transition.w_state
        k = min(len(transition.action_indices), self.k_select)
        self.action_indices[i, :k] = transition.action_indices[:k]
        if k < self.k_select:
            self.action_indices[i, k:] = -1
        self.action_weights[i] = transition.action_weights
        self.rewards[i] = transition.reward
        self.next_snap_idx[i] = transition.next_snap_idx
        self.next_w_state[i] = transition.next_w_state
        self.dones[i] = transition.done
        self.regimes[i] = transition.regime

        # New transitions get max priority so they're always sampled at least once
        if self.per_enabled:
            self.priorities[i] = self._max_priority

        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
        beta: float = 0.4,
    ) -> dict[str, np.ndarray]:
        """Sample a minibatch. With PER: proportional sampling + IS weights.

        Args:
            batch_size: Number of transitions to sample.
            rng: Numpy random generator.
            beta: IS correction exponent (0→1 over training). Only used with PER.

        Returns:
            Dict with transition data. With PER, also includes 'indices' and
            'is_weights' keys.
        """
        if self._size < batch_size:
            raise ValueError(f"Buffer has {self._size} transitions, need {batch_size}")

        if rng is None:
            rng = np.random.default_rng()

        if self.per_enabled:
            # Proportional sampling: P(i) = priority_i^alpha / sum(priority^alpha)
            priorities = self.priorities[:self._size].copy()
            priorities = np.where(np.isfinite(priorities) & (priorities > 0), priorities, 1e-6)
            probs = priorities ** self.per_alpha
            prob_sum = probs.sum()
            if prob_sum == 0 or not np.isfinite(prob_sum):
                probs = np.ones(self._size, dtype=np.float32) / self._size
            else:
                probs = probs / prob_sum

            indices = rng.choice(self._size, size=batch_size, replace=False, p=probs)

            # Importance sampling weights: w_i = (N * P(i))^(-beta) / max(w)
            is_weights = (self._size * probs[indices]) ** (-beta)
            is_weights = is_weights / (is_weights.max() + 1e-8)
            is_weights = is_weights.astype(np.float32)
        else:
            indices = rng.integers(0, self._size, size=batch_size)
            is_weights = np.ones(batch_size, dtype=np.float32)

        result = {
            "snap_idx": self.snap_idx[indices],
            "w_state": self.w_state[indices],
            "action_indices": self.action_indices[indices],
            "action_weights": self.action_weights[indices],
            "rewards": self.rewards[indices],
            "next_snap_idx": self.next_snap_idx[indices],
            "next_w_state": self.next_w_state[indices],
            "dones": self.dones[indices],
            "regimes": self.regimes[indices],
            "indices": indices,
            "is_weights": is_weights,
        }
        return result

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update priorities for sampled transitions based on TD-error magnitude.

        Args:
            indices: Buffer indices from the last sample() call.
            td_errors: Absolute TD-errors for each sampled transition.
        """
        if not self.per_enabled:
            return
        # Small epsilon to prevent zero-priority transitions from never being sampled
        td_abs = np.abs(td_errors)
        td_abs = np.where(np.isfinite(td_abs), td_abs, 1.0)  # NaN/Inf → default priority
        new_priorities = np.clip(td_abs + 1e-6, 1e-6, 100.0).astype(np.float32)
        self.priorities[indices] = new_priorities
        self._max_priority = max(1.0, float(new_priorities.max()))

    def __len__(self) -> int:
        return self._size

    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough transitions for sampling."""
        return self._size >= batch_size
