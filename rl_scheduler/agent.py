from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np


class QLearningAgent:
    def __init__(
        self,
        action_size: int,
        learning_rate: float = 0.15,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
    ):
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table: Dict[Tuple[int, ...], np.ndarray] = defaultdict(
            lambda: np.zeros(self.action_size, dtype=float)
        )

    def choose_action(self, state: Tuple[int, ...], exploit_only: bool = False) -> int:
        if not exploit_only and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state][action]
        best_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        target = reward + self.discount_factor * best_next_q
        self.q_table[state][action] = current_q + self.learning_rate * (target - current_q)

    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
