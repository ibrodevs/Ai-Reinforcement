from __future__ import annotations

from typing import Dict, List

import numpy as np


def train_agent(env, agent, episodes: int = 600) -> Dict[str, List[float]]:
    rewards_history: List[float] = []
    moving_avg_history: List[float] = []

    for _ in range(episodes):
        state = env.reset(shuffle_tasks=True)
        done = False
        episode_reward = 0.0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

        agent.decay_exploration()
        rewards_history.append(episode_reward)
        moving_avg_history.append(float(np.mean(rewards_history[-25:])))

    return {
        "rewards": rewards_history,
        "moving_average": moving_avg_history,
    }
