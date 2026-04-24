from __future__ import annotations

from typing import Dict, List

from rl_scheduler.agent import QLearningAgent
from rl_scheduler.environment import Employee, Task, TaskAssignmentEnv
from rl_scheduler.trainer import train_agent


def build_employees(raw_employees: List[Dict[str, object]]) -> List[Employee]:
    return [
        Employee(
            name=str(item["name"]).strip() or f"Employee {index + 1}",
            strengths=list(item["strengths"]),
            weaknesses=list(item["weaknesses"]),
            speed=int(item["speed"]),
        )
        for index, item in enumerate(raw_employees)
    ]


def build_tasks(raw_tasks: List[Dict[str, object]]) -> List[Task]:
    return [
        Task(
            name=str(item["name"]).strip() or f"Task {index + 1}",
            difficulty=int(item["difficulty"]),
            priority=str(item["priority"]),
            task_type=str(item["task_type"]).strip().lower() or "general",
        )
        for index, item in enumerate(raw_tasks)
    ]


def optimize_assignments(
    raw_employees: List[Dict[str, object]],
    raw_tasks: List[Dict[str, object]],
    episodes: int = 600,
    learning_rate: float = 0.15,
    discount_factor: float = 0.95,
    epsilon_decay: float = 0.995,
):

    employees = build_employees(raw_employees)
    tasks = build_tasks(raw_tasks)
    env = TaskAssignmentEnv(employees, tasks)
    agent = QLearningAgent(
        action_size=len(employees),
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon_decay=epsilon_decay,
    )
    training_history = train_agent(env, agent, episodes=episodes)
    evaluation = env.evaluate_policy(agent)

    return {
        "employees": employees,
        "tasks": tasks,
        "training_history": training_history,
        "evaluation": evaluation,
    }
