from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


PRIORITY_WEIGHT = {"low": 1.0, "medium": 1.2, "high": 1.5}
SKILL_TO_TASK_TYPES = {
    "speed": {"bugfix", "support", "ops"},
    "accuracy": {"qa", "testing", "compliance"},
    "experience": {"architecture", "research", "backend", "frontend"},
}


@dataclass
class Employee:
    name: str
    strengths: List[str]
    weaknesses: List[str]
    speed: int


@dataclass
class Task:
    name: str
    difficulty: int
    priority: str
    task_type: str


class TaskAssignmentEnv:
    def __init__(self, employees: List[Employee], tasks: List[Task]):
        self.employees = employees
        self.tasks = tasks
        self.num_employees = len(employees)
        self.num_tasks = len(tasks)
        self.max_load = max(1, int(np.ceil(sum(task.difficulty for task in tasks) / max(1, self.num_employees))))
        self.assignment_order: List[int] = []
        self.current_task_idx = 0
        self.loads = np.zeros(self.num_employees, dtype=int)
        self.assignments: Dict[int, int] = {}

    def reset(self, shuffle_tasks: bool = True) -> Tuple[int, ...]:
        self.current_task_idx = 0
        self.loads = np.zeros(self.num_employees, dtype=int)
        self.assignments = {}
        self.assignment_order = list(range(self.num_tasks))
        if shuffle_tasks and self.num_tasks > 1:
            np.random.shuffle(self.assignment_order)
        return self._get_state()

    def _get_state(self) -> Tuple[int, ...]:
        if self.current_task_idx >= self.num_tasks:
            return (self.num_tasks,)

        task = self.tasks[self.assignment_order[self.current_task_idx]]
        load_buckets = tuple(min(4, int(load / max(1, self.max_load / 4))) for load in self.loads)
        priority_bucket = {"low": 0, "medium": 1, "high": 2}[task.priority]
        return (
            self.current_task_idx,
            task.difficulty,
            priority_bucket,
            hash(task.task_type) % 7,
            *load_buckets,
        )

    def step(self, action: int):
        task_index = self.assignment_order[self.current_task_idx]
        task = self.tasks[task_index]
        reward = self._calculate_reward(action, task)
        self.loads[action] += task.difficulty
        self.assignments[task_index] = action
        self.current_task_idx += 1
        done = self.current_task_idx >= self.num_tasks
        next_state = self._get_state()
        return next_state, reward, done, {}

    def _calculate_reward(self, employee_idx: int, task: Task) -> float:
        employee = self.employees[employee_idx]
        reward = 0.0

        speed_fit = employee.speed - task.difficulty
        if speed_fit >= 3:
            reward += 10
        elif speed_fit >= 1:
            reward += 7
        elif speed_fit >= -1:
            reward += 3
        else:
            reward -= 4

        preferred_types = set()
        for strength in employee.strengths:
            preferred_types.update(SKILL_TO_TASK_TYPES.get(strength, set()))
        if task.task_type in preferred_types:
            reward += 10

        if any(task.task_type in SKILL_TO_TASK_TYPES.get(weakness, set()) for weakness in employee.weaknesses):
            reward -= 10

        projected_load = self.loads[employee_idx] + task.difficulty
        average_load = (np.sum(self.loads) + task.difficulty) / max(1, self.num_employees)
        overload_penalty = max(0, projected_load - average_load)
        reward -= overload_penalty * PRIORITY_WEIGHT[task.priority]

        if projected_load > self.max_load * 1.3:
            reward -= 5

        reward += max(0, 6 - task.difficulty) * 0.8
        reward *= PRIORITY_WEIGHT[task.priority]

        if reward >= 18:
            reward += 15
        elif reward <= 0:
            reward -= 10

        return reward

    def evaluate_policy(self, agent) -> Dict[str, object]:
        state = self.reset(shuffle_tasks=False)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.choose_action(state, exploit_only=True)
            state, reward, done, _ = self.step(action)
            total_reward += reward

        assignments = []
        for task_idx, employee_idx in sorted(self.assignments.items()):
            assignments.append(
                {
                    "task": self.tasks[task_idx],
                    "employee": self.employees[employee_idx],
                    "employee_index": employee_idx,
                }
            )

        loads = self.loads.tolist()
        load_std = float(np.std(loads)) if loads else 0.0
        load_balance_score = max(0.0, 100 - load_std * 12)
        efficiency = max(0.0, min(100.0, 55 + total_reward / max(1, self.num_tasks * 2)))
        optimality = max(0.0, min(100.0, (efficiency * 0.65) + (load_balance_score * 0.35)))

        return {
            "assignments": assignments,
            "total_reward": total_reward,
            "loads": loads,
            "efficiency": efficiency,
            "optimality": optimality,
            "load_balance_score": load_balance_score,
        }
