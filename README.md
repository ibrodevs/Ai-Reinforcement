# RL Task Optimizer

Portfolio-ready web application for intelligent task allocation between employees using Reinforcement Learning and Q-Learning.

## Features

- Employee setup with strengths, weaknesses, and execution speed
- Task setup with difficulty, priority, and task type
- RL training with Q-Learning
- Automatic task assignment after training
- Efficiency, optimality, and load-balance metrics
- Reward-over-time training chart
- Workload distribution visualization
- Retrain button for rapid experimentation

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── README.md
└── rl_scheduler
    ├── __init__.py
    ├── agent.py
    ├── environment.py
    ├── logic.py
    └── trainer.py
```

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## RL Model

- `State`: current task, task properties, and employee load buckets
- `Action`: assign current task to one employee
- `Reward`: encourages skill fit, fast execution, priority-aware handling, and balanced workload
- `Algorithm`: Q-Learning

## Notes

This project is intentionally designed to stay simple to run while still showing a clear Reinforcement Learning pipeline that can be presented in a portfolio.
