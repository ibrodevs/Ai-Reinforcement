from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from rl_scheduler.logic import optimize_assignments


st.set_page_config(
    page_title="RL Task Optimizer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


SKILL_OPTIONS = ["speed", "accuracy", "experience"]
TASK_TYPE_OPTIONS = [
    "backend",
    "frontend",
    "qa",
    "research",
    "support",
    "ops",
    "bugfix",
    "compliance",
    "architecture",
]


def inject_styles():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Manrope:wght@400;500;700&display=swap');

            :root {
                --bg: #07111f;
                --panel: rgba(11, 24, 39, 0.82);
                --panel-border: rgba(122, 162, 255, 0.18);
                --accent: #61e0b8;
                --accent-soft: #163d3b;
                --text: #ecf4ff;
                --muted: #93a9c4;
                --gold: #f9cb68;
                --danger: #ff7b72;
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(97, 224, 184, 0.10), transparent 28%),
                    radial-gradient(circle at top right, rgba(115, 142, 255, 0.14), transparent 32%),
                    linear-gradient(180deg, #050b14 0%, #081423 100%);
                color: var(--text);
                font-family: 'Manrope', sans-serif;
            }

            h1, h2, h3, .metric-label {
                font-family: 'Space Grotesk', sans-serif !important;
                letter-spacing: -0.02em;
            }

            .hero {
                padding: 1.4rem 1.6rem;
                border: 1px solid var(--panel-border);
                background: linear-gradient(135deg, rgba(10, 24, 40, 0.92), rgba(7, 17, 31, 0.82));
                border-radius: 26px;
                box-shadow: 0 24px 80px rgba(0, 0, 0, 0.28);
                margin-bottom: 1rem;
            }

            .hero-kicker {
                color: var(--accent);
                text-transform: uppercase;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.2em;
            }

            .panel-card {
                padding: 1rem 1.1rem;
                border: 1px solid var(--panel-border);
                border-radius: 22px;
                background: var(--panel);
                backdrop-filter: blur(10px);
                margin-bottom: 0.75rem;
            }

            .assignment-card {
                padding: 0.95rem 1rem;
                border-radius: 18px;
                background: linear-gradient(135deg, rgba(97, 224, 184, 0.12), rgba(122, 162, 255, 0.08));
                border: 1px solid rgba(97, 224, 184, 0.22);
                margin-bottom: 0.6rem;
            }

            div[data-testid="stMetric"] {
                background: rgba(9, 22, 36, 0.92);
                border: 1px solid var(--panel-border);
                padding: 0.8rem;
                border-radius: 18px;
            }

            .stButton > button {
                width: 100%;
                border-radius: 16px;
                border: none;
                background: linear-gradient(135deg, #61e0b8, #7aa2ff);
                color: #061018;
                font-weight: 800;
                padding: 0.85rem 1.2rem;
            }

            .caption-text {
                color: var(--muted);
                font-size: 0.95rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state():
    if "employee_count" not in st.session_state:
        st.session_state.employee_count = 3
    if "task_count" not in st.session_state:
        st.session_state.task_count = 5
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def employee_form(count: int) -> List[Dict[str, object]]:
    employees = []
    for index in range(count):
        with st.container():
            st.markdown(f"<div class='panel-card'><h3>Employee {index + 1}</h3></div>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Name", value=f"Employee {index + 1}", key=f"employee_name_{index}")
                strengths = st.multiselect(
                    "Strengths",
                    SKILL_OPTIONS,
                    default=[SKILL_OPTIONS[index % len(SKILL_OPTIONS)]],
                    key=f"employee_strengths_{index}",
                )
            with col2:
                weaknesses = st.multiselect(
                    "Weaknesses",
                    SKILL_OPTIONS,
                    default=[],
                    key=f"employee_weaknesses_{index}",
                )
                speed = st.slider("Execution Speed", 1, 10, 6, key=f"employee_speed_{index}")

        employees.append(
            {
                "name": name,
                "strengths": strengths or ["experience"],
                "weaknesses": weaknesses,
                "speed": speed,
            }
        )
    return employees


def task_form(count: int) -> List[Dict[str, object]]:
    tasks = []
    for index in range(count):
        with st.container():
            st.markdown(f"<div class='panel-card'><h3>Task {index + 1}</h3></div>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("Task Name", value=f"Task {index + 1}", key=f"task_name_{index}")
                difficulty = st.slider("Difficulty", 1, 5, min(5, 2 + index % 3), key=f"task_difficulty_{index}")
            with col2:
                priority = st.selectbox("Priority", ["low", "medium", "high"], index=1, key=f"task_priority_{index}")
                task_type = st.selectbox(
                    "Task Type",
                    TASK_TYPE_OPTIONS,
                    index=index % len(TASK_TYPE_OPTIONS),
                    key=f"task_type_{index}",
                )

        tasks.append(
            {
                "name": name,
                "difficulty": difficulty,
                "priority": priority,
                "task_type": task_type,
            }
        )
    return tasks


def plot_training_curve(history: Dict[str, List[float]]):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(history["rewards"], color="#7aa2ff", linewidth=1.4, alpha=0.5, label="Episode reward")
    ax.plot(history["moving_average"], color="#61e0b8", linewidth=2.4, label="Moving average")
    ax.set_title("Training Progress")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)
    fig.patch.set_alpha(0)
    ax.set_facecolor("#091624")
    ax.tick_params(colors="#dce9ff")
    ax.title.set_color("#ecf4ff")
    ax.xaxis.label.set_color("#dce9ff")
    ax.yaxis.label.set_color("#dce9ff")
    for spine in ax.spines.values():
        spine.set_color("#27415f")
    return fig


def plot_distribution(assignments, employees):
    employee_names = [employee.name for employee in employees]
    task_counts = {name: 0 for name in employee_names}
    total_complexity = {name: 0 for name in employee_names}

    for item in assignments:
        employee_name = item["employee"].name
        task_counts[employee_name] += 1
        total_complexity[employee_name] += item["task"].difficulty

    x = np.arange(len(employee_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - width / 2, [task_counts[name] for name in employee_names], width, label="Tasks", color="#61e0b8")
    ax.bar(
        x + width / 2,
        [total_complexity[name] for name in employee_names],
        width,
        label="Total complexity",
        color="#f9cb68",
    )
    ax.set_title("Workload Distribution")
    ax.set_xticks(x, employee_names)
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=False)
    fig.patch.set_alpha(0)
    ax.set_facecolor("#091624")
    ax.tick_params(colors="#dce9ff")
    ax.title.set_color("#ecf4ff")
    for spine in ax.spines.values():
        spine.set_color("#27415f")
    return fig


def render_results(result):
    evaluation = result["evaluation"]
    employees = result["employees"]
    assignments = evaluation["assignments"]

    st.subheader("Optimization Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Efficiency", f"{evaluation['efficiency']:.1f}%")
    m2.metric("Optimality", f"{evaluation['optimality']:.1f}%")
    m3.metric("Load Balance", f"{evaluation['load_balance_score']:.1f}%")

    st.markdown("### Assignment Summary")
    for item in assignments:
        st.markdown(
            (
                "<div class='assignment-card'>"
                f"<strong>{item['employee'].name}</strong> → {item['task'].name}"
                f"<br><span class='caption-text'>Type: {item['task'].task_type} | "
                f"Priority: {item['task'].priority} | Difficulty: {item['task'].difficulty}</span>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_training_curve(result["training_history"]), use_container_width=True)
    with col2:
        st.pyplot(plot_distribution(assignments, employees), use_container_width=True)


def main():
    inject_styles()
    initialize_state()

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">AI Dashboard</div>
            <h1>Reinforcement Learning Task Optimizer</h1>
            <p class="caption-text">
                Configure employees and tasks, launch Q-Learning training, and let the AI build an efficient assignment plan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Scenario Settings")
        employee_count = st.slider("Number of Employees", 2, 8, st.session_state.employee_count)
        task_count = st.slider("Number of Tasks", 2, 12, st.session_state.task_count)
        episodes = st.slider("Training Episodes", 200, 2000, 700, step=100)
        learning_rate = st.slider("Learning Rate", 0.05, 0.5, 0.15, step=0.05)
        discount_factor = st.slider("Discount Factor", 0.70, 0.99, 0.95, step=0.01)
        epsilon_decay = st.slider("Exploration Decay", 0.970, 0.999, 0.995, step=0.001)
        st.session_state.employee_count = employee_count
        st.session_state.task_count = task_count

    left, right = st.columns([1.05, 1.05], gap="large")

    with left:
        st.subheader("Employees")
        employees = employee_form(employee_count)

    with right:
        st.subheader("Tasks")
        tasks = task_form(task_count)

    start = st.button("Start AI Optimization", type="primary")
    retrain = st.button("Retrain AI")

    if start or retrain:
        with st.spinner("Training the RL agent and searching for the best distribution..."):
            st.session_state.last_result = optimize_assignments(
                employees,
                tasks,
                episodes=episodes,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                epsilon_decay=epsilon_decay,
            )

    if st.session_state.last_result is not None:
        render_results(st.session_state.last_result)
    else:
        st.info("Fill in the scenario and run the optimizer to see assignments, efficiency, and training analytics.")


if __name__ == "__main__":
    main()
