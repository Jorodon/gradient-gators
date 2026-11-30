# Gradient Gators

## Reward Design and Robustness in RL Agents

This repo is for a senior research project focused on studying how different reward structures affect the policies learned by a reinforcement learning (RL) agent.

The project will compare a sparse reward baseline against shaped reward structures designed to emphasize priorities such as efficiency, safety, and balanced performance. The trained policies will then be evaluated under changes to the environment to study how well they generalize.

## Research Question

**How do different reward structures affect the policies learned by a reinforcement learning agent, and which reward structures produce the most robust behavior under changes in hazards, enemy behavior, and map layout?**

The project will also examine:

- How sparse and dense reward structures compare in learning efficiency and final performance.
- Which reward structures best balance task completion, safety, and robustness.
- How well trained policies generalize when the environment changes.

## Proposed Environment

The project will use a controlled 2.5D simulated environment designed for repeated RL experiments.

The environment is planned to include:

- A single RL-controlled agent
- A goal or target area
- Static obstacles
- Configurable hazards
- An enemy with adjustable behavior
- Multiple map layouts or environmental configurations

The agent's primary objective will be to reach the goal. Depending on the reward structure being tested, it may also be encouraged to avoid hazards, minimize unsafe interactions, reduce the number of steps taken, and/or adapt to environmental changes.

## Reward Structures

The initial planned comparison includes:

- **Sparse baseline** — reward for reaching the goal.
- **Efficiency focused** — adds a per-step penalty to encourage shorter paths.
- **Safety focused** — penalizes hazards, damage, and unsafe enemy interactions.
- **Balanced** — combines efficiency and safety incentives.
- **Progress focused** — may be explored later using progress toward the goal as an additional reward signal.

These reward structures may be adjusted as development and testing reveal useful behaviors or issues.

## Tech Stack

- **Python** — environment, training, evaluation, and analysis
- **Gymnasium** — custom RL environment API
- **Stable-Baselines3** — RL training and evaluation
- **PyTorch** — neural-network backend
- **NumPy** — environment and observation data
- **pandas** — experiment logging and analysis
- **Matplotlib** — result visualization

Additional visualization tools may be added later if needed.


## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Recurrent training

The supported training entry point uses the frozen recurrent PPO method: 900 TRAIN
scenarios, complete-episode collection, entropy 0.01 and 2,000,000 interactions per
policy. The shared environment and five reward formulas remain available separately.

See [recurrent training](docs/research/recurrent_training.md) for setup, the saved
checkpoint schedule, a construction-only check and a small reproduction command.
The published study remains separate from new training outputs.

## Dashboard

Run the Streamlit research dashboard from the project root:

```bash
python -m streamlit run dashboard.py
```

The dashboard opens saved results. In **Data**, expand **Download a published study**,
select a study and click **Download results**.
Check **Include replay worlds** for recorded map playback. Downloads are verified
and loaded from `docs/research/dashboard/downloaded_releases/` by default.
You can also choose an existing common release folder, or set
`GATOR_DASHBOARD_DATA_DIR` before launching Streamlit. Keep downloaded releases out of Git.

Use **Results**, **Learning**, **Robustness**, **Replays**, **Findings**, and **Data**
to explore one selected study. Filters live with each view; **MOCK DATA** provides
labelled synthetic examples. Raw return is shown for one reward at a time because
reward formulas use different scales.

See the [dashboard integration guide](docs/research/dashboard/integration.md)
for loading, result scopes and exports, and the
[acceptance receipt](docs/research/dashboard/acceptance.json) for performed
checks and their limits.
