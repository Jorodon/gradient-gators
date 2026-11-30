# Gradient Gators

## Reward Design and Robustness in RL Agents

This repo is for a senior research project focused on studying how different reward structures affect the policies learned by a reinforcement learning (RL) agent.

The completed frozen study compared a sparse reward baseline against efficiency, safety, balanced and progress rewards. Each reward used the same recurrent PPO method across five matched training seeds, so the comparison kept the training setup consistent while changing the reward. The final policies were evaluated on held-out scenarios with changes to hazards, obstacles and enemy pursuit.

## Research Question

**How do different reward structures affect the policies learned by a reinforcement learning agent, and which reward structures produce the most robust behavior under changes in hazards, enemy behavior, and map layout?**

The study also examined:

- How sparse and dense reward structures compare in learning efficiency and final performance.
- Which reward structures best balance task completion, safety, and robustness.
- How well trained policies generalize when the environment changes.

## Environment

The project uses a controlled 2.5D simulated environment designed for repeated RL experiments.

The environment includes:

- A single RL-controlled agent
- A goal or target area
- Static obstacles
- Configurable hazards
- An enemy with adjustable behavior
- Multiple map layouts or environmental configurations

The agent's primary objective is to reach the goal. Depending on the reward structure being tested, it may also be encouraged to avoid hazards, minimize unsafe interactions, reduce the number of steps taken, and/or adapt to environmental changes.

## Reward Structures

The frozen comparison includes:

- **Sparse baseline** — reward for reaching the goal.
- **Efficiency focused** — adds a per-step penalty to encourage shorter paths.
- **Safety focused** — penalizes hazards, damage, and unsafe enemy interactions.
- **Balanced** — combines efficiency and safety incentives.
- **Progress focused** — adds potential-based shaping using Manhattan distance to the goal.

The [frozen reward manifest](configs/reward_calibration/frozen_reward_manifest.json) records the coefficients. Future experiments can investigate changes, but their results should remain separate from the published comparison.

## Tech Stack

- **Python** — environment, training, evaluation, and analysis
- **Gymnasium** — custom RL environment API
- **Stable-Baselines3 and SB3-Contrib** — recurrent PPO training and evaluation
- **PyTorch** — neural-network backend
- **NumPy** — environment and observation data
- **pandas** — experiment logging and analysis
- **Matplotlib** — result visualization

The Streamlit dashboard displays the published results and recorded replays.


## Setup

Use Python 3.14.7, then create and activate a virtual environment before installing the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Recurrent training

The supported training entry point uses the frozen recurrent PPO method: 900 TRAIN
scenarios, complete-episode collection, entropy 0.01 and 2,000,000 interactions per
policy. The shared environment and five reward formulas remain available separately.

See [recurrent training](docs/research/recurrent_training.md) for setup, the saved
checkpoint schedule, a construction-only check and a small reproduction command.
The published study remains separate from new training outputs. See the
[completed benchmark and handoff](docs/research/studies/recurrent_ppo_frozen_protocol_v1/completion.md)
for execution accounting, self-reproduction and the remaining verification limits.
The [reviewed findings](docs/research/studies/recurrent_ppo_frozen_protocol_v1/conclusions.json)
record the results and their limitations.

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
