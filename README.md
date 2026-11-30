# Gradient Gators

Gradient Gators is a senior research project that examines how changing the reward formula affects what a reinforcement learning agent learns to do. The agent moves through a grid with elevation, obstacles, hazards and an enemy. To study this, the project includes a Gymnasium environment, five reward formulas and a recurrent PPO training command. It also includes a Streamlit dashboard where the saved evidence can be inspected.

In the completed frozen study, sparse, efficiency, safety, balanced and progress rewards were compared across five matched training seeds. The training method stayed the same for these comparisons while the reward formula changed. After training, final evaluation used held-out scenarios with changes to hazards, obstacles and enemy pursuit. The [study handoff](docs/research/studies/recurrent_ppo_frozen_protocol_v1/completion.md) records the protocol, results, execution accounting and limitations, while the [reviewed findings](docs/research/studies/recurrent_ppo_frozen_protocol_v1/conclusions.json) show the evidence behind each conclusion.

## Install

Use Git and **Python 3.14.7**, the recorded study version. Run the commands from the repository root. The examples below use PowerShell:

```powershell
git clone --branch develop https://github.com/Jorodon/gradient-gators.git
cd gradient-gators
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Check that `python --version` reports `Python 3.14.7` before creating the environment. On Linux or macOS, activate it with `source .venv/bin/activate`. There is no separate build step. The declared dependencies include Gymnasium, Stable-Baselines3, SB3-Contrib, PyTorch, NumPy, pandas, Matplotlib, pytest and Streamlit. The frozen training command uses CPU execution; the quick check below needs no GPU or downloaded research assets.

## Quick check

This example creates a small three-tile map and takes two steps to reach the goal. By running it, you can check that the environment can be constructed, the agent can move and finish the episode, and the observation matches the declared space. It does not train a policy.

```powershell
@'
from src.configs.environment_config import EnvironmentConfig, MapConfig
from src.environment.action_space import Action
from src.environment.gator_env import GatorEnv
from src.environment.map import GameMap, Tile

game_map = GameMap(3, 1, [[Tile(), Tile(), Tile()]], (0, 0), (2, 0))
env = GatorEnv(game_map=game_map, map_config=MapConfig(width=3, height=1),
               environment_config=EnvironmentConfig(max_steps=4))
try:
    env.reset(seed=7)
    for action in (Action.RIGHT, Action.RIGHT):
        observation, reward, terminated, truncated, info = env.step(action)
    print(info['episode_end_reason'], terminated, truncated,
          env.observation_space.contains(observation))
finally:
    env.close()
'@ | python -
```

Expected output is `goal True False True`: the goal ends the episode, the time limit does not, and the final observation belongs to the declared space. For a short automated check, run `python -m pytest tests/environment/test_action_space.py -q`; both cases should pass. See [testing and maintenance](docs/maintenance.md) for the full suite and optional asset checks.

## Inspect saved results

With the virtual environment active, run the project-root launcher from the repository root:

```powershell
python -m streamlit run dashboard.py
```

The dashboard lets you inspect saved results. To load them, open **Data**, expand **Download a published study**, choose the study and select **Download results**. Select **Include replay worlds** as well if you want to play back the recorded maps. The downloads are checked against the publication manifest and saved under `docs/research/dashboard/downloaded_releases/` by default. To use another location, set `GATOR_DASHBOARD_DATA_DIR` or choose an existing release directory.

The dashboard has separate views for endpoint results, learning histories, frozen-cohort robustness, replays, reviewed findings and data management. When no release is loaded, **MOCK DATA** shows labelled synthetic examples so you can still inspect the views, although these examples do not show research performance. If worlds are missing, the affected replays cannot be played, but the available numerical results can still be read. The [dashboard guide](docs/research/dashboard/integration.md) explains source formats, filters, exports and access requirements.

## Train and maintain

Use `python -m src.training.run_research` for training. Before running it, you need the published training-data asset; the dashboard replay worlds do not contain the required training data. The [training guide](docs/research/recurrent_training.md) explains how to verify that asset, check construction, run bounded training and run the full single-policy command. Each new run writes to a new output directory, which keeps it separate from the frozen study.

The maintained runner does not run the full 25-policy campaign or final held-out evaluation, and it does not promise exact continuation from a checkpoint. The historical released checkpoints still use their archived module paths, so follow the training guide to determine which implementation to use. Do not replace the current source with an archive.

The [architecture guide](docs/architecture.md) explains what the components do and how they share data. Use [testing and maintenance](docs/maintenance.md) when making changes, and keep generated outputs, environments and downloaded assets out of Git. Existing results and dated validation receipts describe the revisions that were checked at the time. Although the quick check can confirm the behavior in its example, it does not reproduce the study or show that every feature is bug-free.
