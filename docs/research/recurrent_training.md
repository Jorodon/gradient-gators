# Recurrent PPO training

Use the supported command, `python -m src.training.run_research`, to train one policy
with the frozen recurrent method and evaluate its saved checkpoints on the 100
learning-validation scenarios. The standard PPO launch commands
and their configuration examples have been retired, although their historical
source is still available in Git. The shared Gymnasium environment, reward formulas
and saved-result readers have not changed.

## Setup and data

The study used Python 3.14.7, so use that version and install `requirements.txt` in a
virtual environment. The five scientific packages are pinned to the versions
recorded for the study. If you already have an environment, activate it and rerun
the installation step.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`RecurrentPPO` requires a separate package, `sb3-contrib`. If you get an error
importing `sb3_contrib`, the package is missing from the interpreter running pytest.
Copying `requirements.txt` does not install the packages listed in it, so use
`python -m pip` and `python -m pytest` in the same activated environment.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/training/test_research_runner.py tests/evaluation/test_checkpoint_evaluation.py tests/rewards/test_reward_calibration.py
```

Download `recurrent_ppo_frozen_protocol_v1_data.zip` from the
[frozen-study release](https://github.com/Jorodon/gradient-gators/releases/tag/recurrent-ppo-frozen-protocol-v1).
Check its SHA-256 against the committed
[publication manifest](studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json),
then extract it outside Git and keep its top-level directory. The download contains
the full training data, which is different from the dashboard's optional
replay-worlds download. You do not need model weights to start fresh training.

```powershell
$DataRoot = Read-Host 'Extracted recurrent_ppo_frozen_protocol_v1_data directory'
$Output = Read-Host 'New output directory outside the repository and downloaded data'
```

The runner checks both the saved datasets and the published scenario order for the
seed you selected. Keep the downloaded assets and generated outputs out of commits.

## Construction check and bounded reproduction

The following command checks the datasets, constructs the model, saves its initial
weights and verifies that they reload. It does these checks without resetting or
stepping an environment, training or evaluation:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0 --check-only
```

For a clean-setup smoke check, select a **new** output directory and run:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0 --smoke-steps 2000
```

Unlike `--check-only`, this command trains the policy. Smoke mode accepts
2,000–10,000 consumed interactions and evaluates the initial and final policies on
two fixed learning-validation scenarios. This gives four evaluation cases to check
that the pipeline works, but these cases are not primary research results and
learning-threshold metrics do not apply. Record the command, revision, installation
details, status and output location, along with who performed the check. Even when
the versions match, training may not be identical across machines.

This type of run was completed on 11/30/26 using the published data, a fresh
checkout and a new virtual environment. The run completed 2,000 consumed steps,
two training updates and four evaluation episodes. After reloading the saved
parameters, they matched the parameters from the run. The
[self-reproduction receipt](studies/recurrent_ppo_frozen_protocol_v1/self_reproduction.json)
records the exact revision, dependencies and interaction accounting.

## Frozen settings and checkpoints

[configs/recurrent_protocol.json](../../configs/recurrent_protocol.json) records
the method shared by all rewards, the original reward-manifest identity, the data
identities and five matched model/schedule seed slots. Choose `sparse`,
`efficiency`, `safety`, `balanced` or `progress`, with seed slot 0–4. The settings
below stay the same for all rewards.

| Setting | Frozen value |
| --- | --- |
| Algorithm and policy | Complete-episode recurrent PPO; `MultiInputLstmPolicy` |
| Representation | Geometry extractor; separate actor/critic LSTMs, 64 units each |
| Experience | One environment, 900 TRAIN scenarios, saved cyclic order |
| Budget | Exactly 2,000,000 consumed interactions |
| Collection | At least 1,000 transitions, ending at a natural episode boundary; capacity 1,399 |
| Entropy | 0.01 |
| Rewards | Frozen coefficients; multiply training rewards by 0.01; evaluate raw rewards |
| Named checkpoints | 0, 100k, 250k, 500k, 1M, 1.5M, 2M |

An intermediate checkpoint is saved after the first completed optimizer update
that reaches its named threshold, so the actual consumed count can be higher than
the checkpoint's label. At the exact 2M endpoint, the unfinished prefix of an
episode counts as consumed interactions but is excluded from optimization. The
records keep consumed, optimized and excluded transitions separate. Although
collection uses complete episodes, it still uses bootstrapping and GAE; the PPO
objective is not replaced with pure Monte Carlo returns.

To train one policy with the full frozen budget, use another new output directory:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0
```

After training, each of the seven saved models is evaluated deterministically on
all 100 learning-validation scenarios, which gives 700 cases per policy. The
evaluator keeps the LSTM state through an episode and resets it between scenarios.
Evaluation interactions are counted separately from training interactions.

## Outputs and scope

- `config.json`, `datasets.json`, `schedule.json`: settings, seed, source revision,
  software versions and input identities. The runtime paths refer to this particular run.
- `checkpoints/` and `checkpoints.json`: saved models, hashes and interaction counts.
- `batches/`, `exposure.json`, `status.json`: completed update records, per-scenario
  exposure and completion or failure status.
- `checkpoint_evaluation_episodes.csv`, `checkpoint_learning_metrics.csv` and
  `checkpoint_learning_metrics.json`: raw evaluation cases, checkpoint summaries
  and learning metrics, written after evaluation completes.

If a temporary access failure prevents a file from being replaced, the runner
retries a limited number of times. It refuses to use an existing output directory
and keeps the saved evidence if a run fails. It does not automatically retrain or
continue exactly from a checkpoint.

This entry point does not run the entire 25-policy matrix, TRAIN evaluation,
untouched final ID/OOD panels, selected replay export or dashboard bundle creation.
Its new outputs do not automatically become a dashboard release. Continue to use
the published study's final evidence as the authoritative record and its existing
one-folder dashboard loading workflow; neither has changed.

The original released model files still use the archived
`engine.recurrent_complete_episode` module path, so use the corresponding archived
implementation to load them. The maintained runner saves new models under
`src.training.recurrent_complete_episode`. Do not overwrite the maintained source
with the source archive.
