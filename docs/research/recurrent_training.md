# Recurrent PPO training

The supported training command is `python -m src.training.run_research`. It trains
one policy using the frozen recurrent method and evaluates its saved checkpoints
on the 100 learning-validation scenarios. Standard PPO launch commands and their
configuration examples have been retired; their historical source remains in Git.
The shared Gymnasium environment, reward formulas and saved-result readers are unchanged.

## Setup and data

Use Python 3.14.7, the recorded study version, and install `requirements.txt` in a
virtual environment. The five scientific packages are pinned to the recorded
versions. For an existing environment, activate it and rerun the installation step.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`RecurrentPPO` requires the separate `sb3-contrib` package. An error importing
`sb3_contrib` means it is missing from the interpreter running pytest; copying
`requirements.txt` does not install its packages. Use `python -m pip` and
`python -m pytest` in the same activated environment.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_research_runner.py tests/test_checkpoint_evaluation.py tests/test_reward_calibration.py
```

Download `recurrent_ppo_frozen_protocol_v1_data.zip` from the
[frozen-study release](https://github.com/Jorodon/gradient-gators/releases/tag/recurrent-ppo-frozen-protocol-v1).
Check its SHA-256 against the committed
[publication manifest](studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json),
then extract it outside Git, preserving its top-level directory. This is the full
training-data asset, not the dashboard's optional replay-worlds download. Model
weights are not needed for fresh training.

```powershell
$DataRoot = Read-Host 'Extracted recurrent_ppo_frozen_protocol_v1_data directory'
$Output = Read-Host 'New output directory outside the repository and downloaded data'
```

The runner checks the saved datasets and the selected seed's published scenario
order. Keep downloaded assets and generated outputs out of commits.

## Construction check and bounded reproduction

Check the datasets, construct the model, save its initial weights and verify their
reload without resetting or stepping an environment, training or evaluation:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0 --check-only
```

For a clean-setup smoke check, select a **new** output directory and run:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0 --smoke-steps 2000
```

Unlike `--check-only`, this command trains. Smoke mode accepts 2,000–10,000 consumed
interactions and evaluates the initial and final policies on two fixed
learning-validation scenarios. Its four evaluation cases check the pipeline;
they are not primary research results and learning-threshold metrics are inapplicable.
Record the command, revision, installation details, status and output location,
including who performed the check. Matching versions does not guarantee identical
training across machines.

A run of this type was completed on 11/30/26 from a fresh checkout and new
virtual environment using the published data. It completed 2,000 consumed steps,
two training updates and four evaluation episodes, and the saved parameters
matched after reload. The [self-reproduction receipt](studies/recurrent_ppo_frozen_protocol_v1/self_reproduction.json)
records the exact revision, dependencies and accounting. 

## Frozen settings and checkpoints

[configs/recurrent_protocol.json](../../configs/recurrent_protocol.json) contains
the common method, original reward-manifest identity, data identities and five
matched model/schedule seed slots. Choose `sparse`, `efficiency`, `safety`,
`balanced` or `progress`, with seed slot 0–4. All rewards use the same settings.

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

Intermediate checkpoints are saved after the first completed optimizer update
that reaches each named threshold. Their actual consumed count can exceed the
label. At the exact 2M endpoint, an unfinished episode prefix is consumed but
excluded from optimization. Records distinguish consumed, optimized and excluded
transitions. Complete-episode collection still uses bootstrapping and GAE; it does
not replace the PPO objective with pure Monte Carlo returns.

To train one policy with the full frozen budget, use another new output directory:

```powershell
python -B -m src.training.run_research --data-root "$DataRoot" --output "$Output" --reward sparse --seed-slot 0
```

The seven saved models are evaluated after training, deterministically on all 100
learning-validation scenarios: 700 cases per policy. The evaluator carries LSTM
state within an episode and resets it between scenarios. Evaluation is separate
from training interaction counts.

## Outputs and scope

- `config.json`, `datasets.json`, `schedule.json`: settings, seed, source revision,
  software versions and input identities. Runtime paths identify this particular run.
- `checkpoints/` and `checkpoints.json`: saved models, hashes and interaction counts.
- `batches/`, `exposure.json`, `status.json`: completed update records, per-scenario
  exposure and completion or failure status.
- `checkpoint_evaluation_episodes.csv`, `checkpoint_learning_metrics.csv` and
  `checkpoint_learning_metrics.json`: raw evaluation cases, checkpoint summaries
  and learning metrics, written after evaluation completes.

File replacement has bounded retries for temporary access failures. Existing
output directories are refused. Failures preserve saved evidence; there is no
automatic retraining or exact checkpoint continuation.

This entry point does not run the entire 25-policy matrix, TRAIN evaluation,
untouched final ID/OOD panels, selected replay export or dashboard bundle creation.
New outputs are not automatically a dashboard release. The published study's
final evidence and one-folder dashboard loading remain authoritative and unchanged.

Original released model files retain the archived `engine.recurrent_complete_episode`
module path. Use their corresponding archived implementation for loading them;
the maintained runner saves new models under `src.training.recurrent_complete_episode`.
Do not overwrite the maintained source with the source archive.
