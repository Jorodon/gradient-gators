# Testing and maintenance

Run checks from the repository root in the environment installed through the [README](../README.md). Use `python -m pytest` so the test runner and the installed packages use the same interpreter. The suite checks environment and scientific contracts, data boundaries, training/evaluation behavior, and the way saved evidence is presented.

## Run the checks

The default suite follows `pytest.ini` and collects under `tests/`:

```powershell
python -m pytest -q -ra
```

CI also selects the reference readers/metrics and archived-source verification tests:

```powershell
$env:MPLBACKEND = 'Agg'
python -m pytest tests research_support/dashboard_reference/tests research_support/recurrent_protocol/tests -q -ra --durations=10
```

The handoff tree collects 636 cases in the default selection and 722 in the explicit CI selection. These counts show how many cases were collected; they do not show how many passed. When a required release asset is missing, the cases that depend on it may skip, so read the `-ra` summary before interpreting the result. The workflow in [tests.yml](../.github/workflows/tests.yml) uses Python 3.14, installs the declared requirements and keeps a JUnit report.

For a focused change, select its folder or exact test first, then run the relevant wider checks. For example:

```powershell
python -m pytest tests/environment/test_action_space.py -q
python -m pytest tests/dashboard -q -ra
```

The recorded grid player's existing JavaScript check needs Node.js:

```powershell
node research_support/dashboard_reference/viewer/test_grid_player.js
```

That check uses an in-memory DOM, so it does not replace checking playback in a real browser. The repository does not declare a separate linter, formatter, type-checker or package-build command. When recording validation results, include only the tools that were actually run.

The frozen protocol uses CPU execution only. A bounded training smoke runs separately from pytest and evaluates four cases, which checks a small run without reproducing long training. These commands do not establish GPU validation or full campaign retraining.

## Suite organization

| Location | Responsibility |
| --- | --- |
| `tests/environment/` | Gymnasium/action/observation contracts, movement, hazards, enemies, pursuit, transition events and episode boundaries. |
| `tests/datasets/` | Map/scenario generation, saved snapshots, witness/survival validation, frozen collections and dataset builders. |
| `tests/rewards/` | Reward configuration, calculators, transition context, invariance, calibration and diagnostic behavior. |
| `tests/training/` | Supported model construction, geometry features, complete-episode accounting and checkpoint persistence. |
| `tests/evaluation/` | Episode/research logging, checkpoint evaluation and trajectory records. |
| `tests/dashboard/` | Artifact loading, portable evidence, Streamlit selection state, results, robustness and replay integration. |
| `tests/publication/` | Publication manifests and verified asset retrieval. |
| `research_support/dashboard_reference/tests/` | Shared bundle/readers, protocol metrics, saved replay and export contracts, including historical compatibility. |
| `research_support/recurrent_protocol/tests/` | Published source verification and archived implementation support. |

`tests/conftest.py` stays at the shared parent so the tests continue to share it. Environment fixtures clean up their instances, and dashboard release fixtures keep their module scope. The tests are not Python packages and still use the existing import mode. Keep the dashboard test modules together because the AppTest suite uses a sibling data helper. When moving a test, check its `__file__` path calculations, working-directory-relative data paths, helper imports, fixtures, skips and CI/documentation selectors. Then compare collected node IDs using explicit path mappings, including every parametrized case. The total can stay the same even if different tests were collected, so matching counts alone does not show that the same tests survived.

## What a test result establishes

Environment tests cover observation shapes/dtypes and padded map masks, legal movement and WAIT, damage order, goal/death/time-limit outcomes, seeded resets, and agreement between simulation and validation paths. Reward tests protect the separation between mechanics and scoring, including progress shaping at terminal boundaries. Training/evaluation tests protect recurrent state, complete-episode accounting, checkpoint identities and learning-summary calculations. Use the [architecture guide](architecture.md) to locate the implementation for each contract.

Dashboard tests check that missing measurements stay missing, expected/completed denominators and independent training-seed counts are preserved, conditions and checkpoints stay separate, and mock data stays distinct from measured data. They also check that approved conclusions match their study, protocol, release and export hash. Although fixture tests check these behaviors, they cannot by themselves show that a published bundle has the expected shape. Checks using the release independently compare selected displays with the saved JSON and expected-result records.

The default installation includes small maps, synthetic examples and a limited authentic replay fixture. To check full saved-result acceptance, download the release bundles. Training smoke runs need the full training-data asset; the dashboard's optional replay worlds are a separate asset. The [dashboard verification commands](research/dashboard/integration.md#offline-validation), [training guide](research/recurrent_training.md), and [publication manifest](research/studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json) describe the required inputs. If an asset is unavailable, record that limit instead of treating the affected check as passed.

The [dashboard acceptance receipt](research/dashboard/acceptance.json), [reference check record](../research_support/dashboard_reference/test_results.md), and [study validation](research/studies/recurrent_ppo_frozen_protocol_v1/validation.json) keep their original dates and revisions because they describe the work checked at that time. For new work, record the command, environment, source revision and result separately. Short checks can cover their stated behavior, but they do not establish long-run stability, full training reproduction, or independent scientific replication.

## Change the project without changing the study

Keep current system descriptions in the architecture guide, operational commands in the training/dashboard guides, and frozen results in their study directory. Link to the authoritative description instead of copying coefficients, thresholds or headline numbers into several documents.

Before changing mechanics, identify affected observations, actions, RNG use, rewards, termination/truncation, witness validation and saved-scenario compatibility. Before changing training or evaluation, check recurrent-state resets, optimizer/update accounting, nominal versus actual checkpoints, split identities, denominators and checkpoint module paths. Add a regression test for a concrete uncovered failure, and preserve boundary and negative cases even when they share setup.

Treat a new protocol or a correction to the scientific method as separate research work. Keep the original artifacts, and do not combine different budgets, splits or seeds to make one result look better. Before removing frozen configurations, recorded identities, historical readers or compatibility code, determine what still uses them and what is needed to reproduce the earlier work. Changes to downloaded-data handling must preserve the recorded hashes and their checks, along with explicit failure states; if loading fails, it must not silently fall back to another study.

For handoff, follow the README in a fresh environment using the actual edited tree, and record what ran, what it produced and what remained unavailable. Check the final diff for accidental assets, local paths and lost tests. Then apply the delivered files to a clean copy and run collection and a representative smoke check on the tree that will actually be handed over.
