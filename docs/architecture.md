# Architecture

Gradient Gators compares reward formulas using the same environment. When the formula changes, it changes the score assigned to a completed transition, but movement, damage, enemy behavior and the episode boundary stay the same. The current recurrent runner also uses saved scenarios so each reward in a matched seed slot receives the same scenario order. Published results keep the dataset, source and checkpoint identities from their runs, which means that changing the maintained implementation does not update those older results.

## Environment and reward interface

`GatorEnv` is the Gymnasium environment. `reset()` returns an observation and an info dictionary; `step(action)` returns observation, reward, terminated, truncated and info. The five integer actions are UP=0, RIGHT=1, DOWN=2, LEFT=3 and WAIT=4. Coordinates are `(x, y)` while map tiles and observation layers use `[y][x]` indexing.

The observation contains eight `(10, 10)` int8 layers: elevation, obstacles, hazards, special traversal, goal, enemy occupancy, agent occupancy and map mask. Agent HP is a `(1,)` float32 array. When a map is smaller than the observation space, it fills the upper-left region, and the mask marks which cells belong to the map. This allows an empty tile to be distinguished from padding. The observation contains the full map, but it is not a rendered frame.

Movement uses the shared predicate in `src/environment/traversal.py` to determine whether a move is allowed. Both endpoints must be clear of obstacles, and moving upward requires special traversal on the destination tile. Although a descent can be legal, it can still cause fall damage. Each step first resolves movement and falling, then hazard damage, enemy movement and enemy contact, in that order. WAIT and blocked moves still consume a step. Enemy contact occurs when the agent ends on the same tile as the enemy or exchanges tiles with a patrolling enemy.

The damage fields in `info['events']` record how much HP was actually lost. For example, if the agent has 5 HP and receives 10 hazard damage, the recorded loss is 5. The contact flags are still available if an earlier phase has already reduced HP to zero. If the agent dies while reaching the goal, death takes priority; if it reaches the goal alive on the last allowed step, the goal takes priority over timeout. Goal and death terminate the episode, while a time limit truncates it. Research episodes allow `4 * map width * map height` steps, and callers stop or reset after either boundary.

The reward registry selects a calculator during construction. Each calculator receives an immutable `TransitionContext` built after the step has resolved. It includes before/after position, HP and Manhattan goal distance, copied event fields and the outcome. `src/rewards/reward_calculators.py` implements the shaped formulas, while `src/environment/sparse_reward.py` preserves the named baseline interface. The [frozen reward manifest](../configs/reward_calibration/frozen_reward_manifest.json) is the coefficient reference.

Progress uses potential-based shaping with negative Manhattan distance. At a true terminal, the next-state potential is zero, while a truncation keeps the observed next-state potential. When gamma is below one, WAIT can have a small positive raw shaping term. This is expected under the formula, so changing it would also change the study. The reward-component diagnostics can include configured components that the selected formula does not use, which means that summing every diagnostic field may not give the selected reward.

## Saved scenarios and generation

The maintained training workflow loads published data rather than generating a new map for every episode. `scenario_serialization.py` first reads a versioned snapshot and checks its digest and identity, then reconstructs independent objects and replays the saved living witness. `scenario_collections.py` checks the collection manifest and verifies that the schedule refers to that collection. During training, the scenarios cycle through a frozen permutation for the selected seed slot, while evaluation selects each scenario explicitly. Repeating `reset(seed=...)` does not rewind the saved training schedule.

The generation modules remain available for inspecting and extending the dataset pipeline:

```mermaid
flowchart LR
    C[Generation settings and root seed] --> M[Map and patrol candidate]
    M --> W[Living witness search]
    W --> S[Versioned scenario snapshot]
    S --> D[Collection manifest and schedule]
    D --> E[GatorEnv]
    E --> T[Finalized transition]
    T --> R[Reward calculator]
```

The research generator samples map dimensions once per root seed and keeps them across rejected attempts. One NumPy random generator supplies map and patrol draws. Area bands cover 25-49, 50-74 and 75-100 tiles, with widths and heights from 5 to 10. Terrain uses rectangular elevation patches; obstacles, hazards and special-traversal tiles occupy separate cells. Start and goal are excluded from those features.

Survival validation first tries a directed shortest route with bounded WAIT variants. It can then try a route that accounts for fall and hazard damage. An accepted witness shows that there is one path through the scenario where the agent stays alive. However, because the search is bounded, it can reject other maps that are survivable as well; it does not check every possible solution. The recorded enemy-spawn and witness-contact diagnostics help show how this selection affects the accepted scenarios.

Patrol and pursuit are versioned enemy behaviors stored in each scenario. `pursuit_bfs_v1` recomputes a legal shortest path toward the agent after its move, using reverse-edge search because elevation makes traversal directional. Equal paths resolve UP, RIGHT, DOWN, LEFT. The behavior consumes no random draws. Saved pursuit scenarios are accepted only in `FINAL_OOD_*` collections, keeping this held-out behavior out of TRAIN, checkpoint validation and FINAL_ID.

The offline builders are Python interfaces, not command-line tools. `build_frozen_dataset` writes TRAIN, checkpoint validation and a reward-independent schedule. Its defaults preserve the earlier TRAIN300 setup; they are not instructions to reconstruct the published recurrent TRAIN900 dataset. `build_final_evaluation` builds the five ID/OOD conditions and checks scenario/map separation from TRAIN and validation. Both stage their outputs and refuse a populated destination. Use the published assets for the existing study and give changed generation protocols new identities.

## Boundaries to preserve

Keep scenario schema checks, split separation, seeded ordering and action IDs stable when making maintenance changes. Changes to enemy tie-breaking or movement rules require a new behavior identity and new validation; changing only a label would make old scenario evidence misleading. Keep module paths needed by archived source and model loading intact. The existing tests include simulator/environment agreement, final-step goal/death precedence, cross-reward state invariance, checksum corruption, split disjointness and seed-order checks because each protects a different failure mode.

The four fixed map JSONs are small fixtures that are still maintained. Although the recurrent runner uses published snapshots, the legacy procedural generation and historical calibration inputs are still useful for regression checks and for tracing the earlier work. Keep them clearly labeled instead of removing them for that reason alone.


## Recurrent training and checkpoints

`src/training/run_research.py` is the supported single-policy entry point. It reads `configs/recurrent_protocol.json`, verifies the published TRAIN900 and learning100 snapshots and selected schedule, loads the frozen reward coefficients, then constructs `RecurrentEnv` inside one SB3 `DummyVecEnv`. Configuration is frozen; the command selects a reward, one of five seed slots, data/output paths, and either full, construction-only or bounded smoke mode. It does not accept the older standard-PPO configuration files.

`GeometryExtractorV1` combines 32 global spatial features, 16 features at the agent, 16 at the goal and 35 explicit geometry features. The resulting 99-dimensional output goes to separate actor and critic LSTMs with 64 units each. The actor and critic share the trainable extractor, but each keeps its own recurrent state. Terrain heights and HP use the declared observation bounds, while positions use the actual map extents. Explicit flags identify padding and absent enemies.

`RecurrentEnv` applies the saved cyclic order and records per-scenario starts, completions and consumed steps. Training rewards are multiplied by 0.01; evaluation keeps raw rewards. `CompleteEpisodeRecurrentPPO` extends collection and buffer handling while retaining the stock recurrent PPO update. A regular batch reaches at least 1,000 steps and ends at a natural boundary, with capacity 1,399 for the maximum 400-step episode. At the exact final budget, an unfinished prefix still counts as consumed work but is excluded from optimization. Timeout value bootstrapping is applied once; true terminations do not receive that continuation value.

The buffer uses one cyclic rotation per epoch to preserve recurrent sequences. The balanced minibatches contain 2-125 real transitions, and each included transition is used once in each of ten epochs. During collection, the policy digests and optimizer counters are checked. Optional collection/update sinks allow collection and update accounting to be recorded, but they must preserve random-number and learning state so that recording does not change the algorithm between updates.

Each checkpoint records its nominal threshold along with the actual consumed, optimized and excluded counts. Intermediate checkpoints are saved after the first completed update at or beyond a threshold, and the final save includes the exact consumed cap. Each checkpoint has a SHA-256. The initial and final saves are also reloaded to check the saved parameters while preserving Python, NumPy and Torch RNG state. Files are written atomically with bounded retries. The runner refuses existing output directories and keeps failure/accounting records when a run is interrupted, although it does not support exact resume. See the [training guide](research/recurrent_training.md) for all commands and output files.

## Evaluation, logging and evidence

`evaluate_saved_checkpoints` verifies file locations, checksums and interaction accounting before loading a saved model. Full single-policy evaluation uses all 100 learning-validation scenarios at seven checkpoints. Prediction is deterministic; LSTM state is carried within an episode and reset before the next scenario. Smoke mode uses two scenarios at the initial and final checkpoint and marks learning-threshold metrics inapplicable. Learning validation is separate from TRAIN and from final held-out ID/OOD reporting.

`ResearchEpisodeLogger` takes the actual reset/step results and uses `EpisodeLogger` to write stable CSV records. Optional `TrajectoryRecorder` output links an episode to its scenario, model and reward. Frame zero shows reset, and each frame after that shows the state after an action. Native WAIT and invalid-move percentages are calculated as 100 times count divided by episode length. However, exported fractions and pooled transition rates have their own units and denominators, so use the schema to determine the unit instead of assuming it from the label.

The published campaign's final evaluation and exporter belong to its archived implementation. The maintained runner produces a new single-policy run, not a replacement published campaign. Original checkpoint class paths begin with `engine`; maintained checkpoints use `src.training`. The [archived-source guide](../research_support/recurrent_protocol/README.md) explains verification and loading limits. Preserve both identities instead of overwriting current source with the archive.

## Dashboard and reproducibility boundaries

`dashboard.py` calls the Streamlit application in `src/evaluation/dashboard_app.py`. `dashboard_data.py` discovers supported saved sources and builds records; `dashboard_evidence.py` binds approved findings and portable exports to exact identities. The active readers, protocol metrics and saved-frame player are in `research_support/dashboard_reference/`. They are runtime dependencies despite the directory's historical name.

The dashboard accepts supported native CSV runs, structured bundles, normalized development records and historical inputs. The bundle manifests list artifact IDs, byte counts and hashes, which the readers use to reject evidence that is inconsistent or missing a required part. If optional worlds or traces fail, the affected replay becomes unavailable. The player displays the stored states; it does not run policy inference or add movement between those states. `research_support/verify_publication.py` downloads releases with checksum checks and preserves existing files when they conflict with the download.

Results keep protocol, configuration, reward, independent training seed, split, checkpoint and evaluation mode separate. Missing measurements remain unavailable. Learning uses the declared protocol's grid and consumed-step coordinates, while robustness uses the full frozen cohort. Raw return can be compared within one reward scale, but it should not be compared across different reward scales. Approved conclusions are shown only when the study, protocol, release and export hash agree. The [dashboard guide](research/dashboard/integration.md) and [metric reference](research/dashboard/recurrent_protocol.md) explain these display and calculation rules.

Frozen study manifests, expected results, conclusions and dated receipts describe the runs that were recorded. Historical calibration, the one-seed 500k development cohort, historical 1M final transport and the five-seed 2M recurrent study use different protocols, so their budgets and outcomes must not be pooled. The [study handoff](research/studies/recurrent_ppo_frozen_protocol_v1/completion.md) records the completed accounting, and the [maintenance guide](maintenance.md) explains tests and checks for extending the project.
