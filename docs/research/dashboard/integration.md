# Integration, evidence and downloads

This reference supports measured development evidence, published frozen-study results and labelled synthetic examples. It uses the saved records from these sources, so integrating them does not run training or evaluations.

## Dashboard views

Use the header to select a study and choose saved or mock data. The dashboard opens saved results, but if none are available, use **Data** to download a study. Mock data provides synthetic examples for all five rewards and is labelled separately from research.

| Tab | Content and scope |
|---|---|
| Results | One evaluation set and endpoint, with success/safety charts, seed variation, records and exports |
| Learning | Selected policy curves on one graph, individual learning metrics, records and exports |
| Robustness | Published full-study qualification and comparisons, independent of Results filters |
| Replays | Verified saved episodes, map playback and optional matched-scenario configuration |
| Findings | Reviewed conclusions and limitations with their original evidence scope |
| Data | Release downloads, refresh, directory settings and source metadata |

The success chart shows pooled success as bars and individual training seeds as dots on a fixed 0–100% scale. The results tables also show across-seed sample SD, which describes variation between seeds rather than a confidence interval.

Results, Learning and Replays each keep their own filters when you switch tabs. Advanced study, run and seed selections are collapsed by default. An evaluation set combines the dataset role and distribution so you cannot select contradictory options, and changing the study resets options that no longer apply. Only the active tab renders. When you leave Replays, the player is removed; when you return, playback starts paused at frame zero. The learning model, finding and replay episode you selected stay selected across tabs. Replay controls use the dashboard theme, and you can expand recorded frame details without covering the map with raw event output.

In Learning, use **Models to compare** to select the curves. When multiple models are plotted, a legend appears. Each reward has one base color, and its policies use different shades that stay the same when you change the selected curves. Use **Learning model** to select the single policy shown in the checkpoint table and metrics beneath the graph. If every selected history supplies actual interactions, the graph uses those interactions. Otherwise, it uses nominal checkpoints for every curve. Incomplete histories show the recorded points without connecting them, and exports identify both the models being compared and the model used for the metrics.

Replay uses a navy tile palette with complementary SVG icons and a labeled legend.
Player, goal, enemy, hazard, obstacle and special-traversal markers can share a tile
without hiding one another. Elevation numbers and saved frame details are unchanged.

For the declared frozen protocols, sustained 80% means at least 80 successes out of 100 at two adjacent scheduled checkpoints after step zero. The second checkpoint is when the threshold is attained. If no qualifying pair was recorded within the training horizon, the dashboard shows **Not observed**, while exports keep the statistical status `censored`. This only describes what was observed within that horizon; it does not predict performance beyond it. An incomplete evaluation remains different from a complete study that did not attain the threshold.

Average return reads **Per reward** when multiple rewards are selected because their scales differ. Select one reward to see its recorded value. The dashboard explains missing measurements, incomplete coverage and incompatible cohorts separately. Different reward formulas and independent run IDs can still be compared descriptively for success/safety, although incompatible configurations within one reward are not pooled.

Each view exports the selection it displays, while Robustness and Findings exports keep their full-study scope. Installing a release in Data is a separate action from exporting a result table that is already loaded. The application uses the repository's `assets/gradient-gators-logo.png` for its browser-tab icon, and the header uses text.

## One download folder

In Streamlit, choose **SAVED RESULTS**, open **Data**, and expand **Download a published study**. Choose a published study, optionally check **Include replay worlds**, and click **Download results**. The app first downloads the required results ZIP and optional worlds into the selected common directory, then checks their published byte counts and SHA-256 digests before extracting them for the existing loader. It does not download model weights, full training datasets or audit archives because the dashboard does not need them.

The default directory is `docs/research/dashboard/downloaded_releases/`. Files are stored on the computer running Streamlit, so visitors to a hosted app do not need to download their own copies. The host needs network access and a writable directory. Files stay available when the page is refreshed, although whether they survive a host restart depends on its storage. Downloads only run when requested. If you repeat a request, the app verifies and reuses matching folders without overwriting modified or conflicting data. You can also repeat an interrupted request; incomplete staging folders are not used as dashboard sources.

The study selector reads published `docs/research/studies/*/publication_manifest.json` files. To register a future release, add its manifest using the supported publication schema, mark `publication.status` as `published`, and supply its repository URL, study ID, asset download URLs, byte counts and SHA-256 hashes. The `dashboard.results_bundle` and optional `dashboard.worlds_bundle` must each match one asset's `top_level_folder`. When the contents change, use new bundle IDs. Compatible result formats can use the existing loader, but a new data format still needs reader support. The download control does not offer unpublished drafts or hardcode experiment names, seeds or checkpoints.

### Manual downloads

Use the relevant study's publication manifest for release links and checksums; contact **@jorodons** if an asset is not listed. The [frozen recurrent study manifest](../studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json) lists its published assets. Download results for numerical views, matching worlds for spatial replay, and synthetic examples for developer/player checks. The internal bundle IDs below are not GitHub release titles, tags or published asset names.

Create `docs/research/dashboard/downloaded_releases/` at the repository root, then extract the downloads into it. Preserve each archive's bundled top-level folder and all manifest IDs; do not flatten or rename the bundle contents. The supplied `.gitignore` excludes this directory. An external directory also works when explicitly supplied to the readers.

In Streamlit, choose **SAVED RESULTS**, enter the common extraction directory in **Data**, and choose the detected results bundle in the header if needed. You can also select the bundle directory directly. Existing CSV input still works. This one selection determines where to find both the results and sibling worlds, so users do not need to configure the two developer-test environment variables below.

## Repository and release boundaries

The dashboard reference directories keep reusable code, schemas, metadata examples, a small authentic case/trace test fixture and integration documentation. They contain **no playable maps, terrain snapshots or trajectories embedding a synthetic world**. The separate `src/environment/maps/` directory contains four fixed maps for the environment and its tests; those are not the published research collections or replay worlds. Dataset membership lists and scenario hashes are metadata, not maps.

The full recorded corpus and worlds are distributed separately from Git:

| Internal bundle ID | Contents | Use |
|---|---|---|
| `dashboard_recorded_results_v1` | Five-reward reference summaries, curves, 3,501 cases, 36 traces, configurations, dataset manifests and answer key | Full numerical/identity acceptance evidence |
| `research_worlds_v1` | 400 unique TRAIN/DEV world snapshots | Exact geometry for recorded replay; WAIT reuses an existing DEV world |
| `dashboard_synthetic_examples_v1` | Labelled synthetic snapshot and embedded-world trajectory | Player/parser checks, never scientific evidence |

These historical reference assets do not include model weights, full training folders or final holdouts. The frozen study has separate results, worlds and reproducibility assets, which are described in its publication manifest. Each results/world bundle has a `release_manifest.json` and checksum. Keep the folder IDs defined by the manifest when extracting because the readers use those IDs to find dependencies. Existing world downloads can only be reused when their exact identities and hashes match.

An example local extraction layout is:

```text
docs/research/dashboard/downloaded_releases/    # Git-ignored
  dashboard_recorded_results_v1/
    bundle_manifest.json
    expected_results.json
    experiments/...
    datasets/...
    ...release and binding metadata...
  research_worlds_v1/
    release_manifest.json
    worlds/...
  dashboard_synthetic_examples_v1/
    release_manifest.json
    payload/...
```

`BundleIndex(bundle_directory, releases_root=...)` receives both roots explicitly. When an entry uses legacy `storage: repository`, its path is relative to **the selected bundle directory**, even if that bundle was extracted from a release. The field does not mean that the file must be committed to Git. A `storage: release` entry resolves from `releases_root/release_id/relative_path`, where `release_id` is the manifest's internal bundle ID. Indexed reads check length and SHA-256 and reject paths that escape the roots or are ambiguous. The readers only use the explicit local roots; they do not automatically download or search for missing files.

Without the full results download, the small fixture can only support limited regression checks and cannot reproduce the five-reward totals. If the results are available but the worlds are missing, you can still read numerical summaries, curves and case/event records, although the affected spatial replay reports unavailable. Never substitute a synthetic world for missing measured terrain.

## Authentic reference cohort

`entropy_0_01_experiment` contains the five historical `fixed_e001_*` jobs from SCREEN-01: model seed **85235071**, schedule seed **1852481053**, original rewards, fixed collection, entropy **0.01**, budget **500,000 training steps**. These are five reward conditions from a larger screen, not five seeds of one reward and not the complete experiment archive.

| Reward | DEV successes at 0 / 100k / 250k / 500k (each /100) | TRAIN endpoint /300 | DEV normalized AULC |
|---|---|---:|---:|
| Sparse | 0 / 17 / 26 / 39 | 193 | 24.40% |
| Efficiency | 0 / 4 / 12 / 26 | 151 | 12.30% |
| Safety | 0 / 0 / 9 / 21 | 85 | 8.85% |
| Balanced | 0 / 0 / 7 / 19 | 107 | 7.55% |
| Progress | 0 / 5 / 10 / 23 | 118 | 11.00% |

The cohort has **3,500 cases, 25 summary panels, 20 DEV curve points and 35 endpoint traces**. To calculate AULC, take the trapezoidal area of success fraction against actual checkpoint steps and divide it by the 500k horizon (multiply by 100 for the percentages above). This describes the four-point curve, which is separate from the supported final research protocols.

The separately labelled `recurrent_ppo_experiment/wait_example` adds **one case and one trace**, excluded from baseline totals. Source job `anchor_confirmation_s2_recurrent_progress`, model seed **3380075943**, 1M checkpoint, scenario `scn_0c28e5e21850fded08c4fa74388c211d42ccd4818cf2b13ff5dd233395e2dcde`: WAIT at step 3, success after 13 steps, final HP 90.

The small fixture under `research_support/dashboard_reference/tests/fixtures/recorded_examples/` contains selected genuine evidence and the metadata needed to join it. Its selection metadata explains which evidence was selected and the limits of that selection. The release contains the full-cohort summaries; the small subset does not provide that full empirical coverage.

## What the files mean

| File/record | Meaning and required interpretation |
|---|---|
| `bundle_manifest.json` | Packing list: stable artifact IDs, relative locations, lengths, byte hashes and source references; excludes itself |
| `expected_results.json` | Full-corpus importer answer key with denominators and scope; neither a new experiment nor a policy target |
| `publication_verification.json` | Evidence-preparation audit; not proof of publication or Streamlit acceptance |
| `replay_bindings.json` | Exact case/trace/configuration/checkpoint/dataset/world joins; filenames alone are insufficient |
| `configuration.json` | Derived portable configuration; original machine directories replaced by dataset IDs |
| Checkpoint metadata | Nominal, consumed and optimized steps plus recorded model hashes; absent model ZIPs cannot be reverified |
| Case | `identity`, `metrics`, `sha256`, `status`; join reward/configuration/checkpoint/collection/scenario/evaluation mode |
| Trace | Initial state, ordered post-action frames and internal content seal |
| Result | Scoped counts/sums/means and case-hash inventory; existence alone does not prove full coverage |
| Dataset manifest | Expected membership and collection/scenario/checksum identity |
| World snapshot | Terrain and initial world, distributed separately |

All original raw cases and traces keep their bytes and internal seals. The six portable configurations record different hashes for different purposes: `source_job_sha256` identifies the original canonical job **content**, `source_file_sha256` fingerprints the original job **file bytes**, and the bundle entry fingerprints the **adapted file**. Because these are different hash domains, do not recalculate historical case identities from an adapted configuration. A trace's internal seal also differs from its whole-file hash because the seal excludes its own field. Historical `trace_file` values describe producer-relative provenance; they are not instructions to search another machine.

The known metric mappings are `length → episode_length`, `damage → damage_taken`, `illegal_moves → invalid_moves`, and `wait → wait_actions`. Modern damage is measured in HP, while older invalid-move/wait fields may be 0–100 percentages. Keep those units and leave unsupported fields unavailable. The baseline aggregates do not provide separate all-case fall/hazard/enemy damage totals, and training and evaluation seeds have different roles.

## Replay semantics and gaps

The 35 baseline traces use the same five DEV and two TRAIN scenarios across rewards. Of these traces, 12 include invalid moves and none includes WAIT. Since this is a selected set, it does not estimate how often those events occur. The separate WAIT example allows that case to be rendered without changing the baseline summaries.

A bounded audit of 1,898 saved traces found no authentic death-on-goal example. A labelled synthetic fixture can be used to check rendering precedence, although it cannot fill that gap in the measured evidence.

Frame 0 shows the reset state, and frame N shows the state after action N, including enemy movement and damage. With WAIT/invalid moves, the position can stay the same while time, enemies and HP change. Reaching the goal only counts as success if the agent is alive; dying on the goal is failure. If action probabilities, critic values, LSTM state or reward components are missing, they cannot be reconstructed as measured evidence.

### Recorded episode playback

The Streamlit player embeds the supplied `grid_player.js` and CSS with the verified reader payload. The dashboard requires Streamlit 1.67 or newer for `st.iframe` support; the integration is checked with Streamlit 1.67.0. Run `python -m pip install -r requirements.txt` in the dashboard environment, then `python -m streamlit run dashboard.py` from the repository root.

The **Recorded episode** selector follows the **Replays** tab's filters. It gets its choices from the loaded bundle, including the recorded condition, checkpoint and scenario identities. Only selected episodes have traces, so an empty choice set does not mean the evaluation failed. Use **Show supplemental recorded examples** to see separately labelled examples such as WAIT. These examples stay outside the filtered totals and never add evaluation cases.

Playback starts paused at frame zero. Use **Play/Pause**, **Previous**, **Next**, or the **Recorded frame** slider. Changing the source, episode, filters or refreshing the dashboard resets playback. The map shows recorded terrain, agent and enemy positions, HP, attempted action, reward and terminal flags. Unchanged position after WAIT or an invalid move remains unchanged; intermediate states are not inferred. Expand **Episode identity and verification** for the full selection and source hashes. Synthetic examples are labelled in the player and are not scientific results.

If only the results are loaded, the player reports the missing world or trace, although numerical results remain available. Extract the matching worlds beside the results bundle in the common download folder, then choose **Refresh saved data**. Do not copy worlds into the repository or substitute another scenario. When a native trace has no verified terrain binding, it keeps a labelled coordinate-history view instead of showing an invented map.

For a browser check, play an episode, switch to another episode and confirm that the new map starts paused at frame zero. Repeat with another bundle containing a different checkpoint and trace length. Check a recorded WAIT and invalid move, plus the labelled synthetic death-on-goal fixture. Confirm that results-only loading and adding the matching worlds followed by Refresh produce identical numerical tables. Parser checks and AppTest do not replace this browser check.

## Other supported input families

| Family | Handling |
|---|---|
| Repository CSV | Explicit episode/evaluation/checkpoint scope and manifest; parse booleans and join full identities; no one-summary-file precedence |
| Structured export | Historical `research-results-v1`/`m4-results-v1`; recurrent `research-results-v2` with explicit protocol; DEV remains DEV |
| Manual studies | Contract/cells/checkpoint/evaluation CSVs and optional gzip traces; preserve seed roles, units, failed-attempt lineage and coverage |
| Older entropy/terrain | JSONL reset/step traces with matching summary/configuration/checkpoint/mode; distinguish deterministic and sampled evaluation |
| Historical aggregates | Preserve limitations; unavailable curves/replays remain unavailable |

Each reader handles a specific format. The dashboard supports the recorded corpus, native CSV input, structured scientific exports and normalized development studies. Future development studies can supply `normalized_studies.json` with their declared study/configuration/seed/checkpoint identities, so their names and checkpoint lists do not have to match a previous experiment. If learning metrics are required, declare a training horizon and checkpoint grid. Normalized records do not establish case/trace/world bindings, although their numerical results can still be used without replay. A new raw layout needs an explicit adapter because field meanings should not be inferred. Consult the [schema contracts](../../../research_support/dashboard_reference/schemas/results_contract.md) and [normalized-record contract](../../../research_support/dashboard_reference/schemas/normalized_studies_contract.md).

## Supported final protocols

The historical protocol requires genuine observations at 0/250k/500k/750k/1M, while the recurrent protocol requires 0/100k/250k/500k/1M/1.5M/2M and uses actual consumed steps for learning area and threshold coordinates. Each panel contains 100 learning-validation cases. Sustained 80% is attained at the second of two qualifying positive scheduled checkpoints. If the complete horizon is observed without attainment, the result is right-censored at its declared budget; if measurements are missing, it is incomplete. Neither contract applies to the four-point pilot curve. See [recurrent protocol](recurrent_protocol.md) for the versioned reader, exporter and native statistic names.

Final roles are ID, hazard, obstacle, pursuit and combined OOD, with 200 scenarios each. [replay_selection.json](replay_selection.json) documents the historical 1M selection. The recurrent exporter uses the completed producer's `selected_traces.json` at 2M: two outcome-independent hash-selected scenarios per condition, primary slot0, all five rewards (50 matched selections), plus separately labeled representative selections. The original hash namespace and collection identities are retained. Reference code contains no measured final outcomes or final worlds.

## Conclusions and selected-result downloads

### View scope and metric interpretation

**Results** uses the selected study, configuration, reward, seed, evaluation set, evaluation mode and checkpoint for both the results and safety tables. Conditions and checkpoints are shown separately instead of pooling their history into one performance rate. Expected/completed counts stay visible, and missing measures stay unavailable. If a final panel is incomplete, it does not produce a success rate or robustness pass. Development records that have no expected count only describe the cases that were observed.

**Learning** only includes development/learning-validation records, so TRAIN and final ID/OOD are excluded. Select policies in **Models to compare** to show separate curves, then choose a **Learning model** for its checkpoint table and metrics. The view reports scheduled checkpoints, missing measurements and horizon, along with normalized area under the learning curve (AULC) and sustained-80% status when supported. If all counts are supplied, the compared curves share actual consumed interactions; otherwise they share nominal checkpoints. Optimized steps and any recorded excluded final tail are kept separate from consumed experience. When a curve is incomplete, the graph shows only the observed points instead of filling in a line or treating it as a right-censored complete run. The producer's metrics are preserved. Otherwise, a supported descriptive AULC is only calculated when the full declared horizon is complete.

**Robustness** uses the full frozen cohort even when descriptive filters change in other tabs. It requires the declared protocol, final endpoint and complete model/condition coverage. Published paired comparisons also keep their original test family. Mean differences, nominal 95% confidence intervals and each saved seed-pair difference are displayed in percentage points. The confidence intervals are unadjusted, while Holm-adjusted p-values account for the prespecified comparison family. Neither is recalculated for a filtered subset.

The Results sample standard deviation is calculated from complete comparable policies, with one policy per independent training seed and an `n - 1` denominator. This describes how much the results vary between seeds; it is not a confidence interval or a measure of variation among evaluation episodes. Known conflicts in dataset identities, evaluation modes or reward definitions are flagged. Raw returns are only compared within the same reward definition and scale.

### Reviewed conclusions and downloads

The Streamlit evidence section reads `docs/research/studies/<study_id>/conclusions.json`, which contains the researcher's interpretation separately from the measured results. Its `binding` must match the loaded `study_id`, `protocol_id`, verified `release_tag` and `export_sha256`. Publication details are only attached when the published manifest matches the loaded result-file digest. Moving the downloads directory does not change the identity of that evidence.

The conclusions file uses `schema_version: 1`, a `status` of `draft`, `approved` or `superseded`, `author`, `reviewer`, ISO `reviewed_at` and `evidence_cutoff` dates, and a `claims` array. Each claim has a stable `id`, an explicit `scope`, the `claim` text, a `limitations` array and an `evidence` array referencing `record_id`, `model_id`, `comparison_id` or `configuration_id` values supplied by that study. The researcher declares the evidence cutoff; it is not taken from the publication preparation date. The export hash identifies the exact evidence bytes. Inspect the source panel to see which identities are available.

Each conclusions file explicitly records its review status. Check the interpretation, limitations and supporting identities against the published results, and only set `status` to `approved` after that review. If a file is missing, draft, superseded, malformed or mismatched, conclusions stay unavailable, although valid numerical results can still load. Refresh or rerun the page after editing. A newer result export needs its own reviewed binding, so an older conclusion must not be silently transferred to it.

Conclusions are labelled study context, and changing filters does not change the scope their author gave them. The source panel shows that study context separately from the current selection. CSV downloads contain the displayed portable records table. JSON downloads also include filter values, displayed summary metrics and available provenance, plus `displayed_views`: selected Results tables, learning comparison curves and their shared coordinate, the detail model's points/metrics and explicitly scoped full-cohort robustness tables. Missing values stay missing, and aggregate rows describe evaluation panels rather than individual episodes. The downloads exclude private absolute paths and raw internal metadata. Relative artifact references and original/published hashes stay distinct, and unavailable source identities are not guessed for older inputs. As in the current dashboard, an empty filter list means there is no restriction. The downloaded JSON summarizes the selection; it cannot replace a release bundle or be used as input to the strict research-results importer.

This feature works with results-only downloads, so worlds and model weights are not required. Extract releases under the common directory described above and keep downloaded contents out of Git. The focused checks are:

```powershell
python -B -m pytest -q tests/dashboard/test_dashboard_evidence.py tests/dashboard/test_dashboard_app.py tests/dashboard/test_dashboard_data.py tests/dashboard/test_dashboard_results.py tests/dashboard/test_dashboard_robustness.py
```

## Offline validation

From the repository root, basic checks need no RL libraries, worlds or full dataset:

```powershell
python -B -m unittest discover -s research_support/dashboard_reference/tests -p 'test_*.py'
```

For full reference and replay checks after extracting the separate downloads:

```powershell
$env:DASHBOARD_RELEASES_ROOT = (Resolve-Path 'docs/research/dashboard/downloaded_releases').Path
$env:DASHBOARD_RESULTS_BUNDLE = Join-Path $env:DASHBOARD_RELEASES_ROOT 'dashboard_recorded_results_v1'
python -B -m unittest discover -s research_support/dashboard_reference/tests -p 'test_*.py'
node research_support/dashboard_reference/viewer/test_grid_player.js
```

Both modes check the small fixture. Setting `DASHBOARD_RESULTS_BUNDLE` adds full-corpus numerical/coverage checks, and full replay checks also require `DASHBOARD_RELEASES_ROOT`. Tests that depend on release assets explicitly skip when those assets are missing, so a skip does not mean a replay check passed. The Node check uses an in-memory DOM rather than a real browser. [test_results.md](../../../research_support/dashboard_reference/test_results.md) records the reference checks, while [acceptance.json](acceptance.json) records the integration checks and their limits.

Acceptance must preserve hashes, expected/completed counts, metric definitions and values, while keeping unsupported capabilities unsupported. Exporting and reimporting must preserve identities and values. Separate browser checks must confirm that filters, cards, tables, charts and replays agree. These checks do not rerun simulator physics or certify that the final research is ready.
