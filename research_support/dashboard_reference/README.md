# Dashboard reference code

This directory contains the readers, metrics, replay rendering and offline checks used by **Streamlit**, which remains the final UI. The maintained dashboard imports the readers and metrics, then embeds the player to display saved states. These components work from saved data, so nothing here trains a policy, loads model weights or steps an environment.

Read the [dashboard overview](../../docs/research/dashboard/README.md) and [integration/evidence guide](../../docs/research/dashboard/integration.md) for the scientific rules, reference results, release layout and validation commands. The schema contracts are in `schemas/`, and `readers/legacy_csv.py` handles supported older inputs.

## Folders and files

The readers load the evidence and check that it follows the structure defined by the schemas. The metric helpers calculate the agreed measurements, and the player displays the saved episodes in Streamlit.

| Folder | Purpose |
|---|---|
| `readers/` | Translate known formats and check identity; filenames alone cannot reliably join models, checkpoints and scenarios |
| `metrics/` | Shared scientific calculations so charts and tables use the same definitions |
| `schemas/` | Machine-readable JSON shapes and written field/coverage contracts |
| `viewer/` | Reusable grid player, not a second dashboard application |
| `examples/` | Tiny labelled synthetic metadata examples, not measured results; world references require a separate download |
| `tests/` | Offline checks plus a small authentic fixture under `fixtures/recorded_examples/` |

The table below lists the main interfaces and representative checks. The maintained application uses these modules, and the exporter and verifiers can also be used for offline work.

| File | What it does | Role |
|---|---|---|
| `readers/bundle_paths.py` | Resolve indexed artifact IDs within explicit local bundle/release roots; verify lengths/hashes and reject ambiguous/escaping paths | Reusable file access |
| `readers/results_adapter.py` | Validate structured research exports, datasets/models/metrics and final-protocol restrictions; retain legacy schema compatibility | Reusable reader for this format, not a universal importer |
| `protocols.py` | Define the supported historical and recurrent scientific protocols, grids, endpoints and training-counter checks | Shared protocol selection |
| `readers/recurrent_export.py` | Convert a completed recurrent producer report into a portable results bundle, optionally with separate saved replay/world assets | Offline export; preserves producer statistics |
| `readers/recurrent_replay.py` | Verify recurrent case/trace/world joins and normalize recorded frames for the existing player | Saved-data replay; no inference |
| `readers/replay.py` | Check exact case/world/configuration/checkpoint/trace joins and prepare saved display frames | Reusable replay adapter |
| `readers/legacy_csv.py` | Read supported older CSV/manual-study records from an explicitly chosen folder | Reusable format-specific reader |
| `readers/normalized_model.py` | Validate common normalized study records and numeric fields | Reusable validation |
| `metrics/research_metrics.py` | Aggregates, learning area, sustained-success time, paired comparisons, Holm correction, robustness and fixed replay selection | Reusable calculations; frozen final rules are not automatically appropriate for older studies |
| `viewer/grid_player.js` | Draw supplied geometry and saved frames with step/play controls and cleanup | Reusable rendering; no file fetching, actions or environment execution |
| `viewer/test_grid_player.js` | Check player behavior, independent mounts and cleanup with the external synthetic release | Developer test; in-memory DOM, not Streamlit/browser acceptance |
| `tests/test_bundle_paths.py` | Check portable lookup, byte verification, invalid paths and absent releases | Developer test |
| `tests/test_results_reference.py` | Check structured-result counts and joins, including inconsistent/rejected evidence | Developer test |
| `tests/test_research_metrics.py` | Check calculations and frozen coverage/selection rules | Developer test |
| `tests/test_portable_outputs.py` | Check relative/logical output references and legacy/final-role restrictions | Developer test |
| `tests/test_recorded_bindings.py` | Check small authentic fixture; optionally add full-corpus numeric coverage and released-world replay verification | Developer test; fixture coverage is not full-cohort coverage |

`viewer/grid_player.css` styles the player. `schemas/*.schema.json` defines the structure that software can check, while the neighboring contract Markdown explains what the fields mean. `examples/research_results.json` and `normalized_studies.json` contain synthetic metadata examples, and `examples/bundle_manifest.json` links those examples to synthetic world/trajectory assets released separately.

`test_results.md` records the checks that were performed. `source_provenance.json` records fingerprints of the reusable code/docs and identifies the source revision, while evidence bundles have their own manifests. The small fixture's selection metadata explains what it covers and its limitations; the fixture cannot serve as an alternative five-reward answer key. The code-root `.gitattributes` prevents line-ending conversion from changing indexed bytes, and the documentation `.gitignore` excludes downloaded release assets. The `test_recurrent_*.py` modules use labeled synthetic inputs to check the versioned protocol, metrics, native export and saved replay.

These folders use Python namespace packages, so run checks/imports with the repository root on Python's import path.

## Portable API

Use the [publication manifest](../../docs/research/studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json) to find the frozen study's release links and checksums, or follow the [integration guide](../../docs/research/dashboard/integration.md#manual-downloads) for manual loading. Create `docs/research/dashboard/downloaded_releases/` at the repository root and extract the downloads there, keeping the bundled top-level folders and manifest IDs unchanged. The example uses `dashboard_recorded_results_v1` as the internal bundle ID. This ID does not specify a GitHub release title, tag or published asset name.

```python
from pathlib import Path
from research_support.dashboard_reference.readers.bundle_paths import BundleIndex

downloads = Path('docs/research/dashboard/downloaded_releases')
bundle = BundleIndex(
    downloads / 'dashboard_recorded_results_v1',
    releases_root=downloads,
)
# Verify bundle-local evidence; world downloads are not required for this check.
bundle.verify_all(include_releases=False)
# artifact_id comes from bundle_manifest.json or replay_bindings.json:
# record = bundle.read_json(artifact_id)
```

The caller supplies the local roots explicitly. Use an artifact ID with `read_json`, or use `artifact_for_source` to resolve a logical producer ID + relative artifact path + optional source hash. Legacy `storage: repository` means that the path is relative to the selected bundle directory, even when the bundle was extracted from a release; it does not require the file to be stored in Git. When worlds are missing, the reader raises an explicit unavailable-asset error. Recorded hashes still describe the provenance of absent model archives, but they do not mean those model bytes have been verified again.

Historical structured exports use `research-results-v1`, and immutable `m4-results-v1` exports are still accepted. The recurrent protocol explicitly uses `research-results-v2` with `recurrent-complete-900-2m-v1`. Direct readers require an explicit `allowed_root`. Use `load_bundle_export` for bundle-aware exports, `load_selected(..., bundle=bundle)` for structured replay from either supported recorder, and `load_recorded_binding(bundle, binding)` for authentic reference replay. The maintained dashboard uses these readers for supported saved inputs. Normalized development records still have their declared limitations. The [Recurrent protocol/export instructions](../../docs/research/dashboard/recurrent_protocol.md) explain how to convert a completed campaign and how its metric fields map to the export.

```javascript
const player = window.GatorRecordedGrid.mount(containerElement, validatedReplayPayload);
// On component replacement/unmount:
player.destroy();
```

Python validates the payload before rendering it, and the Streamlit application handles filters and episode selection. The player's in-memory DOM tests do not establish browser acceptance, so that still requires a separate check.

## Checks and downloads

From repository root:

```powershell
python -B -m unittest discover -s research_support/dashboard_reference/tests -p 'test_*.py'
```

This command always checks the small authentic fixture and synthetic metadata. To check the full numerical results, download the results and set `DASHBOARD_RESULTS_BUNDLE`; those checks run in addition to the fixture checks. Spatial replay needs the measured worlds, while developer/player checks use synthetic examples. Set `DASHBOARD_RELEASES_ROOT` to the common download directory when checking replay with the worlds. See [integration.md](../../docs/research/dashboard/integration.md#offline-validation) for the exact commands. These checks require no RL libraries or environment steps. If a check is skipped because a download is missing, it has not passed.
