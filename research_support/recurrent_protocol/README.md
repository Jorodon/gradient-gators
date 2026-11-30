# Frozen recurrent protocol source reference

This folder provides a small source-verification utility and the recorded software inventory for `recurrent_ppo_frozen_protocol_v1`. The source release preserves the implementation used by the published study. The maintained training entry point is described in [recurrent training](../../docs/research/recurrent_training.md).

## Files

- `source_catalog.json` pins the public source manifest and the original first-party file identities. It records publication transformations without claiming the published bytes are all identical to the executed bytes.
- `recorded_runtime.json` records the observed Python and package versions. It is evidence of the executed environment, not a tested installation lock or an installer.
- `verify_source.py` checks the extracted source asset against the pinned catalog and parses Python syntax without importing scientific modules.
- `tests/test_source_verifier.py` checks rejected corruption, identity changes, path traversal and accidental execution risks using small synthetic files.

## Verify the source download

Download the study's source release asset and verify its archive checksum against the published checksum list. Extract `recurrent_ppo_frozen_protocol_v1_source.zip` to a location of your choice, preserving its top-level folder. From the repository root:

```powershell
$SourceRoot = Read-Host 'Extracted recurrent_ppo_frozen_protocol_v1_source folder'
python -B research_support/recurrent_protocol/verify_source.py --source-root "$SourceRoot"
```

This command reads files and reports JSON. It does not import the trainer, load a checkpoint, step an environment or write into the source asset. Python 3.10 or newer is required for the verifier; scientific code syntax must also be supported by the chosen interpreter. The experiment's recorded Python version is listed separately in `recorded_runtime.json`.

The source archive is an auditable implementation reference. Its scientific module paths are preserved, including `engine.recurrent_complete_episode` and `src.training.geometry_features`. Some archived files have declared path-only publication transformations; placeholders are archival labels and must not be treated as working launch paths. Do not add this archive to the running dashboard's import path or overwrite the application's current source with it.

## Reproduction status

The frozen study completed, and its results and saved replay were verified by the producer. Publication checks verify source identities and saved data, not fresh-machine training reproduction. The maintained runner supplies explicit data/output paths, pinned scientific dependencies and construction-only and bounded smoke modes. It runs one policy at a time; it does not replace the archived campaign controller or its final evaluation/export process.

The [self-reproduction receipt](../../docs/research/studies/recurrent_ppo_frozen_protocol_v1/self_reproduction.json) records the a completed clean-setup smoke run, including fresh dependency installation, 2,000 training interactions, checkpoint reload and four evaluation episodes. The [completion record](../../docs/research/studies/recurrent_ppo_frozen_protocol_v1/completion.md) distinguishes this check from the published campaign and its final evaluation. No full-study retraining is required merely to verify publication integrity.

For saved-results browsing, use the existing dashboard's results/worlds bundles and one-folder loading workflow; neither this source asset nor model weights are required.
