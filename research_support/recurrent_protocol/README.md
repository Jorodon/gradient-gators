# Frozen recurrent protocol source reference

This folder contains a small utility for checking the source files and a record of the software used for `recurrent_ppo_frozen_protocol_v1`. The source release keeps the implementation that was used for the published study. To use the maintained training entry point, follow the [recurrent training](../../docs/research/recurrent_training.md) guide.

## Files

- `source_catalog.json` pins the public source manifest and the original first-party file identities. Some files were transformed for publication, so it records those changes rather than claiming that every published file has the same bytes as the file that was executed.
- `recorded_runtime.json` records the Python and package versions observed in the environment that ran the study. These versions show what was used, but the file is not a tested installation lock or an installer.
- `verify_source.py` checks the extracted source asset against the pinned catalog. It also parses the Python syntax without importing scientific modules.
- `tests/test_source_verifier.py` uses small synthetic files to check that corruption, identity changes and path traversal are rejected, and that scientific modules are not accidentally executed.

## Verify the source download

Download the study's source release asset and check its archive checksum against the published checksum list. Then extract `recurrent_ppo_frozen_protocol_v1_source.zip` to a location of your choice and keep its top-level folder. Run the following command from the repository root:

```powershell
$SourceRoot = Read-Host 'Extracted recurrent_ppo_frozen_protocol_v1_source folder'
python -B research_support/recurrent_protocol/verify_source.py --source-root "$SourceRoot"
```

This command reads the files and reports the results as JSON. It does not import the trainer, load a checkpoint, step an environment or write into the source asset. Use Python 3.10 or newer for the verifier, and make sure that the interpreter also supports the syntax in the scientific code. The Python version recorded for the experiment is listed separately in `recorded_runtime.json`.

The source archive allows you to inspect the implementation used for the study. It keeps the scientific module paths, including `engine.recurrent_complete_episode` and `src.training.geometry_features`. Some archived files have declared changes for publication, but those changes affect only paths. Placeholders in the archive are labels and are not working launch paths. Do not add the archive to the running dashboard's import path or use it to overwrite the application's current source.

## Reproduction status

The frozen study is complete, and the producer verified its results and saved replay. The publication checks verify the source identities and saved data, but they do not establish that training was reproduced on a fresh machine. The maintained runner uses explicit data/output paths and pinned scientific dependencies, and it offers construction-only and bounded smoke modes. It runs one policy at a time, so it does not replace the archived campaign controller or the controller's final evaluation/export process.

The [self-reproduction receipt](../../docs/research/studies/recurrent_ppo_frozen_protocol_v1/self_reproduction.json) records a completed smoke run from a clean setup. This included a fresh dependency installation, 2,000 training interactions, checkpoint reload and four evaluation episodes. The [completion record](../../docs/research/studies/recurrent_ppo_frozen_protocol_v1/completion.md) explains how this check differs from the published campaign and its final evaluation. You do not need to retrain the full study just to verify the integrity of the publication.

To browse the saved results, use the existing dashboard's results/worlds bundles and one-folder loading workflow. You do not need the source asset or model weights for this.
