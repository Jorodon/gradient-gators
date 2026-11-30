# Recurrent research protocol and dashboard export

Streamlit reads saved records after they have been validated. The research campaign first produces the evidence, then the offline exporter translates it into the format the dashboard uses, and finally the UI displays it. These are separate stages, so no dashboard action runs a policy or modifies the evidence.

## Supported scientific contracts

| Field | Historical common PPO | Recurrent complete-episode PPO |
|---|---|---|
| Protocol | `m4-common-ppo-v1` | `recurrent-complete-900-2m-v1` |
| Wire format | `research-results-v1` or `m4-results-v1` | `research-results-v2` |
| TRAIN collection | 300 | 900 |
| Final endpoint | 1M | 2M consumed interactions |
| Nominal learning checkpoints | 0,250k,500k,750k,1M | 0,100k,250k,500k,1M,1.5M,2M |
| Learning/final scenarios per panel | 100/200 | 100/200 |

The recurrent common method uses normalized geometry observations, recurrent PPO, entropy 0.01, gamma 0.99, GAE lambda 0.95, learning rate 0.0003, ten epochs, batch target 125, clip 0.2 and reward scale 0.01. It collects at least 1,000 transitions and then finishes the current episode before updating, with a collector capacity of 1,399. If the exact 2M cap leaves an incomplete final episode prefix, that prefix is excluded from optimization and reported. The five original reward definitions remain unchanged.

The five rewards use five independent training seeds, paired across rewards. The approved seed slots are part of the scientific protocol, while selectors get the identities to display from the records instead of hardcoding names. New experiments can declare other study/release identities, but if the scientific design changes, it needs a supported protocol definition. Changing the identities cannot be used to bypass validation.

The complete recurrent inventory contains 25 final policies and 175 saved checkpoint-model identities. Across 175 learning panels, 25 TRAIN panels and 125 final panels, there are 65,000 unique evaluation cases. Repeated recovery work and selected replay-verification attempts are counted separately. Although a complete inventory shows that the required records are present, it does not by itself establish statistical correctness, experiment quality or task success.

## Export a completed campaign

The exporter reads the native completed report along with its matrix/contract hashes, collection manifests, case index, selected trace list and passed replay receipt. It refuses a controller that is still running or incomplete, and it never imports an RL library. Choose a new output directory outside the source campaign because the exporter will not overwrite an existing output. If an export fails, it leaves a labeled partial directory that cannot appear as a completed bundle.

From the repository root, after the campaign completes:

```powershell
$CampaignRoot = Read-Host 'Completed campaign directory'
$ExportRoot = Read-Host 'New export directory outside the campaign'
python -B -m research_support.dashboard_reference.readers.recurrent_export --source "$CampaignRoot" --output "$ExportRoot" --study-id recurrent_ppo_complete_episode_experiment --include-replay
```

The example study ID is a label; the importer does not require that exact ID. Omit `--include-replay` if you only need numerical results. The tool creates a results bundle and, when requested, a separate bundle containing the selected worlds. It does not package model weights or the entire training directory. Collection manifests only contain metadata listing the expected scenarios, so they cannot be used as playable world files. Each bundle has a release manifest and file hashes.

After reviewing the two bundle folders, upload them as separate release assets without committing their full contents. Consumers extract the assets under `docs/research/dashboard/downloaded_releases/` and keep their top-level folder names intact. The publication supplies the actual release names/tags, so no fixed GitHub release name is required. If worlds are missing, the affected replays are unavailable, although numerical results still work.

The exporter checks structural coverage, configuration identity and the joins for selected replays. It uses the producer's scientific statistics; it does not independently recompute 65,000 raw episodes or reverify model archives that are absent. Keep the original run and its validation receipts so these checks can be audited.

The report and native case recorder use different canonical Unicode encodings when calculating job hashes. Because of this, the export keeps `producer_report_job_sha256` and the native `source_job_sha256` separate. They identify the same source job under different documented hash domains, and one must not be substituted for the other.

## Integration API and metric fields

Use `BundleIndex(bundle_directory, releases_root=download_directory)`, then `load_bundle_export(bundle, 'research_results')`. Standard records provide nominal `checkpoint`, `actual_training_steps` and `optimized_training_steps`. The `results.inventory` object records both the required and observed coverage. If data is unavailable, leave it unavailable instead of reporting zero or a robustness pass.

The exporter preserves native scientific values in named fields:

| Export field | Meaning |
|---|---|
| `learning` |175 per-checkpoint evaluation panels with nominal and actual coordinates |
| `producer_learning_metrics` |25 complete producer curves, `normalized_aulc`, `time_to_sustained_80`, `threshold_status`, `censoring_steps` |
| `comparisons` |Four prespecified shaped-minus-sparse combined-OOD contrasts; native `ci95_nominal`, `p_two_sided`, `p_holm` and paired-seed differences |
| `producer_robustness_models` / `producer_robustness_rewards` |Exported per-model checks and reward-family qualification |
| Outcome `source_metrics` |Original HP damage, source damage, action fractions, raw return and conditional route statistics with their original names |
| `provenance` / `compute_accounting` |Producer hashes, evidence scope, logical interaction and unique-case totals |

The reader keeps these values under `results.extensions` and per-record `metadata.exported`. An average illegal-move count cannot be treated as an integer pooled total, and raw return cannot be used as a common scale for ranking different reward formulas.

Recurrent AULC is calculated from the trapezoidal success area against actual consumed checkpoint steps, divided by 2M. Sustained 80% requires two adjacent positive scheduled checkpoints, and the actual coordinate of the second point is when the threshold is attained. When observations are missing, the curve is incomplete. When every observation is present but the curve never qualifies, it is right-censored at 2M. The pure metric helper calls these fields `time_to_80_successes` and `censoring_timestep`, which correspond to the producer names above. Do not recompute either representation in browser code.

Final ID and hazard/obstacle/pursuit/combined OOD each have 200 scenarios per model. The original broad-robustness thresholds and four-test Holm family remain unchanged. The five seeds are the independent training replicates; running hundreds of repeated episodes does not add independent training replicates. A policy can perform poorly and still provide valid evidence.

## Saved replay and acceptance

Use `load_selected(study, selected_index, bundle=bundle)`. Each recurrent selection links the exact case, trace, world, collection, job digest, checkpoint hash, evaluation seed and condition. The loader first checks the original content seals and stored event/summary totals, then returns frames through the same grid-player interface. It does not simulate missing states or reevaluate a model.

Matched selections use two outcome-independent hash-selected scenarios per condition, primary slot 0 and all five rewards. Representative selections are kept separate. Read the producer selection list rather than using the historical 1M reference selection file as a 2M trace index.

Synthetic checks cover protocol separation, checkpoint overshoot, missing/censored curves, complete-vs-partial inventories, export relocation, source immutability and saved replay joins. The existing historical tests still apply. For each new release or application revision, reconcile the real release and perform a Streamlit browser smoke check. The existing [application acceptance](acceptance.json) and [study validation](../studies/recurrent_ppo_frozen_protocol_v1/validation.json) describe the checks performed at their recorded revisions. Passing synthetic tests does not supply primary research results.
