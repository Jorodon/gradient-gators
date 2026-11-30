# Completed benchmark and reproducibility handoff

The frozen study completed all 25 policies across five rewards and five matched training seeds. Each policy consumed 2,000,000 training interactions, so the primary campaign used 50,000,000 interactions in total. This record reconciles the completed execution for #114 and the self-reproduction evidence for #115 as of 11/30/26. Scientific findings remain in [conclusions.json](conclusions.json).

## Method and comparison

The original issue descriptions specified standard PPO, 300 TRAIN maps and a 250k budget with 25k checkpoints. The completed study used recurrent PPO, 900 TRAIN maps and the seven checkpoints defined in the [frozen configuration](../../../../configs/recurrent_protocol.json). These are different protocol versions; earlier experiments keep their original budgets and identities. All five rewards in this campaign used the same recurrent configuration and consumed budget.

The [training guide](../../recurrent_training.md) explains the architecture, collector, commands and output files. The [reward manifest](../../../../configs/reward_calibration/frozen_reward_manifest.json) supplies the coefficients, while the [calculators](../../../../src/rewards/reward_calculators.py) score an immutable [TransitionContext](../../../../src/rewards/transition_context.py). Reward choice changes the score assigned to a transition, not the environment mechanics. The shared [environment](../../../../src/environment/gator_env.py) and [enemy movement](../../../../src/environment/enemy.py) remain the implementation references.

## Completed accounting

| Measurement | Completed result |
| --- | ---: |
| Policies / saved checkpoints | 25 / 175 |
| Consumed / optimized training interactions | 50,000,000 / 49,997,436 |
| Unfinished final prefixes excluded from optimization | 2,564 |
| Learning-validation evaluations: 25 × 7 × 100 | 17,500 |
| TRAIN endpoint evaluations: 25 × 900 | 22,500 |
| Final evaluations: 25 × 5 conditions × 200 | 25,000 |
| Unique evaluation cases | 65,000 |

The excluded prefixes were still counted against the budget because the agent had consumed those interactions. Each matched seed slot had the same initial policy weights and scenario order across rewards. All 900 TRAIN scenarios had positive exposure for every policy, and each policy's exposure totals reconciled to 2M steps. The audit checked all 175 checkpoint hashes and the saved receipts showing that learning evaluation did not update the policy or optimizer.

Final evaluation began after the inventory check established 25 completed models and 40,000 learning/TRAIN cases. Model success was not an eligibility condition. The [evaluation and metric reference](../../dashboard/recurrent_protocol.md) explains the separate learning/final collections, AULC, paired-seed comparisons, robustness qualification and replay selection. Repeated scenarios are evaluations of a policy, not additional independent training seeds.

## Measured runtime and resources

| Measurement | Observed value and scope |
| --- | --- |
| Training interval per policy | 4.22–4.56 hours; 121.72–131.55 consumed interactions/second |
| Sum of training intervals | 109.70 worker-hours; concurrent workers overlap |
| Learning/TRAIN evaluation and cleanup | 354.31–492.04 seconds per policy for 1,600 cases |
| Final evaluation worker | 194.50–257.48 seconds per policy for 1,000 cases |
| Controller start to completion | 59.49 elapsed hours, including gaps and replay checks |
| Saved checkpoint files | 303,634,476 bytes, approximately 289.57 MiB |
| Six published archives | 610,284,477 bytes, approximately 582.01 MiB |

[benchmark.json](benchmark.json) records all 25 policy measurements and the calculation rules. Training time is the difference between the recorded start and completion timestamps; it includes initialization and checkpoint writes. Subtracting that interval from the learning worker's time gives evaluation plus cleanup, so it is not a separately measured checkpoint-only evaluation speed. The controller ran from 11/15/26 at 14:16:48 UTC to 11/18/26 at 01:46:07 UTC. That elapsed interval comes from a retained controller record.

The host used an Intel i9-10850K with 20 logical processors and approximately 32 GiB of visible RAM. A 11/16/26 snapshot recorded training-process lifetime peak working sets of 514,371,584 and 522,141,696 bytes. These observations do not establish campaign-wide peak memory or the peak combined use of both workers. Saved artifact sizes also do not establish maximum working disk space.

The accepted primary execution recorded no failed jobs or repeated primary training/evaluation work. An earlier preflight failed an exact floating-point return comparison; after its audit tolerance was corrected, four additional TRAIN evaluations completed the check without more training. Preflight used 17,958 training interactions and ten evaluation episodes in total, separate from the primary budget. The retained timeout/gamma check passed seven scripted collector transitions without optimizer updates; its source identity was checked against the archived collector. Another 100 selected replay checks are separate from the 65,000 unique scientific cases. Existing evidence is retained after a failure; the maintained single-policy runner requires a new output directory and does not silently restart or promise exact checkpoint continuation.

## Evidence and handoff

Use the [publication manifest](publication_manifest.json) for the exact release links, archive checksums, original source seal and published report identity. The evidence archive contains each policy's `training_started.json`, `training_complete.json`, `learning_result.json` and `final_result.json` under `results/{job_id}/`. These reproduce the benchmark's per-policy timing and accounting. Controller timing and the memory snapshot are separately identified retained producer records. The original run also retains detailed exposure and inventory-barrier records.

The [publication validation](validation.json) and [dashboard acceptance](../../dashboard/acceptance.json) describe checks performed at their recorded revisions. They remain historical receipts rather than being rewritten as new verification. Current setup instructions are in the training guide; [source verification](../../../../research_support/recurrent_protocol/README.md) explains the archived implementation and its limits. Streamlit continues to use the existing one-folder release loader.

The frozen study has no remaining primary training or evaluation work. Independent reproduction and formal faculty acceptance are not established by these execution records. Future protocol improvements should have separate study identities so they do not replace the frozen results or turn final ID/OOD reporting into development selection.
