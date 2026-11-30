# Research dashboard

The Streamlit dashboard uses saved research results to show how the policies performed and recorded episodes to show what happened during evaluation. It reads these files, calculates metrics and displays episodes using the readers, metric helpers and grid player in [`research_support/dashboard_reference`](../../../research_support/dashboard_reference/README.md). Since the dashboard works from saved records, opening it does not train a policy, load model weights or step an environment.

After following the [project setup](../../../README.md), run `python -m streamlit run dashboard.py` from the repository root. In **Data**, choose **Download a published study**, select the frozen recurrent study and download its results. Include replay worlds if you want to play the recorded episodes on a map. The [integration guide](integration.md) explains the six tabs, where downloads go, which input formats are supported, and how to export results and check the dashboard.

## Evidence and comparison

The published recurrent study and the historical development cohort use different protocols, so their data stays separate. The [protocol reference](recurrent_protocol.md) explains the 2M recurrent and 1M historical transport contracts, while the [integration guide](integration.md#authentic-reference-cohort) describes the separate four-checkpoint, 500k development example. Repeated evaluation during development does not turn those results into held-out final evidence.

Each result keeps the reward, training seed, evaluation collection, checkpoint and evaluation mode it came from. When a measurement is missing, the dashboard leaves it unavailable. Each training seed represents an independent policy; evaluating repeated scenarios or sampling more actions does not create additional training seeds. Task completion and safety can be compared across rewards, but raw return should only be compared within the same reward formula and scale.

The repository contains code, schemas, metadata examples and a small authentic case/trace fixture. The full result bundles and measured replay worlds are downloaded separately. With only the results, you can still use the numerical views, although spatial replay is unavailable for episodes whose worlds are missing. Synthetic examples are used to check software behavior; they do not fill gaps in measured evidence. The [publication manifest](../studies/recurrent_ppo_frozen_protocol_v1/publication_manifest.json) identifies the frozen study's downloads and checksums.

## Maintenance and history

The [code guide](../../../research_support/dashboard_reference/README.md) explains the reusable interfaces and offline checks. Portable artifact IDs, original source hashes and adapted-file hashes refer to different things and must stay distinct. Existing protocol IDs, collection identities and hash namespaces are kept because the saved evidence depends on them.

The [reference verification record](../../../research_support/dashboard_reference/test_results.md) and [application acceptance receipt](acceptance.json) describe what was checked at their recorded revisions, so they do not certify later changes. Earlier integration planning used commit `e1a13b32c0149376a9cd8f07e044237241a937d1`. The current application and [integration guide](integration.md) describe how that workflow is implemented.

Use lowercase `snake_case` for new stable experiment and bundle IDs, and give them separate display labels. A new scientific design needs explicit protocol support because changing an experiment's name does not change its scientific contract. Keep old release identities intact and give corrected evidence a new version.
