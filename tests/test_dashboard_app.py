"""Tests for dashboard data preparation and filtering."""

from pathlib import Path
import json
import re
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.evaluation.dashboard_data import load_dashboard_artifacts

from src.evaluation.dashboard_app import (
    DEMO_COLUMNS,
    _selection_key,
    build_sample_data,
    filter_episode_data,
)


def run_saved_dashboard(root: str) -> AppTest:
    """Runs integrated dashboard against a saved results directory."""
    dashboard_path = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(dashboard_path, default_timeout=20)
    app.run()
    app.radio[0].set_value("SAVED RESULTS").run()
    return set_root(app, root)


def set_tab(app: AppTest, label: str) -> AppTest:
    '''
    Selects a lazy dashboard tab using its Streamlit state.
    '''
    app.session_state["dashboard_tab"] = label
    return app.run()


def set_root(app: AppTest, root: str) -> AppTest:
    '''
    Changes the saved directory in Data and returns to the active view.
    '''
    previous = app.session_state["dashboard_tab"]
    set_tab(app, "Data")
    next(item for item in app.text_input if item.label == "Results/release directory").set_value(root).run()
    return set_tab(app, previous)


def refresh_saved_data(app: AppTest) -> AppTest:
    '''
    Refreshes saved files in Data without changing the selected view.
    '''
    previous = app.session_state["dashboard_tab"]
    set_tab(app, "Data")
    next(item for item in app.button if item.label == "Refresh saved data").click().run()
    return set_tab(app, previous)


def widget_values(app: AppTest, label: str) -> list[object]:
    """Returns current vals for a labelled multiselect control."""
    return next(item.value for item in app.multiselect if item.label == label)


def require_saved_bundle(path: str) -> str:
    """Skips release-backed UI checks when optional assets are unavailable."""
    if not Path(path).exists():
        pytest.skip(f"Saved dashboard bundle not downloaded: {path}")
    return path


def _write_development_bundle(root: Path, study_id: str, seed: int, checkpoints: list[int], count: int) -> Path:
    '''
    Writes invented development records with overlapping local IDs for source-switch checks.
    '''
    directory = root / study_id
    directory.mkdir(parents=True)
    records = []
    for index, checkpoint in enumerate(checkpoints):
        records.append(dict(
            id=f"shared-{index}", condition="sparse", split="DEV", seed=seed,
            checkpoint=checkpoint, episodes=count, successes=index, deaths=0,
            timeouts=count-index, mean_damage=0, mean_length=4,
            evaluation_mode="deterministic", orientation="original",
            source="invented.json", evidence="Synthetic compatibility fixture; not scientific evidence.",
            data_status="complete", training_budget=checkpoints[-1],
        ))
    study = dict(
        id=study_id, title=f"Synthetic compatibility: {study_id}", fixture=True,
        protocol="development fixture", status="completed", sources=["invented.json"],
        caveats=["Synthetic compatibility fixture; no policy or environment was executed."],
        metadata=dict(training_budget=checkpoints[-1], checkpoint_grid=checkpoints), records=records,
    )
    (directory / "normalized_studies.json").write_text(
        json.dumps(dict(schema_version=1, studies=[study])), encoding="utf-8",
    )
    return directory


def test_sample_data_has_expected_demo_columns():
    """Verify that the dashboard is populated by representative mock data."""
    data = build_sample_data(episodes_per_group=2)

    assert list(data.columns) == list(DEMO_COLUMNS)
    assert len(data) == 20
    assert set(data["reward_type"]) == {"sparse", "efficiency", "safety", "balanced", "progress"}
    assert data["success"].equals(data["end_reason"].eq("goal"))
    assert data["truncated"].equals(data["end_reason"].eq("timestep_limit"))


def test_dashboard_filters_reward_and_distribution():
    """Verify that dashboard selections narrow the episode data."""
    data = build_sample_data(episodes_per_group=3)

    filtered = filter_episode_data(
        data,
        reward_types=["balanced"],
        distribution=["OOD"],
        episode_range=(2, 3),
    )

    assert set(filtered["reward_type"]) == {"balanced"}
    assert set(filtered["distribution"]) == {"OOD"}
    assert set(filtered["episode"]) == {2, 3}
    assert len(filtered) == 2


def test_dashboard_filters_shared_saved_result_dimensions():
    """Keeps study, phase, mode, seed, + checkpoint filters consistent."""
    data = pd.DataFrame(
        [
            {
                "study_id": "study-a",
                "configuration_id": "config-a",
                "reward_type": "balanced",
                "distribution": "ID",
                "dataset_role": "DEV",
                "evaluation_mode": "deterministic",
                "model_seed": 11,
                "model_seed_slot": 0,
                "checkpoint_timestep": 100,
            },
            {
                "study_id": "study-b",
                "configuration_id": "config-b",
                "reward_type": "balanced",
                "distribution": "OOD",
                "dataset_role": "FINAL_OOD",
                "evaluation_mode": "stochastic",
                "model_seed": 22,
                "model_seed_slot": 1,
                "checkpoint_timestep": 200,
            },
        ]
    )

    filtered = filter_episode_data(
        data,
        study_ids=["study-a"],
        configuration_ids=["config-a"],
        model_seeds=[11],
        dataset_roles=["DEV"],
        evaluation_modes=["deterministic"],
        checkpoint_timestep=100,
    )

    assert len(filtered) == 1
    assert filtered.iloc[0]["study_id"] == "study-a"
    native = data.rename(columns={"model_seed": "training_seed"})
    assert filter_episode_data(native, model_seeds=[22])["training_seed"].tolist() == [22]


def test_selection_key_changes_when_source_or_options_change():
    """Resets dependent Streamlit selections for changed sources or options."""
    original = _selection_key("replay", "source-a", ["episode-1"])

    assert original != _selection_key("replay", "source-b", ["episode-1"])
    assert original != _selection_key("replay", "source-a", ["episode-2"])


def test_saved_dashboard_labels_and_endpoint_controls_match_recorded_bundle():
    """Exercises integrated saved data labels & endpoint filter controls."""
    app = run_saved_dashboard(
        require_saved_bundle(
            "docs/research/dashboard/downloaded_releases/dashboard_recorded_results_v1"
        )
    )

    assert not app.exception
    assert widget_values(app, "Study") == ["entropy_0_01_experiment"]
    assert next(item.value for item in app.selectbox if item.label == "Evaluation set") == ("DEV", "DEV")
    assert widget_values(app, "Training seed") == [85235071]
    assert next(item for item in app.selectbox if item.label == "Endpoint checkpoint").value == 500000
    assert "origin: recorded" in next(item.value for item in app.caption if item.value.startswith("Data source:"))
    assert "availability: complete" in next(item.value for item in app.caption if item.value.startswith("Data source:"))
    assert "publication: not_published" in next(item.value for item in app.caption if item.value.startswith("Data source:"))
    assert len(app.get("vega_lite_chart")) == 2
    assert next(item.value for item in app.metric if item.label == "Average return") == "Per reward"
    next(item for item in app.multiselect if item.label == "Reward type").set_value(["sparse"]).run()
    assert not app.exception
    assert next(item.value for item in app.metric if item.label == "Average return") == "39.00"


def test_learning_history_keeps_validation_separate_from_final_results():
    '''
    Keeps learning checkpoints separate from final evaluation conditions.
    '''
    app = run_saved_dashboard("research_support/dashboard_reference/examples")
    set_tab(app, "Learning")

    assert not app.exception
    assert next(item.value for item in app.selectbox if item.label == "Evaluation set")[0] == "LEARNING_VALIDATION"
    assert not any(item.label == "Success rate" for item in app.metric)
    assert not any(item.label == "Endpoint checkpoint" for item in app.selectbox)
    assert any(
        "Learning history uses all available checkpoints." in item.value
        for item in app.caption
    )


def test_saved_dashboard_switching_bundle_resets_available_selector_values():
    """Refreshes second bundle w/o retaining the first bundle's choices."""
    app = run_saved_dashboard(
        require_saved_bundle(
            "docs/research/dashboard/downloaded_releases/dashboard_recorded_results_v1"
        )
    )
    original_checkpoint_options = tuple(next(item for item in app.selectbox if item.label == "Endpoint checkpoint").options)

    set_root(app, "research_support/dashboard_reference/examples")

    assert not app.exception
    assert widget_values(app, "Study") == ["synthetic_interaction_fixture"]
    assert widget_values(app, "Training seed") == [189707373, 845630960]
    endpoint = next(item for item in app.selectbox if item.label == "Endpoint checkpoint")
    assert tuple(endpoint.options) != original_checkpoint_options
    assert endpoint.value == 1000000
    assert "origin: synthetic" in next(item.value for item in app.caption if item.value.startswith("Data source:"))


def test_frozen_release_defaults_to_a_compatible_endpoint_when_available():
    """Loads frozen cohort w/o selecting an empty checkpoint scope."""
    root = Path(
        "docs/research/dashboard/downloaded_releases/"
        "recurrent_ppo_frozen_protocol_v1_results"
    )
    if not root.exists():
        pytest.skip("Published recurrent results bundle not downloaded")

    app = run_saved_dashboard(str(root))

    assert not app.exception
    endpoint = next(
        item for item in app.selectbox if item.label == "Endpoint checkpoint"
    )
    assert endpoint.value == 2000000
    assert any(metric.label == "Episodes" for metric in app.metric)
    assert not any(item.label == "Trajectory" for item in app.selectbox)
    source_caption = next(
        item.value for item in app.caption if item.value.startswith("Data source:")
    )
    assert "origin: measured" in source_caption
    assert "publication: published" in source_caption

def test_recorded_learning_points_preserves_gaps_and_incomplete_data():
    from src.evaluation.dashboard_app import recorded_learning_points

    def checkpoint(nominal, actual, completed=100, role="LEARNING_VALIDATION"):
        return {
            "role": role,
            "checkpoint_step": nominal,
            "actual_training_steps": actual,
            "optimized_training_steps": nominal,
            "n_expected": 100,
            "n_completed": completed,
            "success_count": 50,
            "source_metrics": {
                "model_id": "model-a",
                "reward": "sparse",
                "seed": 123,
            },
        }

    results = {
        "learning": [
            checkpoint(0, 0),
            checkpoint(100000, 100587, completed=90),
            checkpoint(500000, 500631),
            checkpoint(2000000, 2000000, role="FINAL_ID"),
        ]
    }

    points = recorded_learning_points(results)

    assert points["nominal_steps"].tolist() == [0, 100000, 500000]
    assert points["actual_steps"].tolist() == [0, 100587, 500631]
    assert points["complete"].tolist() == [True, False, True]
    assert 250000 not in points["nominal_steps"].tolist()

def test_learning_comparison_preserves_gaps_shared_axis_and_policy_identity():
    from src.evaluation.dashboard_app import _learning_comparison, recorded_learning_points

    records = []
    for model, steps in {"complete": [0, 100, 200], "missing": [0, 200],
                         "incomplete": [0, 100, 200], "ambiguous": [0, 200]}.items():
        for step in steps:
            completed = 5 if model == "incomplete" and step == 100 else 10
            records.append(dict(
                model_id=f"{model}__t{step}", reward_type="sparse", model_seed=7,
                dataset_role="LEARNING_VALIDATION", record_type="aggregate",
                evaluation_mode="stochastic" if model == "ambiguous" and step == 200 else "deterministic",
                checkpoint_timestep=step, consumed_training_steps=None if model == "missing" else step,
                episode_count=completed, n_expected=10, success_count=step // 100,
                training_budget=200, checkpoint_grid=[0, 100, 200],
                reported_metrics={"source_metrics": {"model_id": model}},
            ))
    points = recorded_learning_points({}, pd.DataFrame(records))
    assert points.groupby("model_id").size().to_dict() == {
        "ambiguous": 2, "complete": 3, "incomplete": 3, "missing": 2,
    }
    assert points.loc[points["model_id"] != "ambiguous"].groupby("model_id")["policy_identity"].nunique().eq(1).all()
    comparison = _learning_comparison(points, {}, sorted(points["model_id"].unique()), points)
    observed = comparison["points"]
    assert comparison["coordinate"] == "nominal_steps"
    assert set(comparison["excluded"]) == {"ambiguous"}
    assert observed.groupby("model_id")["nominal_steps"].apply(list).to_dict() == {
        "complete": [0, 100, 200], "incomplete": [0, 200], "missing": [0, 200],
    }
    assert observed.groupby("model_id")["connect"].all().to_dict() == {
        "complete": True, "incomplete": False, "missing": False,
    }
    complete = _learning_comparison(points, {}, ["complete"], points)
    assert complete["coordinate"] == "actual_steps"
    duplicate = pd.concat([points, points.loc[(points["model_id"] == "complete") & (points["nominal_steps"] == 100)]])
    rejected = _learning_comparison(duplicate, {}, ["complete", "missing"], points)
    assert set(rejected["excluded"]) == {"complete"}
    assert set(rejected["points"]["model_id"]) == {"missing"}


def test_learning_comparison_chart_export_and_colors_follow_selected_models(tmp_path, monkeypatch):
    from colorsys import rgb_to_hls
    from src.evaluation import dashboard_app

    root = _write_development_bundle(tmp_path, "comparison", 71, [0, 100, 200], 10)
    path = root / "normalized_studies.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    original_rows = payload["studies"][0]["records"]
    payload["studies"][0]["records"] = [
        dict(row, id=f"{seed}-{row['id']}", seed=seed, condition=reward)
        for reward, seed in (("sparse", 71), ("sparse", 72), ("safety", 73))
        for row in original_rows
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    exports = []
    original_export = dashboard_app.build_export

    def capture(*args, **kwargs):
        result = original_export(*args, **kwargs)
        exports.append(result)
        return result

    monkeypatch.setattr(dashboard_app, "build_export", capture)
    app = run_saved_dashboard(str(root))
    set_tab(app, "Learning")
    assert not app.exception
    assert json.loads(app.get("vega_lite_chart")[0].proto.spec)["encoding"]["color"]["legend"] is None
    initial = exports[-1]["displayed_views"]["learning"]["comparison"]
    colors = initial["colors"]
    models = sorted(initial["labels"])
    selector = next(item for item in app.multiselect if item.label == "Models to compare")
    assert set(selector.options) == {"Sparse · seed 71", "Sparse · seed 72", "Safety · seed 73"}
    selector.set_value(models).run()
    assert not app.exception
    learning = exports[-1]["displayed_views"]["learning"]
    comparison = learning["comparison"]
    assert learning["scope"] == "selected_learning_models"
    assert comparison["model_ids"] == models
    assert {row["model_id"] for row in comparison["points"]["rows"]} == set(models)
    assert len(comparison["points"]["rows"]) == 9
    assert {row["model_id"] for row in learning["points"]["rows"]} == {learning["metrics_model_id"]}
    assert learning["metrics_model_id"] in models
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    assert spec["encoding"]["x"]["field"] == comparison["coordinate"]
    encoding = spec["encoding"]["color"]
    assert encoding["legend"] is not None
    assert dict(zip(encoding["scale"]["domain"], encoding["scale"]["range"])) == {
        comparison["labels"][model]: colors[model] for model in models
    }
    sparse = [model for model in models if comparison["labels"][model].startswith("Sparse")]
    assert colors[sparse[0]] != colors[sparse[1]]
    hues = [rgb_to_hls(*(int(colors[model][start:start+2], 16) / 255 for start in (1, 3, 5)))[0] for model in sparse]
    assert abs(hues[0] - hues[1]) < .01
    next(item for item in app.multiselect if item.label == "Models to compare").set_value(list(reversed(sparse))).run()
    assert exports[-1]["displayed_views"]["learning"]["comparison"]["colors"] == colors
    next(item for item in app.selectbox if item.label == "Learning model").set_value(sparse[-1]).run()
    assert exports[-1]["displayed_views"]["learning"]["metrics_model_id"] == sparse[-1]
    next(item for item in app.multiselect if item.label == "Reward type").set_value(["sparse"]).run()
    assert exports[-1]["displayed_views"]["learning"]["comparison"]["colors"] == colors
    next(item for item in app.multiselect if item.label == "Models to compare").set_value([]).run()
    assert not app.exception
    assert not app.get("vega_lite_chart")
    assert any("Select at least one model" in item.value for item in app.info)


def test_frozen_release_learning_history_shows_curves_and_metrics():
    root = Path("docs/research/dashboard/downloaded_releases/recurrent_ppo_frozen_protocol_v1_results")
    if not root.exists():
        pytest.skip("Published recurrent results bundle not downloaded")

    app = run_saved_dashboard(str(root))
    set_tab(app, "Learning")

    assert not app.exception
    assert any(item.label == "Models to compare" for item in app.multiselect)
    assert any(item.label == "Learning model" for item in app.selectbox)
    assert any(metric.label == "Normalized AULC" for metric in app.metric)
    assert next(metric.value for metric in app.metric if metric.label == "Sustained 80%") == "Not observed"
    assert any("two consecutive scheduled checkpoints" in item.value for item in app.caption)
    assert any("right-censored" in item.value and "2,000,000" in item.value for item in app.caption)
    assert not any(item.label == "Endpoint checkpoint" for item in app.selectbox)

def test_all_recurrent_learning_curves_match_release():
    from src.evaluation.dashboard_app import _learning_comparison, recorded_learning_points

    root = Path(
        "docs/research/dashboard/downloaded_releases/"
        "recurrent_ppo_frozen_protocol_v1_results"
    )
    if not root.exists():
        pytest.skip("Recurrent release not downloaded")

    artifacts = load_dashboard_artifacts(root)
    results = artifacts.scientific_results
    points = recorded_learning_points(results)

    assert len(points) == 175
    assert points["model_id"].nunique() == 25
    records = artifacts.episodes.loc[artifacts.episodes["dataset_role"] == "LEARNING_VALIDATION"]
    recorded = recorded_learning_points(results, records)
    assert len(recorded) == 175
    assert recorded.groupby("model_id")["policy_identity"].nunique().eq(1).all()
    comparison = _learning_comparison(recorded, results, sorted(recorded["model_id"].unique()), recorded)
    assert comparison["excluded"] == {}
    assert len(comparison["points"]) == 175
    assert comparison["points"]["connect"].all()

    for source in results["learning"]:
        if source["role"] != "LEARNING_VALIDATION":
            continue

        matching = points[
            (points["model_id"] == source["source_metrics"]["model_id"])
            & (points["nominal_steps"] == source["checkpoint_step"])
        ]

        assert len(matching) == 1
        row = matching.iloc[0]
        assert row["actual_steps"] == source["actual_training_steps"]
        assert row["optimized_steps"] == source["optimized_training_steps"]
        assert row["success_rate"] == (
            source["success_count"] / source["n_completed"]
        )

# Ensures evidence downloads use the displayed selection without fixture conclusions
def test_evidence_downloads_follow_the_displayed_selection(monkeypatch):
    from src.evaluation import dashboard_app

    captured = []
    original = dashboard_app.build_export

    def capture(*args, **kwargs):
        payload = original(*args, **kwargs)
        captured.append(payload)
        return payload

    monkeypatch.setattr(dashboard_app, "build_export", capture)
    app = run_saved_dashboard("research_support/dashboard_reference/examples")
    assert not app.exception
    seed_filter = next(item for item in app.multiselect if item.label == "Training seed")
    assert seed_filter.options == ["Slot 0 · Seed 189707373", "Slot 1 · Seed 845630960"]
    assert not any(item.label in ("Model seed", "Model seed slot") for item in app.multiselect)
    seed_filter.set_value([845630960]).run()
    assert not app.exception
    assert captured[-1]["filters"]["model_seeds"] == [845630960]
    assert {(row["model_seed_slot"], row["model_seed"]) for row in captured[-1]["table"]["rows"]} == {(1, 845630960)}
    seed_filter.set_value([]).run()
    assert {row["model_seed_slot"] for row in captured[-1]["table"]["rows"]} == {0, 1}
    original_rows = len(captured[-1]["table"]["rows"])
    reward_filter = next(item for item in app.multiselect if item.label == "Reward type")
    reward_filter.set_value([reward_filter.options[0]]).run()
    assert not app.exception
    payload = captured[-1]
    table = next(item.value for item in app.dataframe if list(item.value.columns) == payload["table"]["columns"])
    assert len(payload["table"]["rows"]) < original_rows
    pd.testing.assert_frame_equal(
        pd.DataFrame(payload["table"]["rows"], columns=payload["table"]["columns"]),
        table.reset_index(drop=True), check_dtype=False,
    )
    assert payload["filters"]["reward_types"] == reward_filter.value
    assert payload["conclusions"]["status"] != "available"
    assert len(app.get("download_button")) == 2
    set_tab(app, "Findings")
    assert any("No approved conclusions" in item.value for item in app.info)


# Replay choices must belong to one displayed panel, including unavailable choices
def test_replay_options_require_one_matching_recurrent_row():
    '''
    Rejects identities assembled from different displayed model rows.
    '''
    from src.evaluation.dashboard_app import _replay_options

    rows = pd.DataFrame([
        dict(record_id="model-a:FINAL_ID", checkpoint_timestep=100, model_seed=11),
        dict(record_id="model-b:FINAL_OOD_HAZARD", checkpoint_timestep=200, model_seed=22),
    ])
    selected = dict(model_id="model-a", role="FINAL_ID", checkpoint=100, seed=11)
    bindings = [
        dict(available=False, selection=selected),
        dict(selection={**selected, "role": "FINAL_OOD_HAZARD"}),
        dict(selection={**selected, "checkpoint": 200, "seed": 22}),
        dict(selection={**selected, "seed": 22}),
        dict(selection=dict(model_id="model-b", role="FINAL_OOD_HAZARD", checkpoint=200, seed=22)),
    ]

    assert _replay_options(bindings, rows) == [0, 4]


def test_replay_options_keep_historical_and_supplemental_scopes_separate():
    '''
    Matches historical panels without treating evaluation seeds as model seeds.
    '''
    from src.evaluation.dashboard_app import _replay_options

    rows = pd.DataFrame([
        dict(study_id="study-a", reward_type="sparse", dataset_role="DEV", checkpoint_timestep=100, model_seed=11, checkpoint_sha256="a" * 64),
        dict(study_id="study-b", reward_type="balanced", dataset_role="TRAIN", checkpoint_timestep=200, model_seed=22, checkpoint_sha256="b" * 64),
    ])
    selected = dict(experiment_id="study-a", condition_id="sparse", role="DEV", checkpoint_step=100, evaluation_seed=999, checkpoint_sha256="a" * 64)
    bindings = [
        dict(selection=selected),
        dict(selection={**selected, "condition_id": "balanced", "role": "TRAIN", "checkpoint_step": 200}),
        dict(selection=dict(experiment_id="study-b", condition_id="balanced", role="TRAIN", checkpoint_step=200, checkpoint_sha256="b" * 64)),
        dict(selection=dict(experiment_id="other-study", condition_id="wait_example", evidence_scope="supplemental_wait")),
        dict(selection={**selected, "checkpoint_sha256": "c" * 64}),
    ]

    assert _replay_options(bindings, rows) == [0, 2]
    assert _replay_options(bindings, rows, supplemental=True) == [3]


def test_replay_html_preserves_payload_without_executable_recorded_text():
    '''
    Escapes recorded strings while embedding the canonical player and stylesheet.
    '''
    from src.evaluation.dashboard_app import _replay_html

    recorded_text = '</script><script>window.replayInjected=true</script>'
    binding = dict(fixture=True, selection={"scenario_id": recorded_text}, frames=[{"step": 0}])
    document = _replay_html(binding, "render-one", {"textColor": "#f1f5fb", "secondaryBackgroundColor": "#223b64", "primaryColor": "#fa4616"})
    embedded = re.search(r'<script id="recorded-data" type="application/json">(.*?)</script>', document, re.S)
    viewer = Path(__file__).resolve().parents[1] / "research_support" / "dashboard_reference" / "viewer"

    assert recorded_text not in document
    assert "\\u003c/script>" in embedded.group(1)
    assert json.loads(embedded.group(1)) == {"render_id": "render-one", "replay": binding}
    assert (viewer / "grid_player.js").read_text(encoding="utf-8") in document
    assert (viewer / "grid_player.css").read_text(encoding="utf-8") in document
    assert "background: transparent" in document
    assert "--replay-accent: #fa4616" in document


def test_recorded_replay_rerun_selection_and_unavailable_source_replace_iframe():
    '''
    Checks iframe documents and reset identities; browser playback is verified separately.
    '''
    def render(bindings, rows):
        '''
        Exercises the replay section with explicit source changes.
        '''
        import pandas as pd
        import streamlit as st
        from src.evaluation.dashboard_app import _render_recorded_replay

        source = st.radio("Replay test source", ("first", "second", "missing"))
        selected = bindings if source == "first" else [bindings[1]]
        if source == "missing":
            selected = [{**bindings[0], "available": False, "reason_unavailable": "World bundle unavailable."}]
        _render_recorded_replay(st, selected, pd.DataFrame(rows), source)

    # These invented payloads exercise transport only, not reader or game semantics
    bindings = [
        dict(available=True, fixture=True, selection=dict(model_id="model-a", role="FINAL_ID", checkpoint=100, seed=11,
             scenario_id="first-world", reward="sparse"), frames=[{"step": 0}, {"step": 1}]),
        dict(available=True, fixture=True, selection=dict(model_id="model-b", role="FINAL_ID", checkpoint=200, seed=22,
             scenario_id="second-world", reward="balanced"), frames=[{"step": 0}, {"step": 1}, {"step": 2}]),
    ]
    rows = [
        dict(record_id="model-a:FINAL_ID", checkpoint_timestep=100, model_seed=11),
        dict(record_id="model-b:FINAL_ID", checkpoint_timestep=200, model_seed=22),
    ]
    app = AppTest.from_function(render, args=(bindings, rows)).run()

    def payload():
        '''
        Reads the document sent to the single player iframe.
        '''
        assert not app.exception
        assert len(app.get("iframe")) == 1
        document = app.get("iframe")[0].proto.srcdoc
        embedded = re.search(r'<script id="recorded-data" type="application/json">(.*?)</script>', document, re.S)
        return json.loads(embedded.group(1))

    first = payload()
    assert first["replay"] == bindings[0]
    app.run()
    rerun = payload()
    assert rerun["render_id"] != first["render_id"]
    assert rerun["replay"] == bindings[0]

    next(item for item in app.selectbox if item.label == "Recorded episode").set_value(1).run()
    second = payload()
    assert second["replay"] == bindings[1]
    assert second["render_id"] != rerun["render_id"]

    app.radio[0].set_value("second").run()
    assert payload()["replay"] == bindings[1]
    app.radio[0].set_value("missing").run()
    assert not app.exception
    assert not app.get("iframe")
    assert any("World bundle unavailable." in item.value for item in app.warning)

    app.radio[0].set_value("first").run()
    returned = payload()
    assert returned["replay"] == bindings[1]
    assert returned["render_id"] not in {first["render_id"], rerun["render_id"], second["render_id"]}


def test_development_sources_refresh_switch_relocate_and_export(tmp_path, monkeypatch):
    '''
    Keeps filters, learning coordinates and exports bound to the selected source after refresh.
    '''
    from src.evaluation import dashboard_app

    exports = []
    original = dashboard_app.build_export
    original_loader = dashboard_app.load_dashboard_artifacts

    def capture(*args, **kwargs):
        payload = original(*args, **kwargs)
        exports.append(payload)
        return payload

    def load_float_coordinates(*args, **kwargs):
        artifacts = original_loader(*args, **kwargs)
        artifacts.episodes["checkpoint_timestep"] = artifacts.episodes["checkpoint_timestep"].astype(float)
        return artifacts

    monkeypatch.setattr(dashboard_app, "build_export", capture)
    monkeypatch.setattr(dashboard_app, "load_dashboard_artifacts", load_float_coordinates)
    root = tmp_path / "downloaded_releases"
    _write_development_bundle(root, "synthetic_alpha", 71, [0, 100, 400], 10)
    app = run_saved_dashboard(str(root))
    assert not app.exception
    first_export = exports[-1]
    assert widget_values(app, "Training seed") == [71]
    assert next(item for item in app.multiselect if item.label == "Training seed").options == ["Seed 71"]
    assert next(item.value for item in app.selectbox if item.label == "Endpoint checkpoint") == 400
    assert {row["study_id"] for row in first_export["table"]["rows"]} == {"synthetic_alpha"}

    second = _write_development_bundle(root, "synthetic_beta", 902, [0, 75, 300], 7)
    refresh_saved_data(app)
    selector = next(item for item in app.selectbox if item.label == "Saved study")
    selector.set_value(next(option for option in selector.options if "synthetic_beta" in option)).run()
    assert not app.exception
    assert widget_values(app, "Study") == ["synthetic_beta"]
    assert widget_values(app, "Training seed") == [902]
    assert next(item.value for item in app.selectbox if item.label == "Endpoint checkpoint") == 300
    assert {row["study_id"] for row in exports[-1]["table"]["rows"]} == {"synthetic_beta"}
    assert {row["episode_count"] for row in exports[-1]["table"]["rows"]} == {7}
    assert not app.get("iframe")

    set_tab(app, "Learning")
    assert not app.exception
    assert {row["checkpoint_timestep"] for row in exports[-1]["table"]["rows"]} == {0, 75, 300}
    learning = exports[-1]["displayed_views"]["learning"]
    assert learning["scope"] == "selected_learning_models"
    assert {row["nominal_steps"] for row in learning["points"]["rows"]} == {0, 75, 300}
    set_tab(app, "Robustness")
    assert any("pending" in item.value.lower() for item in app.info)
    set_tab(app, "Learning")

    selector = next(item for item in app.selectbox if item.label == "Saved study")
    selector.set_value(next(option for option in selector.options if "synthetic_alpha" in option)).run()
    assert not app.exception
    assert widget_values(app, "Training seed") == [71]
    assert {row["study_id"] for row in exports[-1]["table"]["rows"]} == {"synthetic_alpha"}

    relocated = tmp_path / "relocated" / second.name
    shutil.copytree(second, relocated)
    old = load_dashboard_artifacts(second)
    moved = load_dashboard_artifacts(relocated)
    assert old.source_id == moved.source_id
    pd.testing.assert_frame_equal(old.episodes, moved.episodes)
    set_root(app, str(relocated))
    assert not app.exception
    assert widget_values(app, "Training seed") == [902]

    path = relocated / "normalized_studies.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    set_tab(app, "Learning")
    assert not app.exception
    learning = exports[-1]["displayed_views"]["learning"]
    assert all(isinstance(row["nominal_steps"], float) for row in learning["points"]["rows"])
    assert learning["metrics"]["normalized_aulc"] is not None

    payload["studies"][0]["records"].append(dict(payload["studies"][0]["records"][-1], id="shared-3", checkpoint=301))
    payload["studies"][0]["metadata"]["checkpoint_grid"].append(301)
    path.write_text(json.dumps(payload), encoding="utf-8")
    refresh_saved_data(app)
    assert not app.exception
    learning = exports[-1]["displayed_views"]["learning"]
    assert learning["missing_checkpoints"] == []
    assert learning["metrics"]["normalized_aulc"] is None

    payload["studies"][0]["records"].pop()
    payload["studies"][0]["metadata"]["checkpoint_grid"].pop()
    payload["studies"][0]["records"].pop(1)
    path.write_text(json.dumps(payload), encoding="utf-8")
    refresh_saved_data(app)
    assert not app.exception
    learning = exports[-1]["displayed_views"]["learning"]
    assert {row["nominal_steps"] for row in learning["points"]["rows"]} == {0, 300}
    assert learning["missing_checkpoints"] == [75]
    assert learning["metrics"]["normalized_aulc"] is None
    assert learning["metrics"]["threshold_status"] == "not declared"


def test_invalid_sources_report_failure_without_a_replay(tmp_path):
    '''
    Distinguishes unsupported interchange and changed indexed bytes from valid saved results.
    '''
    valid = _write_development_bundle(tmp_path, "valid_source", 71, [0, 100, 400], 10)
    app = run_saved_dashboard(str(valid))
    assert not app.exception
    assert app.dataframe

    unsupported = tmp_path / "unsupported"
    unsupported.mkdir()
    (unsupported / "normalized_studies.json").write_text(
        json.dumps(dict(schema_version=999, studies=[])), encoding="utf-8",
    )
    set_root(app, str(unsupported))
    assert not app.exception
    assert any("schema_version" in item.value for item in app.error)
    assert not app.get("iframe")
    assert not app.dataframe


def test_native_single_episode_loads_without_a_range_slider(tmp_path):
    '''
    Displays a native singleton without constructing a slider with identical bounds.
    '''
    from test_dashboard_data import episode_rows

    episodes = episode_rows().iloc[:1].drop(columns="model_seed_slot").copy()
    episodes[["distribution_label", "distribution", "dataset_role"]] = None
    episodes.to_csv(tmp_path / "evaluation_episodes.csv", index=False)
    app = run_saved_dashboard(str(tmp_path))
    assert not app.exception
    assert not any(item.label == "Episode range" for item in app.slider)
    assert next(item for item in app.multiselect if item.label == "Training seed").options == ["Seed 1"]
    assert len(app.session_state["dashboard_last_accepted"]["artifacts"].episodes) == 1


def test_published_download_loads_into_selected_directory(tmp_path, monkeypatch):
    '''
    Loads a downloaded study using the selected destination and replay option.
    '''
    from src.evaluation import dashboard_app

    manifest = tmp_path / "publication_manifest.json"
    root = tmp_path / "downloaded_releases"
    calls = []

    def download(manifest_path, releases_root, include_worlds=False):
        calls.append((manifest_path, Path(releases_root), include_worlds))
        _write_development_bundle(Path(releases_root), "downloaded_study", 902, [0, 75, 300], 7)
        return Path(releases_root)

    monkeypatch.setattr(dashboard_app, "published_manifests", lambda studies_root: {"Published fixture": manifest})
    monkeypatch.setattr(dashboard_app, "download_dashboard", download)
    app = run_saved_dashboard(str(root))
    set_tab(app, "Data")
    next(item for item in app.checkbox if item.label == "Include replay worlds").set_value(True).run()
    next(item for item in app.button if item.label == "Download results").click().run()

    assert not app.exception
    assert calls == [(manifest, root, True)]
    set_tab(app, "Results")
    assert widget_values(app, "Study") == ["downloaded_study"]
    assert widget_values(app, "Training seed") == [902]
    assert next(item.value for item in app.selectbox if item.label == "Endpoint checkpoint") == 300


def test_failed_download_preserves_existing_results(tmp_path, monkeypatch):
    '''
    Reports a download failure while keeping the selected study available.
    '''
    from src.evaluation import dashboard_app

    _write_development_bundle(tmp_path, "existing_study", 71, [0, 100, 400], 10)
    monkeypatch.setattr(dashboard_app, "published_manifests", lambda studies_root: {"Published fixture": tmp_path / "publication_manifest.json"})

    def download(manifest_path, releases_root, include_worlds=False):
        raise OSError("Download unavailable")

    monkeypatch.setattr(dashboard_app, "download_dashboard", download)
    app = run_saved_dashboard(str(tmp_path))
    previous = app.session_state["dashboard_last_accepted"]["artifacts"].episodes.copy()
    set_tab(app, "Data")
    next(item for item in app.button if item.label == "Download results").click().run()

    assert not app.exception
    assert any("Download unavailable" in item.value for item in app.error)
    set_tab(app, "Results")
    assert widget_values(app, "Study") == ["existing_study"]
    pd.testing.assert_frame_equal(previous, app.session_state["dashboard_last_accepted"]["artifacts"].episodes)


def test_replay_runs_only_on_its_active_tab(monkeypatch):
    '''
    Keeps replay rendering out of Results, Learning and the other inactive views.
    '''
    from src.evaluation import dashboard_app

    calls = []

    def render(st, bindings, filtered, source_key):
        from streamlit.components.v1 import html

        calls.append("Replays")
        html("<p>Recorded replay fixture</p>")

    monkeypatch.setattr(dashboard_app, "_render_recorded_replay", render)
    app = run_saved_dashboard("research_support/dashboard_reference/examples")
    assert [item.label for item in app.tabs] == ["Results", "Learning", "Robustness", "Replays", "Findings", "Data"]
    assert not app.get("iframe")
    for label in ("Learning", "Robustness", "Findings", "Data"):
        set_tab(app, label)
        assert not app.exception
        assert not app.get("iframe")
    assert calls == []

    set_tab(app, "Replays")
    assert not app.exception
    assert calls == ["Replays"]
    assert len(app.get("iframe")) == 1
    set_tab(app, "Results")
    assert not app.get("iframe")
    assert calls == ["Replays"]


def test_results_and_learning_keep_independent_filters():
    '''
    Restores each tab's reward selection after visiting another view.
    '''
    from src.evaluation.dashboard_app import recorded_learning_points

    app = run_saved_dashboard("research_support/dashboard_reference/examples")
    next(item for item in app.multiselect if item.label == "Reward type").set_value(["sparse"]).run()
    set_tab(app, "Learning")
    next(item for item in app.multiselect if item.label == "Reward type").set_value(["balanced"]).run()
    records = load_dashboard_artifacts("research_support/dashboard_reference/examples").episodes
    records = records.loc[records["dataset_role"] == "LEARNING_VALIDATION"]
    points = recorded_learning_points({}, records)
    models = sorted(points.loc[points["reward_type"] == "balanced", "model_id"].unique())
    next(item for item in app.multiselect if item.label == "Models to compare").set_value(models).run()
    model = models[-1]
    next(item for item in app.selectbox if item.label == "Learning model").set_value(model).run()
    set_tab(app, "Results")
    assert not app.exception
    assert widget_values(app, "Reward type") == ["sparse"]
    set_tab(app, "Learning")
    assert not app.exception
    assert widget_values(app, "Reward type") == ["balanced"]
    assert widget_values(app, "Models to compare") == models
    assert next(item.value for item in app.selectbox if item.label == "Learning model") == model

    set_tab(app, "Replays")
    next(item for item in app.text_input if item.label == "Matched scenario config (optional)").set_value("missing-example.json").run()
    set_tab(app, "Results")
    set_tab(app, "Replays")
    assert not app.exception
    assert next(item.value for item in app.text_input if item.label == "Matched scenario config (optional)") == "missing-example.json"


def test_replay_validation_errors_remain_visible_without_a_player():
    '''
    Explains rejected traces when no verified replay can be shown.
    '''
    def render():
        import pandas as pd
        import streamlit as st
        from types import SimpleNamespace
        from src.evaluation.dashboard_app import _render_replays

        artifacts = SimpleNamespace(traces={}, replay_bindings=(), trace_errors=("bad trace",))
        _render_replays(st, artifacts, pd.DataFrame(), "test-source")

    app = AppTest.from_function(render).run()
    assert not app.exception
    assert any("failed validation" in item.value for item in app.warning)
    assert not app.get("iframe")
