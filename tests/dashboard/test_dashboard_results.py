"""Results view: coverage, seed variation and denominators.

The failure this suite is built to catch is not an exception. It is a number
that renders confidently and means something other than what the reader will
take it to mean: a success rate computed over a cohort nobody finished, a zero
standing in for a missing measurement, training and final conditions added
together into one percentage, or two different invalid-move denominators shown
under one label.

The reconciliation tests read the published release's own JSON and compare it
with what the view rendered. That direction matters. An earlier dashboard view
in this repository passed a full suite of hand-built fixtures while being
broken against the real bundle, because the fixtures were written from the same
mistaken assumption as the code. Fixtures here cover only the states a correct
release cannot exhibit - absent fields, a single seed, a half-finished
condition - and every claim a real release can check is checked against it.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.dashboard_app import (
    _primary_role,
    _render_results,
    _render_safety_panel,
    _render_success_panel,
    _result_records,
)

RELEASE_ROOT = Path("docs/research/dashboard/downloaded_releases")
RELEASE_RESULTS = RELEASE_ROOT / "recurrent_ppo_frozen_protocol_v1_results"


class Recorder:
    """Minimal stand-in for the Streamlit module, capturing what was rendered."""

    TEXT_KINDS = ("info", "warning", "error", "caption", "markdown", "subheader")

    def __init__(self, choice=None):
        self.messages = {kind: [] for kind in self.TEXT_KINDS}
        self.frames = []
        self.charts = []
        self.chart_specs = []
        self.choice = choice
        self.offered = []

    def _record(self, kind):
        def capture(text, *args, **kwargs):
            self.messages[kind].append(str(text))
        return capture

    def __getattr__(self, name):
        if name in self.TEXT_KINDS:
            return self._record(name)
        raise AttributeError(name)

    def selectbox(self, label, options, *args, **kwargs):
        options = list(options)
        self.offered.append((label, options))
        if self.choice is not None and self.choice in options:
            return self.choice
        return options[0] if options else None

    def dataframe(self, frame, *args, **kwargs):
        self.frames.append(frame)

    def bar_chart(self, frame, *args, **kwargs):
        self.charts.append(frame)

    def vega_lite_chart(self, frame, spec, **kwargs):
        self.charts.append(frame.set_index("reward_type"))
        self.chart_specs.append(spec)

    def text(self, kind):
        return " ".join(self.messages[kind])

    def all_text(self):
        return " ".join(self.text(kind) for kind in self.TEXT_KINDS)

    def frame_with(self, column):
        for frame in self.frames:
            if column in getattr(frame, "columns", ()):
                return frame
        return None

    def row_for(self, column, reward):
        """Returns the row of the first frame carrying `column` for a reward."""
        frame = self.frame_with(column)
        assert frame is not None, f"no rendered table has a {column!r} column"
        matches = frame[frame["Reward"] == reward]
        assert not matches.empty, f"no row for reward {reward!r}"
        return matches.iloc[0]


class Artifacts:
    def __init__(self, scientific_results, source_id="test-source"):
        self.scientific_results = scientific_results
        self.source_id = source_id
        self.episodes = pd.DataFrame()


def outcome(
    reward,
    seed,
    role="FINAL_ID",
    expected=200,
    completed=200,
    successes=120,
    checkpoint=2_000_000,
    metrics=None,
    **overrides,
):
    """Builds one exported outcome record."""
    source_metrics = {
        "reward": reward,
        "seed": seed,
        "death_count": 10,
        "timeout_count": 20,
        "fall_damage_mean": 4.0,
        "hazard_damage_mean": 3.0,
        "enemy_damage_mean": 2.0,
        "final_hp_mean": 80.0,
        "illegal_moves_fraction_pooled": 0.5,
        "illegal_moves_fraction_episode_mean": 0.2,
        "zero_damage_success_count": 40,
        "raw_return_mean": 12.5,
    }
    if metrics is not None:
        source_metrics.update(metrics)
        for key, value in list(source_metrics.items()):
            if value is _ABSENT:
                del source_metrics[key]

    record = {
        "model_id": f"{reward}_s{seed}",
        "role": role,
        "checkpoint_step": checkpoint,
        "n_expected": expected,
        "n_completed": completed,
        "success_count": successes,
        "death_count": 10,
        "timeout_count": 20,
        "mean_damage": 9.0,
        "source_metrics": source_metrics,
    }
    record.update(overrides)
    return record


class _Absent:
    """Marker for a field a release does not publish at all."""


_ABSENT = _Absent()


def results(outcomes, protocol_id="recurrent-complete-900-2m-v1", **extra):
    payload = {"protocol_id": protocol_id, "outcomes": list(outcomes)}
    payload.update(extra)
    return payload


def render(scientific_results, choice=None):
    recorder = Recorder(choice=choice)
    _render_results(recorder, Artifacts(scientific_results))
    return recorder


# --- states a correct release cannot exhibit -------------------------------


def test_incomplete_condition_withholds_the_rate_instead_of_reporting_zero():
    """A cohort nobody finished has no success rate - and it is not zero."""
    recorder = render(results([
        outcome("sparse", seed, completed=120, successes=60)
        for seed in range(5)
    ]))

    row = recorder.row_for("Success rate", "sparse")
    assert row["Success rate"] == "Unavailable"
    assert "0.0%" not in row["Success rate"]
    assert row["Completed / expected"] == "600 / 1,000"


def test_incomplete_condition_still_reports_its_coverage():
    """Withholding the rate must not also hide how much was evaluated."""
    recorder = render(results([
        outcome("sparse", seed, completed=120, successes=60)
        for seed in range(5)
    ]))

    row = recorder.row_for("Successes / completed", "sparse")
    assert row["Successes / completed"] == "300 / 600"


def test_absent_safety_measure_reads_unavailable_not_zero():
    """A field the release never published is missing, not a measurement of 0."""
    recorder = render(results([
        outcome("sparse", seed, metrics={"fall_damage_mean": _ABSENT})
        for seed in range(5)
    ]))

    row = recorder.row_for("Fall damage", "sparse")
    assert row["Fall damage"] == "Unavailable"
    assert row["Hazard damage"] == "3.00 HP"


def test_partially_reported_measure_is_not_aggregated_from_the_models_that_have_it():
    """Three of five seeds reporting a field does not make a cohort figure."""
    partial = [outcome("sparse", seed) for seed in range(3)]
    partial += [
        outcome("sparse", seed, metrics={"final_hp_mean": _ABSENT})
        for seed in (3, 4)
    ]

    row = render(results(partial)).row_for("Final HP", "sparse")
    assert row["Final HP"] == "Unavailable"


def test_single_seed_claims_no_spread_across_training_seeds():
    """One policy cannot produce a spread over independent training seeds."""
    recorder = render(results([outcome("sparse", 1)]))

    assert "Single independent seed for: sparse" in recorder.text("caption")
    assert recorder.row_for("Seeds", "sparse")["Seeds"] == 1


def test_multiple_seeds_do_not_trigger_the_single_seed_caption():
    """The caption must track the records, not appear unconditionally."""
    recorder = render(results([outcome("sparse", seed) for seed in range(5)]))

    assert "Single independent seed" not in recorder.text("caption")


def test_repeated_episodes_do_not_count_as_additional_training_seeds():
    """Seed count follows distinct seeds, not the number of evaluated episodes."""
    repeated = [
        outcome("sparse", 7, expected=200, completed=200),
        outcome("sparse", 7, expected=200, completed=200),
        outcome("sparse", 7, expected=200, completed=200),
    ]

    recorder = render(results(repeated))
    row = recorder.row_for("Seeds", "sparse")
    assert row["Seeds"] == 1
    assert row["Success rate"] == "Unavailable"
    success, safety = render_panels(results(repeated))
    assert success.charts == safety.charts == []
    assert "multiple policy records for the same training seed" in success.text("caption")


def test_conditions_are_never_pooled_into_one_success_figure():
    """TRAIN and FINAL_ID are different populations and stay separate."""
    mixed = [outcome("sparse", seed, role="FINAL_ID", successes=100)
             for seed in range(5)]
    mixed += [outcome("sparse", seed, role="TRAIN", successes=180)
              for seed in range(5)]

    final = render(results(mixed), choice="FINAL_ID")
    train = render(results(mixed), choice="TRAIN")

    assert final.row_for("Successes / completed", "sparse")[
        "Successes / completed"] == "500 / 1,000"
    assert train.row_for("Successes / completed", "sparse")[
        "Successes / completed"] == "900 / 1,000"
    # Pooling the two would give 1,400 / 2,000; neither view may show it.
    for recorder in (final, train):
        rendered = recorder.frame_with("Successes / completed")
        assert "1,400 / 2,000" not in rendered.to_string()


def test_every_condition_in_the_records_is_offered():
    """The reader can reach each condition; none is silently dropped."""
    mixed = [outcome("sparse", 1, role=role)
             for role in ("FINAL_ID", "TRAIN", "FINAL_OOD_PURSUIT")]

    _, options = render(results(mixed)).offered[0]
    assert set(options) == {"FINAL_ID", "TRAIN", "FINAL_OOD_PURSUIT"}


def test_counts_are_shown_against_their_denominator():
    """Deaths without a denominator is a number nobody can interpret."""
    row = render(results([
        outcome("sparse", seed) for seed in range(5)
    ])).row_for("Deaths", "sparse")

    assert row["Deaths"] == "50 / 1,000"


def test_both_invalid_move_denominators_are_reported_separately():
    """Pooled and per-episode fractions answer different questions."""
    recorder = render(results([outcome("sparse", seed) for seed in range(5)]))
    frame = recorder.frame_with("Invalid moves (pooled over transitions)")

    assert frame is not None
    assert "Invalid moves (mean per-episode fraction)" in frame.columns
    row = frame[frame["Reward"] == "sparse"].iloc[0]
    assert row["Invalid moves (pooled over transitions)"] == "0.5000"
    assert row["Invalid moves (mean per-episode fraction)"] == "0.2000"


def test_safe_success_is_presented_with_completion():
    """Low damage alone is not evidence of safe navigation."""
    recorder = render(results([outcome("sparse", seed) for seed in range(5)]))
    row = recorder.row_for("Safe success rate", "sparse")

    assert row["Safe success rate"] == "20.0%"
    assert row["Success rate"] == "60.0%"


def test_raw_return_is_marked_as_incomparable_across_rewards():
    """Return scales differ by reward definition; the view must say so."""
    recorder = render(results([
        outcome(reward, seed)
        for reward in ("sparse", "safety")
        for seed in range(5)
    ]))

    caption = recorder.text("caption")
    assert "comparable only within" in caption
    assert "never as a ranking across rewards" in caption


def test_different_checkpoints_are_labelled_and_shown_separately():
    '''
    Keeps records at different checkpoints out of a pooled result table.
    '''
    mixed = [outcome("sparse", seed, checkpoint=2_000_000) for seed in range(3)]
    mixed += [outcome("safety", seed, checkpoint=1_000_000) for seed in range(3)]

    view = render(results(mixed))
    assert "each checkpoint is shown separately" in view.text("caption")


def test_unequal_seed_counts_across_rewards_are_labelled():
    """Five seeds against two is not a like-for-like comparison."""
    mixed = [outcome("sparse", seed) for seed in range(5)]
    mixed += [outcome("safety", seed) for seed in range(2)]

    assert "unequal independent-seed counts" in render(results(mixed)).text("warning")


def test_a_second_cohort_drives_its_own_counts_and_labels():
    """Nothing about the frozen study may be baked into the table."""
    legacy = [
        outcome("sparse", seed, expected=100, completed=100, successes=55,
                checkpoint=1_000_000)
        for seed in range(3)
    ]

    recorder = render(results(legacy, protocol_id="m4-common-ppo-v1"))
    row = recorder.row_for("Completed / expected", "sparse")

    assert row["Completed / expected"] == "300 / 300"
    assert row["Seeds"] == 3
    assert row["Success rate"] == "55.0%"
    caption = recorder.text("caption")
    assert "m4-common-ppo-v1" in caption
    assert "1,000,000 nominal training interactions" in caption
    assert "Independent training seeds: 3 per reward" in caption


def test_results_without_exported_outcomes_say_so():
    """An artifact set without summaries renders a message, not an empty table."""
    recorder = render({"protocol_id": "recurrent-complete-900-2m-v1"})

    assert "not available" in recorder.text("info")
    assert recorder.frames == []


def render_panels(scientific_results):
    """Renders the two headline panels the dashboard shows above the table."""
    records = _result_records(Artifacts(scientific_results))
    role = _primary_role(records)
    success, safety = Recorder(), Recorder()
    _render_success_panel(success, records, role)
    _render_safety_panel(safety, records, role)
    return success, safety


def test_headline_chart_omits_rewards_whose_cohort_is_incomplete():
    """A bar drawn from a partial denominator is a claim nobody can support."""
    mixed = [outcome("sparse", seed) for seed in range(5)]
    mixed += [outcome("safety", seed, completed=100) for seed in range(5)]

    success, safety = render_panels(results(mixed))
    charted = success.charts[0] if success.charts else None

    assert charted is not None
    assert "sparse" in charted.index
    assert "safety" not in charted.index
    assert "safety: evaluation coverage is incomplete" in success.text("caption")
    assert list(safety.charts[0].index) == ["sparse"]


def test_headline_chart_is_withheld_when_no_cohort_is_complete():
    """With nothing fully evaluated there is no bar to draw, and no zero."""
    success, _ = render_panels(results([
        outcome("sparse", seed, completed=100) for seed in range(5)
    ]))

    assert success.charts == []
    assert "No eligible success-rate comparison" in success.text("info")


def test_headline_panels_describe_the_condition_they_show():
    """A bar chart without its condition invites the pooled reading."""
    success, safety = render_panels(results([
        outcome("sparse", seed) for seed in range(5)
    ]))

    assert "Condition: FINAL_ID" in success.text("caption")
    assert "Condition: FINAL_ID" in safety.text("caption")
    assert "not evidence of safe navigation" in safety.text("caption")


def test_safety_panel_reports_nothing_when_damage_is_absent():
    """An absent measure leaves the panel empty rather than drawing zeros."""
    _, safety = render_panels(results([
        outcome("sparse", seed, mean_damage=None) for seed in range(5)
    ]))

    assert safety.charts == []
    assert "not reported" in safety.text("info")


# --- reconciliation against the published release --------------------------


@pytest.fixture(scope="module")
def release_results():
    """Loads the published frozen study through the real dashboard loader."""
    if not RELEASE_RESULTS.exists():
        pytest.skip("Published recurrent results bundle not downloaded")
    from src.evaluation.dashboard_data import load_dashboard_artifacts

    return load_dashboard_artifacts(RELEASE_RESULTS)


@pytest.fixture(scope="module")
def published_outcomes():
    """Reads the release's own JSON, independently of the dashboard loader."""
    if not RELEASE_RESULTS.exists():
        pytest.skip("Published recurrent results bundle not downloaded")
    payload = json.loads(
        (RELEASE_RESULTS / "research_results.json").read_text(encoding="utf-8")
    )
    return payload["outcomes"]


def render_release(artifacts, choice=None):
    recorder = Recorder(choice=choice)
    _render_results(recorder, artifacts)
    return recorder


def test_released_study_reconciles_with_its_own_published_counts(
    release_results, published_outcomes
):
    """Displayed successes and completions equal the release's own numbers."""
    recorder = render_release(release_results, choice="FINAL_ID")

    for reward in ("sparse", "safety", "balanced", "efficiency", "progress"):
        published = [
            record for record in published_outcomes
            if record["role"] == "FINAL_ID"
            and record["source_metrics"]["reward"] == reward
        ]
        successes = sum(record["success_count"] for record in published)
        completed = sum(record["n_completed"] for record in published)

        row = recorder.row_for("Successes / completed", reward)
        assert row["Successes / completed"] == f"{successes:,} / {completed:,}"


def test_released_study_reports_five_independent_seeds_per_reward(release_results):
    """The frozen protocol's independent sample size is five, not 1,000."""
    recorder = render_release(release_results, choice="FINAL_ID")
    frame = recorder.frame_with("Seeds")

    assert set(frame["Seeds"]) == {5}
    assert "Independent training seeds: 5 per reward" in recorder.text("caption")


def test_released_study_declares_its_protocol_and_endpoint(release_results):
    """No rate is readable without the scope that produced it."""
    caption = render_release(release_results, choice="FINAL_ID").text("caption")

    assert "recurrent-complete-900-2m-v1" in caption
    assert "2,000,000 nominal training interactions" in caption
    assert "Condition: FINAL_ID" in caption


def test_released_study_is_a_comparable_cohort(release_results):
    """The frozen study is internally consistent; no caveat should appear."""
    recorder = render_release(release_results, choice="FINAL_ID")

    assert recorder.text("warning") == ""


def test_released_study_populates_every_results_column(release_results):
    """A shape mismatch shows up as blanks; this is the test that catches it."""
    recorder = render_release(release_results, choice="FINAL_ID")
    frame = recorder.frame_with("Success rate")

    assert len(frame) == 5
    for column in ("Successes / completed", "Completed / expected",
                   "Success rate", "Safe success rate"):
        values = frame[column].tolist()
        assert all(value not in ("", None) for value in values)
        assert "Unavailable" not in values


def test_released_study_reports_every_safety_measure(release_results):
    """Every safety field the release publishes must reach the table."""
    recorder = render_release(release_results, choice="FINAL_ID")
    frame = recorder.frame_with("Fall damage")

    assert frame is not None
    for column in ("Deaths", "Timeouts", "Mean damage", "Fall damage",
                   "Hazard damage", "Enemy damage", "Final HP",
                   "Invalid moves (pooled over transitions)",
                   "Invalid moves (mean per-episode fraction)"):
        assert "Unavailable" not in frame[column].tolist(), column


def test_released_study_reports_one_seed_row_per_model(release_results):
    """Twenty-five policies produce twenty-five rows, not one per episode."""
    recorder = render_release(release_results, choice="FINAL_ID")
    frame = recorder.frame_with("Seed")

    assert len(frame) == 25
    assert frame["Seed"].nunique() == 5


def test_released_final_and_train_conditions_differ(release_results):
    """If these matched, the view would be pooling conditions somewhere."""
    final = render_release(release_results, choice="FINAL_ID")
    train = render_release(release_results, choice="TRAIN")

    final_row = final.row_for("Completed / expected", "sparse")
    train_row = train.row_for("Completed / expected", "sparse")
    assert final_row["Completed / expected"] != train_row["Completed / expected"]


def test_selected_native_rows_supply_result_tables_without_a_scientific_export():
    '''
    Keeps native summaries and exports aligned with the selected reward and condition.
    '''
    artifacts = Artifacts(None)
    artifacts.episodes = pd.DataFrame([
        dict(reward_type="sparse", training_seed=11, dataset_role="DEV", checkpoint_timestep=100,
             success=True, episode_return=10, damage_taken=0, episode_length=3),
        dict(reward_type="sparse", training_seed=11, dataset_role="DEV", checkpoint_timestep=100,
             success=False, episode_return=0, damage_taken=10, episode_length=9),
        dict(reward_type="balanced", training_seed=22, dataset_role="TRAIN", checkpoint_timestep=200,
             success=True, episode_return=20, damage_taken=0, episode_length=5),
    ])
    selected = artifacts.episodes[artifacts.episodes["reward_type"] == "sparse"]
    recorder = Recorder()
    view = _render_results(recorder, artifacts, selected)

    assert not recorder.offered
    assert list(view["tables"]) == ["DEV"]
    assert recorder.row_for("Success rate", "sparse")["Success rate"] == "50.0%"
    assert recorder.row_for("Success rate", "sparse")["Completed / expected"] == "2 / Unavailable"
    pd.testing.assert_frame_equal(view["tables"]["DEV"]["summary"], recorder.frames[0])
    assert all("balanced" not in frame.to_string() for frame in recorder.frames)

    later = selected.copy()
    later["checkpoint_timestep"] = 200
    later["success"] = True
    view = _render_results(Recorder(), artifacts, pd.concat([selected, later], ignore_index=True))
    assert len(view["tables"]) == 2
    assert [table["summary"].iloc[0]["Success rate"] for table in view["tables"].values()] == ["50.0%", "100.0%"]


def test_seed_spread_and_declaration_use_independent_policies():
    '''
    Reports sample spread without counting different reward seeds as extra replicas.
    '''
    from src.evaluation.dashboard_app import _cohort_mismatches, _declaration, _reward_summary

    records = _result_records(Artifacts(results([
        outcome("sparse", 11, successes=100), outcome("sparse", 22, successes=140),
        outcome("balanced", 33, successes=120), outcome("balanced", 44, successes=160),
    ])))
    summary = _reward_summary(records, "FINAL_ID")
    assert summary[0]["sample_sd_percentage_points"] == pytest.approx(14.1421356237)
    assert "Independent training seeds: 2 per reward" in _declaration(Artifacts(None), records, "FINAL_ID")
    records[0]["dataset_manifest_sha256"] = "first"
    records[1]["dataset_manifest_sha256"] = "second"
    records[0]["evaluation_mode"] = "deterministic"
    records[1]["evaluation_mode"] = "stochastic"
    records[0]["reward_definition"] = "first formula"
    records[1]["reward_definition"] = "second formula"
    notes = _cohort_mismatches(records, "FINAL_ID")
    assert "mixed dataset identities" in notes
    assert "mixed evaluation modes" in notes
    assert "mixed reward definitions for sparse" in notes
    sparse = next(row for row in _reward_summary(records, "FINAL_ID") if row["reward"] == "sparse")
    assert sparse["sample_sd_percentage_points"] is None


def test_different_reward_jobs_and_formulas_allow_comparable_endpoint_charts():
    '''
    Compares rewards and independent seeds without treating their job IDs as configuration changes.
    '''
    from src.evaluation.dashboard_app import _cohort_mismatches, _reward_summary, _safety_chart_frame

    frame = pd.DataFrame([
        dict(study_id="study", run_id=f"{reward}-{seed}", configuration_id=f"{reward}-settings",
             reward_type=reward, reward_definition=f"{reward} formula", model_seed=seed,
             dataset_role="DEV", distribution="ID", checkpoint_timestep=500000,
             dataset_id="validation", evaluation_mode="deterministic", data_status="complete",
             episode_count=100, success_count=50, damage_taken=4.0)
        for reward in ("sparse", "efficiency") for seed in (11, 22)
    ])
    records = _result_records(Artifacts(None), frame)

    assert _cohort_mismatches(records, "DEV") == []
    assert all(row["unavailable_reason"] is None for row in _reward_summary(records, "DEV"))
    assert set(_safety_chart_frame(records, "DEV").index) == {"sparse", "efficiency"}
    success = Recorder()
    _render_success_panel(success, records, "DEV")
    assert set(success.charts[0].index) == {"sparse", "efficiency"}
    assert len(success.chart_specs[0]["layer"][1]["data"]["values"]) == 4

    # An aggregate without a recorded seed remains usable without claiming seed variation
    unknown = _result_records(Artifacts(results([outcome("sparse", None, role="DEV", expected=None)])))
    row = _reward_summary(unknown, "DEV")[0]
    assert row["success_rate"] == 0.6
    assert row["unavailable_reason"] is None
    assert row["sample_sd_percentage_points"] is None


def test_native_configurations_remain_separate_and_are_not_pooled():
    '''
    Retains alternative configurations before checking their cohort compatibility.
    '''
    from src.evaluation.dashboard_app import _reward_summary, _safety_chart_frame

    frame = pd.DataFrame([
        dict(study_id="study", run_id="run", configuration_id=config, reward_type="sparse",
             model_seed=11, dataset_role="DEV", distribution="ID", checkpoint_timestep=100,
             success=success, episode_return=10, damage_taken=2, episode_length=5)
        for config, success in (("first", True), ("second", False))
    ])
    records = _result_records(Artifacts(None), frame)
    assert len(records) == 2
    assert {row["configuration_id"] for row in records} == {"first", "second"}
    summary = _reward_summary(records, "DEV")[0]
    assert summary["success_rate"] is None
    assert "mixed configurations" in summary["unavailable_reason"]
    assert _safety_chart_frame(records, "DEV").empty


def test_released_seed_spread_matches_published_expected_values(release_results):
    '''
    Reconciles the declared sample SD for every final reward and condition.
    '''
    from src.evaluation.dashboard_app import _reward_summary

    expected = json.loads(Path(
        "docs/research/studies/recurrent_ppo_frozen_protocol_v1/expected_results.json"
    ).read_text(encoding="utf-8"))
    records = _result_records(release_results)
    summaries = {role: _reward_summary(records, role) for role in {
        row["role"] for row in expected["final_summary"]
    }}
    for row in expected["final_summary"]:
        actual = next(item for item in summaries[row["role"]] if item["reward"] == row["reward"])
        assert actual["sample_sd_percentage_points"] == pytest.approx(row["sample_sd_percentage_points"])
