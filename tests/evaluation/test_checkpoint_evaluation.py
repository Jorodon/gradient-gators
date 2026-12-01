"""Tests for frozen checkpoint evaluation metrics / validation contracts."""

import pytest

from src.evaluation.checkpoint_evaluation import (
    calculate_normalized_aulc,
    validate_checkpoint_validation_manifest,
)


def _manifest(count: int = 100, split: str = "CHECKPOINT_VALIDATION") -> dict:
    """Builds minimal manifest for validation contract tests."""
    entries = [
        {
            "scenario_id": f"scenario-{index}",
            "map_id": f"map-{index}",
            "checksum": f"checksum-{index}",
            "area_band": "small",
        }
        for index in range(count)
    ]
    return {
        "collection_id": "validation",
        "split": split,
        "entries": entries,
        "checksum": "manifest-checksum",
    }


def test_validation_manifest_requires_100_unique_held_out_scenarios():
    """Requires exactly 100 checkpoint validation scenarios."""
    assert len(validate_checkpoint_validation_manifest(_manifest())) == 100

    with pytest.raises(ValueError, match="exactly 100"):
        validate_checkpoint_validation_manifest(_manifest(99))

    with pytest.raises(ValueError, match="CHECKPOINT_VALIDATION"):
        validate_checkpoint_validation_manifest(_manifest(split="TRAIN"))


def test_validation_manifest_rejects_train_overlap():
    """Rejects scenario or map IDs shared w/ the training collection."""
    train = _manifest()
    validation = _manifest()
    train["entries"] = [train["entries"][0]]

    with pytest.raises(ValueError, match="scenario IDs overlap"):
        validate_checkpoint_validation_manifest(validation, train_manifest=train)


def test_aulc_uses_observed_points_without_imputing_missing_checkpoints():
    """Calculates normalized trapezoids using only observed checkpoints."""
    points = [(0, 0.0), (50_000, 0.4), (100_000, 0.8)]

    assert calculate_normalized_aulc(points, training_budget=100_000) == pytest.approx(0.4)


def test_recurrent_evaluation_carries_state_and_resets_between_scenarios(monkeypatch, tmp_path):
    '''
    Carry recurrent state within each case and reset it after either end condition.
    '''
    from types import SimpleNamespace
    import numpy as np
    from src.evaluation import checkpoint_evaluation as evaluator

    calls = []
    resets = []
    actions = []

    class FakeModel:
        def predict(self, observation, *, state, episode_start, deterministic):
            calls.append((state, episode_start.copy().tolist(), deterministic))
            return np.asarray(4), ("state", len(calls))

    class FakeEnvironment:
        closed = False

        def reset(self, *, seed, options):
            self.scenario_id = options["scenario_id"]
            self.steps = 0
            resets.append((seed, self.scenario_id))
            return {}, {"scenario_id": self.scenario_id, "max_episode_steps": 2}

        def step(self, action):
            actions.append(action)
            self.steps += 1
            done = self.steps == 2
            timeout = self.scenario_id == "case-b"
            return {}, 2.5, done and not timeout, done and timeout, {}

        def close(self):
            self.closed = True

    class FakeLogger:
        def __init__(self, **kwargs):
            self.records = []
            assert kwargs["training_seed"] == kwargs["environment_seed"] == 123
            assert kwargs["reward_type"] == "sparse"

        def start_episode(self, *, episode, reset_info):
            self.current = {"scenario_id": reset_info["scenario_id"], "episode_return": 0.0}

        def record_step(self, action, reward, terminated, truncated, info):
            self.current["episode_return"] += reward
            if terminated or truncated:
                row = dict(self.current, terminated=terminated, truncated=truncated)
                record = SimpleNamespace(to_dict=lambda: row)
                self.records.append(record)
                return record
            return None

    env = FakeEnvironment()
    reward_config = SimpleNamespace(variant="sparse")

    def fake_make_env(directory, reward):
        assert directory == tmp_path
        assert reward is reward_config
        return env

    monkeypatch.setattr(evaluator, "make_env", fake_make_env)
    monkeypatch.setattr(evaluator, "ResearchEpisodeLogger", FakeLogger)
    rows = evaluator._evaluate_model(
        FakeModel(), reward_config=reward_config, model_seed=123, model_seed_slot=2,
        validation_dir=tmp_path, scenario_ids=("case-a", "case-b", "case-c"),
        experiment_id="fake-evaluation", model_id="saved-checkpoint",
    )

    assert calls == [
        (None, [True], True), (("state", 1), [False], True),
        (None, [True], True), (("state", 3), [False], True),
        (None, [True], True), (("state", 5), [False], True),
    ]
    assert resets == [(123, "case-a"), (123, "case-b"), (123, "case-c")]
    assert actions == [4, 4, 4, 4, 4, 4]
    assert all(type(action) is int for action in actions)
    assert [row["episode_return"] for row in rows] == [5.0, 5.0, 5.0]
    assert [(row["terminated"], row["truncated"]) for row in rows] == [
        (True, False), (False, True), (True, False),
    ]
    assert all(row["model_seed_slot"] == 2 and row["model_id"] == "saved-checkpoint" for row in rows)
    assert env.closed


def test_primary_checkpoint_evaluation_uses_actual_steps_for_learning_metrics(monkeypatch, tmp_path):
    '''
    Reconcile all seven primary panels without constructing a model or environment.
    '''
    import hashlib
    from pathlib import Path
    from types import SimpleNamespace
    from src.evaluation import checkpoint_evaluation as evaluator

    nominal = [0, 100_000, 250_000, 500_000, 1_000_000, 1_500_000, 2_000_000]
    actual = [0, 100_100, 250_200, 500_300, 1_000_400, 1_500_500, 2_000_000]
    successes = [0, 10, 20, 30, 40, 50, 60]
    checkpoints = []
    for index, (scheduled, consumed) in enumerate(zip(nominal, actual)):
        filename = f"checkpoint-{scheduled}.zip"
        payload = f"fake saved checkpoint {index}".encode()
        (tmp_path / filename).write_bytes(payload)
        excluded = 17 if scheduled == 2_000_000 else 0
        checkpoints.append({
            "nominal_steps": scheduled, "actual_steps": consumed,
            "optimized_steps": consumed - excluded, "excluded_steps": excluded,
            "optimizer_steps": index * 10, "file": filename,
            "sha256": hashlib.sha256(payload).hexdigest(),
        })

    manifest = _manifest()
    manifest["entries"].reverse()
    expected_ids = sorted(entry["scenario_id"] for entry in manifest["entries"])
    reward_config = SimpleNamespace(variant="sparse")
    loaded = []
    evaluated = []

    def fake_loader(path, *, device):
        assert device == "cpu"
        loaded.append(Path(path).name)
        return Path(path).name

    def fake_evaluate(model, **kwargs):
        index = next(i for i, checkpoint in enumerate(checkpoints) if checkpoint["file"] == model)
        assert kwargs["scenario_ids"] == expected_ids
        assert kwargs["reward_config"] is reward_config
        assert kwargs["model_seed"] == 189707373
        assert kwargs["model_seed_slot"] == 0
        evaluated.append(kwargs["model_id"])
        rows = []
        for case_index, scenario_id in enumerate(expected_ids):
            success = case_index < successes[index]
            death = successes[index] <= case_index < successes[index] + 10
            rows.append({
                "scenario_id": scenario_id, "model_seed_slot": 0,
                "success": success, "terminated": success or death,
                "truncated": not success and not death,
                "end_reason": "goal" if success else "death" if death else "timestep_limit",
                "episode_length": case_index % 4 + 1,
                "final_hp": 0 if death else 90,
                "damage_taken": 100 if death else 10,
                "fall_damage": 0, "hazard_contacts": 1, "enemy_contacts": 0,
                "wait_actions": 0, "invalid_moves": 0,
            })
        return rows

    monkeypatch.setattr(evaluator, "_evaluate_model", fake_evaluate)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = evaluator.evaluate_saved_checkpoints(
        run_dir=tmp_path, reward_config=reward_config, model_seed=189707373,
        model_seed_slot=0, validation_dir=tmp_path / "validation",
        validation_manifest=manifest, checkpoints=list(reversed(checkpoints)),
        model_loader=fake_loader,
    )

    assert loaded == evaluated == [checkpoint["file"] for checkpoint in checkpoints]
    assert len(result["episodes"]) == 700
    assert sum(row["success"] for row in result["episodes"]) == 210
    assert sum(row["episode_length"] for row in result["episodes"]) == 1750
    assert sum(row["death_count"] for row in result["checkpoints"]) == 70
    assert sum(row["timeout_count"] for row in result["checkpoints"]) == 420
    assert [row["checkpoint_step"] for row in result["checkpoints"]] == nominal
    assert [row["actual_training_steps"] for row in result["checkpoints"]] == actual
    assert [row["success_count"] for row in result["checkpoints"]] == successes
    assert all(row["n_expected"] == row["n_completed"] == 100 for row in result["checkpoints"])
    assert result["episodes"][-1]["optimized_training_steps"] == 1_999_983
    assert result["episodes"][-1]["excluded_training_steps"] == 17
    assert result["episodes"][-1]["checkpoint_sha256"] == checkpoints[-1]["sha256"]

    metrics = result["learning_metrics"]
    assert metrics["observed_checkpoints"] == nominal
    assert metrics["missing_or_partial_checkpoints"] == []
    assert metrics["reason"] is None
    assert metrics["coordinate"] == "actual_consumed_interactions"
    assert metrics["normalized_aulc"] == pytest.approx(0.382425)
    assert metrics["time_to_80_successes"] is None
    assert metrics["threshold_status"] == "censored"
    assert metrics["censoring_timestep"] == 2_000_000
    assert [point["actual_training_steps"] for point in metrics["checkpoint_coordinates"]] == actual
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
