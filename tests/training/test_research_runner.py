'''
Check recurrent construction, geometry, accounting, and checkpoint persistence.
'''

import hashlib
import json
import random

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces

from src.training import run_research as runner
from src.training.geometry_features import GeometryExtractorV1, SPATIAL_KEYS
from src.training.recurrent_complete_episode import balanced_sizes, final_prefix_count


def observation_space(elevation_maximum=4):
    channels = {
        key: spaces.Box(
            0, elevation_maximum if key == "elevation" else 1,
            shape=(4, 4), dtype=np.int8,
        )
        for key in SPATIAL_KEYS
    }
    channels["agent_hp"] = spaces.Box(0, 100, shape=(1,), dtype=np.float32)
    return spaces.Dict(channels)


class SpacesOnlyEnv(gym.Env):
    observation_space = observation_space()
    action_space = spaces.Discrete(5)

    def reset(self, **kwargs):
        raise AssertionError("Construction must not reset an environment")

    def step(self, action):
        raise AssertionError("Construction must not step an environment")


def test_balanced_minibatches_cover_every_real_transition():
    for count, expected in (
        (2, [2]), (125, [125]), (126, [63, 63]),
        (1000, [125] * 8), (1001, [112] * 2 + [111] * 7),
        (1399, [117] * 7 + [116] * 5),
    ):
        assert balanced_sizes(count) == expected
    with pytest.raises(ValueError):
        balanced_sizes(1)


def test_final_tail_excludes_only_unusable_episode_prefixes():
    cases = [
        ([False, True], (2, 0, "none")),
        ([False, True, False, False], (2, 2, "unfinished_final_episode_prefix")),
        ([False, False], (0, 2, "no_completed_episode_prefix")),
        ([True], (0, 1, "completed_prefix_singleton")),
        ([True, False], (0, 2, "completed_prefix_singleton_and_partial_episode")),
        ([True, True, False], (2, 1, "unfinished_final_episode_prefix")),
    ]
    for dones, expected in cases:
        assert final_prefix_count(dones) == expected


def test_geometry_normalizes_observations_and_respects_padding():
    extractor = GeometryExtractorV1(observation_space())
    observations = {key: torch.zeros((2, 4, 4)) for key in SPATIAL_KEYS}
    observations["map_mask"][:, :2, :3] = 1
    observations["agent_occupancy"][:, 1, 1] = 1
    observations["goal"][:, 0, 2] = 1
    observations["elevation"][:, 1, 1] = 2
    observations["elevation"][:, 1, 2] = 4
    observations["agent_hp"] = torch.tensor([[50.0], [100.0]])
    observations["enemy_occupancy"][1, 0, 0] = 1
    geometry = extractor.geometry_features(observations)
    columns = {
        name: geometry[:, index]
        for index, name in enumerate(extractor.geometry_feature_names)
    }
    for name, expected in {
        "height": [0.5, 0.5], "right_height_delta": [0.5, 0.5],
        "down_boundary": [1.0, 1.0], "down_height_delta": [0.0, 0.0],
        "map_width": [0.75, 0.75], "map_height": [0.5, 0.5],
        "hp_fraction": [0.5, 1.0], "enemy_present": [0.0, 1.0],
        "enemy_dx": [0.0, -0.5], "enemy_dy": [0.0, -1.0],
    }.items():
        torch.testing.assert_close(columns[name], torch.tensor(expected))
    assert geometry.shape == (2, 35)
    with torch.no_grad():
        encoded = extractor(observations)
    assert encoded.shape == (2, 99)
    assert torch.isfinite(encoded).all()


def test_geometry_accepts_flat_elevation_and_rejects_invalid_shapes_or_hp():
    flat = GeometryExtractorV1(observation_space(elevation_maximum=0))
    assert flat.elevation_maximum.item() == 1.0
    bad_shape = observation_space()
    bad_shape["goal"] = spaces.Box(0, 1, shape=(3, 4), dtype=np.int8)
    with pytest.raises(ValueError, match="same two-dimensional shape"):
        GeometryExtractorV1(bad_shape)
    bad_hp = observation_space()
    bad_hp["agent_hp"] = spaces.Box(0, 0, shape=(1,), dtype=np.float32)
    with pytest.raises(ValueError, match="HP requires finite positive"):
        GeometryExtractorV1(bad_hp)


def test_recurrent_model_uses_exact_settings_without_environment_calls(tmp_path):
    model = runner.build_model(SpacesOnlyEnv(), seed=123)
    expected = dict(
        n_steps=1000, batch_size=125, n_epochs=10,
        learning_rate=0.0003, gamma=0.99, gae_lambda=0.95,
        ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
        normalize_advantage=True, target_kl=None, n_envs=1,
    )
    for name, value in expected.items():
        assert getattr(model, name) == value
    assert model.clip_range(1.0) == 0.2
    assert model.clip_range_vf is None
    assert not model.use_sde
    assert model.device.type == "cpu"
    assert model.rollout_buffer.capacity == 1399
    assert model.max_episode_steps == 400
    assert model.num_timesteps == model.train_calls == model.optimizer_steps == 0
    policy = model.policy
    assert isinstance(policy.features_extractor, GeometryExtractorV1)
    assert policy.net_arch == {"pi": [64, 64], "vf": [64, 64]}
    assert policy.share_features_extractor and not policy.normalize_images
    assert not policy.shared_lstm and policy.enable_critic_lstm
    assert policy.lstm_actor is not policy.lstm_critic
    for lstm in (policy.lstm_actor, policy.lstm_critic):
        assert lstm.hidden_size == 64 and lstm.num_layers == 1

    checkpoints = runner.Checkpoints(tmp_path, [0])
    checkpoints.save(model, 0)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    runner._verify_reload(model, tmp_path / checkpoints.records[0]["file"])
    assert random.getstate() == python_rng
    restored_numpy_rng = np.random.get_state()
    assert restored_numpy_rng[0] == numpy_rng[0]
    np.testing.assert_array_equal(restored_numpy_rng[1], numpy_rng[1])
    assert restored_numpy_rng[2:] == numpy_rng[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng)


def test_checkpoints_wait_for_updates_and_preserve_exact_final_cap(tmp_path):
    '''
    Save crossed thresholds after updates and record the final discarded prefix.
    '''
    checkpoints = runner.Checkpoints(tmp_path, [0, 100, 250, 400])
    model = SimpleNamespace(
        num_timesteps=0, total_included=0, total_excluded=0,
        optimizer_steps=0, train_calls=0, last_batch={"train_performed": False},
    )
    model.save = lambda stream: stream.write(str(model.num_timesteps).encode())
    checkpoints.save(model, 0)

    model.num_timesteps = 99
    model.last_batch["train_performed"] = True
    checkpoints.observe(model)
    assert len(checkpoints.records) == 1

    model.num_timesteps = 110
    model.last_batch["train_performed"] = False
    checkpoints.observe(model)
    assert len(checkpoints.records) == 1

    model.total_included = 110
    model.optimizer_steps = 10
    model.train_calls = 1
    model.last_batch["train_performed"] = True
    checkpoints.observe(model)
    checkpoints.observe(model)
    assert [(row["nominal_steps"], row["actual_steps"]) for row in checkpoints.records] == [
        (0, 0), (100, 110),
    ]

    model.num_timesteps = model.total_included = 260
    model.optimizer_steps = 20
    model.train_calls = 2
    checkpoints.observe(model)
    assert checkpoints.records[-1]["nominal_steps"] == 250
    assert checkpoints.records[-1]["actual_steps"] == 260

    model.num_timesteps = 400
    model.total_excluded = 140
    model.last_batch["train_performed"] = False
    checkpoints.observe(model)
    assert len(checkpoints.records) == 3
    checkpoints.save(model, 400)

    final = checkpoints.records[-1]
    assert (final["nominal_steps"], final["actual_steps"]) == (400, 400)
    assert (final["optimized_steps"], final["excluded_steps"]) == (260, 140)
    assert (final["optimizer_steps"], final["train_calls"]) == (20, 2)
    payload = (tmp_path / final["file"]).read_bytes()
    assert payload == b"400"
    assert final["sha256"] == hashlib.sha256(payload).hexdigest()
    assert json.loads((tmp_path / "checkpoints.json").read_text())["checkpoints"] == checkpoints.records


@pytest.mark.parametrize("permanent_failure", [False, True])
def test_atomic_write_retries_without_replacing_the_previous_file(tmp_path, monkeypatch, permanent_failure):
    '''
    Preserve the prior file during access failures and stop after three attempts.
    '''
    path = tmp_path / "checkpoint.zip"
    path.write_bytes(b"previous")
    replace = runner.os.replace
    attempts = []
    delays = []

    def replace_after_retry(source, destination):
        attempts.append((source, destination))
        assert path.read_bytes() == b"previous"
        if permanent_failure or len(attempts) < 3:
            raise PermissionError("temporary file access failure")
        replace(source, destination)

    monkeypatch.setattr(runner.os, "replace", replace_after_retry)
    monkeypatch.setattr(runner.time, "sleep", delays.append)
    if permanent_failure:
        with pytest.raises(PermissionError, match="temporary file access failure"):
            runner._atomic_write(path, lambda stream: stream.write(b"replacement"))
        assert path.read_bytes() == b"previous"
    else:
        runner._atomic_write(path, lambda stream: stream.write(b"replacement"))
        assert path.read_bytes() == b"replacement"
    assert len(attempts) == 3
    assert delays == [0.1, 0.2]
