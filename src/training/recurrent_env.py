'''
Adapt the published TRAIN collection to the shared environment without changing its mechanics.
'''
from pathlib import Path
import hashlib
import json
import re

import gymnasium as gym

from src.configs.environment_config import MapConfig
from src.environment.gator_env import GatorEnv
from src.environment.enemy import PATROL_BEHAVIOR_VERSION
from src.environment.scenario_collections import load_collection_manifest
from src.environment.scenario_serialization import digest, load_scenario, scenario_to_dict


# --- HELPER FUNCTIONS --- #


def read_json(path):
    '''
    Read a JSON record, accepting the optional UTF-8 marker used by Windows tools.
    '''
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    '''
    Return the SHA-256 of the file's original bytes.
    '''
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def composition_for(directory, manifest):
    '''
    Verify the original collection identity for every entry in composed TRAIN900.
    '''
    if not manifest["code_version"].startswith("screen-composition:"):
        return None

    value = read_json(Path(directory) / "entry_provenance.json")
    unsigned = dict(value)
    if unsigned.pop("checksum", None) != digest(unsigned):
        raise ValueError("Composition checksum mismatch")
    if (
        manifest["code_version"] != "screen-composition:" + value["checksum"]
        or set(value["entries"]) != {entry["scenario_id"] for entry in manifest["entries"]}
    ):
        raise ValueError("Composition identity mismatch")
    return value


def verify_collection(directory, split, count=None):
    '''
    Validate saved scenarios and provenance without resetting or stepping an environment.
    '''
    directory = Path(directory)
    manifest = load_collection_manifest(directory)
    entries = manifest["entries"]
    if manifest["split"] != split or (count is not None and len(entries) != count):
        raise ValueError("Collection split/count mismatch")
    if len({entry["map_id"] for entry in entries}) != len(entries):
        raise ValueError("Duplicate maps in collection")

    composition = composition_for(directory, manifest)
    mechanics = None
    files = {"manifest.json": sha256(directory / "manifest.json")}
    if composition:
        files["entry_provenance.json"] = sha256(directory / "entry_provenance.json")

    for entry in entries:
        if not re.fullmatch(r"scn_[0-9a-f]{64}", entry["scenario_id"]):
            raise ValueError("Invalid scenario ID")
        path = directory / (entry["scenario_id"] + ".json")

        # The shared parser verifies schema, snapshot checksum, witness and mechanics.
        record = scenario_to_dict(load_scenario(path))
        keys = ("collection_id", "split", "code_version")
        expected = (
            composition["entries"][entry["scenario_id"]]
            if composition
            else {key: manifest[key] for key in keys}
        )
        if (
            record["scenario_id"] != entry["scenario_id"]
            or record["checksum"] != entry["checksum"]
            or "map_" + digest(record["map"]) != entry["map_id"]
            or record["provenance"]["area_band"] != entry["area_band"]
            or {key: record["provenance"][key] for key in keys} != expected
            or record["provenance"]["split"] != split
        ):
            raise ValueError("Scenario/collection identity mismatch")
        if not 1 <= record["horizon"] <= 400:
            raise ValueError("Complete-episode collector requires horizons at most 400")
        if (
            record["enemy_spec"] is not None
            and record["enemy_spec"]["behavior"] != PATROL_BEHAVIOR_VERSION
        ):
            raise ValueError("Training/validation require the existing patrol behavior")
        if mechanics is not None and record["environment_config"] != mechanics:
            raise ValueError("Collection contains inconsistent environment mechanics")

        mechanics = record["environment_config"]
        files[path.name] = sha256(path)

    return manifest, {
        "path": str(directory.resolve()),
        "count": len(entries),
        "manifest_checksum": manifest["checksum"],
        "files_sha256": files,
        "environment_config": mechanics,
    }


# --- Classes --- #


class RecurrentGatorEnv(GatorEnv):
    '''
    Load composed TRAIN900 snapshots through the existing GatorEnv checks.
    '''

    def _load_saved_scenario(self, scenario_id):
        manifest = self._scenario_manifest
        if not manifest["code_version"].startswith("screen-composition:"):
            return super()._load_saved_scenario(scenario_id)
        if not hasattr(self, "_composition"):
            self._composition = composition_for(self._scenario_dir, manifest)

        provenance = self._composition["entries"][scenario_id]
        if provenance["split"] != manifest["split"]:
            raise ValueError("Mixed split composition forbidden")

        # Each saved snapshot retains its original collection and code-version labels.
        self._scenario_manifest = {**manifest, **provenance}
        try:
            super()._load_saved_scenario(scenario_id)
        finally:
            self._scenario_manifest = manifest


class RecurrentEnv(gym.Wrapper):
    '''
    Cycle the supplied training order and expose raw rewards and true episode boundaries.
    '''

    def __init__(self, env, order=None, reward_scale=0.01):
        super().__init__(env)
        self.order = tuple(order) if order is not None else None
        self.reward_scale = reward_scale
        self.episodes_started = self.consumed = 0
        self.scenario_exposure = {}

    def reset(self, *, seed=None, options=None):
        if self.order is not None:
            if options:
                raise ValueError("Training schedule cannot be overridden")
            options = {
                "scenario_id": self.order[self.episodes_started % len(self.order)]
            }

        observation, info = self.env.reset(seed=seed, options=options)
        self.parent_id = info["scenario_id"]
        self.episodes_started += 1
        exposure = self.scenario_exposure.setdefault(
            self.parent_id, {"episode_starts": 0, "completed_episodes": 0, "steps": 0}
        )
        exposure["episode_starts"] += 1
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.consumed += 1
        exposure = self.scenario_exposure[self.parent_id]
        exposure["steps"] += 1
        if terminated or truncated:
            exposure["completed_episodes"] += 1
        info = dict(
            info,
            raw_environment_reward=float(reward),
            parent_id=self.parent_id,
            true_terminated=bool(terminated),
            true_truncated=bool(truncated),
        )

        # Only learning receives scaled rewards; evaluation records the original reward.
        scale = self.reward_scale if self.order is not None else 1.0
        return observation, float(reward) * scale, terminated, truncated, info


def make_env(directory, reward_config, order=None, reward_scale=0.01):
    '''
    Construct a recurrent training or evaluation environment over saved scenarios.
    '''
    env = RecurrentGatorEnv(
        scenario_collection_dir=directory,
        map_config=MapConfig(map_mode="procedural"),
        reward_config=reward_config,
    )
    return RecurrentEnv(env, order, reward_scale)
