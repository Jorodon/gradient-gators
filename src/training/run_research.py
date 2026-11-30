from __future__ import annotations

import argparse
import json
import hashlib
import math
import os
import platform
import random
import subprocess
import sys
import time
import uuid

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from src.configs.training_config import RewardConfig
from src.training.recurrent_env import make_env, read_json, sha256, verify_collection

# Root path for repository
REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "configs/recurrent_protocol.json"

# --- HELPER FUNCTIONS --- #


def _load_protocol() -> dict:
    '''
    Reads the frozen recurrent settings and paired dataset and seed identities.
    '''
    return read_json(PROTOCOL_PATH)


def _code_revision() -> dict:
    '''
    Records the code revision and whether the current working tree has changes.
    '''
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    return {"git_sha": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain"))}


def _atomic_write(path: Path, writer) -> None:
    '''
    Saves a file with bounded retries for temporary Windows file access failures.
    '''
    temporary = path.with_name(path.name + ".tmp")
    for attempt in range(3):
        try:
            with temporary.open("wb") as stream:
                writer(stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.1 * (attempt + 1))


def _write_manifest(path: Path, data: dict) -> None:
    '''
    Helper function for saving experiment records safely.
    '''
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(payload))


def _verify_inputs(data_root: Path, protocol: dict, seed: dict) -> tuple[dict, dict, list[str]]:
    '''
    Verifies the published TRAIN900, learning100 and paired training schedule.
    '''
    manifests, receipts = {}, {}
    for name, expected in protocol["datasets"].items():
        directory = data_root / expected["directory"]
        if sha256(directory / "manifest.json") != expected["manifest_sha256"]:
            raise ValueError(f"Incorrect frozen {name} manifest")
        manifest, receipt = verify_collection(directory, expected["split"], expected["count"])
        if (manifest["checksum"] != expected["manifest_checksum"]
                or manifest["collection_id"] != expected["collection_id"]
                or manifest["code_version"] != expected["code_version"]):
            raise ValueError(f"Incorrect frozen {name} collection identity")
        if expected.get("composition_sha256") and receipt["files_sha256"].get("entry_provenance.json") != expected["composition_sha256"]:
            raise ValueError("Incorrect TRAIN900 composition")
        manifests[name], receipts[name] = manifest, receipt

    train, validation = manifests["train"], manifests["learning"]
    for field in ("scenario_id", "map_id"):
        if {entry[field] for entry in train["entries"]} & {entry[field] for entry in validation["entries"]}:
            raise ValueError(f"TRAIN/learning-validation overlap: {field}")
    if receipts["train"]["environment_config"] != receipts["learning"]["environment_config"]:
        raise ValueError("TRAIN and learning-validation mechanics differ")

    schedule_path = data_root / seed["schedule_file"]
    if sha256(schedule_path) != seed["schedule_sha256"]:
        raise ValueError("Incorrect frozen schedule for the selected seed slot")
    schedule = read_json(schedule_path)
    order = schedule["orders"][0]
    if (schedule["seed"] != seed["schedule_seed"]
            or schedule["collection_checksum"] != train["checksum"]
            or len(order) != len(train["entries"])
            or set(order) != {entry["scenario_id"] for entry in train["entries"]}):
        raise ValueError("Training schedule does not cover the frozen collection")
    return manifests, receipts, order


def _reward_config(protocol: dict, reward: str) -> RewardConfig:
    '''
    Loads the original reward coefficients without changing their formulas.
    '''
    binding = protocol["reward_manifest"]
    text = (REPO_ROOT / binding["path"]).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != binding["sha256"]:
        raise ValueError("Frozen reward manifest checksum mismatch")
    manifest = json.loads(text)
    coefficients = dict(manifest["variants"][reward])
    if (manifest["status"] != "frozen" or coefficients.pop("formula_version") != "v1"
            or manifest["ppo_gamma"] != protocol["ppo"]["gamma"]):
        raise ValueError("Reward manifest does not match the recurrent protocol")
    return RewardConfig(variant=reward, **coefficients)


def build_model(env, seed: int, protocol: dict | None = None):
    '''
    Constructs the frozen recurrent model without resetting or stepping an environment.
    '''
    import torch
    from src.training.geometry_features import GeometryExtractorV1
    from src.training.recurrent_complete_episode import CompleteEpisodeRecurrentPPO

    protocol = protocol or _load_protocol()
    runtime = protocol["runtime"]
    actual = {name: version(name) for name in runtime["versions"]}
    if actual != runtime["versions"]:
        raise RuntimeError(f"Install requirements.txt; expected {runtime['versions']}, got {actual}")
    torch.set_num_threads(runtime["torch_threads"])
    if torch.get_num_interop_threads() != runtime["torch_threads"]:
        torch.set_num_interop_threads(runtime["torch_threads"])

    return CompleteEpisodeRecurrentPPO(
        protocol["policy_name"], env, seed=seed, device=runtime["device"], verbose=0,
        max_episode_steps=protocol["collector"]["maximum_episode_steps"], **protocol["ppo"],
        policy_kwargs=dict(protocol["policy"], features_extractor_class=GeometryExtractorV1),
    )


class Checkpoints:
    '''
    Saves completed updates at the nominal schedule and records actual interaction counts.
    '''
    def __init__(self, output: Path, steps: list[int]):
        self.output = output
        self.steps = steps
        self.records = []
        (output / "checkpoints").mkdir()

    def save(self, model, nominal_steps: int) -> None:
        path = self.output / "checkpoints" / f"model_{nominal_steps}.zip"
        _atomic_write(path, model.save)
        self.records.append({
            "nominal_steps": nominal_steps, "actual_steps": int(model.num_timesteps),
            "optimized_steps": model.total_included, "excluded_steps": model.total_excluded,
            "optimizer_steps": model.optimizer_steps, "train_calls": model.train_calls,
            "file": path.relative_to(self.output).as_posix(), "sha256": sha256(path),
        })
        _write_manifest(self.output / "checkpoints.json", {"checkpoints": self.records})

    def observe(self, model) -> None:
        if not model.last_batch["train_performed"]:
            return
        saved = {entry["nominal_steps"] for entry in self.records}
        for step in self.steps[1:-1]:
            if step <= model.num_timesteps and step not in saved:
                self.save(model, step)


def _verify_reload(model, checkpoint: Path) -> None:
    '''
    Verifies saved policy parameters without consuming environment transitions.
    '''
    import numpy as np
    import torch
    from src.training.recurrent_complete_episode import CompleteEpisodeRecurrentPPO

    rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    try:
        loaded = CompleteEpisodeRecurrentPPO.load(checkpoint, device="cpu")
        original, restored = model.policy.state_dict(), loaded.policy.state_dict()
        if original.keys() != restored.keys() or not all(torch.equal(value, restored[key]) for key, value in original.items()):
            raise RuntimeError("Saved model parameter reload mismatch")
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.random.set_rng_state(rng[2])


# --- RESEARCH RUNNER --- #


def run(data_root: Path, output: Path, reward: str, seed_slot: int = 0,
        smoke_steps: int | None = None, check_only: bool = False) -> dict:
    '''
    Runs one recurrent policy with frozen inputs, or verifies construction without training.
    '''
    import pandas as pd
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv
    from src.evaluation.checkpoint_evaluation import evaluate_saved_checkpoints

    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    protocol = _load_protocol()
    if seed_slot not in range(len(protocol["seeds"])) or reward not in protocol["reward_variants"]:
        raise ValueError("Select a declared reward and model seed slot")
    if smoke_steps is not None and not 2000 <= smoke_steps <= 10000:
        raise ValueError("Smoke checks require 2,000 to 10,000 interactions")
    if output.exists():
        raise FileExistsError(f"Output must be new: {output}")
    if output.is_relative_to(data_root):
        raise ValueError("Output must be outside the downloaded dataset directory")

    seed = protocol["seeds"][seed_slot]
    manifests, receipts, order = _verify_inputs(data_root, protocol, seed)
    reward_config = _reward_config(protocol, reward)
    budget = smoke_steps or protocol["total_timesteps"]
    steps = [0, budget] if smoke_steps else protocol["checkpoint_steps"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "batches").mkdir()
    status = dict(status="initializing", mode="smoke" if smoke_steps else "frozen_method",
                  consumed=0, optimized=0, excluded=0, evaluation_episodes=0,
                  check_only=check_only, run_id=f"recurrent_{reward}_s{seed_slot}_{uuid.uuid4().hex[:8]}")
    env = model = None

    try:
        source_hashes = {path.relative_to(REPO_ROOT).as_posix(): sha256(path)
                         for path in sorted((REPO_ROOT / "src").rglob("*.py"))}
        _write_manifest(output / "config.json", dict(
            protocol=protocol, protocol_sha256=sha256(PROTOCOL_PATH), seed=seed,
            reward=asdict(reward_config), total_timesteps=budget, checkpoint_steps=steps,
            data_root=str(data_root), output=str(output), source_sha256=source_hashes,
            code=_code_revision(), software={name: version(name) for name in protocol["runtime"]["versions"]},
            python=platform.python_version(), platform=platform.platform(),
            output_scope="new single-policy run; not the original published campaign",
        ))
        _write_manifest(output / "datasets.json", receipts)
        _write_manifest(output / "schedule.json", dict(seed=seed["schedule_seed"], order=order))
        training_env = make_env(
            data_root / protocol["datasets"]["train"]["directory"], reward_config, order,
            reward_scale=protocol["training_reward_scale"],
        )
        env = DummyVecEnv([lambda: training_env])
        model = build_model(env, seed["model_seed"], protocol)
        model.set_logger(configure(str(output), []))
        checkpoints = Checkpoints(output, steps)
        checkpoints.save(model, 0)
        _verify_reload(model, output / checkpoints.records[0]["file"])

        if check_only:
            status.update(status="checked", parameter_reload_matched=True,
                          reset_calls=0, step_calls=0, learn_calls=0)
        else:
            def updated(current):
                batch = dict(current.last_batch)
                batch["training_metrics"] = {key: float(value) for key, value in current.logger.name_to_value.items()
                                             if key.startswith("train/")}
                explained_variance = batch["training_metrics"].get("train/explained_variance")
                if explained_variance is not None and not math.isfinite(explained_variance):
                    batch["training_metrics"]["train/explained_variance"] = None
                _write_manifest(output / "batches" / f'{batch["collection_batch"]:06d}.json', batch)
                checkpoints.observe(current)
                status.update(status="training", consumed=int(current.num_timesteps),
                              optimized=current.total_included, excluded=current.total_excluded,
                              optimizer_steps=current.optimizer_steps, train_calls=current.train_calls)
                _write_manifest(output / "status.json", status)
                _write_manifest(output / "exposure.json", training_env.scenario_exposure)

            model.update_sink = updated
            _write_manifest(output / "status.json", dict(status, status="training"))
            model.learn(total_timesteps=budget)
            if model.num_timesteps != budget or model.total_included + model.total_excluded != budget:
                raise RuntimeError("Final interaction accounting mismatch")
            if not model.train_calls:
                raise RuntimeError("No recurrent optimizer update completed")

            # The exact endpoint includes any consumed final prefix excluded from optimization.
            checkpoints.save(model, budget)
            _verify_reload(model, output / checkpoints.records[-1]["file"])
            status.update(status="evaluating", parameter_reload_matched=True)
            _write_manifest(output / "status.json", status)
            evaluation = evaluate_saved_checkpoints(
                run_dir=output, reward_config=reward_config, model_seed=seed["evaluation_seed"],
                model_seed_slot=seed_slot, validation_dir=data_root / protocol["datasets"]["learning"]["directory"],
                validation_manifest=manifests["learning"], checkpoints=checkpoints.records,
                smoke=smoke_steps is not None,
            )
            for name, rows in (("checkpoint_evaluation_episodes", evaluation["episodes"]),
                               ("checkpoint_learning_metrics", evaluation["checkpoints"])):
                payload = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
                _atomic_write(output / f"{name}.csv", lambda stream, data=payload: stream.write(data))
            _write_manifest(output / "checkpoint_learning_metrics.json", evaluation["learning_metrics"])
            status.update(status="complete", evaluation_episodes=len(evaluation["episodes"]),
                          evaluation_interactions=sum(row["episode_length"] for row in evaluation["episodes"]))

        _write_manifest(output / "status.json", status)
        return status
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        if env is not None:
            status["consumed"] = env.envs[0].consumed
        if model is not None:
            status.update(optimized=model.total_included, excluded=model.total_excluded,
                          optimizer_steps=model.optimizer_steps,
                          unaccounted=status["consumed"] - model.total_included - model.total_excluded)
        try:
            _write_manifest(output / "status.json", status)
        except OSError as write_error:
            print(f"Could not persist failure receipt: {write_error}", file=sys.stderr)
        raise
    finally:
        if env is not None:
            env.close()


def main(argv=None) -> None:
    '''
    Starts a recurrent research run using the published data release.
    '''
    parser = argparse.ArgumentParser(description="Train one policy with the frozen recurrent PPO method")
    parser.add_argument("--data-root", required=True, type=Path,
                        help="Extracted recurrent_ppo_frozen_protocol_v1_data folder")
    parser.add_argument("--output", required=True, type=Path, help="New output directory outside the dataset")
    parser.add_argument("--reward", required=True, choices=_load_protocol()["reward_variants"])
    parser.add_argument("--seed-slot", type=int, choices=range(5), default=0)
    parser.add_argument("--check-only", action="store_true", help="Construct, save and reload; no training or evaluation")
    parser.add_argument("--smoke-steps", type=int, help="Separate 2,000–10,000-step installation check")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.data_root, args.output, args.reward, args.seed_slot,
                         args.smoke_steps, args.check_only), sort_keys=True))


if __name__ == "__main__":
    main()
