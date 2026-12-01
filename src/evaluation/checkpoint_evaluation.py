'''
Evaluate saved recurrent checkpoints and return their frozen validation records.
'''

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from research_support.dashboard_reference.metrics.research_metrics import (
    learning_metrics as recurrent_learning_metrics,
)
from research_support.dashboard_reference.protocols import (
    RECURRENT_PROTOCOL_ID,
    get_protocol,
    validate_training_steps,
)
from src.configs.training_config import RewardConfig
from src.evaluation.research_logging import ResearchEpisodeLogger
from src.training.recurrent_env import make_env


# Historical defaults remain available to existing pure metric callers.
DEFAULT_TRAINING_BUDGET = 250_000
CHECKPOINT_VALIDATION_SIZE = 100


def validate_checkpoint_validation_manifest(
    validation_manifest: Mapping[str, Any],
    *,
    train_manifest: Mapping[str, Any] | None = None,
    expected_count: int = CHECKPOINT_VALIDATION_SIZE,
) -> tuple[str, ...]:
    """Validates frozen collection used for checkpoint evaluation.

    Args:
        validation_manifest: Loaded CHECKPOINT_VALIDATION manifest.
        train_manifest: Optional TRAIN manifest used to check split overlap.
        expected_count: Req number of heldout scenarios.

    Returns:
        tuple[str, ...]: Scenario IDs in manifest order.

    Raises:
        ValueError: If the manifest is not  valid heldout eval set.
    """
    if validation_manifest.get("split") != "CHECKPOINT_VALIDATION":
        raise ValueError("Checkpoint evaluation requires CHECKPOINT_VALIDATION manifest")

    entries = validation_manifest.get("entries")
    if not isinstance(entries, list) or len(entries) != expected_count:
        raise ValueError(
            f"Checkpoint evaluation requires exactly {expected_count} validation scenarios"
        )

    scenario_ids = tuple(entry.get("scenario_id") for entry in entries)
    map_ids = tuple(entry.get("map_id") for entry in entries)
    if (
        any(not isinstance(value, str) or not value for value in scenario_ids)
        or len(set(scenario_ids)) != len(scenario_ids)
        or any(not isinstance(value, str) or not value for value in map_ids)
        or len(set(map_ids)) != len(map_ids)
    ):
        raise ValueError("Checkpoint validation scenarios must have unique IDs + maps")

    if train_manifest is not None:
        train_ids = {entry["scenario_id"] for entry in train_manifest["entries"]}
        train_maps = {entry["map_id"] for entry in train_manifest["entries"]}
        if train_ids.intersection(scenario_ids):
            raise ValueError("TRAIN and checkpoint validation scenario IDs overlap")
        if train_maps.intersection(map_ids):
            raise ValueError("TRAIN and checkpoint validation maps overlap")

    return scenario_ids


def _metric_point(point: Mapping[str, Any] | Sequence[float]) -> tuple[int, float]:
    """Normalize learning  curve point for the public metric helpers."""
    if isinstance(point, Mapping):
        timestep = point["checkpoint_timestep"]
        if "success_rate" in point:
            success_rate = point["success_rate"]
        else:
            success_rate = point["success_count"] / point["scenario_count"]
    else:
        timestep, success_rate = point

    if type(timestep) is not int or timestep < 0:
        raise ValueError("Checkpoint timesteps must be non negative integers")
    if not isinstance(success_rate, (int, float)) or not math.isfinite(success_rate):
        raise ValueError("Success rates must be finite numbers")
    if not 0 <= success_rate <= 1:
        raise ValueError("Success rates must be between zero & one")
    return timestep, float(success_rate)


def calculate_normalized_aulc(
    points: Iterable[Mapping[str, Any] | Sequence[float]],
    *,
    training_budget: int = DEFAULT_TRAINING_BUDGET,
) -> float:
    """Calculates normalized success AULC from observed checkpoints only.

    The trapezoids use adjacent observed checkpoints / the result is divided
    by the full training budget (missing checkpoints are not synthesized).

    Args:
        points: Checkpoint points as mappings or (timestep, success_rate).
        training_budget: Max timestep used for normalization.

    Returns:
        float: Normalized area under the success curve.

    Raises:
        ValueError: If points or the training budget are invalid.
    """
    if type(training_budget) is not int or training_budget <= 0:
        raise ValueError("training_budget must be positive integer")

    observed = sorted(_metric_point(point) for point in points)
    if len({timestep for timestep, _ in observed}) != len(observed):
        raise ValueError("Learning curve points must have unique timesteps")
    if any(timestep > training_budget for timestep, _ in observed):
        raise ValueError("Checkpoint timestep exceeds training budget")

    area = sum(
        (right_timestep - left_timestep) * (left_rate + right_rate) / 2
        for (left_timestep, left_rate), (right_timestep, right_rate) in zip(
            observed, observed[1:]
        )
    )
    return area / training_budget


def _aggregate_checkpoint_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint: Mapping[str, Any],
    validation_manifest: Mapping[str, Any],
    model_seed: int,
) -> dict[str, Any]:
    """Aggregate detailed episode rows for one saved checkpoint."""
    scenario_count = len(rows)
    success_count = sum(bool(row["success"]) for row in rows)
    return {
        "checkpoint_timestep": int(checkpoint["training_steps"]),
        "checkpoint_file": checkpoint["file"],
        "checkpoint_sha256": checkpoint.get("sha256", ""),
        "model_seed": model_seed,
        "model_seed_slot": rows[0].get("model_seed_slot"),
        "validation_collection_id": validation_manifest["collection_id"],
        "validation_collection_checksum": validation_manifest["checksum"],
        "scenario_count": scenario_count,
        "success_count": success_count,
        "success_rate": success_count / scenario_count,
        "death_count": sum(row["end_reason"] == "death" for row in rows),
        "timeout_count": sum(
            bool(row["truncated"]) or row["end_reason"] == "timestep_limit"
            for row in rows
        ),
        "mean_episode_length": sum(row["episode_length"] for row in rows) / scenario_count,
        "mean_final_hp": sum(
            float(row["final_hp"] or 0.0) for row in rows
        ) / scenario_count,
        "total_damage_taken": sum(row["damage_taken"] for row in rows),
        "total_fall_damage": sum(row["fall_damage"] for row in rows),
        "total_hazard_contacts": sum(row["hazard_contacts"] for row in rows),
        "total_enemy_contacts": sum(row["enemy_contacts"] for row in rows),
        "total_wait_actions": sum(row["wait_actions"] for row in rows),
        "total_invalid_moves": sum(row["invalid_moves"] for row in rows),
    }


def _evaluate_model(
    model: Any,
    *,
    reward_config: RewardConfig,
    model_seed: int,
    model_seed_slot: int,
    validation_dir: Path,
    scenario_ids: Sequence[str],
    experiment_id: str,
    model_id: str,
) -> list[dict[str, Any]]:
    '''
    Evaluate selected scenarios with fresh recurrent state for each episode.

    The shared environment returns raw rewards during evaluation. Recurrent
    state is carried between actions, never between separate scenarios.
    '''
    validation_dir = Path(validation_dir)
    if hasattr(model, "policy") and hasattr(model.policy, "set_training_mode"):
        model.policy.set_training_mode(False)

    logger = ResearchEpisodeLogger(
        experiment_id=experiment_id,
        reward_type=reward_config.variant,
        training_seed=model_seed,
        environment_seed=model_seed,
        model_id=model_id,
    )
    env = make_env(validation_dir, reward_config)

    try:
        for episode_index, scenario_id in enumerate(scenario_ids):
            observation, reset_info = env.reset(
                seed=model_seed,
                options={"scenario_id": scenario_id},
            )
            logger.start_episode(episode=episode_index, reset_info=reset_info)
            state = None
            episode_start = np.ones(1, dtype=bool)
            horizon = reset_info["max_episode_steps"]
            if type(horizon) is not int or not 1 <= horizon <= 400:
                raise ValueError("Checkpoint evaluation requires a saved horizon from 1 to 400")

            for _ in range(horizon):
                action, state = model.predict(
                    observation,
                    state=state,
                    episode_start=episode_start,
                    deterministic=True,
                )
                action = int(np.asarray(action).item())
                observation, reward, terminated, truncated, info = env.step(action)
                if not math.isfinite(float(reward)):
                    raise FloatingPointError("Checkpoint evaluation returned a nonfinite reward")
                episode_start[:] = False
                logger.record_step(
                    action,
                    reward,
                    terminated,
                    truncated,
                    info,
                )
                if terminated or truncated:
                    break
            else:
                raise RuntimeError("Checkpoint evaluation exceeded its saved environment horizon")
    finally:
        env.close()

    return [
        dict(record.to_dict(), model_seed=model_seed, model_seed_slot=model_seed_slot,
             model_id=model_id)
        for record in logger.records
    ]


def evaluate_saved_checkpoints(
    *,
    run_dir: str | Path,
    reward_config: RewardConfig,
    model_seed: int,
    model_seed_slot: int,
    validation_dir: str | Path,
    validation_manifest: Mapping[str, Any],
    checkpoints: Sequence[Mapping[str, Any]],
    smoke: bool = False,
    model_loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    '''
    Verify saved models and return episode, checkpoint and learning records.

    Primary evaluation uses all 100 scenarios at the seven frozen checkpoints.
    Smoke evaluation uses only the first two sorted scenario IDs and cannot
    establish primary learning metrics. The caller owns all output writes.
    '''
    run_dir = Path(run_dir).resolve()
    scenario_ids = sorted(validate_checkpoint_validation_manifest(validation_manifest))
    if smoke:
        scenario_ids = scenario_ids[:2]
    if not checkpoints:
        raise ValueError("At least one saved checkpoint is required")

    verified = []
    seen_steps: set[int] = set()
    for checkpoint in checkpoints:
        for key in ("nominal_steps", "actual_steps", "optimized_steps", "excluded_steps", "optimizer_steps"):
            if type(checkpoint.get(key)) is not int or checkpoint[key] < 0:
                raise ValueError(f"Checkpoint {key} must be a nonnegative integer")
        nominal = checkpoint["nominal_steps"]
        if nominal in seen_steps:
            raise ValueError("Run contains duplicate checkpoint timesteps")
        seen_steps.add(nominal)
        if (checkpoint["actual_steps"] < nominal
                or checkpoint["optimized_steps"] + checkpoint["excluded_steps"] != checkpoint["actual_steps"]):
            raise ValueError("Checkpoint interaction counts do not reconcile")
        if not smoke:
            validate_training_steps({
                "checkpoint_step": nominal,
                "actual_training_steps": checkpoint["actual_steps"],
                "optimized_training_steps": checkpoint["optimized_steps"],
            }, RECURRENT_PROTOCOL_ID)

        relative_file = checkpoint.get("file")
        expected_sha256 = checkpoint.get("sha256")
        if (not isinstance(relative_file, str) or not relative_file
                or Path(relative_file).is_absolute()):
            raise ValueError("Checkpoint file must be relative to the run directory")
        checkpoint_path = (run_dir / relative_file).resolve()
        if not checkpoint_path.is_relative_to(run_dir):
            raise ValueError("Checkpoint file leaves the run directory")
        if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(character not in "0123456789abcdef" for character in expected_sha256)):
            raise ValueError("Checkpoint requires a lowercase SHA-256 digest")
        if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"Checkpoint checksum mismatch: {relative_file}")
        verified.append((checkpoint, checkpoint_path))

    if not smoke and seen_steps != set(get_protocol(RECURRENT_PROTOCOL_ID)["grid"]):
        raise ValueError("Primary evaluation requires all seven frozen checkpoints")
    verified.sort(key=lambda item: item[0]["nominal_steps"])

    if model_loader is None:
        from src.training.recurrent_complete_episode import CompleteEpisodeRecurrentPPO
        model_loader = CompleteEpisodeRecurrentPPO.load

    episode_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    for checkpoint, checkpoint_path in verified:
        timestep = checkpoint["nominal_steps"]
        relative_file = checkpoint["file"]
        model = model_loader(str(checkpoint_path), device="cpu")
        rows = _evaluate_model(
            model,
            reward_config=reward_config,
            model_seed=model_seed,
            model_seed_slot=model_seed_slot,
            validation_dir=Path(validation_dir),
            scenario_ids=scenario_ids,
            experiment_id=f"{run_dir.name}-checkpoint-{timestep}",
            model_id=relative_file,
        )
        if [row["scenario_id"] for row in rows] != scenario_ids:
            raise RuntimeError("Checkpoint evaluation did not return every requested scenario in order")
        coordinates = {
            "checkpoint_step": timestep,
            "actual_training_steps": checkpoint["actual_steps"],
            "optimized_training_steps": checkpoint["optimized_steps"],
            "excluded_training_steps": checkpoint["excluded_steps"],
            "optimizer_steps": checkpoint["optimizer_steps"],
        }
        for row in rows:
            row.update(
                {
                    **coordinates,
                    "checkpoint_timestep": timestep,
                    "checkpoint_file": relative_file,
                    "checkpoint_sha256": checkpoint["sha256"],
                }
            )
        episode_rows.extend(rows)
        aggregate = _aggregate_checkpoint_rows(
            rows,
            checkpoint=dict(checkpoint, training_steps=timestep),
            validation_manifest=validation_manifest,
            model_seed=model_seed,
        )
        aggregate.update(coordinates, n_expected=len(scenario_ids), n_completed=len(rows))
        checkpoint_rows.append(aggregate)

    if smoke:
        metrics = {
            "normalized_aulc": None,
            "time_to_80_successes": None,
            "threshold_status": "not_applicable",
            "censoring_timestep": None,
            "reason": "smoke_check_uses_two_scenarios_not_primary_learning_evidence",
        }
    else:
        metrics = recurrent_learning_metrics(checkpoint_rows, protocol_id=RECURRENT_PROTOCOL_ID)
    return {"episodes": episode_rows, "checkpoints": checkpoint_rows, "learning_metrics": metrics}
