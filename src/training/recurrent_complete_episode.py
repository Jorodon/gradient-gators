'''
Collect complete episodes with stock recurrent PPO training and timeout bootstrap.

Collection boundaries, buffer capacity, and minibatch partitioning extend SB3 2.9.2.
Included batches end at an episode boundary; SB3 and VecEnv retain reset ownership.
'''

from __future__ import annotations

import hashlib
import math

from copy import deepcopy
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.buffers import RecurrentDictRolloutBuffer
from stable_baselines3.common.utils import obs_as_tensor

# --- HELPER FUNCTIONS --- #

def balanced_sizes(n: int, maximum: int = 125) -> list[int]:
    '''
    Partition transitions into balanced minibatches without singletons.
    '''
    if n < 2:
        raise ValueError("A PPO training batch must contain at least two transitions")

    if maximum < 2:
        raise ValueError("maximum must be at least two")

    chunks = math.ceil(n / maximum)
    small, extra = divmod(n, chunks)
    result = [small + (index < extra) for index in range(chunks)]

    if min(result) < 2 or max(result) > maximum or max(result) - min(result) > 1:
        raise AssertionError("Invalid balanced minibatch partition")

    return result


def final_prefix_count(dones: list[bool] | np.ndarray) -> tuple[int, int, str]:
    '''
    Count the completed prefix, excluding unfinished episodes and singleton batches.
    '''
    complete = 0
    for index, done in enumerate(dones):
        if done:
            complete = index + 1

    included = complete if complete >= 2 else 0
    reason = "none"
    if len(dones) > complete:
        reason = "unfinished_final_episode_prefix"
    if complete == 1:
        reason = "completed_prefix_singleton" + ("_and_partial_episode" if len(dones) > 1 else "")
    elif complete == 0:
        reason = "no_completed_episode_prefix"

    return included, len(dones) - included, reason


def _policy_digest(policy: Any) -> str:
    '''
    Hash policy state without a forward pass or RNG draws.
    '''
    digest = hashlib.sha256()
    for name, tensor in policy.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())

    return digest.hexdigest()

# --- Classes --- #

class CompleteEpisodeRecurrentDictRolloutBuffer(RecurrentDictRolloutBuffer):
    '''
    Extend the threshold to an episode boundary and seal the complete prefix.
    Reset restores capacity; stock target arithmetic sees only included transitions.
    '''

    def __init__(
        self, buffer_size, observation_space, action_space,
        hidden_state_shape, device="auto", gae_lambda=1.0,
        gamma=0.99, n_envs=1, max_episode_steps=400,
    ):
        self.threshold = int(buffer_size)
        self.max_episode_steps = int(max_episode_steps)
        self.capacity = self.threshold + self.max_episode_steps - 1
        if self.threshold < 2 or self.max_episode_steps < 1 or n_envs != 1:
            raise ValueError("Require threshold >= 2, positive horizon, and one environment")
        self.minibatch_orders: list[np.ndarray] = []
        self.minibatch_sizes: list[list[int]] = []
        hidden_state_shape = (self.capacity, *hidden_state_shape[1:])
        super().__init__(
            self.capacity, observation_space, action_space,
            hidden_state_shape, device=device, gae_lambda=gae_lambda,
            gamma=gamma, n_envs=n_envs,
        )
        if self.n_envs != 1:
            raise ValueError("Complete-episode collector requires exactly one environment")

    def reset(self):
        self.buffer_size = self.capacity
        self.hidden_state_shape = (self.capacity, *self.hidden_state_shape[1:])
        self.minibatch_orders = []
        self.minibatch_sizes = []
        super().reset()

    def seal(self, included: int):
        if not 0 <= included <= self.pos:
            raise ValueError("Included prefix must be within collected transitions")
        if self.generator_ready:
            raise RuntimeError("Cannot seal a buffer already exposed for training")
        self.observations = {key: value[:included].copy() for key, value in self.observations.items()}
        for name in (
            "actions", "rewards", "returns", "episode_starts", "values", "log_probs", "advantages",
            "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
        ):
            setattr(self, name, getattr(self, name)[:included].copy())
        self.buffer_size = included
        self.hidden_state_shape = (included, *self.hidden_state_shape[1:])
        self.pos = included
        self.full = True

    def get(self, batch_size=None):
        assert self.full
        if self.n_envs != 1:
            raise RuntimeError("Exactly one environment is required")
        count = self.buffer_size
        sizes = balanced_sizes(count, 125 if batch_size is None else int(batch_size))
        if not self.generator_ready:
            # Preserve recurrent axis order and sequence construction.
            for name in ("hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf"):
                setattr(self, name, getattr(self, name).swapaxes(1, 2))
            self.observations = {key: self.swap_and_flatten(obs) for key, obs in self.observations.items()}
            for name in (
                "actions", "values", "log_probs", "advantages", "returns",
                "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
                "episode_starts",
            ):
                setattr(self, name, self.swap_and_flatten(getattr(self, name)))
            self.generator_ready = True
        # One cyclic rotation per epoch preserves recurrent temporal sequences.
        split_index = np.random.randint(count)
        indices = np.arange(count)
        indices = np.concatenate((indices[split_index:], indices[:split_index]))
        self.minibatch_orders.append(indices.copy())
        self.minibatch_sizes.append(sizes)
        env_change = np.zeros(count).reshape(count, self.n_envs)
        env_change[0, :] = 1.0
        env_change = self.swap_and_flatten(env_change)
        start = 0
        for size in sizes:
            yield self._get_samples(indices[start:start + size], env_change)
            start += size
        assert start == count


class CompleteEpisodeRecurrentPPO(RecurrentPPO):
    '''
    Collect complete episodes and audit unmodified RecurrentPPO training.

    Sinks receive the model after collection, before an update, and after an update
    or final discard. They must preserve RNG and learning state. Recorded arrays
    retain excluded transitions with NaN targets and an included mask.
    '''

    batch_sink = None
    before_update_sink = None
    update_sink = None

    def __init__(self, *args, max_episode_steps=400, **kwargs):
        supplied = kwargs.pop("rollout_buffer_class", None)
        if supplied not in (None, CompleteEpisodeRecurrentDictRolloutBuffer):
            raise ValueError("CompleteEpisodeRecurrentPPO owns its rollout buffer")
        self.max_episode_steps = int(max_episode_steps)
        for position, name, default in ((3, "n_steps", 1000), (4, "batch_size", 125), (5, "n_epochs", 10)):
            if len(args) <= position:
                kwargs.setdefault(name, default)
        self.train_calls = 0
        self.optimizer_steps = 0
        self.total_included = 0
        self.total_excluded = 0
        self.collection_batches = 0
        self.last_batch: dict[str, Any] = {}
        self.last_batch_arrays: dict[str, np.ndarray] = {}
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        # RecurrentPPO fixes its buffer class; replace it after policy setup.
        super()._setup_model()
        if self.n_envs != 1 or not isinstance(self.action_space, spaces.Discrete) or not isinstance(self.observation_space, spaces.Dict):
            raise ValueError("This collector requires one Dict-observation, discrete-action environment")
        if self.use_sde or self.target_kl is not None:
            raise ValueError("Study requires use_sde=False and target_kl=None")
        if self.n_epochs != 10 or self.batch_size != 125:
            raise ValueError("Study requires exactly ten epochs and minibatches at most125")
        if not self.normalize_advantage:
            raise ValueError("Study requires masked per-minibatch advantage normalization")
        lstm = self.policy.lstm_actor
        self.rollout_buffer = CompleteEpisodeRecurrentDictRolloutBuffer(
            self.n_steps, self.observation_space, self.action_space,
            (self.n_steps, lstm.num_layers, self.n_envs, lstm.hidden_size),
            device=self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
            n_envs=self.n_envs, max_episode_steps=self.max_episode_steps,
        )

    @property
    def actual_train_calls(self):
        return self.train_calls

    @property
    def actual_optimizer_steps(self):
        return self.optimizer_steps

    @property
    def unique_optimized(self):
        return self.total_included

    def _excluded_save_params(self):
        return super()._excluded_save_params() + [
            "batch_sink", "before_update_sink", "update_sink", "last_batch_arrays"
        ]

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        if self._last_obs is None or not bool(np.all(self._last_episode_starts)):
            raise RuntimeError("Complete batch must start at the retained natural reset boundary")
        if self.num_timesteps >= self._total_timesteps:
            raise RuntimeError("No collection is authorized beyond the hard interaction cap")
        if not isinstance(rollout_buffer, CompleteEpisodeRecurrentDictRolloutBuffer):
            raise TypeError("Wrong complete-episode rollout buffer")
        if int(n_rollout_steps) != rollout_buffer.threshold:
            raise RuntimeError("Configured threshold and rollout buffer disagree")
        self.policy.set_training_mode(False)
        before_digest = _policy_digest(self.policy)
        before_adam_steps = self.optimizer_steps
        rollout_buffer.reset()
        callback.on_rollout_start()
        start = int(self.num_timesteps)
        rows: list[dict[str, Any]] = []
        terminal_observations: list[tuple[int, dict[str, np.ndarray]]] = []
        last_done = False
        episode_length = 0
        lstm_states = deepcopy(self._last_lstm_states)

        while self.num_timesteps < self._total_timesteps:
            if rollout_buffer.pos >= rollout_buffer.capacity:
                raise RuntimeError("Episode horizon exceeded the frozen capacity bound")
            # Preserve stock policy invocation and action sampling.
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                episode_starts = th.tensor(self._last_episode_starts, dtype=th.float32, device=self.device)
                actions, values, log_probs, lstm_states = self.policy(obs_tensor, lstm_states, episode_starts)
            actions = actions.cpu().numpy()
            clipped_actions = actions
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                raise RuntimeError("Callback stopped complete collection; phase is incomplete")
            self._update_info_buffer(infos, dones)
            actions = actions.reshape(-1, 1)
            info = infos[0]
            done = bool(dones[0])
            episode_length += 1
            if episode_length > rollout_buffer.max_episode_steps or (episode_length == rollout_buffer.max_episode_steps and not done):
                raise RuntimeError("Environment violated the configured episode horizon")
            if done:
                episode_length = 0
            truncated = bool(info.get("true_truncated", done and info.get("TimeLimit.truncated", False)))
            terminated = bool(info.get("true_terminated", done and not truncated))
            if done != (terminated or truncated) or (terminated and truncated):
                raise RuntimeError("True boundary flags disagree with the frozen mutually-exclusive outcomes")
            if truncated != bool(done and info.get("TimeLimit.truncated", False)):
                raise RuntimeError("VecEnv timeout bootstrap flag lost the true truncation")
            scaled_reward = float(rewards[0])
            terminal_value_scalar = 0.0
            if truncated:
                if info.get("terminal_observation") is None:
                    raise RuntimeError("Timeout lacks the required terminal observation")
                terminal_obs = self.policy.obs_to_tensor(info["terminal_observation"])[0]
                with th.no_grad():
                    terminal_lstm_state = (
                        lstm_states.vf[0][:, 0:1, :].contiguous(),
                        lstm_states.vf[1][:, 0:1, :].contiguous(),
                    )
                    terminal_value = self.policy.predict_values(
                        terminal_obs, terminal_lstm_state,
                        th.tensor([False], dtype=th.float32, device=self.device),
                    )[0]
                terminal_value_scalar = float(terminal_value.item())
                # Apply the SB3 float32 timeout adjustment once.
                rewards[0] += self.gamma * terminal_value
                terminal_observations.append((len(rows), {
                    key: np.array(value, copy=True)
                    for key, value in info["terminal_observation"].items()
                }))
            raw_reward = info.get("raw_environment_reward")
            if raw_reward is None:
                raise RuntimeError("Observer must supply unscaled raw_environment_reward")
            row = {
                "transition_index": int(self.num_timesteps),
                "parent_id": str(info.get("parent_id", info.get("parent_scenario_id", ""))),
                "episode_index": int(info["episode_index"]),
                "raw_reward": float(raw_reward),
                "scaled_reward": scaled_reward,
                "adjusted_reward": float(rewards[0]),
                "timeout_adjustment": float(rewards[0]) - scaled_reward,
                "terminal_value": terminal_value_scalar,
                "terminated": terminated,
                "truncated": truncated,
                "done": done,
                "episode_start": bool(self._last_episode_starts[0]),
                "action": int(actions[0, 0]),
                "value": float(values.flatten()[0].item()),
                "old_log_probability": float(log_probs.flatten()[0].item()),
            }
            if "transition_index" in info and int(info["transition_index"]) != int(self.num_timesteps):
                raise RuntimeError("Observer and PPO consumed counters disagree")
            if not row["parent_id"]:
                raise RuntimeError("Observer must identify every consumed parent")
            if not all(math.isfinite(row[name]) for name in (
                "raw_reward", "scaled_reward", "adjusted_reward", "timeout_adjustment",
                "terminal_value", "value", "old_log_probability"
            )):
                raise FloatingPointError("Nonfinite mandatory rollout value")
            rows.append(row)
            rollout_buffer.add(
                self._last_obs, actions, rewards,
                self._last_episode_starts, values, log_probs,
                lstm_states=self._last_lstm_states,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            self._last_lstm_states = lstm_states
            last_done = done
            if len(rows) >= n_rollout_steps and done:
                break
            if len(rows) >= rollout_buffer.capacity:
                raise RuntimeError("Episode horizon exceeded the frozen capacity bound")

        after_digest = _policy_digest(self.policy)
        if before_digest != after_digest or before_adam_steps != self.optimizer_steps:
            raise RuntimeError("Behavior parameters changed during collection")
        consumed = len(rows)
        at_cap = self.num_timesteps == self._total_timesteps
        if at_cap:
            included, excluded, discard_reason = final_prefix_count([row["done"] for row in rows])
        else:
            if not last_done or not n_rollout_steps <= consumed <= rollout_buffer.capacity:
                raise RuntimeError("Regular batch violates threshold/natural boundary")
            included, excluded, discard_reason = consumed, 0, "none"
        rollout_buffer.seal(included)
        if included:
            # Timeout continuation is already included in the terminal reward.
            if not rows[included - 1]["done"]:
                raise RuntimeError("Included data must end on a completed episode")
            rollout_buffer.compute_returns_and_advantage(
                last_values=th.zeros(1, device=self.device), dones=np.ones(1, dtype=bool)
            )
            if not np.isfinite(rollout_buffer.returns).all() or not np.isfinite(rollout_buffer.advantages).all():
                raise FloatingPointError("Nonfinite PPO target or advantage")

        arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        # Use consistent names for recorded arrays.
        for singular, plural in (
            ("raw_reward", "raw_rewards"), ("scaled_reward", "scaled_rewards"),
            ("adjusted_reward", "adjusted_rewards"), ("timeout_adjustment", "timeout_adjustments"),
            ("terminal_value", "terminal_values"), ("value", "values"),
            ("old_log_probability", "old_log_probabilities"), ("parent_id", "parent_ids"),
            ("episode_index", "episode_indices"), ("transition_index", "transition_indices"),
            ("episode_start", "episode_starts"), ("done", "dones"), ("action", "actions"),
        ):
            arrays[plural] = arrays.pop(singular)
        arrays["included"] = np.arange(consumed) < included
        arrays["advantages"] = np.full(consumed, np.nan, dtype=np.float32)
        arrays["returns"] = np.full(consumed, np.nan, dtype=np.float32)
        if included:
            arrays["advantages"][:included] = rollout_buffer.advantages[:, 0]
            arrays["returns"][:included] = rollout_buffer.returns[:, 0]
        # Retain collected timeout observations without another forward pass.
        arrays["terminal_observation_indices"] = np.asarray([entry[0] for entry in terminal_observations], dtype=np.int64)
        if terminal_observations:
            for key in terminal_observations[0][1]:
                arrays["terminal_observation_" + key] = np.stack([entry[1][key] for entry in terminal_observations])
        self.last_batch_arrays = arrays
        self.collection_batches += 1
        self.total_excluded += excluded
        self.last_batch = {
            "collection_batch": self.collection_batches,
            "consumed_start": start, "consumed_end": int(self.num_timesteps),
            "consumed": consumed, "included": included, "excluded": excluded,
            "included_index_ranges": [[start + 1, start + included]] if included else [],
            "excluded_index_ranges": [[start + included + 1, start + consumed]] if excluded else [],
            "final_included_transition": start + included if included else self.total_included,
            "final_cap": at_cap, "final_episode_complete": last_done,
            "discard_reason": discard_reason,
            "complete_episodes": sum(row["done"] for row in rows),
            "true_terminations": sum(row["terminated"] for row in rows),
            "timeouts": sum(row["truncated"] for row in rows),
            "timeout_adjustment_sum": sum(row["timeout_adjustment"] for row in rows),
            "parent_ids": list(dict.fromkeys(row["parent_id"] for row in rows)),
            "episode_indices": list(dict.fromkeys(row["episode_index"] for row in rows)),
            "behavior_parameter_hash_before": before_digest,
            "behavior_parameter_hash_after": after_digest,
            "train_performed": False, "epoch_count": 0, "optimizer_steps": 0,
            "total_optimizer_steps": self.optimizer_steps,
            "total_included": self.total_included, "total_excluded": self.total_excluded,
            "collector": "complete_episode_recurrent", "threshold": rollout_buffer.threshold,
            "capacity": rollout_buffer.capacity, "included_last_episode_complete": bool(included),
            "minibatch_sampling": "cyclic_rotation_balanced_real_samples",
            "reward_convention": "scaled_plus_single_timeout_bootstrap",
        }
        callback.update_locals(locals())
        callback.on_rollout_end()
        if self.batch_sink is not None:
            self.batch_sink(self)
        return True

    def train(self):
        included = int(self.last_batch["included"])
        if included < 2:
            if not self.last_batch["final_cap"]:
                raise RuntimeError("Only a final capped batch may omit PPO training")
            if self.update_sink is not None:
                self.update_sink(self)
            return
        if self.before_update_sink is not None:
            self.before_update_sink(self)
        initial_epochs = int(self._n_updates)
        initial_steps = self.optimizer_steps

        def observed_step(optimizer, args, kwargs):
            self.optimizer_steps += 1

        hook = self.policy.optimizer.register_step_post_hook(observed_step)
        try:
            # Retain stock recurrent PPO updates and logger aggregation.
            super().train()
        finally:
            hook.remove()
        epochs = int(self._n_updates) - initial_epochs
        actual_steps = self.optimizer_steps - initial_steps
        expected_sizes = balanced_sizes(included, self.batch_size)
        if epochs != 10 or actual_steps != 10 * len(expected_sizes):
            raise RuntimeError("Actual epoch/Adam counters violate the frozen rule")
        if len(self.rollout_buffer.minibatch_orders) != 10:
            raise RuntimeError("Exactly ten per-epoch cyclic rotations are required")
        expected = np.arange(included)
        for order, sizes in zip(self.rollout_buffer.minibatch_orders, self.rollout_buffer.minibatch_sizes):
            if not np.array_equal(np.sort(order), expected) or sizes != expected_sizes:
                raise RuntimeError("Every included transition must appear once per epoch")
        self.train_calls += 1
        self.total_included += included
        self.last_batch.update({
            "train_performed": True, "train_call": self.train_calls,
            "epoch_count": epochs, "optimizer_steps": actual_steps,
            "total_optimizer_steps": self.optimizer_steps,
            "total_included": self.total_included, "total_excluded": self.total_excluded,
            "minibatch_sizes": self.rollout_buffer.minibatch_sizes,
            "per_transition_reuse": 10,
            "approx_kl_aggregation": "unweighted_mean_of_minibatches_in_final_epoch_stock_SB3",
        })
        self.last_batch_arrays["minibatch_orders"] = np.stack(self.rollout_buffer.minibatch_orders)
        self.last_batch_arrays["minibatch_sizes"] = np.asarray(self.rollout_buffer.minibatch_sizes)
        if self.update_sink is not None:
            self.update_sink(self)
