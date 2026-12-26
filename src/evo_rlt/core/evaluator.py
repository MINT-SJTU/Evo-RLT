from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from evo_rlt.core.algorithm import RLTAlgorithm
from evo_rlt.core.collector import Environment, execute_chunk
from evo_rlt.core.config import RLTConfig
from evo_rlt.core.interfaces import ACTUAL_STEPS, EXEC_CHUNK_FLAT, REF_CHUNK_FLAT, STATE_VEC
from evo_rlt.core.losses import critic_loss
from evo_rlt.core.replay_buffer import ReplayBuffer
from evo_rlt.core.utils import flatten_chunk


@dataclass
class EvalMetrics:
    """Evaluation metrics aggregated over episodes."""

    success_rate: float = 0.0
    mean_episode_length: float = 0.0
    throughput: float = 0.0  # successes per 10 minutes
    mean_q: float = 0.0
    mean_ref_deviation: float = 0.0
    episode_returns: list[float] = field(default_factory=list)


def evaluate(
    algorithm: RLTAlgorithm,
    config: RLTConfig,
    env: Environment,
    num_episodes: int = 10,
    max_steps_per_episode: int = 1000,
    success_fn: Callable[[dict], bool] | None = None,
) -> EvalMetrics:
    """Run evaluation episodes and compute metrics.

    Args:
        success_fn: optional function(info_dict) -> bool. Receives the last
                    step's info dict from the environment.
    """
    algorithm.eval()
    policy = algorithm.policy
    metrics = EvalMetrics()
    C = config.chunk_length

    successes = 0
    total_lengths = 0
    q_values: list[float] = []
    ref_deviations: list[float] = []
    start_time = time.time()

    for _ in range(num_episodes):
        obs = env.reset()
        episode_return = 0.0
        episode_steps = 0
        last_info: dict = {}
        done = False

        while episode_steps < max_steps_per_episode:
            with torch.no_grad():
                action_chunk, _, state_vec, ref_chunk = policy.select_action(obs)
                action_flat = flatten_chunk(action_chunk)
                ref_flat = flatten_chunk(ref_chunk)

                q_val = algorithm.critic.min_q(state_vec, action_flat)
                q_values.append(q_val.mean().item())

                dev = ((action_flat - ref_flat) ** 2).mean().item()
                ref_deviations.append(dev)

            obs_list, rewards, done, last_info = execute_chunk(env, action_chunk, C)
            episode_return += sum(rewards)
            episode_steps += len(rewards)

            if done:
                break
            if obs_list:
                obs = obs_list[-1]

        metrics.episode_returns.append(episode_return)
        total_lengths += episode_steps

        episode_success = success_fn(last_info) if success_fn is not None else done
        if episode_success:
            successes += 1

    elapsed = time.time() - start_time

    metrics.success_rate = successes / max(num_episodes, 1)
    metrics.mean_episode_length = total_lengths / max(num_episodes, 1)
    metrics.throughput = successes / max(elapsed / 600.0, 1e-6)
    metrics.mean_q = sum(q_values) / max(len(q_values), 1)
    metrics.mean_ref_deviation = sum(ref_deviations) / max(len(ref_deviations), 1)

    return metrics


@dataclass
class OfflineEvalMetrics:
    """Evaluation metrics for offline RL (no environment rollouts)."""

    expert_action_mse: float = 0.0  # ||actor(state, ref) - expert||^2
    ref_action_mse: float = 0.0  # ||actor(state, ref) - ref||^2
    ref_dropped_mse: float = 0.0  # ||actor(state, 0) - expert||^2
    mean_q_policy: float = 0.0  # Q(state, actor_action)
    mean_q_expert: float = 0.0  # Q(state, expert_action)
    q_gap: float = 0.0  # mean_q_policy - mean_q_expert (should be <= 0)
    mean_critic_td_error: float = 0.0


def evaluate_offline(
    algorithm: RLTAlgorithm,
    val_buffer: ReplayBuffer,
    config: RLTConfig,
    num_batches: int = 10,
) -> OfflineEvalMetrics:
    """Evaluate algorithm on a held-out replay buffer without environment rollouts.

    Computes action quality metrics (MSE vs expert/reference), Q-value
    diagnostics, and critic TD error on validation data.
    Expert MSEs average over executed action elements across all batches.
    """
    algorithm.eval()
    policy = algorithm.policy

    expert_squared_error = 0.0
    executed_elements = 0
    total_ref_mse = 0.0
    ref_dropped_squared_error = 0.0
    total_q_policy = 0.0
    total_q_expert = 0.0
    total_td_error = 0.0

    device = next(algorithm.parameters()).device
    step_indices = torch.arange(config.chunk_length, device=device)

    for _ in range(num_batches):
        batch = val_buffer.sample(config.training.batch_size)
        batch_on_device = {k: v.to(device) for k, v in batch.items()}
        state_vec = batch_on_device[STATE_VEC]
        exec_chunk_flat = batch_on_device[EXEC_CHUNK_FLAT]
        ref_chunk_flat = batch_on_device[REF_CHUNK_FLAT]

        with torch.no_grad():
            mu, _ = policy.actor.forward(state_vec, ref_chunk_flat)
            mu_dropped, _ = policy.actor.forward(state_vec, torch.zeros_like(ref_chunk_flat))

            # A truncated chunk has a full reference but only a prefix of executed actions.
            valid_steps = step_indices < batch_on_device[ACTUAL_STEPS].unsqueeze(1)
            valid = valid_steps.repeat_interleave(config.action_dim, dim=1)
            expert = exec_chunk_flat[valid]
            executed_elements += expert.numel()
            expert_squared_error += F.mse_loss(mu[valid], expert, reduction="sum").item()
            ref_dropped_squared_error += F.mse_loss(mu_dropped[valid], expert, reduction="sum").item()
            total_ref_mse += F.mse_loss(mu, ref_chunk_flat).item()

            total_q_policy += algorithm.critic.min_q(state_vec, mu).mean().item()
            total_q_expert += algorithm.critic.min_q(state_vec, exec_chunk_flat).mean().item()

            td_err = critic_loss(
                algorithm.critic, algorithm.target_critic, policy.actor,
                batch_on_device, config.training.gamma, config.chunk_length,
                target_actor=algorithm.target_actor,
                num_sample=algorithm._redq_num_sample(),
            )
            total_td_error += td_err.item()

    n = max(num_batches, 1)
    return OfflineEvalMetrics(
        expert_action_mse=expert_squared_error / max(executed_elements, 1),
        ref_action_mse=total_ref_mse / n,
        ref_dropped_mse=ref_dropped_squared_error / max(executed_elements, 1),
        mean_q_policy=total_q_policy / n,
        mean_q_expert=total_q_expert / n,
        q_gap=(total_q_policy - total_q_expert) / n,
        mean_critic_td_error=total_td_error / n,
    )
