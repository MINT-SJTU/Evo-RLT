from __future__ import annotations

import torch
import torch.nn.functional as F

from evo_rlt.core.actor import ChunkActor
from evo_rlt.core.critic import TwinCritic
from evo_rlt.core.utils import compute_discount_vector


def discounted_chunk_return(
    reward_seq: torch.Tensor, gamma: float, actual_steps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute discounted return over a chunk of rewards.

    Args:
        reward_seq: (B, C) rewards for each timestep (padded with 0 beyond actual_steps)
        gamma: discount factor
        actual_steps: (B,) number of valid steps per chunk (if None, assume all C are valid)

    Returns:
        (B, 1) discounted return
    """
    C = reward_seq.shape[1]
    discounts = compute_discount_vector(gamma, C, device=reward_seq.device)
    return (reward_seq * discounts.unsqueeze(0)).sum(dim=1, keepdim=True)


def critic_loss(
    critic: TwinCritic,
    target_critic: TwinCritic,
    actor: ChunkActor,
    batch: dict[str, torch.Tensor],
    gamma: float,
    C: int,
    target_actor: ChunkActor | None = None,
    num_sample: int | None = None,
    target_q_clip: float | None = 100.0,
) -> torch.Tensor:
    """TD3-style chunk-level TD loss with correct truncated-chunk handling.

    Uses actual_steps to compute the correct bootstrap exponent gamma^k
    instead of always using gamma^C.

    Args:
        target_actor: opt-in soft-updated target actor. If None, bootstrap on the
            online actor's deterministic mean (Evo-RLT baseline); if given, sample
            the next action from it (standard TD3 target policy).
        num_sample: REDQ target subset size. If None or >= number of heads, take
            the min over all target heads (baseline); else min over a random
            num_sample-subset.
    """
    x = batch["state_vec"]
    a = batch["exec_chunk_flat"]
    x_next = batch["next_state_vec"]
    ref_next = batch["next_ref_flat"]
    reward_seq = batch["reward_seq"]
    done = batch["done"]
    actual_steps = batch.get("actual_steps")

    with torch.no_grad():
        # Use deterministic mean for target action (TD3-style), clamped to [-1,1].
        # Opt-in target actor: sample the bootstrap action from it when present.
        act_for_target = target_actor if target_actor is not None else actor
        mu_next, _ = act_for_target.forward(x_next, ref_next)
        mu_next = mu_next.clamp(-1.0, 1.0)
        # REDQ target subset-min: min over a random |Z|-subset of target heads.
        if num_sample is not None and num_sample < target_critic.num_critics:
            q_next = target_critic.min_q_subset(x_next, mu_next, num_sample)
        else:
            q_next = target_critic.min_q(x_next, mu_next)
        if target_q_clip is not None and target_q_clip > 0:
            q_next = q_next.clamp(-target_q_clip, target_q_clip)
        r = discounted_chunk_return(reward_seq, gamma, actual_steps)

        # Bootstrap with gamma^k where k = actual steps executed
        if actual_steps is not None:
            bootstrap_exp = actual_steps.unsqueeze(-1).float()
        else:
            bootstrap_exp = torch.full_like(done.unsqueeze(-1), C, dtype=torch.float32)
        bootstrap = (gamma ** bootstrap_exp) * (1.0 - done.unsqueeze(-1)) * q_next
        target = r + bootstrap

    # E-head ensemble: sum TD MSE over all heads, normalized by E/2 so the
    # E=2 twin-Q baseline (q1 + q2) is unchanged and the loss / grad-clip scale
    # stays comparable across different num_critics.
    qs = critic(x, a)
    return (2.0 / len(qs)) * sum(F.mse_loss(q, target) for q in qs)


def actor_loss(
    actor: ChunkActor,
    critic: TwinCritic,
    batch: dict[str, torch.Tensor],
    beta: float,
) -> torch.Tensor:
    """Q-maximization + BC regularization toward VLA reference.

    Uses deterministic mean (not noisy samples) for stable optimization.
    BC term is the per-sample squared distance summed across action dims, then
    averaged over the batch — matching the paper's β-scaling convention. This
    differs from mean-MSE by a factor of C*D_flat.

    Actor objective: the classic twin-Q baseline (``num_critics == 2``) keeps
    the TD3 min over both heads. For REDQ ensembles (``num_critics > 2``) we use
    the mean over all ``E`` heads (standard REDQ/RLPD actor update), since the
    min over all ``E`` heads grows increasingly pessimistic with ``E``.
    """
    x = batch["state_vec"]
    ref = batch["ref_chunk_flat"]
    mu, _ = actor.forward(x, ref, training=True)
    if getattr(critic, "num_critics", 2) > 2:
        q = critic.mean_q(x, mu)
    else:
        q = critic.min_q(x, mu)
    bc_reg = ((mu - ref) ** 2).sum(dim=-1).mean()
    return -q.mean() + beta * bc_reg
