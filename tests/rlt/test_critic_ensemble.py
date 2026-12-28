from __future__ import annotations

import torch
import torch.nn as nn

from evo_rlt.core.algorithm import RLTAlgorithm
from evo_rlt.core.critic import TwinCritic
from tests.rlt.helpers import make_test_algorithm


def _make_critic(num_critics: int) -> TwinCritic:
    return TwinCritic(
        state_dim=16, chunk_dim=12, hidden_dim=32, num_layers=1,
        num_critics=num_critics,
    )


def test_num_critics_forward_returns_one_q_per_head():
    critic = _make_critic(num_critics=4)
    state = torch.randn(5, 16)
    action = torch.randn(5, 12)
    qs = critic(state, action)
    assert len(qs) == 4
    assert all(q.shape == (5, 1) for q in qs)


def test_min_q_subset_degenerates_to_min_q_when_num_sample_reaches_head_count():
    critic = _make_critic(num_critics=4)
    state = torch.randn(5, 16)
    action = torch.randn(5, 12)
    subset_min = critic.min_q_subset(state, action, num_sample=4)
    full_min = critic.min_q(state, action)
    assert torch.allclose(subset_min, full_min)


def test_min_q_subset_is_no_smaller_than_full_min():
    critic = _make_critic(num_critics=4)
    state = torch.randn(5, 16)
    action = torch.randn(5, 12)
    subset_min = critic.min_q_subset(state, action, num_sample=2)
    full_min = critic.min_q(state, action)
    # Min over a subset is >= min over all heads.
    assert torch.all(subset_min >= full_min - 1e-6)


def test_target_actor_soft_update_tracks_online_actor():
    algorithm, cfg = make_test_algorithm()
    cfg.training.use_target_actor = True
    algorithm = RLTAlgorithm(algorithm.policy, cfg)
    assert algorithm.target_actor is not None

    tau = 0.005
    before = {k: v.clone() for k, v in algorithm.target_actor.state_dict().items()}
    algorithm.soft_update_target(tau)
    for k, v in algorithm.target_actor.state_dict().items():
        expected = (1.0 - tau) * before[k] + tau * algorithm.policy.actor.state_dict()[k]
        assert torch.allclose(v, expected, atol=1e-6), f"target_actor param {k} not soft-updated"


def _to_legacy_keys(state_dict: dict, prefix: str = "") -> dict:
    """Rewrite ``qs.0.*``/``qs.1.*`` keys to pre-REDQ ``q1.*``/``q2.*`` layout."""
    legacy_sd = {}
    for k, v in state_dict.items():
        if k.startswith("qs.0."):
            legacy_sd[prefix + "q1." + k[len("qs.0."):]] = v
        elif k.startswith("qs.1."):
            legacy_sd[prefix + "q2." + k[len("qs.1."):]] = v
        else:
            legacy_sd[k] = v
    return legacy_sd


def test_legacy_q1_q2_checkpoint_loads_into_modulelist():
    """A pre-REDQ checkpoint stores keys as q1.* / q2.* (fixed twin-Q layout).

    load_state_dict(..., strict=True) must succeed via the load_state_dict
    pre-hook remap, and the loaded weights must match the original twin-Q critic.
    """
    twin = _make_critic(num_critics=2)
    legacy_sd = _to_legacy_keys(twin.state_dict())

    loaded = _make_critic(num_critics=2)
    loaded.load_state_dict(legacy_sd, strict=True)

    for (n1, p1), (n2, p2) in zip(twin.named_parameters(), loaded.named_parameters()):
        assert torch.allclose(p1, p2), f"param mismatch: {n1} vs {n2}"


def test_legacy_q1_q2_checkpoint_loads_as_nested_submodule():
    """Legacy ``critic.q1.*`` / ``target_critic.q1.*`` keys must also load when
    the critic is a submodule loaded through a parent module (the path taken by
    ``ChunkACPolicy`` loading older lerobot ``rlt_ac`` safetensors), where the
    child's ``load_state_dict`` override would never be called.
    """

    class _PolicyLike(nn.Module):
        def __init__(self):
            super().__init__()
            self.critic = _make_critic(num_critics=2)
            self.target_critic = _make_critic(num_critics=2)

    source = _PolicyLike()
    legacy_sd = {}
    legacy_sd.update(_to_legacy_keys(source.critic.state_dict(), prefix="critic."))
    legacy_sd.update(
        _to_legacy_keys(source.target_critic.state_dict(), prefix="target_critic.")
    )

    loaded = _PolicyLike()
    # Replace weights so a no-op load would be caught.
    for p in loaded.parameters():
        p.data.zero_()
    loaded.load_state_dict(legacy_sd, strict=True)

    for attr in ("critic", "target_critic"):
        for (n1, p1), (n2, p2) in zip(
            getattr(source, attr).named_parameters(),
            getattr(loaded, attr).named_parameters(),
        ):
            assert torch.allclose(p1, p2), f"param mismatch: {attr}.{n1} vs {attr}.{n2}"
