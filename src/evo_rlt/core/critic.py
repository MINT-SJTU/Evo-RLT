from __future__ import annotations

import torch
import torch.nn as nn

from evo_rlt.core.actor import ResidualMLP
from evo_rlt.core.utils import build_mlp


class ChunkCritic(nn.Module):
    """Single Q-network for chunk-level actions."""

    def __init__(
        self,
        state_dim: int,
        chunk_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = "relu",
        layer_norm: bool = False,
        residual: bool = False,
    ):
        super().__init__()
        if residual:
            self.net = ResidualMLP(
                state_dim + chunk_dim, hidden_dim, 1, num_layers,
                activation=activation, layer_norm=layer_norm,
            )
        else:
            self.net = build_mlp(
                state_dim + chunk_dim, hidden_dim, 1, num_layers,
                activation=activation, layer_norm=layer_norm,
            )

    def forward(self, state_vec: torch.Tensor, action_flat: torch.Tensor) -> torch.Tensor:
        """Returns Q-value (B, 1)."""
        return self.net(torch.cat([state_vec, action_flat], dim=-1))


class TwinCritic(nn.Module):
    """Ensemble Q-networks for TD3-style clipped double Q-learning.

    ``num_critics=2`` is the classic twin-critic baseline. ``num_critics>2``
    turns it into a REDQ ensemble; ``min_q_subset`` implements the REDQ target
    subset-min (sample a random ``num_sample``-subset and take the element-wise
    minimum over that subset).
    """

    def __init__(
        self,
        state_dim: int,
        chunk_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: str = "relu",
        layer_norm: bool = False,
        residual: bool = False,
        num_critics: int = 2,
    ):
        super().__init__()
        self.num_critics = num_critics
        self.qs = nn.ModuleList(
            [
                ChunkCritic(
                    state_dim, chunk_dim, hidden_dim, num_layers,
                    activation=activation, layer_norm=layer_norm, residual=residual,
                )
                for _ in range(num_critics)
            ]
        )

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Remap legacy ``q1.*``/``q2.*`` keys to ``qs.0.*``/``qs.1.*`` before loading.

        Keeps pre-REDQ twin-Q checkpoints (and the ``critic.q1.*`` safetensors
        saved by the lerobot ``RLTAC`` policy) loadable under the ``ModuleList``
        ensemble layout introduced by ``num_critics``.
        """
        remapped = {}
        for key, value in state_dict.items():
            if key.startswith("q1."):
                remapped["qs.0." + key[len("q1."):]] = value
            elif key.startswith("q2."):
                remapped["qs.1." + key[len("q2."):]] = value
            else:
                remapped[key] = value
        return super().load_state_dict(remapped, *args, **kwargs)

    def forward(
        self, state_vec: torch.Tensor, action_flat: torch.Tensor
    ) -> list[torch.Tensor]:
        """Returns a list of Q-values, each (B, 1)."""
        return [q(state_vec, action_flat) for q in self.qs]

    def min_q(self, state_vec: torch.Tensor, action_flat: torch.Tensor) -> torch.Tensor:
        """Element-wise minimum over ALL heads, (B, 1)."""
        qs = self.forward(state_vec, action_flat)
        return torch.stack(qs, dim=0).min(dim=0).values

    def min_q_subset(
        self, state_vec: torch.Tensor, action_flat: torch.Tensor, num_sample: int
    ) -> torch.Tensor:
        """Element-wise minimum over a random ``num_sample``-subset of heads.

        REDQ target subset-min: sample |Z| of the E target heads and take their
        minimum, rather than the min over all E. If ``num_sample`` >= the number
        of heads, degenerates to ``min_q`` (all heads).
        """
        if num_sample >= self.num_critics:
            return self.min_q(state_vec, action_flat)
        idx = torch.randperm(self.num_critics, device=state_vec.device)[:num_sample]
        qs = [self.qs[i](state_vec, action_flat) for i in idx.tolist()]
        return torch.stack(qs, dim=0).min(dim=0).values
