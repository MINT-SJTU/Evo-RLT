from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class RLTokenConfig:
    token_dim: int = 2048
    nhead: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    ff_dim: int | None = None  # defaults to 4 * token_dim if None
    num_rl_tokens: int = 1  # number of RL tokens (>1 reduces compression ratio)
    normalize_encoder_output: bool = False  # opt-in LayerNorm at the RL-token bottleneck

    def __post_init__(self):
        if self.ff_dim is None:
            self.ff_dim = 4 * self.token_dim


@dataclass
class ActorConfig:
    hidden_dim: int = 256
    num_layers: int = 2
    fixed_std: float = 0.05
    lr: float = 3e-4
    ref_dropout_p: float = 0.5
    activation: str = "relu"
    layer_norm: bool = False
    residual: bool = False


@dataclass
class CriticConfig:
    hidden_dim: int = 256
    num_layers: int = 2
    lr: float = 3e-4
    activation: str = "relu"
    layer_norm: bool = False
    residual: bool = False
    # REDQ ensemble: num_critics=2 is the classic twin-Q baseline; >2 turns the
    # critic into an E-head ensemble. Defaults preserve the original twin-Q.
    num_critics: int = 2
    # REDQ target subset-min: fraction of heads randomly sampled for the target
    # min. 1.0 = min over all heads (baseline); 0.4 = sample |Z| heads (REDQ).
    redq_sample_ratio: float = 1.0

    def __post_init__(self):
        if self.num_critics < 2:
            raise ValueError(f"critic.num_critics must be >= 2 (twin-Q baseline), got {self.num_critics}")
        if not (0.0 < self.redq_sample_ratio <= 1.0):
            raise ValueError(f"critic.redq_sample_ratio must be in (0, 1], got {self.redq_sample_ratio}")


@dataclass
class DemoAdaptConfig:
    steps: int = 5000
    batch_size: int = 32
    lr: float = 1e-4
    vla_ft_weight: float = 1.0
    grad_clip_norm: float = 1.0
    warmup_steps: int = 500
    min_lr: float = 1e-6


@dataclass
class TrainingConfig:
    gamma: float = 0.99
    beta: float = 1.0
    tau: float = 0.005
    batch_size: int = 256
    utd_ratio: int = 5
    actor_update_interval: int = 2
    # TD3-style target actor: when True, add a soft-updated target_actor and
    # sample the bootstrap next-action from it (deterministic mean); False keeps
    # the Evo-RLT baseline (online actor bootstrap).
    use_target_actor: bool = False
    # Symmetric sampling: when True, the training loop samples from
    # a WeightedMixReplayBuffer over prior (demo) and online (rollout) buckets
    # (the caller must supply both --prior-cache-dir and --online-cache-dir);
    # False keeps the single-buffer path. The prior share is controlled by
    # symmetric_sampling_ratio (default 0.5 = 50/50; 0.25 = 25/75 online-leaning).
    symmetric_sampling: bool = False
    symmetric_sampling_ratio: float = 0.5

    def __post_init__(self):
        if not (0.0 <= self.symmetric_sampling_ratio <= 1.0):
            raise ValueError(
                f"training.symmetric_sampling_ratio must be in [0, 1], got {self.symmetric_sampling_ratio}"
            )


@dataclass
class ReplayConfig:
    capacity: int = 200_000


@dataclass
class CollectorConfig:
    warmup_steps: int = 5000
    total_env_steps: int = 100_000
    chunk_subsample_stride: int = 2


@dataclass
class OfflineRLConfig:
    """Configuration for offline RL training on demo data."""

    num_gradient_steps: int = 100_000
    eval_every: int = 5000
    save_every: int = 10000
    log_every: int = 100
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    frame_stride: int = 2
    cache_dir: str | None = None
    demo_adapt_checkpoint: str | None = None


@dataclass
class RLTConfig:
    seed: int = 0
    control_hz: int = 50
    action_dim: int = 14
    proprio_dim: int = 14
    vla_horizon: int = 50
    chunk_length: int = 10
    cameras: list[str] = field(default_factory=lambda: ["wrist_left", "wrist_right", "base"])

    rl_token: RLTokenConfig = field(default_factory=RLTokenConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    demo_adaptation: DemoAdaptConfig = field(default_factory=DemoAdaptConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    collector: CollectorConfig = field(default_factory=CollectorConfig)
    offline_rl: OfflineRLConfig = field(default_factory=OfflineRLConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RLTConfig:
        """Load config from a YAML file, using defaults for missing fields."""
        path = Path(path)
        with open(path) as f:
            raw = yaml.safe_load(f)

        sub_configs = {}
        for key, subcls in [
            ("rl_token", RLTokenConfig),
            ("actor", ActorConfig),
            ("critic", CriticConfig),
            ("demo_adaptation", DemoAdaptConfig),
            ("training", TrainingConfig),
            ("replay", ReplayConfig),
            ("collector", CollectorConfig),
            ("offline_rl", OfflineRLConfig),
        ]:
            if key in raw:
                sub_configs[key] = subcls(**raw.pop(key))

        return cls(**raw, **sub_configs)

    @classmethod
    def default(cls) -> RLTConfig:
        """Load the shipped base.yaml defaults."""
        yaml_path = Path(__file__).parent / "configs" / "base.yaml"
        if yaml_path.exists():
            return cls.from_yaml(yaml_path)
        return cls()
