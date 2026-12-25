from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from evo_rlt.adapters.lerobot import offline_dataset
from evo_rlt.adapters.lerobot.demo_loader import rlt_demo_collate
from evo_rlt.core.config import RLTConfig
from evo_rlt.core.interfaces import ChunkTransition
from evo_rlt.adapters.lerobot.offline_dataset import (
    build_overlap_frame_indices,
    build_transitions_from_demos,
    split_episode_indices,
    save_transition_cache,
    load_transition_cache,
)


def test_split_episode_indices_counts():
    splits = split_episode_indices(100, train_ratio=0.8, val_ratio=0.1, seed=42)
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == 100


def test_split_episode_indices_no_overlap():
    splits = split_episode_indices(50, train_ratio=0.7, val_ratio=0.15, seed=0)
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_split_episode_indices_deterministic():
    s1 = split_episode_indices(80, seed=123)
    s2 = split_episode_indices(80, seed=123)
    assert s1["train"] == s2["train"]
    assert s1["val"] == s2["val"]
    assert s1["test"] == s2["test"]


def _make_transitions(n: int, state_dim: int = 10, action_dim: int = 4, C: int = 3):
    transitions = []
    for _ in range(n):
        transitions.append(ChunkTransition(
            state_vec=torch.randn(state_dim),
            exec_chunk=torch.randn(C, action_dim),
            ref_chunk=torch.randn(C, action_dim),
            reward_seq=torch.randn(C),
            next_state_vec=torch.randn(state_dim),
            next_ref_chunk=torch.randn(C, action_dim),
            done=torch.tensor(0.0),
            intervention=torch.tensor(0.0),
            actual_steps=torch.tensor(C),
        ))
    return transitions


def test_save_load_transition_cache(tmp_path):
    transitions = _make_transitions(15)
    save_transition_cache(transitions, str(tmp_path), split="train")
    buf = load_transition_cache(str(tmp_path), split="train", capacity=100)
    assert len(buf) == 15

    # Verify round-trip preserves tensor values
    batch = buf.sample(15)
    original_states = torch.stack([t.state_vec for t in transitions])
    loaded_states = batch["state_vec"]
    # Each loaded state should match one original (order may differ due to sampling)
    for i in range(15):
        found = any(
            torch.allclose(loaded_states[i], original_states[j], atol=1e-6)
            for j in range(15)
        )
        assert found, f"Loaded state {i} not found in originals"


def test_build_transitions_basic():
    """build_transitions_from_demos requires a demo loader and agent.

    We test the internal _encoded_to_transitions helper directly since
    build_transitions_from_demos depends on a real DataLoader with Observation.
    """
    from evo_rlt.adapters.lerobot.offline_dataset import _encoded_to_transitions

    state_dim, action_dim, C = 10, 4, 3
    encoded = []
    frame_indices = list(range(5))
    for _ in frame_indices:
        s = torch.randn(state_dim)
        r = torch.randn(C, action_dim)
        e = torch.randn(C, action_dim)
        encoded.append((s, r, e))

    transitions = _encoded_to_transitions(
        encoded=encoded,
        frame_indices=frame_indices,
        episode_last_frame=4,
        chunk_length=C,
        stride=1,
    )
    assert len(transitions) == 2

    # Transition starting at t=1 should be terminal because next_state is x_{1+C}=x_4.
    assert transitions[-1].done.item() == 1.0
    for t in transitions[:-1]:
        assert t.done.item() == 0.0

    # next_state must be x_{t+C}, not the next sampled anchor.
    assert torch.allclose(transitions[0].next_state_vec, encoded[3][0])
    assert torch.allclose(transitions[1].next_state_vec, encoded[4][0])

    # Sparse binary reward only appears on the terminal chunk, at the final step.
    assert torch.equal(transitions[0].reward_seq, torch.zeros(C))
    assert torch.equal(transitions[1].reward_seq, torch.tensor([0.0, 0.0, 1.0]))

    # Shapes
    for t in transitions:
        assert t.state_vec.shape == (state_dim,)
        assert t.exec_chunk.shape == (C, action_dim)
        assert t.actual_steps.item() == C


def test_build_transitions_stride_uses_c_step_bootstrap():
    from evo_rlt.adapters.lerobot.offline_dataset import _encoded_to_transitions

    state_dim, action_dim, C, stride = 8, 3, 4, 2
    frame_indices = [0, 2, 4, 6, 8]
    encoded = []
    for _ in frame_indices:
        encoded.append((
            torch.randn(state_dim),
            torch.randn(C, action_dim),
            torch.randn(C, action_dim),
        ))

    transitions = _encoded_to_transitions(
        encoded=encoded,
        frame_indices=frame_indices,
        episode_last_frame=8,
        chunk_length=C,
        stride=stride,
    )

    assert len(transitions) == 3
    assert torch.allclose(transitions[0].next_state_vec, encoded[2][0])  # x_{0+4}
    assert torch.allclose(transitions[1].next_state_vec, encoded[3][0])  # x_{2+4}
    assert torch.allclose(transitions[2].next_state_vec, encoded[4][0])  # x_{4+4}
    assert all(t.actual_steps.item() == C for t in transitions)
    assert transitions[-1].done.item() == 1.0


def test_build_overlap_frame_indices_keeps_terminal_anchor():
    indices = build_overlap_frame_indices(
        episode_start=0,
        episode_stop=14,
        chunk_length=10,
        stride=2,
    )

    assert indices == [0, 2, 3, 4, 6, 8, 10, 12, 13]


def test_encoded_to_transitions_respects_episode_success_flag():
    """When episode_success=False, terminal chunk reward must sum to 0."""
    from evo_rlt.adapters.lerobot.offline_dataset import _encoded_to_transitions

    state_dim, action_dim, C = 10, 4, 3
    frame_indices = list(range(5))
    encoded = []
    for _ in frame_indices:
        encoded.append((
            torch.randn(state_dim),
            torch.randn(C, action_dim),
            torch.randn(C, action_dim),
        ))

    failed = _encoded_to_transitions(
        encoded=encoded,
        frame_indices=frame_indices,
        episode_last_frame=4,
        chunk_length=C,
        stride=1,
        episode_success=False,
    )
    assert failed[-1].done.item() == 1.0
    assert failed[-1].reward_seq.sum().item() == 0.0
    for t in failed:
        assert t.reward_seq.sum().item() == 0.0

    succeeded = _encoded_to_transitions(
        encoded=encoded,
        frame_indices=frame_indices,
        episode_last_frame=4,
        chunk_length=C,
        stride=1,
        episode_success=True,
    )
    assert succeeded[-1].done.item() == 1.0
    assert torch.equal(succeeded[-1].reward_seq, torch.tensor([0.0, 0.0, 1.0]))


def test_encoded_to_transitions_accepts_irregular_terminal_anchor():
    from evo_rlt.adapters.lerobot.offline_dataset import _encoded_to_transitions

    state_dim, action_dim, C, stride = 6, 2, 10, 2
    frame_indices = [0, 2, 3, 4, 6, 8, 10, 12, 13]
    encoded = []
    for _ in frame_indices:
        encoded.append((
            torch.randn(state_dim),
            torch.randn(C, action_dim),
            torch.randn(C, action_dim),
        ))

    transitions = _encoded_to_transitions(
        encoded=encoded,
        frame_indices=frame_indices,
        episode_last_frame=13,
        chunk_length=C,
        stride=stride,
    )

    assert [frame_indices[i] for i in range(len(frame_indices)) if frame_indices[i] + C <= 13] == [0, 2, 3]
    assert len(transitions) == 3
    assert torch.allclose(transitions[-1].next_state_vec, encoded[8][0])  # x_{3+10}=x_13
    assert transitions[-1].done.item() == 1.0


class _DemoBatchDataset(Dataset):
    def __init__(self, num_frames: int, chunk_length: int, proprio_dim: int, action_dim: int):
        self._items = []
        for frame_idx in range(num_frames):
            self._items.append({
                "proprio": torch.full((proprio_dim,), float(frame_idx)),
                "expert_actions": torch.full((chunk_length, action_dim), float(frame_idx)),
            })

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._items[idx]


class _FakePolicy:
    def __init__(self, chunk_length: int, action_dim: int):
        self.chunk_length = chunk_length
        self.action_dim = action_dim

    def eval(self) -> None:
        return None

    def encode_observation(self, obs):
        state_vec = obs.proprio.float()
        ref_chunk = state_vec[:, :1].unsqueeze(-1).repeat(1, self.chunk_length, self.action_dim)
        return state_vec, ref_chunk


def _build_demo_transitions_for_episode_success(episode_success: bool):
    chunk_length = 3
    action_dim = 2
    dataset = _DemoBatchDataset(num_frames=5, chunk_length=chunk_length, proprio_dim=4, action_dim=action_dim)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        collate_fn=rlt_demo_collate,
        num_workers=0,
        drop_last=False,
    )
    return build_transitions_from_demos(
        policy=_FakePolicy(chunk_length=chunk_length, action_dim=action_dim),
        demo_loader=loader,
        frame_indices=[0, 1, 2, 3, 4],
        episode_last_frame=4,
        chunk_length=chunk_length,
        device="cpu",
        episode_id=3,
        episode_success=episode_success,
    )


def test_build_transitions_from_demos_terminal_failure_has_zero_reward():
    transitions = _build_demo_transitions_for_episode_success(episode_success=False)
    assert transitions[-1].done.item() == 1.0
    assert transitions[-1].reward_seq.sum().item() == pytest.approx(0.0)


def test_build_transitions_from_demos_terminal_success_rewards_last_step():
    transitions = _build_demo_transitions_for_episode_success(episode_success=True)
    assert transitions[-1].done.item() == 1.0
    assert torch.equal(transitions[-1].reward_seq, torch.tensor([0.0, 0.0, 1.0]))


def test_raw_replay_uses_recorded_episode_outcomes():
    class LabeledDemos(_DemoBatchDataset):
        def get_episode_success(self, episode_idx):
            return {1: True, 2: False}[episode_idx]

    dataset = LabeledDemos(num_frames=18, chunk_length=4, proprio_dim=4, action_dim=2)
    config = RLTConfig(chunk_length=4, vla_horizon=4, proprio_dim=4, action_dim=2)
    with (
        patch.object(offline_dataset, "RLTDemoDataset", return_value=dataset),
        patch.object(offline_dataset, "_episode_frame_range", side_effect=[(6, 12), (12, 18)]),
    ):
        replay = offline_dataset.build_transition_replay_buffer(
            _FakePolicy(chunk_length=4, action_dim=2), "unused", config, episode_ids=[1, 2],
        )

    terminals = [t for t in replay.buffer if t.done.item()]
    assert [t.episode_id.item() for t in terminals] == [1, 2]
    assert terminals[0].reward_seq.tolist() == [0.0, 0.0, 0.0, 1.0]
    assert terminals[1].reward_seq.sum().item() == 0.0
