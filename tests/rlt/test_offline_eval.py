from __future__ import annotations

import math
from unittest.mock import patch

import torch

from evo_rlt.core.evaluator import evaluate_offline, OfflineEvalMetrics
from evo_rlt.core.trainer import offline_rl_loop
from tests.rlt.helpers import make_test_algorithm, fill_buffer, make_batch


def test_evaluate_offline_returns_metrics():
    algorithm, cfg = make_test_algorithm()
    algorithm.policy.freeze_vla()
    algorithm.policy.freeze_rl_token_encoder()
    val_buf = fill_buffer(30)

    metrics = evaluate_offline(algorithm, val_buf, cfg, num_batches=3)

    assert isinstance(metrics, OfflineEvalMetrics)
    assert not math.isnan(metrics.expert_action_mse)
    assert not math.isnan(metrics.ref_action_mse)
    assert not math.isnan(metrics.mean_q_policy)
    assert not math.isnan(metrics.mean_q_expert)
    assert not math.isnan(metrics.q_gap)
    assert not math.isnan(metrics.mean_critic_td_error)
    assert metrics.expert_action_mse >= 0.0
    assert metrics.ref_action_mse >= 0.0


def test_evaluate_offline_q_gap_sign():
    """After some training, q_gap = Q(policy) - Q(expert) should not be NaN."""
    algorithm, cfg = make_test_algorithm()
    algorithm.policy.freeze_vla()
    algorithm.policy.freeze_rl_token_encoder()
    buf = fill_buffer(50)

    offline_rl_loop(algorithm, cfg, buf)

    val_buf = fill_buffer(20)
    metrics = evaluate_offline(algorithm, val_buf, cfg, num_batches=5)

    assert not math.isnan(metrics.q_gap)
    # q_gap is mean_q_policy - mean_q_expert: should be a finite number
    assert math.isfinite(metrics.q_gap)


def test_evaluate_offline_reports_ref_dropped_mse():
    algorithm, cfg = make_test_algorithm()
    algorithm.policy.freeze_vla()
    algorithm.policy.freeze_rl_token_encoder()
    val_buf = fill_buffer(30)

    metrics = evaluate_offline(algorithm, val_buf, cfg, num_batches=3)

    assert hasattr(metrics, "ref_dropped_mse")
    assert not math.isnan(metrics.ref_dropped_mse)
    assert metrics.ref_dropped_mse >= 0.0


def test_expert_mse_counts_only_executed_steps_across_batches():
    algorithm, cfg = make_test_algorithm(batch_size=1)
    val_buf = fill_buffer(1)
    short, full = make_batch(1), make_batch(1)
    short["actual_steps"].fill_(1)
    short["done"].fill_(1)
    short["exec_chunk_flat"].zero_()
    short["exec_chunk_flat"][:, :cfg.action_dim] = 1.0
    full["exec_chunk_flat"].zero_()
    short["ref_chunk_flat"].fill_(1)
    full["ref_chunk_flat"].zero_()

    prediction = torch.ones_like(short["exec_chunk_flat"])
    with (
        patch.object(val_buf, "sample", side_effect=[short, full]),
        patch.object(algorithm.policy.actor, "forward", return_value=(prediction, None)),
    ):
        metrics = evaluate_offline(algorithm, val_buf, cfg, num_batches=2)

    # One correct step and a full chunk of unit errors. The reference is full-length.
    expected = cfg.chunk_length / (1 + cfg.chunk_length)
    assert math.isclose(metrics.expert_action_mse, expected)
    assert math.isclose(metrics.ref_dropped_mse, expected)
    assert metrics.ref_action_mse == 0.5
