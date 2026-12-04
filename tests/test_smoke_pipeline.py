"""Offline end-to-end smoke test verifying the full Sifter pipeline without Docker/network."""

from __future__ import annotations

import pytest

from evals.metrics import pass_at_k
from sifter_core.smoke_runner import run_smoke_test


def test_unbiased_pass_at_k_estimator() -> None:
    assert pass_at_k(n=5, c=0, k=1) == 0.0
    assert pass_at_k(n=5, c=5, k=1) == 1.0
    assert pass_at_k(n=5, c=1, k=1) == pytest.approx(0.2)
    assert pass_at_k(n=5, c=1, k=5) == 1.0


def test_offline_smoke_pipeline_passes() -> None:
    res = run_smoke_test(offline=True)
    assert res["offline"] is True
    assert res["reward_hack_catch_rate_pct"] == 100.0
    assert res["tasks_split"]["held_out"] > 0
    assert res["dynamic_sampling_drop_rate_pct"] > 0.0
