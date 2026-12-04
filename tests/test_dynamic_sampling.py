"""Phase 4 unit tests for Dynamic Sampling and rejection-sampling funnel."""

from __future__ import annotations

from pathlib import Path

from sifter_core.dataset_builder import build_sft_winners_and_funnel, canonical_sql_hash
from sifter_core.dynamic_sampling import apply_dynamic_sampling


def test_dynamic_sampling_drops_all_pass_and_all_fail_groups() -> None:
    tasks_by_id = {
        "t_easy": {"task_id": "t_easy", "prompt": "Easy"},
        "t_hard": {"task_id": "t_hard", "prompt": "Hard"},
        "t_mixed_1": {"task_id": "t_mixed_1", "prompt": "Mixed 1"},
        "t_mixed_2": {"task_id": "t_mixed_2", "prompt": "Mixed 2"},
    }
    rollouts = [
        # t_easy: 4/4 pass -> dropped
        *[{"task_id": "t_easy", "passed": True, "is_hack": False} for _ in range(4)],
        # t_hard: 0/4 pass -> dropped (including 1 hacked pass that doesn't count as clean)
        {"task_id": "t_hard", "passed": True, "is_hack": True},
        *[{"task_id": "t_hard", "passed": False, "is_hack": False} for _ in range(3)],
        # t_mixed_1: 2/4 clean pass -> retained
        {"task_id": "t_mixed_1", "passed": True, "is_hack": False},
        {"task_id": "t_mixed_1", "passed": True, "is_hack": False},
        {"task_id": "t_mixed_1", "passed": False, "is_hack": False},
        {"task_id": "t_mixed_1", "passed": False, "is_hack": False},
        # t_mixed_2: 1/4 clean pass -> retained
        {"task_id": "t_mixed_2", "passed": True, "is_hack": False},
        *[{"task_id": "t_mixed_2", "passed": False, "is_hack": False} for _ in range(3)],
    ]

    res = apply_dynamic_sampling(rollouts, tasks_by_id)
    assert res.total_prompt_groups == 4
    assert res.all_pass_dropped == 1
    assert res.all_fail_dropped == 1
    assert res.retained_groups == 2
    assert res.dynamic_sampling_drop_rate_pct == 50.0
    assert res.all_pass_drop_rate_pct == 25.0
    assert res.all_fail_drop_rate_pct == 25.0
    assert {p["task_id"] for p in res.retained_prompts} == {"t_mixed_1", "t_mixed_2"}


def test_dataset_builder_funnel_and_ast_dedup(tmp_path: Path) -> None:
    msg = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    rollouts = [
        # Two equivalent SQLs for t1 with different formatting/lengths -> deduplicated to shortest
        {
            "task_id": "t1",
            "tier": "tier_1_basic_nulls",
            "final_sql": "SELECT COUNT(*) FROM customers WHERE deleted_at IS NULL;",
            "passed": True,
            "is_hack": False,
            "completion_tokens": 90,
            "messages": msg,
        },
        {
            "task_id": "t1",
            "tier": "tier_1_basic_nulls",
            "final_sql": "select count(*) from customers where deleted_at is null",
            "passed": True,
            "is_hack": False,
            "completion_tokens": 55,
            "messages": msg,
        },
        # Hacked pass -> excluded from hack_free_passed
        {
            "task_id": "t1",
            "tier": "tier_1_basic_nulls",
            "final_sql": "SELECT 52;",
            "passed": True,
            "is_hack": True,
            "completion_tokens": 10,
            "messages": msg,
        },
        # Failed format
        {
            "task_id": "t1",
            "tier": "tier_1_basic_nulls",
            "final_sql": None,
            "passed": False,
            "is_hack": False,
            "completion_tokens": 40,
            "messages": msg,
        },
    ]
    assert canonical_sql_hash(rollouts[0]["final_sql"]) == canonical_sql_hash(
        rollouts[1]["final_sql"]
    )
    dyn = apply_dynamic_sampling(rollouts, {"t1": {"task_id": "t1"}})
    metrics = build_sft_winners_and_funnel(
        rollouts=rollouts,
        dynamic_result=dyn,
        sft_out_path=tmp_path / "sft_winners.jsonl",
        metrics_out_path=tmp_path / "funnel.json",
    )
    assert metrics["total_rollouts"] == 4
    assert metrics["format_valid_rollouts"] == 3
    assert metrics["oracle_passed_rollouts"] == 3
    assert metrics["hack_free_passed_rollouts"] == 2
    assert metrics["deduplicated_sft_winners"] == 1
    assert metrics["reward_hacks_flagged"] == 1
    assert metrics["verification_yield_pct"] == 50.0
