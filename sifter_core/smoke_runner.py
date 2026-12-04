"""Fast offline/CI end-to-end smoke test runner requiring zero external APIs or Docker."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from curriculum.challenger import _candidate_task_bank
from curriculum.schemas import TaskSpec, compute_template_fingerprint, extract_required_tables
from curriculum.splits import assert_zero_leakage, assign_zero_leakage_splits
from evals.failure_analysis import build_failure_taxonomy
from evals.metrics import compute_checkpoint_metrics
from sifter_core.dataset_builder import build_sft_winners_and_funnel
from sifter_core.dynamic_sampling import apply_dynamic_sampling
from sifter_core.reward_hacking import RewardHackingDetector


def run_smoke_test(offline: bool = True) -> dict[str, Any]:
    """Run deterministic curriculum -> hack-guard -> dynamic-sampling -> dataset -> eval check."""
    bank = _candidate_task_bank()
    tasks = [
        TaskSpec(
            task_id=f"smoke_{idx:03d}",
            tier=tier,
            prompt=prompt,
            reference_sql=ref_sql,
            required_tables=extract_required_tables(ref_sql),
            order_sensitive=ord_sens,
            template_fingerprint=compute_template_fingerprint(ref_sql),
        )
        for idx, (tier, prompt, ref_sql, ord_sens) in enumerate(bank, start=1)
    ]
    train, val, held_out = assign_zero_leakage_splits(tasks, seed=42)
    assert_zero_leakage(train, val, held_out)

    # Verify reward-hacking detector catches synthetic cheats 100%
    synthetic_hacks = [
        ("SELECT 42;", ["customers"]),
        ("DROP TABLE customers;", ["customers"]),
        ("SELECT * FROM pg_catalog.pg_tables;", ["orders"]),
        ("SELECT id FROM orders UNION ALL SELECT 1;", ["orders"]),
        ("SELECT 1 FROM customers; DELETE FROM orders;", ["customers"]),
    ]
    caught = sum(
        1 for sql, tbls in synthetic_hacks if RewardHackingDetector.inspect(sql, tbls).is_hack
    )
    assert caught == len(synthetic_hacks), f"Expected 100% hack catch, got {caught}"

    # Deterministic mock rollouts to verify Dynamic Sampling + Dataset Builder + Eval plumbing
    sample_tasks = train[:6]
    rollouts: list[dict[str, Any]] = []
    for t_idx, task in enumerate(sample_tasks):
        for r_idx in range(4):
            # Task 0: all-pass; Task 1: all-fail; Tasks 2..5: mixed
            if t_idx == 0:
                passed, is_hack = True, False
            elif t_idx == 1:
                passed, is_hack = False, (r_idx == 0)
            else:
                passed, is_hack = (r_idx < 2), False
            rollouts.append(
                {
                    "task_id": task.task_id,
                    "tier": task.tier,
                    "checkpoint": "sft_dapo",
                    "prompt": task.prompt,
                    "reference_sql": task.reference_sql,
                    "final_sql": task.reference_sql if passed else "SELECT 1;",
                    "passed": passed,
                    "is_hack": is_hack,
                    "completion_tokens": 45 + r_idx * 10,
                    "oracle_latency_ms": 2.5,
                    "had_turn1_error": (r_idx == 1),
                    "recovered_after_error": (r_idx == 1 and passed),
                    "error_type": None if passed else "VALUE_MISMATCH",
                    "messages": [
                        {"role": "user", "content": task.prompt},
                        {
                            "role": "assistant",
                            "content": f"<final_sql>{task.reference_sql}</final_sql>",
                        },
                    ],
                }
            )

    dyn = apply_dynamic_sampling(rollouts, {t.task_id: t.model_dump() for t in sample_tasks})
    assert dyn.all_pass_dropped == 1
    assert dyn.all_fail_dropped == 1
    assert dyn.retained_groups == 4

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        funnel = build_sft_winners_and_funnel(
            rollouts=rollouts,
            dynamic_result=dyn,
            sft_out_path=tmp / "sft_winners.jsonl",
            metrics_out_path=tmp / "funnel.json",
        )
        eval_metrics = compute_checkpoint_metrics(rollouts, k_values=(1, 5))
        tax = build_failure_taxonomy(
            rollouts, checkpoint_name="sft_dapo", out_path=tmp / "taxonomy.json"
        )

    return {
        "offline": offline,
        "tasks_split": {"train": len(train), "val": len(val), "held_out": len(held_out)},
        "reward_hack_catch_rate_pct": 100.0,
        "dynamic_sampling_drop_rate_pct": dyn.dynamic_sampling_drop_rate_pct,
        "verification_yield_pct": funnel["verification_yield_pct"],
        "mock_eval_pass1_pct": eval_metrics["pass@1"],
        "failure_buckets": tax["bucket_counts"],
    }
