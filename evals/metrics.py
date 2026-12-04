"""Unbiased pass@k estimator and evaluation summary metrics for Sifter."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def pass_at_k(n: int, c: int, k: int) -> float:
    """Compute unbiased pass@k = 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    eff_k = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < eff_k:
        return 1.0
    return 1.0 - (math.comb(n - c, eff_k) / math.comb(n, eff_k))


def compute_checkpoint_metrics(
    traces: list[dict[str, Any]],
    k_values: tuple[int, ...] = (1, 5),
) -> dict[str, Any]:
    """Aggregate pass@k, latency, token count, recovery rate, and hack rate across tasks."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by_task[str(t["task_id"])].append(t)

    n_tasks = len(by_task)
    n_rollouts = len(traces)

    pass_scores: dict[str, float] = {}
    for k in k_values:
        if n_tasks == 0:
            pass_scores[f"pass@{k}"] = 0.0
            continue
        vals = []
        for group in by_task.values():
            n = len(group)
            c = sum(1 for r in group if bool(r.get("passed")) and not bool(r.get("is_hack")))
            vals.append(pass_at_k(n=n, c=c, k=k))
        pass_scores[f"pass@{k}"] = round(100.0 * sum(vals) / n_tasks, 2)

    avg_tokens = (
        round(sum(int(r.get("completion_tokens", 0)) for r in traces) / n_rollouts, 2)
        if n_rollouts
        else 0.0
    )
    avg_latency = (
        round(sum(float(r.get("oracle_latency_ms", 0.0)) for r in traces) / n_rollouts, 2)
        if n_rollouts
        else 0.0
    )
    hack_count = sum(1 for r in traces if bool(r.get("is_hack")))
    hack_rate = round(100.0 * hack_count / n_rollouts, 2) if n_rollouts else 0.0

    turn1_errors = [r for r in traces if bool(r.get("had_turn1_error"))]
    recovered = [r for r in turn1_errors if bool(r.get("recovered_after_error"))]
    recovery_rate = (
        round(100.0 * len(recovered) / len(turn1_errors), 2) if turn1_errors else 0.0
    )
    format_valid = sum(1 for r in traces if bool(r.get("final_sql")))
    format_valid_rate = round(100.0 * format_valid / n_rollouts, 2) if n_rollouts else 0.0

    # Per-tier pass@1 breakdown
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by_tier[str(t.get("tier", "unknown"))].append(t)
    tier_pass1: dict[str, float] = {}
    for tier, t_traces in sorted(by_tier.items()):
        t_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in t_traces:
            t_groups[str(r["task_id"])].append(r)
        t_vals = [
            pass_at_k(
                len(g),
                sum(1 for r in g if bool(r.get("passed")) and not bool(r.get("is_hack"))),
                1,
            )
            for g in t_groups.values()
        ]
        tier_pass1[tier] = round(100.0 * sum(t_vals) / len(t_vals), 2) if t_vals else 0.0

    return {
        "tasks_evaluated": n_tasks,
        "total_rollouts": n_rollouts,
        "rollouts_per_task": (n_rollouts // n_tasks) if n_tasks else 0,
        **pass_scores,
        "format_valid_rate_pct": format_valid_rate,
        "avg_completion_tokens": avg_tokens,
        "multi_turn_recovery_rate_pct": recovery_rate,
        "reward_hacking_rate_pct": hack_rate,
        "reward_hacks_count": hack_count,
        "avg_oracle_latency_ms": avg_latency,
        "tier_pass1_pct": tier_pass1,
    }
