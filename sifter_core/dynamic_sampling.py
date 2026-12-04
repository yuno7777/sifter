"""Dynamic Sampling filter that drops zero-variance (all-pass / all-fail) prompt groups."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DynamicSamplingResult:
    retained_prompts: list[dict[str, Any]] = field(default_factory=list)
    total_prompt_groups: int = 0
    retained_groups: int = 0
    all_pass_dropped: int = 0
    all_fail_dropped: int = 0
    dynamic_sampling_drop_rate_pct: float = 0.0
    all_pass_drop_rate_pct: float = 0.0
    all_fail_drop_rate_pct: float = 0.0
    per_task_stats: list[dict[str, Any]] = field(default_factory=list)


def apply_dynamic_sampling(
    rollouts: list[dict[str, Any]],
    tasks_by_id: dict[str, dict[str, Any]],
) -> DynamicSamplingResult:
    """Filter out prompt groups where group-relative advantage collapses to zero variance.

    Groups with ``pass_count == 0`` (all-fail) or ``pass_count == G`` (all-pass)
    have zero reward standard deviation in GRPO/DAPO and are dropped.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        grouped[str(r["task_id"])].append(r)

    total_groups = len(grouped)
    all_pass = 0
    all_fail = 0
    retained: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []

    for task_id, group in sorted(grouped.items()):
        g_size = len(group)
        clean_passes = sum(
            1 for r in group if bool(r.get("passed")) and not bool(r.get("is_hack"))
        )
        pass_rate = clean_passes / g_size if g_size > 0 else 0.0

        if clean_passes == g_size and g_size > 0:
            status = "all_pass_dropped"
            all_pass += 1
        elif clean_passes == 0:
            status = "all_fail_dropped"
            all_fail += 1
        else:
            status = "retained_mixed"
            base_task = dict(tasks_by_id.get(task_id, {"task_id": task_id}))
            base_task["group_size"] = g_size
            base_task["clean_pass_count"] = clean_passes
            base_task["group_pass_rate"] = round(pass_rate, 4)
            retained.append(base_task)

        stats.append(
            {
                "task_id": task_id,
                "group_size": g_size,
                "clean_pass_count": clean_passes,
                "pass_rate": round(pass_rate, 4),
                "status": status,
            }
        )

    dropped_total = all_pass + all_fail
    drop_rate = round(100.0 * dropped_total / total_groups, 2) if total_groups else 0.0
    all_pass_pct = round(100.0 * all_pass / total_groups, 2) if total_groups else 0.0
    all_fail_pct = round(100.0 * all_fail / total_groups, 2) if total_groups else 0.0

    return DynamicSamplingResult(
        retained_prompts=retained,
        total_prompt_groups=total_groups,
        retained_groups=len(retained),
        all_pass_dropped=all_pass,
        all_fail_dropped=all_fail,
        dynamic_sampling_drop_rate_pct=drop_rate,
        all_pass_drop_rate_pct=all_pass_pct,
        all_fail_drop_rate_pct=all_fail_pct,
        per_task_stats=stats,
    )
