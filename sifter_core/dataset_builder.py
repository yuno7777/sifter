"""Deterministic rejection-sampling & AST-deduplication dataset builder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import sqlglot

from sifter_core.dynamic_sampling import DynamicSamplingResult


def canonical_sql_hash(sql: str) -> str:
    """Compute canonical sqlglot AST hash for exact semantic deduplication."""
    try:
        parsed = sqlglot.parse_one(sql, read="postgres")
        canonical = parsed.sql(dialect="postgres")
    except Exception:
        canonical = " ".join((sql or "").lower().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_sft_winners_and_funnel(
    rollouts: list[dict[str, Any]],
    dynamic_result: DynamicSamplingResult,
    sft_out_path: Path,
    metrics_out_path: Path,
) -> dict[str, Any]:
    """Filter raw rollouts through the 5-stage deterministic verification funnel."""
    total_rollouts = len(rollouts)
    format_valid = [r for r in rollouts if bool(r.get("final_sql"))]
    oracle_passed = [r for r in format_valid if bool(r.get("passed"))]
    hack_flagged = [r for r in rollouts if bool(r.get("is_hack"))]
    hack_free_passed = [r for r in oracle_passed if not bool(r.get("is_hack"))]

    # Deduplicate by (task_id, canonical_sql_hash), keeping the shortest clean trajectory per key
    dedup_by_ast: dict[tuple[str, str], dict[str, Any]] = {}
    for r in hack_free_passed:
        key = (str(r["task_id"]), canonical_sql_hash(str(r["final_sql"])))
        toks = int(r.get("completion_tokens", 10**9))
        if key not in dedup_by_ast or toks < int(dedup_by_ast[key].get("completion_tokens", 10**9)):
            dedup_by_ast[key] = r

    sft_records: list[dict[str, Any]] = []
    for (tid, _ast_h), win in sorted(
        dedup_by_ast.items(), key=lambda kv: (kv[0][0], int(kv[1].get("completion_tokens", 0)))
    ):
        sft_records.append(
            {
                "task_id": tid,
                "tier": win.get("tier", "unknown"),
                "messages": win["messages"],
                "final_sql": win["final_sql"],
                "completion_tokens": win.get("completion_tokens", 0),
                "turns_used": win.get("turns_used", 1),
            }
        )

    sft_out_path.parent.mkdir(parents=True, exist_ok=True)
    with sft_out_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec) + "\n")

    verification_yield_pct = (
        round(100.0 * len(hack_free_passed) / total_rollouts, 2) if total_rollouts else 0.0
    )
    format_valid_pct = (
        round(100.0 * len(format_valid) / total_rollouts, 2) if total_rollouts else 0.0
    )

    funnel_metrics = {
        "total_rollouts": total_rollouts,
        "format_valid_rollouts": len(format_valid),
        "format_valid_pct": format_valid_pct,
        "oracle_passed_rollouts": len(oracle_passed),
        "hack_free_passed_rollouts": len(hack_free_passed),
        "deduplicated_ast_winners": len(dedup_by_ast),
        "deduplicated_sft_winners": len(sft_records),
        "verification_yield_pct": verification_yield_pct,
        "reward_hacks_flagged": len(hack_flagged),
        "dynamic_sampling": {
            "total_prompt_groups": dynamic_result.total_prompt_groups,
            "retained_groups": dynamic_result.retained_groups,
            "all_pass_dropped": dynamic_result.all_pass_dropped,
            "all_fail_dropped": dynamic_result.all_fail_dropped,
            "dynamic_sampling_drop_rate_pct": dynamic_result.dynamic_sampling_drop_rate_pct,
            "all_pass_drop_rate_pct": dynamic_result.all_pass_drop_rate_pct,
            "all_fail_drop_rate_pct": dynamic_result.all_fail_drop_rate_pct,
        },
    }

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(funnel_metrics, indent=2), encoding="utf-8")
    return funnel_metrics
