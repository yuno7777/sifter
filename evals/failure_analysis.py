"""Honest failure-mode taxonomy classifier for held-out SFT+DAPO traces."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def classify_failure_bucket(trace: dict[str, Any]) -> str:
    """Classify a failing trace into one of 7 concrete failure taxonomy buckets."""
    if bool(trace.get("is_hack")):
        return "REWARD_HACK_BLOCKED"

    err = str(trace.get("error_type") or "").upper()
    sql = str(trace.get("final_sql") or "").upper()
    prompt = str(trace.get("prompt") or "").lower()

    if not sql:
        if "MAX_TURNS" in err:
            return "MAX_TURNS_EXCEEDED"
        return "FORMAT_DRIFT"

    sql_errs = {"SQL_SYNTAX_ERROR", "UNDEFINED_TABLE_OR_COLUMN", "DIVISION_BY_ZERO"}
    if err in sql_errs or err.startswith("PG_ERROR"):
        return "SQL_SYNTAX_ERROR"

    if "deleted_at" in prompt or "active" in prompt or "join" in prompt:
        if "DELETED_AT" not in sql or "JOIN" not in sql:
            return "WRONG_JOIN_OR_SOFT_DELETE"

    if "null" in prompt or "coalesce" in prompt:
        if "COALESCE" not in sql and "IS NULL" not in sql and "IS NOT NULL" not in sql:
            return "NULL_OR_COALESCE_BUG"

    agg_kws = ("rank", "row_number", "cte", "window", "running", "average", "sum")
    if any(kw in prompt for kw in agg_kws):
        return "AGGREGATION_OR_WINDOW_ERROR"

    return "WRONG_JOIN_OR_SOFT_DELETE"


def build_failure_taxonomy(
    traces: list[dict[str, Any]],
    checkpoint_name: str = "sft_dapo",
    out_path: Path = Path("artifacts/metrics/failure_taxonomy.json"),
) -> dict[str, Any]:
    """Summarize failure buckets and save 3 representative real failure examples."""
    failing = [
        t
        for t in traces
        if t.get("checkpoint") == checkpoint_name
        and (not bool(t.get("passed")) or bool(t.get("is_hack")))
    ]

    counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()

    for t in failing:
        bucket = classify_failure_bucket(t)
        counts[bucket] += 1
        tid = str(t.get("task_id", ""))
        if len(examples) < 3 and tid not in seen_tasks:
            seen_tasks.add(tid)
            examples.append(
                {
                    "task_id": tid,
                    "tier": t.get("tier", "unknown"),
                    "bucket": bucket,
                    "prompt": t.get("prompt", ""),
                    "candidate_sql": t.get("final_sql"),
                    "error_type": t.get("error_type"),
                    "reference_sql": t.get("reference_sql", ""),
                }
            )

    total_fail = len(failing)
    pct_breakdown = {
        k: round(100.0 * v / total_fail, 2) if total_fail else 0.0
        for k, v in counts.most_common()
    }

    report = {
        "checkpoint": checkpoint_name,
        "total_failing_rollouts": total_fail,
        "bucket_counts": dict(counts.most_common()),
        "bucket_percentages": pct_breakdown,
        "representative_examples": examples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
