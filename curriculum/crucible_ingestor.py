"""Crucible -> Sifter failure-trace ingestor with live Oracle verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from curriculum.schemas import (
    TaskSpec,
    compute_template_fingerprint,
    extract_required_tables,
)
from curriculum.splits import prompt_jaccard
from sandbox.oracle import OracleSandbox
from sifter_core.config import SandboxConfig


def ingest_crucible_failures(
    input_path: Path,
    out_path: Path,
    sandbox_cfg: SandboxConfig,
    merge_train_path: Path | None = None,
    held_out_path: Path = Path("artifacts/datasets/held_out.jsonl"),
) -> dict[str, Any]:
    """Validate Crucible exported failure traces against Oracle and save to train-only JSONL."""
    oracle = OracleSandbox(sandbox_cfg)
    if not oracle.healthcheck():
        raise RuntimeError("Execution Oracle is not reachable for Crucible ingestion.")

    # Load held_out tasks to guarantee zero leakage on ingestion
    held_out_tasks: list[TaskSpec] = []
    if held_out_path.exists():
        for line in held_out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                held_out_tasks.append(TaskSpec.model_validate_json(line))
    held_fps = {t.template_fingerprint for t in held_out_tasks}

    valid_tasks: list[TaskSpec] = []
    rejected: list[dict[str, str]] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                rejected.append({"line": str(line_num), "reason": f"invalid_json: {exc}"})
                continue

            trace_id = str(rec.get("trace_id") or f"crucible_{line_num:03d}")
            prompt = str(rec.get("task_prompt") or "").strip()
            expected_sql = str(rec.get("expected_sql") or "").strip()
            order_sensitive = bool(rec.get("order_sensitive", False))

            if not prompt or not expected_sql:
                rejected.append({"trace_id": trace_id, "reason": "missing_prompt_or_expected_sql"})
                continue

            res = oracle.execute_readonly(expected_sql)
            if not res.ok:
                rejected.append(
                    {
                        "trace_id": trace_id,
                        "reason": f"oracle_execution_failed: {res.error_type}: {res.error_message}",
                    }
                )
                continue

            fp = compute_template_fingerprint(expected_sql)
            is_leaked = fp in held_fps or any(
                prompt_jaccard(prompt, h.prompt) >= 0.85 for h in held_out_tasks
            )
            if is_leaked:
                rejected.append({"trace_id": trace_id, "reason": "held_out_leakage_blocked"})
                continue

            valid_tasks.append(
                TaskSpec(
                    task_id=f"crucible_{trace_id}",
                    tier="crucible_ingested",
                    source="crucible_failure_trace",
                    prompt=prompt,
                    reference_sql=expected_sql,
                    required_tables=extract_required_tables(expected_sql),
                    order_sensitive=order_sensitive,
                    template_fingerprint=fp,
                    split="train",
                )
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for t in valid_tasks:
            out_f.write(t.model_dump_json() + "\n")

    merged_count = 0
    if merge_train_path is not None and merge_train_path.exists() and valid_tasks:
        existing_ids: set[str] = set()
        for line in merge_train_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(TaskSpec.model_validate_json(line).task_id)
        with merge_train_path.open("a", encoding="utf-8") as mf:
            for t in valid_tasks:
                if t.task_id not in existing_ids:
                    mf.write(t.model_dump_json() + "\n")
                    merged_count += 1

    return {
        "input_path": str(input_path),
        "out_path": str(out_path),
        "ingested_valid": len(valid_tasks),
        "rejected_count": len(rejected),
        "rejected_details": rejected,
        "merged_into_train": merged_count,
    }
