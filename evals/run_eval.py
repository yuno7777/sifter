"""Held-out evaluation benchmarking Base vs. SFT-Only vs. SFT+DAPO on isolated tasks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from curriculum.schemas import TaskSpec
from evals.failure_analysis import build_failure_taxonomy
from evals.metrics import compute_checkpoint_metrics
from sandbox.oracle import OracleSandbox
from sandbox.verifier import SQLVerifier
from sifter_core.config import (
    load_hardware_profile,
    load_sandbox_config,
    load_sft_config,
    load_smoke_config,
)
from sifter_core.rollout_collector import collect_task_rollouts
from train.model_loader import (
    clear_cuda_cache,
    get_peak_vram_gb,
    load_model_and_tokenizer,
    reset_peak_vram,
)


def run_heldout_evaluation(
    split_path: Path = Path("artifacts/datasets/held_out.jsonl"),
    out_path: Path = Path("artifacts/metrics/eval_summary.json"),
    sandbox_cfg_path: Path = Path("configs/sandbox.yaml"),
    n_rollouts: int = 5,
    mode: str = "auto",
    tasks_limit: int = 0,
) -> dict[str, Any]:
    """Benchmark Base, SFT-Only, and SFT+DAPO sequentially with strict CUDA cleanup."""
    hw = load_hardware_profile()
    effective_mode = (
        "gpu" if (mode == "auto" and hw.get("selected_profile") == "gpu_8gb") else mode
    )
    if effective_mode == "auto":
        effective_mode = "smoke"

    sb_cfg = load_sandbox_config(sandbox_cfg_path)
    oracle = OracleSandbox(sb_cfg)
    if not oracle.healthcheck():
        raise RuntimeError("Execution Oracle is not reachable for held-out evaluation.")
    verifier = SQLVerifier(oracle)

    tasks = [
        TaskSpec.model_validate_json(line)
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tasks_limit > 0 and tasks_limit < len(tasks):
        by_tier: dict[str, list[TaskSpec]] = {}
        for t in tasks:
            by_tier.setdefault(t.tier, []).append(t)
        selected: list[TaskSpec] = []
        tier_names = sorted(by_tier.keys())
        idx_t = 0
        while len(selected) < tasks_limit and any(by_tier.values()):
            tn = tier_names[idx_t % len(tier_names)]
            if by_tier[tn]:
                selected.append(by_tier[tn].pop(0))
            idx_t += 1
        tasks = selected

    if effective_mode == "gpu":
        sft_cfg = load_sft_config("configs/sft.yaml")
        model_id = sft_cfg.base_model
        load_in_4bit = True
        max_new_tokens = 64
        sub_batch = min(4, n_rollouts)
    else:
        smoke_cfg = load_smoke_config("configs/smoke.yaml")
        model_id = smoke_cfg.base_model
        load_in_4bit = False
        n_rollouts = min(n_rollouts, smoke_cfg.eval_k)
        max_new_tokens = 96
        sub_batch = min(2, n_rollouts)

    checkpoints = [
        ("base", None),
        ("sft_only", Path("artifacts/checkpoints/sft_lora")),
        ("sft_dapo", Path("artifacts/checkpoints/sft_dapo_lora")),
    ]

    all_traces: list[dict[str, Any]] = []
    checkpoint_results: dict[str, Any] = {}
    t_total = time.perf_counter()

    for ckpt_name, adapter_path in checkpoints:
        clear_cuda_cache()
        reset_peak_vram()
        t0 = time.perf_counter()

        adapter_arg = (
            adapter_path
            if (adapter_path is not None and (adapter_path / "adapter_config.json").exists())
            else None
        )
        model, tokenizer, backend = load_model_and_tokenizer(
            model_id=model_id,
            load_in_4bit=load_in_4bit,
            adapter_path=adapter_arg,
            for_training=False,
            padding_side="left",
        )

        ckpt_traces: list[dict[str, Any]] = []
        for idx, task in enumerate(tasks, start=1):
            recs = collect_task_rollouts(
                task=task,
                model=model,
                tokenizer=tokenizer,
                oracle=oracle,
                verifier=verifier,
                group_size=n_rollouts,
                max_new_tokens=max_new_tokens,
                sub_batch_size=sub_batch,
                max_turns=1,
            )
            for r in recs:
                r["checkpoint"] = ckpt_name
                ckpt_traces.append(r)
            passes = sum(1 for r in recs if r["passed"] and not r["is_hack"])
            print(
                f"[eval:{ckpt_name}] ({idx}/{len(tasks)}) {task.task_id} -> {passes}/{n_rollouts}",
                flush=True,
            )
            clear_cuda_cache()

        peak_vram = get_peak_vram_gb()
        elapsed = round(time.perf_counter() - t0, 2)
        del model
        clear_cuda_cache()

        metrics = compute_checkpoint_metrics(ckpt_traces, k_values=(1, 5))
        metrics["elapsed_seconds"] = elapsed
        metrics["peak_vram_gb"] = peak_vram
        metrics["loader_backend"] = backend
        metrics["adapter_loaded"] = str(adapter_arg) if adapter_arg else None
        checkpoint_results[ckpt_name] = metrics
        all_traces.extend(ckpt_traces)

    traces_path = Path("artifacts/metrics/eval_traces.jsonl")
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("w", encoding="utf-8") as f:
        for tr in all_traces:
            f.write(json.dumps(tr) + "\n")

    taxonomy = build_failure_taxonomy(
        traces=all_traces,
        checkpoint_name="sft_dapo",
        out_path=Path("artifacts/metrics/failure_taxonomy.json"),
    )

    summary = {
        "mode": effective_mode,
        "model_id": model_id,
        "split_path": str(split_path),
        "held_out_tasks": len(tasks),
        "rollouts_per_task_n": n_rollouts,
        "total_elapsed_seconds": round(time.perf_counter() - t_total, 2),
        "checkpoints": checkpoint_results,
        "failure_taxonomy_summary": taxonomy["bucket_counts"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
