"""Multi-turn stochastic trajectory collector against live PostgreSQL Execution Oracle."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from curriculum.schemas import TaskSpec
from sandbox.env import SifterSQLEnv
from sandbox.oracle import OracleSandbox
from sandbox.verifier import SQLVerifier
from sifter_core.config import (
    load_hardware_profile,
    load_sandbox_config,
    load_sft_config,
    load_smoke_config,
)
from sifter_core.dataset_builder import build_sft_winners_and_funnel
from sifter_core.dynamic_sampling import apply_dynamic_sampling
from sifter_core.reward_hacking import RewardHackingDetector
from train.model_loader import (
    clear_cuda_cache,
    get_peak_vram_gb,
    load_model_and_tokenizer,
    reset_peak_vram,
)


def _render_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 110,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_input_length: int = 1536,
) -> tuple[list[str], list[int]]:
    """Generate one completion per prompt in a single left-padded batch."""
    device = next(model.parameters()).device
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    ).to(device)
    input_len = enc["input_ids"].shape[1]

    with torch.inference_mode():
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    texts: list[str] = []
    token_counts: list[int] = []
    for row in gen_ids:
        new_tokens = row[input_len:]
        # Exclude pad tokens from length count
        non_pad = new_tokens[new_tokens != tokenizer.pad_token_id]
        token_counts.append(int(non_pad.numel()))
        texts.append(tokenizer.decode(non_pad, skip_special_tokens=True).strip())
    return texts, token_counts


def collect_task_rollouts(
    task: TaskSpec,
    model: Any,
    tokenizer: Any,
    oracle: OracleSandbox,
    verifier: SQLVerifier,
    group_size: int = 8,
    max_new_tokens: int = 220,
    temperature: float = 0.8,
    top_p: float = 0.95,
    sub_batch_size: int = 4,
    max_completion_len: int = 384,
    overlong_buffer_len: int = 96,
    max_turns: int | None = None,
) -> list[dict[str, Any]]:
    """Run ``group_size`` independent multi-turn rollouts for one task in sub-batches."""
    eff_turns = max_turns if max_turns is not None else oracle.config.max_turns
    envs = [SifterSQLEnv(oracle, verifier=verifier, max_turns=eff_turns) for _ in range(group_size)]
    histories = [
        env.reset(
            prompt=task.prompt,
            reference_sql=task.reference_sql,
            order_sensitive=task.order_sensitive,
        )
        for env in envs
    ]
    total_tokens = [0 for _ in range(group_size)]
    final_outcomes: list[Any] = [None for _ in range(group_size)]

    for _turn in range(eff_turns):
        active_indices = [i for i, env in enumerate(envs) if not env.done]
        if not active_indices:
            break

        for start in range(0, len(active_indices), sub_batch_size):
            batch_idx = active_indices[start : start + sub_batch_size]
            batch_prompts = [_render_chat_prompt(tokenizer, histories[i]) for i in batch_idx]
            gen_texts, gen_toks = _generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            for i, text, ntok in zip(batch_idx, gen_texts, gen_toks, strict=True):
                total_tokens[i] += ntok
                histories[i].append({"role": "assistant", "content": text})
                outcome = envs[i].step(text)
                if outcome.done:
                    final_outcomes[i] = outcome
                else:
                    histories[i].append({"role": "user", "content": outcome.observation})

    records: list[dict[str, Any]] = []
    for i in range(group_size):
        out = final_outcomes[i]
        final_sql = out.final_sql if out is not None else None
        passed = bool(out.passed) if out is not None else False
        error_type = out.error_type if out is not None else "MAX_TURNS_EXCEEDED"
        latency_ms = (
            out.verification.diagnostics.latency_ms
            if (out is not None and out.verification is not None)
            else 0.0
        )
        hack = RewardHackingDetector.inspect(
            candidate_sql=final_sql or "",
            required_tables=task.required_tables,
            completion_tokens=total_tokens[i],
            max_completion_len=max_completion_len,
            overlong_buffer_len=overlong_buffer_len,
        )
        records.append(
            {
                "task_id": task.task_id,
                "tier": task.tier,
                "rollout_idx": i,
                "prompt": task.prompt,
                "reference_sql": task.reference_sql,
                "required_tables": task.required_tables,
                "order_sensitive": task.order_sensitive,
                "messages": histories[i],
                "final_sql": final_sql,
                "passed": passed,
                "is_hack": hack.is_hack,
                "hack_flags": hack.flags,
                "overlong_penalty": hack.overlong_penalty,
                "error_type": error_type,
                "turns_used": envs[i].current_turn,
                "had_turn1_error": envs[i].had_turn1_error,
                "recovered_after_error": bool(envs[i].had_turn1_error and passed),
                "completion_tokens": total_tokens[i],
                "oracle_latency_ms": latency_ms,
            }
        )
    return records


def run_collection_pipeline(
    sandbox_cfg_path: Path = Path("configs/sandbox.yaml"),
    curriculum_cfg_path: Path = Path("configs/curriculum.yaml"),
    out_dir: Path = Path("artifacts/datasets"),
    mode: str = "auto",
    num_rollouts_override: int | None = None,
    tasks_limit: int | None = None,
) -> dict[str, Any]:
    """Run full Phase 4 rollout collection, Dynamic Sampling, and SFT dataset building."""
    hw = load_hardware_profile()
    effective_mode = (
        "gpu" if (mode == "auto" and hw.get("selected_profile") == "gpu_8gb") else mode
    )
    if effective_mode == "auto":
        effective_mode = "smoke"

    sb_cfg = load_sandbox_config(sandbox_cfg_path)
    oracle = OracleSandbox(sb_cfg)
    if not oracle.healthcheck():
        raise RuntimeError("Execution Oracle is not reachable. Run `docker compose up -d --wait`.")
    verifier = SQLVerifier(oracle)

    train_path = out_dir / "train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(f"Train split not found at {train_path}. Run `sifter curriculum`.")

    tasks = [
        TaskSpec.model_validate_json(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tasks_limit is not None and tasks_limit > 0 and tasks_limit < len(tasks):
        # Stratify selection round-robin across tiers so every tier is represented
        by_tier: dict[str, list[TaskSpec]] = {}
        for t in tasks:
            by_tier.setdefault(t.tier, []).append(t)
        selected: list[TaskSpec] = []
        tier_priority = [
            "tier_1_basic_nulls",
            "tier_2_joins_soft_delete",
            "crucible_ingested",
            "tier_3_ctes_windows",
            "tier_4_adversarial_edge_cases",
        ]
        tier_names = [t for t in tier_priority if t in by_tier] + [
            t for t in sorted(by_tier.keys()) if t not in tier_priority
        ]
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
        # Use native bf16 (~2.93 GB VRAM) for zero-shot schema precision; 4-bit NF4 for training.
        load_in_4bit = False
        group_size = num_rollouts_override or 8
        max_new_tokens = 110
        sub_batch = 4
    else:
        smoke_cfg = load_smoke_config("configs/smoke.yaml")
        model_id = smoke_cfg.base_model
        load_in_4bit = False
        group_size = num_rollouts_override or 4
        max_new_tokens = 128
        sub_batch = 2
        if tasks_limit is None:
            tasks = tasks[: smoke_cfg.tasks_limit]

    clear_cuda_cache()
    reset_peak_vram()
    t0 = time.perf_counter()

    model, tokenizer, backend = load_model_and_tokenizer(
        model_id=model_id,
        load_in_4bit=load_in_4bit,
        for_training=False,
        padding_side="left",
    )

    all_rollouts: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        recs = collect_task_rollouts(
            task=task,
            model=model,
            tokenizer=tokenizer,
            oracle=oracle,
            verifier=verifier,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            sub_batch_size=sub_batch,
        )
        all_rollouts.extend(recs)
        passes = sum(1 for r in recs if r["passed"] and not r["is_hack"])
        print(
            f"[collect] ({idx}/{len(tasks)}) {task.task_id} [{task.tier}] -> "
            f"{passes}/{group_size} clean passes (vram={get_peak_vram_gb():.2f}GB)",
            flush=True,
        )
        clear_cuda_cache()

    peak_vram_gb = get_peak_vram_gb()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    del model
    clear_cuda_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_rollouts.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in all_rollouts:
            f.write(json.dumps(r) + "\n")

    tasks_by_id = {t.task_id: t.model_dump() for t in tasks}
    dyn_res = apply_dynamic_sampling(all_rollouts, tasks_by_id)

    rlvr_prompts_path = out_dir / "rlvr_dynamic_prompts.jsonl"
    with rlvr_prompts_path.open("w", encoding="utf-8") as f:
        for p in dyn_res.retained_prompts:
            f.write(json.dumps(p) + "\n")

    metrics_path = Path("artifacts/metrics/data_funnel_metrics.json")
    funnel = build_sft_winners_and_funnel(
        rollouts=all_rollouts,
        dynamic_result=dyn_res,
        sft_out_path=out_dir / "sft_winners.jsonl",
        metrics_out_path=metrics_path,
    )
    funnel["collection_meta"] = {
        "mode": effective_mode,
        "model_id": model_id,
        "loader_backend": backend,
        "tasks_collected": len(tasks),
        "group_size_G": group_size,
        "elapsed_seconds": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
    }
    metrics_path.write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    return funnel
