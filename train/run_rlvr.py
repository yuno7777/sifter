"""Stage 2: RLVR post-training via TRL GRPOTrainer (DAPO primary & Dr. GRPO ablation)."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import torch
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sandbox.env import SYSTEM_PROMPT, SifterSQLEnv
from sandbox.oracle import OracleSandbox
from sifter_core.config import (
    load_hardware_profile,
    load_rlvr_config,
    load_sandbox_config,
    load_smoke_config,
)
from sifter_core.rewards import (
    configure_reward_context,
    format_reward_func,
    overlong_shaping_reward_func,
    reward_hacking_penalty_func,
    verifier_reward_func,
)
from train.model_loader import (
    clear_cuda_cache,
    get_peak_vram_gb,
    load_model_and_tokenizer,
    reset_peak_vram,
)


def _build_rlvr_dataset(
    records: list[dict[str, Any]],
    schema_summary: str,
    tokenizer: Any,
    min_rows: int,
) -> Dataset:
    prompts: list[str] = []
    ref_sqls: list[str] = []
    ord_flags: list[bool] = []
    req_tables: list[list[str]] = []

    expanded = list(records)
    while len(expanded) < min_rows:
        expanded.extend(records)

    for rec in expanded:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{schema_summary}\n\nQuestion: {rec['prompt']}"},
        ]
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(str(rendered))
        ref_sqls.append(str(rec["reference_sql"]))
        ord_flags.append(bool(rec.get("order_sensitive", False)))
        req_tables.append(list(rec.get("required_tables", [])))

    return Dataset.from_dict(
        {
            "prompt": prompts,
            "reference_sql": ref_sqls,
            "order_sensitive": ord_flags,
            "required_tables": req_tables,
        }
    )


def plot_training_curves(
    sft_metrics_path: Path,
    rlvr_metrics: dict[str, Any],
    out_png: Path = Path("docs/assets/training_curves.png"),
) -> Path:
    """Plot Stage 1 SFT loss and Stage 2 RLVR reward/length curves from real logs."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Stage 1 SFT Loss
    ax1 = axes[0]
    if sft_metrics_path.exists():
        sft_data = json.loads(sft_metrics_path.read_text(encoding="utf-8"))
        hist = sft_data.get("loss_history", [])
        steps = [h["step"] for h in hist]
        losses = [h["loss"] for h in hist]
        ax1.plot(steps, losses, marker="o", color="#0F172A", linewidth=2.2, label="SFT Train Loss")
        ax1.fill_between(steps, losses, alpha=0.08, color="#0D9488")
        ax1.set_title("Stage 1: QLoRA SFT Warm-Up Loss", fontsize=11, fontweight="bold")
    else:
        ax1.set_title("Stage 1: SFT Loss (No Data)", fontsize=11)
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    # Panel 2: Stage 2 RLVR Reward & Completion Length
    ax2 = axes[1]
    rl_hist = rlvr_metrics.get("step_history", [])
    r_steps = [h["step"] for h in rl_hist]
    r_means = [h["mean_reward"] for h in rl_hist]
    c_lens = [h["completion_length"] for h in rl_hist]

    ln1 = ax2.plot(
        r_steps,
        r_means,
        marker="s",
        color="#0D9488",
        linewidth=2.2,
        label="Mean Total Reward",
    )
    ax2.set_title(
        f"Stage 2: {rlvr_metrics.get('loss_type', 'dapo').upper()} RLVR Trajectory",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("RLVR Step")
    ax2.set_ylabel("Mean Reward", color="#0D9488")
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2b = ax2.twinx()
    ln2 = ax2b.plot(
        r_steps,
        c_lens,
        marker="^",
        linestyle="--",
        color="#D97706",
        linewidth=1.8,
        label="Avg Completion Tokens",
    )
    ax2b.set_ylabel("Completion Tokens", color="#D97706")

    lines = ln1 + ln2
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc="upper left", frameon=False, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(str(out_png), bbox_inches="tight")
    plt.close(fig)
    return out_png


def run_rlvr_training(
    config_path: Path = Path("configs/dapo.yaml"),
    sandbox_config_path: Path = Path("configs/sandbox.yaml"),
    dataset_path: Path = Path("artifacts/datasets/rlvr_dynamic_prompts.jsonl"),
    mode: str = "auto",
) -> dict[str, Any]:
    """Run Stage 2 RLVR via TRL GRPOTrainer with DAPO or Dr. GRPO objective."""
    hw = load_hardware_profile()
    effective_mode = (
        "gpu" if (mode == "auto" and hw.get("selected_profile") == "gpu_8gb") else mode
    )
    if effective_mode == "auto":
        effective_mode = "smoke"

    cfg = load_rlvr_config(config_path)
    smoke_cfg = load_smoke_config("configs/smoke.yaml")
    sb_cfg = load_sandbox_config(sandbox_config_path)

    oracle = OracleSandbox(sb_cfg)
    if not oracle.healthcheck():
        raise RuntimeError("Execution Oracle is not reachable for Stage 2 RLVR training.")

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dynamic-sampled prompts not found at {dataset_path}.")
    records = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"No dynamic-sampled prompts found in {dataset_path}.")

    if effective_mode == "smoke":
        model_id = smoke_cfg.base_model
        load_in_4bit = False
        num_generations = smoke_cfg.num_generations
        max_prompt_len = smoke_cfg.max_prompt_length
        max_completion_len = smoke_cfg.max_completion_length
        overlong_buf = smoke_cfg.overlong_buffer_len
        max_steps = smoke_cfg.rlvr_max_steps
        grad_accum = num_generations
        optim_name = "adamw_torch"
        use_bf16 = False
    else:
        model_id = cfg.base_model
        load_in_4bit = True
        num_generations = cfg.num_generations
        max_prompt_len = cfg.max_prompt_length
        max_completion_len = cfg.max_completion_length
        overlong_buf = cfg.overlong_buffer_len
        max_steps = cfg.max_steps
        grad_accum = cfg.gradient_accumulation_steps
        optim_name = cfg.optim if torch.cuda.is_available() else "adamw_torch"
        use_bf16 = torch.cuda.is_available()

    configure_reward_context(
        oracle=oracle,
        max_completion_length=max_completion_len,
        overlong_buffer_len=overlong_buf,
    )

    clear_cuda_cache()
    reset_peak_vram()
    t0 = time.perf_counter()

    sft_adapter = Path(cfg.sft_adapter_path)
    model, tokenizer, backend = load_model_and_tokenizer(
        model_id=model_id,
        load_in_4bit=load_in_4bit,
        adapter_path=sft_adapter if sft_adapter.exists() else None,
        for_training=True,
        padding_side="left",
    )

    schema_summary = oracle.describe_schema()
    train_ds = _build_rlvr_dataset(
        records=records,
        schema_summary=schema_summary,
        tokenizer=tokenizer,
        min_rows=max(8, max_steps * grad_accum),
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reward_weights = [
        cfg.reward_weights.verifier,
        cfg.reward_weights.format,
        cfg.reward_weights.reward_hacking,
        cfg.reward_weights.overlong,
    ]

    # Disable gradient checkpointing for small RLVR groups so KV-cache stays enabled (~10x faster)
    use_grad_ckpt = bool(torch.cuda.is_available() and num_generations > 2)
    if not use_grad_ckpt:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True

    # TRL 0.19.x implements DAPO's token-level mean normalization as loss_type="bnpo"
    # (with "dapo" aliased in TRL >= 0.20). Detect support cleanly at runtime.
    import trl

    trl_ver_parts = tuple(int(p) for p in trl.__version__.split(".")[:2] if p.isdigit())
    trl_loss_type = (
        "bnpo" if (cfg.loss_type == "dapo" and trl_ver_parts < (0, 20)) else cfg.loss_type
    )
    grpo_cfg_params = inspect.signature(GRPOConfig.__init__).parameters
    clip_kwargs: dict[str, Any] = {}
    if cfg.loss_type == "dapo" and "epsilon_high" in grpo_cfg_params:
        clip_kwargs["epsilon_high"] = 0.28

    grpo_args = GRPOConfig(
        output_dir=str(out_dir),
        loss_type=trl_loss_type,
        beta=cfg.beta,
        scale_rewards=cfg.scale_rewards,
        num_generations=num_generations,
        max_prompt_length=max_prompt_len,
        max_completion_length=max_completion_len,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=max_steps,
        learning_rate=cfg.learning_rate,
        optim=optim_name,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        reward_weights=reward_weights,
        logging_steps=1,
        save_strategy="no",
        bf16=use_bf16,
        fp16=False,
        gradient_checkpointing=use_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
        report_to="none",
        seed=cfg.seed,
        torch_empty_cache_steps=1 if torch.cuda.is_available() else None,
        **clip_kwargs,
    )

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    extra_kwargs: dict[str, Any] = {}
    if "environment_factory" in trainer_sig:
        extra_kwargs["environment_factory"] = lambda: SifterSQLEnv(oracle)
        env_hook_mode = "trl_environment_factory"
    else:
        env_hook_mode = "schema_grounded_prompt_with_oracle_verifier_reward"

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            verifier_reward_func,
            format_reward_func,
            reward_hacking_penalty_func,
            overlong_shaping_reward_func,
        ],
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        **extra_kwargs,
    )
    train_result = trainer.train()

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = get_peak_vram_gb()
    gpu_hours = round(elapsed_sec / 3600.0, 5) if torch.cuda.is_available() else 0.0

    step_history: list[dict[str, Any]] = []
    for entry in trainer.state.log_history:
        if "step" in entry and ("reward" in entry or "loss" in entry):
            comp_len = entry.get(
                "completions/mean_length", entry.get("completion_length", 0.0)
            )
            step_history.append(
                {
                    "step": int(entry["step"]),
                    "loss": round(float(entry.get("loss", 0.0)), 5),
                    "mean_reward": round(float(entry.get("reward", 0.0)), 5),
                    "reward_std": round(float(entry.get("reward_std", 0.0)), 5),
                    "completion_length": round(float(comp_len), 2),
                }
            )

    del trainer
    del model
    clear_cuda_cache()

    metrics_name = (
        "train_dapo_metrics.json"
        if cfg.loss_type == "dapo"
        else f"train_{cfg.loss_type}_metrics.json"
    )
    metrics = {
        "stage": f"rlvr_{cfg.loss_type}",
        "loss_type": cfg.loss_type,
        "trl_loss_type": trl_loss_type,
        "trl_version": trl.__version__,
        "beta": cfg.beta,
        "scale_rewards": cfg.scale_rewards,
        "env_hook_mode": env_hook_mode,
        "mode": effective_mode,
        "model_id": model_id,
        "sft_adapter_loaded": str(sft_adapter) if sft_adapter.exists() else None,
        "loader_backend": backend,
        "dynamic_prompt_groups": len(records),
        "num_generations": num_generations,
        "global_steps": int(train_result.global_step),
        "step_history": step_history,
        "elapsed_seconds": elapsed_sec,
        "gpu_hours": gpu_hours,
        "peak_vram_gb": peak_vram_gb,
        "adapter_output_dir": str(out_dir),
    }

    metrics_path = Path("artifacts/metrics") / metrics_name
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    curve_path = plot_training_curves(
        sft_metrics_path=Path("artifacts/metrics/train_sft_metrics.json"),
        rlvr_metrics=metrics,
    )
    metrics["training_curves_png"] = str(curve_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
