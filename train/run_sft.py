"""Stage 1: Brief 4-bit QLoRA SFT cold-start warm-up on Oracle-verified winners."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from sifter_core.config import (
    load_hardware_profile,
    load_sft_config,
    load_smoke_config,
)
from train.model_loader import (
    clear_cuda_cache,
    get_peak_vram_gb,
    load_model_and_tokenizer,
    reset_peak_vram,
)


def _format_sft_dataset(records: list[dict[str, Any]], tokenizer: Any) -> Dataset:
    texts: list[str] = []
    for rec in records:
        msgs = rec.get("messages", [])
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(str(rendered))
    return Dataset.from_dict({"text": texts})


def run_sft_training(
    config_path: Path = Path("configs/sft.yaml"),
    dataset_path: Path = Path("artifacts/datasets/sft_winners.jsonl"),
    mode: str = "auto",
) -> dict[str, Any]:
    """Run Stage 1 QLoRA SFT warm-up and persist adapter + real training telemetry."""
    hw = load_hardware_profile()
    effective_mode = (
        "gpu" if (mode == "auto" and hw.get("selected_profile") == "gpu_8gb") else mode
    )
    if effective_mode == "auto":
        effective_mode = "smoke"

    cfg = load_sft_config(config_path)
    smoke_cfg = load_smoke_config("configs/smoke.yaml")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"SFT dataset not found at {dataset_path}. Run `sifter collect` first."
        )
    records = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"SFT dataset at {dataset_path} has 0 verified trajectories.")

    if effective_mode == "smoke":
        model_id = smoke_cfg.base_model
        load_in_4bit = False
        max_seq_len = smoke_cfg.max_seq_length
        lora_r = smoke_cfg.lora_r
        lora_alpha = smoke_cfg.lora_alpha
        optim_name = "adamw_torch"
        max_steps = smoke_cfg.sft_max_steps
        grad_accum = 1
        use_bf16 = False
    else:
        model_id = cfg.base_model
        load_in_4bit = cfg.load_in_4bit
        max_seq_len = cfg.max_seq_length
        lora_r = cfg.lora_r
        lora_alpha = cfg.lora_alpha
        optim_name = cfg.optim if torch.cuda.is_available() else "adamw_torch"
        grad_accum = min(cfg.gradient_accumulation_steps, max(1, len(records) // 2))
        max_steps = 8 if len(records) < 16 else -1
        use_bf16 = torch.cuda.is_available()

    clear_cuda_cache()
    reset_peak_vram()
    t0 = time.perf_counter()

    model, tokenizer, backend = load_model_and_tokenizer(
        model_id=model_id,
        load_in_4bit=load_in_4bit,
        for_training=True,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        padding_side="right",
    )

    train_ds = _format_sft_dataset(records, tokenizer)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(out_dir),
        dataset_text_field="text",
        max_length=max_seq_len,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim=optim_name,
        logging_steps=1,
        save_strategy="no",
        bf16=use_bf16,
        fp16=False,
        gradient_checkpointing=torch.cuda.is_available(),
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if torch.cuda.is_available()
        else None,
        report_to="none",
        seed=cfg.seed,
        torch_empty_cache_steps=1 if torch.cuda.is_available() else None,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    train_result = trainer.train()

    # Save PEFT LoRA adapter + tokenizer
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    elapsed_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = get_peak_vram_gb()
    gpu_hours = round(elapsed_sec / 3600.0, 5) if torch.cuda.is_available() else 0.0

    loss_history = [
        {
            "step": int(entry["step"]),
            "loss": round(float(entry["loss"]), 5),
            "learning_rate": float(entry.get("learning_rate", cfg.learning_rate)),
        }
        for entry in trainer.state.log_history
        if "loss" in entry
    ]

    del trainer
    del model
    clear_cuda_cache()

    metrics = {
        "stage": "sft_cold_start",
        "mode": effective_mode,
        "model_id": model_id,
        "loader_backend": backend,
        "dataset_path": str(dataset_path),
        "num_examples": len(records),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "global_steps": int(train_result.global_step),
        "final_loss": round(float(train_result.training_loss), 5),
        "loss_history": loss_history,
        "elapsed_seconds": elapsed_sec,
        "gpu_hours": gpu_hours,
        "peak_vram_gb": peak_vram_gb,
        "adapter_output_dir": str(out_dir),
    }
    metrics_path = Path("artifacts/metrics/train_sft_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
