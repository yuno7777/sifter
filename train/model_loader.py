"""Unified 4-bit NF4 QLoRA (CUDA) and CPU fallback model loader for Sifter."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def clear_cuda_cache() -> None:
    """Release cached GPU memory between pipeline stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024**3), 3)


def load_model_and_tokenizer(
    model_id: str,
    load_in_4bit: bool = True,
    adapter_path: str | Path | None = None,
    for_training: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    target_modules: list[str] | None = None,
    padding_side: str = "left",
) -> tuple[Any, Any, str]:
    """Load base model (+ optional LoRA adapter) with automatic 8 GB VRAM guardrails.

    Returns ``(model, tokenizer, loader_backend)``.
    """
    use_cuda = torch.cuda.is_available()
    use_4bit = bool(load_in_4bit and use_cuda)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    tokenizer.truncation_side = "left"

    loader_backend = "transformers_cpu_fp32"

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        loader_backend = "transformers_bnb_4bit_nf4"
        if for_training:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif use_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        loader_backend = "transformers_cuda_bf16"
        if for_training:
            model.gradient_checkpointing_enable()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
        )
        loader_backend = "transformers_cpu_fp32"

    model.config.use_cache = not for_training

    if adapter_path is not None and Path(adapter_path).exists():
        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
            is_trainable=for_training,
        )
    elif for_training:
        mods = target_modules or [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=mods,
        )
        model = get_peft_model(model, lora_cfg)

    if for_training and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    return model, tokenizer, loader_backend
