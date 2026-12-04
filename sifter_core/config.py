"""Typed Pydantic configuration loaders for Sifter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
HARDWARE_PROFILE_PATH = ROOT_DIR / "artifacts" / "hardware_profile.json"


class SandboxConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 5449
    admin_user: str = "sifter_admin"
    admin_password: str = "sifter_dev_pw"
    readonly_user: str = "sifter_readonly"
    readonly_password: str = "sifter_ro_pw"
    template_db: str = "sifter_template"
    per_turn_timeout_ms: int = 3000
    work_mem: str = "16MB"
    max_turns: int = 3
    max_rows_preview: int = 15
    float_tolerance: float = 1e-4

    def admin_dsn(self, dbname: str | None = None) -> str:
        db = dbname or self.template_db
        return (
            f"host={self.host} port={self.port} dbname={db} "
            f"user={self.admin_user} password={self.admin_password}"
        )

    def readonly_dsn(self, dbname: str | None = None) -> str:
        db = dbname or self.template_db
        return (
            f"host={self.host} port={self.port} dbname={db} "
            f"user={self.readonly_user} password={self.readonly_password}"
        )


class CurriculumSplits(BaseModel):
    train: float = 0.70
    val: float = 0.15
    held_out: float = 0.15


class CurriculumConfig(BaseModel):
    seed: int = 42
    target_tasks_per_tier: dict[str, int] = Field(
        default_factory=lambda: {
            "tier_1_basic_nulls": 20,
            "tier_2_joins_soft_delete": 20,
            "tier_3_ctes_windows": 20,
            "tier_4_adversarial_edge_cases": 20,
        }
    )
    splits: CurriculumSplits = Field(default_factory=CurriculumSplits)
    dedup_jaccard_threshold: float = 0.85


class SFTConfigModel(BaseModel):
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    fallback_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_in_4bit: bool = True
    max_seq_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    optim: str = "paged_adamw_8bit"
    output_dir: str = "artifacts/checkpoints/sft_lora"
    seed: int = 42


class RewardWeightsConfig(BaseModel):
    verifier: float = 1.0
    format: float = 0.2
    reward_hacking: float = 1.0
    overlong: float = 0.5


class RLVRConfigModel(BaseModel):
    sft_adapter_path: str = "artifacts/checkpoints/sft_lora"
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    loss_type: Literal["dapo", "dr_grpo", "grpo"] = "dapo"
    beta: float = 0.0
    scale_rewards: bool = True
    num_generations: int = 4
    max_prompt_length: int = 768
    max_completion_length: int = 384
    overlong_buffer_len: int = 96
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_steps: int = 24
    learning_rate: float = 1e-5
    optim: str = "paged_adamw_8bit"
    temperature: float = 0.8
    top_p: float = 0.95
    reward_weights: RewardWeightsConfig = Field(default_factory=RewardWeightsConfig)
    output_dir: str = "artifacts/checkpoints/sft_dapo_lora"
    seed: int = 42


class SmokeConfigModel(BaseModel):
    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    load_in_4bit: bool = False
    max_seq_length: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    num_generations: int = 2
    max_prompt_length: int = 256
    max_completion_length: int = 192
    overlong_buffer_len: int = 48
    sft_max_steps: int = 6
    rlvr_max_steps: int = 6
    eval_k: int = 3
    tasks_limit: int = 12


def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT_DIR / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_sandbox_config(path: str | Path = "configs/sandbox.yaml") -> SandboxConfig:
    return SandboxConfig(**_load_yaml(path))


def load_curriculum_config(path: str | Path = "configs/curriculum.yaml") -> CurriculumConfig:
    return CurriculumConfig(**_load_yaml(path))


def load_sft_config(path: str | Path = "configs/sft.yaml") -> SFTConfigModel:
    return SFTConfigModel(**_load_yaml(path))


def load_rlvr_config(path: str | Path = "configs/dapo.yaml") -> RLVRConfigModel:
    return RLVRConfigModel(**_load_yaml(path))


def load_smoke_config(path: str | Path = "configs/smoke.yaml") -> SmokeConfigModel:
    return SmokeConfigModel(**_load_yaml(path))


def load_hardware_profile(path: str | Path = HARDWARE_PROFILE_PATH) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "os": "unknown",
        "cuda_available": False,
        "gpu_name": "None (CPU Mode)",
        "vram_gb": 0.0,
        "selected_profile": "cpu_smoke",
        "recommended_base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    }
