---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
- rlvr
- dapo
- grpo
- qlora
- text-to-sql
- postgresql
- sifter
library_name: peft
---

# Model Card: Sifter QLoRA PostgreSQL Analytics Adapter (`sft_dapo_lora`)

## Model Summary
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Adapter Type**: PEFT LoRA (`r=16`, `alpha=32`, 4-bit NF4 QLoRA)
- **Training Pipeline**: 2-stage post-training — Stage 1 SFT cold-start (`8` steps, final loss `1.6941`) followed by Stage 2 RLVR with DAPO token-level objective (`4` steps, `beta=0.0`, TRL `0.19.1` `bnpo`).
- **Hardware Used**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.0 GB` VRAM), peak VRAM `5.166 GB`, total compute `0.07247` GPU-hours.

## Evaluation Results (GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU))
Evaluated on `4` isolated held-out tasks (`n=2` rollouts per task):

| Checkpoint | Mode | pass@1 | pass@2 (n=2) | Format Valid | Avg Tokens | Multi-Turn Recovery | Reward Hacks | Avg Oracle Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen/Qwen2.5-1.5B-Instruct`) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |
| `sft_only` (Stage 1 QLoRA) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 57.88 | 0.00% | 0.00% | 0.0 ms |
| `sft_dapo` (Stage 1 + Stage 2 DAPO) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |

## Intended Use & Ecosystem Deployment
Designed for read-only PostgreSQL enterprise analytics queries (handling `COALESCE` NULLs, soft deletes `deleted_at IS NULL`, multi-currency joins, and CTE/window queries). Exported PEFT adapters can be served directly via the **Loom** inference router.

## Limitations & Failure Modes
- Lightweight local post-training ran for `8` SFT steps and `4` DAPO steps on a single consumer laptop GPU (`0.07247` GPU-hours); complex Tier 3–4 multi-CTE and adversarial queries still require larger rollout/step budgets.
- Observed held-out failure buckets (`sft_dapo`): `{"MAX_TURNS_EXCEEDED": 8}`.
- Must only be executed against read-only database roles with strict statement timeouts.
