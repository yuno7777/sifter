# ADR-001: Two-Stage SFT Cold-Start to DAPO / Dr. GRPO RLVR

## Status
Accepted

## Context
Running pure RLVR from a raw 1.5B instruct checkpoint suffers from severe format drift: base rollouts hit only `20.00%` valid `<final_sql>` formatting, wasting RL exploration on syntax instead of SQL semantics.

## Decision
Use a 2-stage pipeline:
1. **Stage 1 (Brief 4-bit NF4 QLoRA SFT)**: Warm-start the policy on Oracle-verified, AST-deduplicated winning trajectories so the model internalizes the `<final_sql>` protocol and schema conventions (`peak_vram=3.728 GB`).
2. **Stage 2 (DAPO / Dr. GRPO RLVR)**: Optimize the SFT LoRA adapter directly against deterministic PostgreSQL execution rewards with `beta=0.0` (no KL anchor bottleneck), token-level DAPO policy-gradient loss (`bnpo` in TRL `0.19.1` + Clip-Higher `epsilon_high=0.28`), and a `configs/dr_grpo.yaml` ablation (`scale_rewards=False`).

## Consequences
Stage 2 DAPO reached mean reward `0.52` while shrinking mean completion length from `113.5` to `40.0` tokens inside `5.166 GB` VRAM.
