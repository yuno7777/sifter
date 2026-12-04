---
language:
- en
license: apache-2.0
task_categories:
- text-generation
- tabular-question-answering
tags:
- synthetic-data
- rlvr
- sql
- postgresql
- dynamic-sampling
---

# Dataset Card: Sifter Grounded PostgreSQL RLVR Curriculum & Rollouts

## Dataset Summary
Sifter's dataset consists of **Oracle-verified PostgreSQL analytical tasks** grounded in an 8-table enterprise schema (plus ingested Crucible failure traces), together with multi-turn verification-filtered trajectories for SFT warm-up and Dynamic-Sampled prompt groups for DAPO/Dr. GRPO.

## Task Distribution by Difficulty Tier
| Tier | Verified Tasks |
|---|---:|
| `tier_1_basic_nulls` | 20 |
| `tier_2_joins_soft_delete` | 20 |
| `tier_3_ctes_windows` | 20 |
| `tier_4_adversarial_edge_cases` | 20 |

## Zero-Leakage Split Guarantee
Tasks are grouped atomically by normalized `sqlglot` AST `template_fingerprint` and prompt 3-gram Jaccard similarity (`>= 0.85`) before splitting (`seed=42`):
- `train.jsonl`: `56` grounded tasks (+ Crucible ingested regressions)
- `val.jsonl`: `12` tasks
- `held_out.jsonl`: `12` strictly isolated tasks (`zero_leakage_verified=True`)

## Verification Funnel & Dynamic Sampling Telemetry
- **Total Multi-Turn Rollouts Collected**: `40`
- **Format-Valid Rollouts**: `8` (`20.00%`)
- **Hack-Free Oracle Passes (Verification Yield)**: `3` (`7.50%`)
- **Deduplicated SFT Winners**: `3`
- **Dynamic Sampling Drop Rate**: `80.00%` (`8` all-fail, `0` all-pass, `2` mixed-outcome retained)
