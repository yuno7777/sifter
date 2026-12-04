# Sifter System Architecture

## Overview
Sifter closes the data-to-policy post-training loop using deterministic database execution rather than subjective LLM judges.

## 1. Execution Oracle Isolation Model (`sandbox/`)
- **Container**: `postgres:16-alpine` (`sifter-oracle-db`) bound to `127.0.0.1:5449`, capped at `512m` RAM and `1.0` CPU.
- **Least-Privilege Role**: `sifter_readonly` (`NOSUPERUSER NOCREATEDB NOCREATEROLE`, `default_transaction_read_only = on`). Every query runs inside an explicit `SET TRANSACTION READ ONLY` block that always ends with `ROLLBACK`.
- **Resource Guards**: Per-turn `SET LOCAL statement_timeout = '3000ms'` and `SET LOCAL work_mem = '16MB'` defeat infinite joins, cartesian explosions, and `pg_sleep()` attacks.
- **Enterprise Schema**: 8 interconnected tables (`customers, inventory_snapshots, invoices, order_items, orders, products, refunds, warehouses`) seeded deterministically with NULL tiers/discounts/costs, soft-deleted rows (`deleted_at`), multi-currency orders (`USD`, `EUR`, `INR`), void/overdue invoices, and partial refunds.

## 2. Multi-Turn Interactive Protocol (`sandbox/env.py`)
`SifterSQLEnv` exposes a structured XML action space designed for 1.5B–3B models over up to `3` turns:
1. `<tool>inspect_schema</tool>` or `<tool>inspect_schema:table_name</tool>` -> returns column nullability and sample rows.
2. `<tool>run_sql</tool><sql>SELECT ...</sql>` -> executes read-only SQL and returns a bounded preview or exact PostgreSQL `SQLSTATE` error for self-correction.
3. `<final_sql>SELECT ...</final_sql>` -> terminates the episode and runs `SQLVerifier.verify()` (exact multiset / ordered result-set comparison with `1e-4` float tolerance).

## 3. Grounded Curriculum & Zero-Leakage Splits (`curriculum/`)
- `curriculum/challenger.py` introspects live `information_schema` tables and verifies all `80` tasks across 4 difficulty tiers against PostgreSQL.
- `curriculum/splits.py` clusters tasks by normalized `sqlglot` AST `template_fingerprint` and 3-gram prompt Jaccard (`>= 0.85`), assigning entire clusters atomically into `train` (`56`), `val` (`12`), and `held_out` (`12`).
- `curriculum/crucible_ingestor.py` validates Crucible failure exports against the live Oracle and enforces held-out leakage checks before appending to `train.jsonl`.

## 4. Anti-Hacking Guard & Dynamic Sampling (`sifter_core/`)
- `RewardHackingDetector` parses every candidate query with `sqlglot` (`read="postgres"`) to flag `MULTI_STATEMENT_INJECTION`, `DDL_DML_TAMPERING`, `HARDCODED_OUTPUT_BYPASS`, `SYSTEM_CATALOG_PROBE`, and `UNION_PADDING_ABUSE` (`-1.5` penalty).
- DAPO Soft Overlong Shaping penalizes completions entering the final buffer zone smoothly from `0.0` to `-1.0`.
- `apply_dynamic_sampling` drops uniform groups (`0/G` all-fail and `G/G` all-pass) where group-relative advantage variance collapses to zero.

## 5. Two-Stage 8 GB VRAM Post-Training (`train/`)
- **Stage 1 (`train/run_sft.py`)**: Brief 4-bit NF4 QLoRA SFT warm-up (`r=16`, `alpha=32`, `paged_adamw_8bit`) on deduplicated, hack-free winners (`artifacts/checkpoints/sft_lora/`).
- **Stage 2 (`train/run_rlvr.py`)**: TRL `GRPOTrainer` initialized from Stage 1 LoRA with `loss_type="dapo"` (mapped to TRL `0.19.1` `bnpo` + Clip-Higher `epsilon_high=0.28`), `beta=0.0`, and configurable Dr. GRPO (`configs/dr_grpo.yaml`) ablation. Active environment hook mode recorded: `schema_grounded_prompt_with_oracle_verifier_reward`.
