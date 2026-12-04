# Sifter Data Catalog

## 1. PostgreSQL Enterprise Schema (`sandbox/db/schema.sql`)
All 8 tables live in `sifter_template` with read-only access granted to `sifter_readonly`:
1. `customers`: 60 rows (NULL `tier`, soft-deleted `deleted_at`, duplicate emails across active + soft-deleted).
2. `warehouses`: 4 rows (3 active, 1 inactive `WH-BLR`).
3. `products`: 36 rows (NULL `cost_cents`, discontinued `discontinued_at`).
4. `inventory_snapshots`: 144 rows (4 warehouses x 12 products x 3 snapshot dates).
5. `orders`: 160 rows (multi-currency `USD`/`EUR`/`INR`, NULL `discount_cents`/`shipping_cents`, soft-deleted rows).
6. `order_items`: 380+ rows (NULL `warehouse_id`, NULL `tax_bps`).
7. `invoices`: 140 rows (`open`, `paid`, `void`, `overdue`, NULL `paid_at`).
8. `refunds`: 48 rows (order-level NULL `order_item_id`, unprocessed NULL `processed_at`).

## 2. JSONL Artifact Contracts (`artifacts/datasets/`)
- `train.jsonl`, `val.jsonl`, `held_out.jsonl`: `TaskSpec` records (`task_id`, `tier`, `source`, `prompt`, `reference_sql`, `required_tables`, `order_sensitive`, `template_fingerprint`, `split`).
- `crucible_tasks.jsonl`: Crucible exported failure traces validated against the live Oracle (`trace_id`, `task_prompt`, `failed_sql_or_action`, `failure_reason`, `expected_sql`).
- `raw_rollouts.jsonl`: Full 3-turn transcripts, tool observations, verifier outcome, `HackReport` flags, token count, and Oracle latency.
- `sft_winners.jsonl`: Shortest clean, hack-free trajectory per unique `(task_id, canonical_sql_hash)` formatted as chat `messages`.
- `rlvr_dynamic_prompts.jsonl`: Mixed-outcome prompt groups (`0 < pass_count < G`) retained by Dynamic Sampling.

## 3. Split Isolation Audit
- Grounded tasks audited: `80`
- Zero-leakage check (`assert_zero_leakage`): `True`
