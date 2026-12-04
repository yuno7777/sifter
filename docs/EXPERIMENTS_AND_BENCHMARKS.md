# Experiments & Benchmarks

All numbers below are generated programmatically from actual local execution logs in `artifacts/hardware_profile.json` and `artifacts/metrics/*.json`.

## 1. Verified Hardware & Compute Profile
- **Execution Profile**: `GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU)`
- **Host OS**: `Windows-11-10.0.26300-SP0`
- **CPU / RAM**: `16` cores / `15.8 GB` RAM
- **Accelerator**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.0 GB` VRAM, CUDA `12.4`)
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Peak Measured VRAM**:
  - Collection: `3.35 GB`
  - Stage 1 SFT (4-bit NF4 QLoRA): `3.728 GB`
  - Stage 2 DAPO RLVR (4-bit NF4 QLoRA): `5.166 GB`
- **Measured Compute Budget**: `0.07247` GPU-hours total (`44.74s` SFT + `216.15s` DAPO)

## 2. Data Funnel & Dynamic Sampling Metrics
| Funnel Stage | Count | Share / Rate |
|---|---:|---:|
| Raw Multi-Turn Rollouts (`10` tasks x `G=4`) | 40 | 100.00% |
| Format-Valid `<final_sql>` Rollouts | 8 | 20.00% |
| Oracle-Passed Rollouts | 3 | - |
| Hack-Free Verified Rollouts (Verification Yield) | 3 | 7.50% |
| Deduplicated AST SFT Winners | 3 | - |
| Reward Hacks Flagged (Live Rollouts) | 0 | - |
| Dynamic Sampling Groups Dropped (`0/G` all-fail + `G/G` all-pass) | 8 / 10 | 80.00% |
| Dynamic Sampling Mixed Groups Retained | 2 / 10 | 20.00% |

## 3. Stage 2 DAPO Step Trajectory
| Step | Mean Total Reward | Reward Std | Avg Completion Tokens |
|---:|---:|---:|---:|
| 1 | -0.27344 | 0.32041 | 113.5 |
| 2 | 0.02 | 0.02828 | 57.5 |
| 3 | -0.25 | 0.35355 | 71.5 |
| 4 | 0.52 | 0.73539 | 40.0 |

![Sifter Stage 1 SFT and Stage 2 DAPO Training Curves](assets/training_curves.png)

## 4. Held-Out Benchmark: Base vs. SFT-Only vs. SFT + DAPO
Evaluated on `4` strictly isolated held-out tasks (`n=2` rollouts per task):

| Checkpoint | Mode | pass@1 | pass@2 (n=2) | Format Valid | Avg Tokens | Multi-Turn Recovery | Reward Hacks | Avg Oracle Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen/Qwen2.5-1.5B-Instruct`) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |
| `sft_only` (Stage 1 QLoRA) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 57.88 | 0.00% | 0.00% | 0.0 ms |
| `sft_dapo` (Stage 1 + Stage 2 DAPO) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |

## 5. Honest Failure-Mode Breakdown (`sft_dapo` on Held-Out Split)
Total failing held-out rollouts analyzed: **8**

| Failure Bucket | Count | Share |
|---|---:|---:|
| `MAX_TURNS_EXCEEDED` | 8 | 100.0% |

### Representative Real Failures
- **`sifter_tier_1_020` (`tier_1_basic_nulls` -> `MAX_TURNS_EXCEEDED`)**: Compute total available inventory (quantity_on_hand - reserved_qty) captured on 2025-12-01 UTC.
  - Candidate SQL: `None` (Error: `MAX_TURNS_EXCEEDED`)
  - Reference SQL: `SELECT SUM(quantity_on_hand - reserved_qty) AS total_available FROM inventory_snapshots WHERE captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00';`
- **`sifter_tier_2_035` (`tier_2_joins_soft_delete` -> `MAX_TURNS_EXCEEDED`)**: Calculate average order item count per non-deleted order for each order status.
  - Candidate SQL: `None` (Error: `MAX_TURNS_EXCEEDED`)
  - Reference SQL: `SELECT status, AVG(item_cnt) AS avg_items FROM (SELECT o.order_id, o.status, COUNT(oi.order_item_id) AS item_cnt FROM orders o JOIN order_items oi ON o.order_id = oi.order_id WHERE o.deleted_at IS NULL GROUP BY o.order_id, o.status) sub GROUP BY status;`
- **`sifter_tier_3_050` (`tier_3_ctes_windows` -> `MAX_TURNS_EXCEEDED`)**: For each product, calculate the net change in quantity_on_hand between 2025-10-01 and 2025-12-01 across all warehouses, returning product_id and delta_qty.
  - Candidate SQL: `None` (Error: `MAX_TURNS_EXCEEDED`)
  - Reference SQL: `WITH oct AS (SELECT product_id, SUM(quantity_on_hand) AS q_oct FROM inventory_snapshots WHERE captured_at = TIMESTAMPTZ '2025-10-01 00:00:00+00' GROUP BY product_id), dec AS (SELECT product_id, SUM(quantity_on_hand) AS q_dec FROM inventory_snapshots WHERE captured_at = TIMESTAMPTZ '2025-12-01 00:00:00+00' GROUP BY product_id) SELECT dec.product_id, dec.q_dec - oct.q_oct AS delta_qty FROM dec JOIN oct ON dec.product_id = oct.product_id;`
