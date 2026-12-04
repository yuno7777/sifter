# Sifter

**Verifier-Backed Synthetic Data Generation & 2-Stage Post-Training (SFT -> DAPO / Dr. GRPO) Flywheel**

Sifter is an end-to-end RLVR (Reinforcement Learning with Verifiable Rewards) pipeline engineered to run comfortably on a single **8 GB VRAM consumer GPU** (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8.0 GB` VRAM) with an automatic offline/CPU smoke-test mode. Instead of relying on noisy LLM-as-a-judge scores that trigger synthetic data model collapse, every candidate SQL trajectory is graded deterministically against a Dockerized **PostgreSQL 16 Execution Oracle**, audited by an AST-based **Reward-Hacking Detector**, filtered via **Dynamic Sampling**, and optimized via **4-bit NF4 QLoRA SFT -> DAPO / Dr. GRPO**.

## Architecture at a Glance

```text
  [Crucible Failure Traces] ---> sifter ingest ---+
                                                  v
  [Postgres 16 Schema] -> Grounded Challenger -> Zero-Leakage Splits (train / val / held_out)
                                                  |
                                                  v
                                  Multi-Turn Rollout Collector (3 turns)
                                    ^                               |
                                    |  SQLSTATE / Row Preview       v
                             [Docker Execution Oracle] <--- [AST Reward-Hacking Guard]
                                    |
                 +------------------+------------------+
                 v                                     v
       Rejection Sampling + AST Dedup          Dynamic Sampling (drop 0/G & G/G)
                 |                                     |
                 v                                     v
       Stage 1: 4-bit QLoRA SFT  ---------->  Stage 2: DAPO / Dr. GRPO RLVR
                                                       |
                                                       v
                                      Exported LoRA Adapter ---> [Loom Router]
```

## Measured Local Benchmark Results (GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU))

Evaluated on **4** strictly isolated held-out tasks across all 4 curriculum tiers (`n=2` rollouts per task, zero template/prompt leakage):

| Checkpoint | Mode | pass@1 | pass@2 (n=2) | Format Valid | Avg Tokens | Multi-Turn Recovery | Reward Hacks | Avg Oracle Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen/Qwen2.5-1.5B-Instruct`) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |
| `sft_only` (Stage 1 QLoRA) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 57.88 | 0.00% | 0.00% | 0.0 ms |
| `sft_dapo` (Stage 1 + Stage 2 DAPO) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |

### Data Funnel & Training Telemetry (Measured)
- **Hardware**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.0 GB` VRAM), `Windows-11-10.0.26300-SP0`, PyTorch `2.6.0+cu124`
- **Peak Measured VRAM**: `5.166 GB` (budget `< 7.8 GB`)
- **Total Training Compute**: `0.07247` GPU-hours (Stage 1 SFT: `0.01243` GPU-h / `44.74s`; Stage 2 DAPO: `0.06004` GPU-h / `216.15s`)
- **Rollout Verification Yield**: `7.50%` (`3/40` clean passes)
- **Dynamic Sampling Drop Rate**: `80.00%` (`8` all-fail + `0` all-pass groups dropped; `2` mixed-outcome groups retained)
- **Reward-Hacking Guard**: `100.0%` catch rate on synthetic SQL cheat suite (`0` flagged during live collection)

## Quick Start

### 1-Command Offline Smoke Test (No GPU, No Docker, No API Keys)
```bash
uv sync --extra dev
uv run sifter smoke-test --offline
```

### Full Local Pipeline (Windows PowerShell / Linux Bash)
```bash
docker compose up -d --wait
uv run sifter oracle status
uv run sifter curriculum --config configs/curriculum.yaml --out artifacts/datasets/
uv run sifter ingest --from-crucible tests/fixtures/crucible_sample_failures.jsonl --out artifacts/datasets/crucible_tasks.jsonl
uv run sifter collect --config configs/sandbox.yaml --curriculum configs/curriculum.yaml --out artifacts/datasets/
uv run sifter train-sft --config configs/sft.yaml
uv run sifter train-rlvr --config configs/dapo.yaml
uv run sifter eval --split artifacts/datasets/held_out.jsonl --out artifacts/metrics/eval_summary.json
uv run sifter build-docs
uv run sifter build-pdf
```

## AI Systems Stack Integration (Crucible -> Sifter -> Loom)
- **Upstream (`Crucible`)**: Production agent trace failures exported via `crucible export --to-sifter` feed directly into `uv run sifter ingest --from-crucible <path.jsonl>`, which verifies every trace against the PostgreSQL Oracle and merges valid regressions strictly into `train.jsonl` (never `held_out.jsonl`).
- **Downstream (`Loom`)**: Sifter's exported PEFT LoRA adapters in `artifacts/checkpoints/sft_dapo_lora/` drop straight into Loom's latency- and cost-aware inference router to serve specialized 1.5B queries locally at a fraction of frontier-API latency and cost.

## Documentation & Visual Guide
- **[Plain-English Visual Guide (PDF)](docs/SIFTER_GUIDE.pdf)**
- [Architecture](docs/ARCHITECTURE.md) | [Experiments & Benchmarks](docs/EXPERIMENTS_AND_BENCHMARKS.md)
- [Hugging Face Model Card](docs/MODEL_CARD.md) | [Hugging Face Dataset Card](docs/DATASET_CARD.md)
- [Data Catalog](docs/DATA_CATALOG.md) | [Testing Strategy](docs/TESTING_STRATEGY.md) | [ADRs](docs/decisions/)
