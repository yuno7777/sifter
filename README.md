<div align="center">

<br />

# Sifter

<sub>**[ verifier-backed · deterministic · 8 gb vram ]**</sub>

<br />

#### A verifier-backed synthetic data and 2-stage post-training flywheel for small models.

<sub>Graded row-for-row by PostgreSQL 16 instead of LLM judges — built to run on a single 8 GB laptop GPU.</sub>

<br />

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-000000?style=flat-square&logo=python&logoColor=white&labelColor=000)
![PyTorch](https://img.shields.io/badge/pytorch-cuda_12.4-000000?style=flat-square&logo=pytorch&logoColor=white&labelColor=000)
![TRL](https://img.shields.io/badge/trl-dapo_%2F_dr._grpo-000000?style=flat-square&logo=huggingface&logoColor=white&labelColor=000)
![PostgreSQL](https://img.shields.io/badge/oracle-postgres_16-000000?style=flat-square&logo=postgresql&logoColor=white&labelColor=000)
![QLoRA](https://img.shields.io/badge/qlora-4bit_nf4-000000?style=flat-square&logo=nvidia&logoColor=white&labelColor=000)
![CI](https://img.shields.io/github/actions/workflow/status/yuno7777/sifter/ci.yml?branch=main&style=flat-square&label=ci&labelColor=000)

<br />

<a href="docs/SIFTER_GUIDE.pdf"><img src="https://img.shields.io/badge/guide-visual_pdf-2DD4BF?style=flat-square&labelColor=000" alt="Visual PDF Guide"/></a>
<a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-architecture-2DD4BF?style=flat-square&labelColor=000" alt="Architecture"/></a>
<a href="docs/EXPERIMENTS_AND_BENCHMARKS.md"><img src="https://img.shields.io/badge/eval-benchmarks-2DD4BF?style=flat-square&labelColor=000" alt="Benchmarks"/></a>
<a href="docs/MODEL_CARD.md"><img src="https://img.shields.io/badge/hf-model_card-2DD4BF?style=flat-square&labelColor=000" alt="Model Card"/></a>
<a href="docs/DATASET_CARD.md"><img src="https://img.shields.io/badge/hf-dataset_card-2DD4BF?style=flat-square&labelColor=000" alt="Dataset Card"/></a>
<a href="docs/decisions/"><img src="https://img.shields.io/badge/adrs-5_records-2DD4BF?style=flat-square&labelColor=000" alt="ADRs"/></a>
![license](https://img.shields.io/badge/license-Apache_2.0-2DD4BF?style=flat-square&labelColor=000)

<br />

`╌──────────────────────────────────────────────────────────╌`

</div>

<br />

![Sifter 1080p Telemetry & Training Curves](docs/assets/screenshots/01_telemetry_dashboard_1080p.png)

<br />

---

<br />

## What it does

Small open-weight models (`1.5B–3B`) are fast and cheap, but on messy enterprise SQL — nullable discounts, soft-deleted accounts, void invoices, mixed currencies — they quietly produce wrong answers. Training them on their own unverified guesses (or grading with another LLM) compounds those mistakes into **model collapse**.

Sifter replaces judge guesswork with a **Dockerized PostgreSQL 16 Execution Oracle**:

1. **Grounded Challenger** inspects the live 8-table schema (plus imported production failures from **Crucible**) and builds **80 Oracle-verified tasks** across 4 difficulty tiers, split with strict AST-fingerprint zero leakage.
2. **Multi-Turn Solver** generates stochastic rollouts with up to 3 turns to inspect tables, run read-only probe queries, read real PostgreSQL `SQLSTATE` errors, and self-correct before submitting `<final_sql>`.
3. **Anti-Cheat + Dynamic Sampling** parses every final query via `sqlglot` to block 5 SQL reward-hacking shortcuts (`-1.5` penalty), applies DAPO soft overlong shaping, and drops zero-variance prompt groups (`0/G` or `G/G`) before RLVR.
4. **2-Stage 8 GB Post-Training** warms up on verified winners (Stage 1 4-bit NF4 QLoRA SFT) and sharpens reasoning directly against deterministic execution rewards (Stage 2 DAPO / Dr. GRPO via TRL `GRPOTrainer`).

<br />

```text
  Crucible Failures ──► sifter ingest ──┐
                                        ▼
  Postgres 16 Schema ─► Challenger ──► Zero-Leakage Splits (train / val / held_out)
                                        │
                                        ▼
                         Multi-Turn Rollouts (3 turns)
                           ▲                      │
             SQLSTATE /    │                      ▼
             row preview   └── Docker Oracle ◄── AST Hack Guard (sqlglot)
                                   │
                  ┌────────────────┴────────────────┐
                  ▼                                 ▼
        Rejection Sampling                Dynamic Sampling
        (AST dedup winners)              (drop 0/G & G/G)
                  │                                 │
                  ▼                                 ▼
       Stage 1: QLoRA SFT ─────────────► Stage 2: DAPO / Dr. GRPO
                                                    │
                                                    ▼
                                         LoRA Adapter ──► Loom Router
```

<br />

---

<br />

## Quick start

### Offline smoke test

<sub>No GPU, no Docker, no API keys — verifies curriculum splits, 100% reward-hack catch rate, Dynamic Sampling, and eval plumbing in under 15 seconds.</sub>

```bash
uv sync --extra dev
uv run sifter smoke-test --offline
```

<br />

<details>
<summary><b>Full local GPU flywheel (PostgreSQL 16 Docker + 8 GB CUDA GPU)</b></summary>
<br />

```bash
# 1. Start the isolated PostgreSQL 16 Execution Oracle
docker compose up -d --wait
uv run sifter oracle status

# 2. Generate 80 Oracle-verified tasks + ingest Crucible failure traces
uv run sifter curriculum --config configs/curriculum.yaml --out artifacts/datasets/
uv run sifter ingest --from-crucible tests/fixtures/crucible_sample_failures.jsonl --out artifacts/datasets/crucible_tasks.jsonl

# 3. Collect multi-turn rollouts, run Dynamic Sampling & build SFT winners
uv run sifter collect --config configs/sandbox.yaml --curriculum configs/curriculum.yaml --out artifacts/datasets/

# 4. Stage 1 (QLoRA SFT) -> Stage 2 (DAPO RLVR; or configs/dr_grpo.yaml for Dr. GRPO ablation)
uv run sifter train-sft --config configs/sft.yaml
uv run sifter train-rlvr --config configs/dapo.yaml

# 5. Benchmark Base vs. SFT-Only vs. SFT+DAPO on isolated held_out.jsonl
uv run sifter eval --split artifacts/datasets/held_out.jsonl --out artifacts/metrics/eval_summary.json

# 6. Regenerate docs, HF cards, and the 6-page visual PDF guide
uv run sifter build-docs
uv run sifter build-pdf
```

</details>

<details>
<summary><b>Run tests &amp; linter</b></summary>
<br />

```bash
uv run ruff check .
uv run pytest -v                        # Full suite (31 tests incl. Docker Oracle)
uv run pytest -m "not requires_docker"  # Offline CI suite (21 tests)
```

</details>

<br />

---

<br />

## Measured local results

<sub>Every number below is read programmatically from <code>artifacts/hardware_profile.json</code> and <code>artifacts/metrics/*.json</code>. Zero fabricated or extrapolated metrics.</sub>

<br />

- **Hardware**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.0 GB` VRAM, CUDA `12.4`) · Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- **Peak measured VRAM**: `5.166 GB` (SFT `3.728 GB` · DAPO `5.166 GB` · budget `< 7.8 GB`)
- **Total compute**: `0.07247` GPU-hours (lightweight run: `8` SFT steps in `44.74s` + `4` DAPO steps in `216.15s`)
- **Data funnel**: `7.50%` clean verification yield (`3/40` rollouts) · `80.00%` Dynamic Sampling drop rate · `100.0%` AST cheat catch rate
- **DAPO trajectory**: mean reward `-0.27344` → `+0.52` while mean completion length compressed `113.5` → `40.0` tokens (`frac_reward_zero_std = 0.0`)

<br />

| Checkpoint | Mode | pass@1 | pass@2 (n=2) | Format Valid | Avg Tokens | Multi-Turn Recovery | Reward Hacks | Avg Oracle Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen/Qwen2.5-1.5B-Instruct`) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |
| `sft_only` (Stage 1 QLoRA) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 57.88 | 0.00% | 0.00% | 0.0 ms |
| `sft_dapo` (Stage 1 + Stage 2 DAPO) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |

<sub>Honest note: the held-out table above reflects a lightweight single-turn (`max_turns=1`, `64`-token) local check across `4` isolated tasks (`n=2`). Full funnel and failure-mode details are in [`docs/EXPERIMENTS_AND_BENCHMARKS.md`](docs/EXPERIMENTS_AND_BENCHMARKS.md).</sub>

<br />

---

<br />

## Screenshots

<details open>
<summary><b>CLI, offline smoke test &amp; automated test suite (1080p)</b></summary>
<br />

![Sifter CLI & Tests 1080p](docs/assets/screenshots/02_cli_and_tests_1080p.png)

</details>

<details>
<summary><b>6-page plain-English visual guide preview — docs/SIFTER_GUIDE.pdf (1080p)</b></summary>
<br />

[![Sifter Visual PDF Guide 1080p](docs/assets/screenshots/03_visual_pdf_spread_1080p.png)](docs/SIFTER_GUIDE.pdf)

</details>

<br />

---

<br />

## Ecosystem &amp; docs

| Layer | Project | Role |
|---|---|---|
| Capture | **Crucible** | OpenTelemetry agent trace-eval harness exporting production failures via `crucible export --to-sifter` |
| Post-Train | **Sifter** *(this repo)* | Verifies failures against PostgreSQL 16, filters via Dynamic Sampling + AST guard, trains `SFT → DAPO` LoRA |
| Serve | **Loom** | Cost- and latency-aware inference router serving Sifter's exported PEFT adapters locally |

<br />

**Documentation**: [Visual PDF Guide](docs/SIFTER_GUIDE.pdf) · [Architecture](docs/ARCHITECTURE.md) · [Experiments & Benchmarks](docs/EXPERIMENTS_AND_BENCHMARKS.md) · [Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) · [Data Catalog](docs/DATA_CATALOG.md) · [Testing Strategy](docs/TESTING_STRATEGY.md) · [5 ADRs](docs/decisions/)

<br />

---

<br />

## Roadmap

```text
   [x]   Dockerized PostgreSQL 16 Execution Oracle (read-only role, 3s timeout, 8 messy tables)
   [x]   3-turn interactive SQL environment with real SQLSTATE error feedback
   [x]   80 Oracle-verified grounded tasks across 4 tiers + zero-leakage AST splitter
   [x]   Crucible failure-trace ingestor (sifter ingest --from-crucible)
   [x]   sqlglot AST reward-hacking guard (100% synthetic cheat catch) + DAPO overlong shaping
   [x]   Dynamic Sampling zero-variance group filter + AST-deduplicated SFT builder
   [x]   2-stage 8 GB VRAM QLoRA SFT -> DAPO / Dr. GRPO trainer via TRL
   [x]   Held-out pass@k evaluator, failure taxonomy, HF cards, ADRs & 6-page visual PDF guide
   [x]   Offline GitHub Actions CI smoke pipeline (< 15s, zero keys)
   [ ]   Full-budget overnight GPU run (62 tasks x G=8, 60 DAPO steps, Dr. GRPO ablation)
   [ ]   vLLM / SGLang rollout server adapter + resumable streaming collection
   [ ]   Loom adapter export manifest & Hugging Face Hub publish command
```

<br />

---

<br />

<div align="center">

`╌──────────────────────────────────────────────────────────╌`

<br />

**Sifter · built by [@yuno7777](https://github.com/yuno7777) · Apache-2.0**

<sub>*verifier-backed post-training on a single 8 GB GPU*</sub>

</div>
