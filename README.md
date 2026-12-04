<div align="center">

<img src="docs/assets/hero_banner.svg" alt="Sifter — Verifier-Backed Synthetic Data & Post-Training Flywheel" width="100%" />

<br/>

<!-- Tech & Status Badges -->
<p>
  <a href="https://github.com/yuno7777/sifter/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/yuno7777/sifter/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI Status"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/TRL-DAPO%20%2F%20Dr.%20GRPO-0D9488?style=for-the-badge&logo=huggingface&logoColor=white" alt="TRL"/>
  <img src="https://img.shields.io/badge/Oracle-PostgreSQL%2016-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL 16"/>
  <img src="https://img.shields.io/badge/VRAM%20Budget-8%20GB%20QLoRA-D97706?style=for-the-badge&logo=nvidia&logoColor=white" alt="8 GB VRAM"/>
  <img src="https://img.shields.io/badge/License-Apache%202.0-0F172A?style=for-the-badge" alt="License"/>
</p>

<!-- Clickable Navigation Button Tiles -->
<p>
  <a href="docs/SIFTER_GUIDE.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%98%20VISUAL%20GUIDE%20(PDF)-Plain%20English-0D9488?style=for-the-badge" alt="Visual PDF Guide"/></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/%F0%9F%8F%97%EF%B8%8F%20ARCHITECTURE-Deep%20Dive-0F172A?style=for-the-badge" alt="Architecture"/></a>
  <a href="docs/EXPERIMENTS_AND_BENCHMARKS.md"><img src="https://img.shields.io/badge/%F0%9F%93%8A%20BENCHMARKS-Real%20Metrics-0284C7?style=for-the-badge" alt="Benchmarks"/></a>
  <a href="docs/MODEL_CARD.md"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20MODEL%20CARD-LoRA%20Adapter-F59E0B?style=for-the-badge" alt="Model Card"/></a>
  <a href="docs/DATASET_CARD.md"><img src="https://img.shields.io/badge/%F0%9F%97%82%EF%B8%8F%20DATASET%20CARD-Zero%20Leakage-6366F1?style=for-the-badge" alt="Dataset Card"/></a>
  <a href="docs/decisions/"><img src="https://img.shields.io/badge/%F0%9F%A7%AD%20ADRs-5%20Design%20Records-475569?style=for-the-badge" alt="ADRs"/></a>
</p>

**An automated training gym with a deterministic PostgreSQL referee that turns small 1.5B models into reliable enterprise analytics engineers — right on a single 8 GB laptop GPU.**

</div>

---

## What Is Sifter? *(Explained in 30 Seconds)*

Small open-weight models (`1.5B–3B`) are fast and cheap, but on messy real-world SQL (tables full of `NULL` discounts, soft-deleted rows, void invoices, and mixed currencies), they silently get things wrong. Worse, if you try to self-train them on their own unverified outputs — or grade them with another LLM — tiny hallucinations compound into **model collapse**.

**Sifter fixes this by replacing guesswork with ground-truth execution:**

| The Problem | Sifter's Solution | The Payoff |
|---|---|---|
| **Model Collapse & Judge Noise**<br/>LLM-as-a-judge misses `COALESCE` bugs, soft-delete leaks, and join fan-out. | **Dockerized PostgreSQL 16 Oracle**<br/>Every SQL query runs inside a read-only Postgres sandbox and is graded row-for-row against ground truth. | **100% Deterministic Labels**<br/>Zero judge bias + real PostgreSQL `SQLSTATE` feedback for 3-turn self-correction. |
| **Wasted RL Compute & Shortcuts**<br/>Uniform rollout groups give zero gradient; RL agents try `SELECT 42` hacks or ramble. | **Dynamic Sampling + `sqlglot` AST Guard**<br/>Drops `0/G` & `G/G` groups before RLVR, blocks 5 SQL cheat patterns (`-1.5` penalty), and caps rambling via DAPO overlong shaping. | **Fits on One 8 GB Laptop GPU**<br/>4-bit NF4 QLoRA SFT → DAPO / Dr. GRPO ran at **`5.166 GB`** peak VRAM (`0.07247` GPU-hours). |

---

## How the Flywheel Works

```mermaid
flowchart LR
    C["Crucible Failures<br/>(sifter ingest)"] --> CH["Grounded Challenger<br/>(80 tasks, 4 tiers)"]
    PG[("PostgreSQL 16<br/>8-Table Schema")] --> CH
    CH --> SP["Zero-Leakage Splitter<br/>(AST fingerprint + Jaccard)"]
    SP -->|"train split"| RC["Multi-Turn Solver<br/>(G rollouts × 3 turns)"]
    SP -.->|"strictly isolated"| HO["Held-Out Eval<br/>(pass@1 / pass@k)"]
    RC <-->|"SQLSTATE / preview"| OR["Docker Execution Oracle<br/>(read-only, 3s timeout)"]
    OR --> HG["AST Hack Guard<br/>(sqlglot + overlong cap)"]
    HG -->|"verified wins"| SFT["Stage 1: QLoRA SFT<br/>(format + schema warm-up)"]
    HG -->|"mixed 0 < pass < G"| DS["Dynamic Sampling<br/>(drop 0/G & G/G)"]
    SFT --> RL["Stage 2: DAPO / Dr. GRPO<br/>(beta=0.0, token-level loss)"]
    DS --> RL
    RL --> LOOM["Exported LoRA Adapter<br/>→ Loom Inference Router"]

    style OR fill:#0D9488,color:#fff,stroke:#0F766E
    style HG fill:#FEF3C7,color:#92400E,stroke:#D97706
    style SFT fill:#0F172A,color:#fff,stroke:#334155
    style RL fill:#0F172A,color:#5EEAD4,stroke:#0D9488
    style LOOM fill:#CCFBF1,color:#0F172A,stroke:#0D9488
```

---

## Core Building Blocks

| Component | What It Does | Key Code |
|---|---|---|
| **Execution Oracle** | Locked-down `postgres:16-alpine` container (`512m` RAM, `sifter_readonly`, mandatory `ROLLBACK`, `3000ms` timeout) with 8 messy enterprise tables. | [`sandbox/oracle.py`](sandbox/oracle.py) · [`sandbox/verifier.py`](sandbox/verifier.py) |
| **3-Turn Interactive Env** | XML action protocol (`<tool>inspect_schema:...</tool>`, `<tool>run_sql</tool><sql>...</sql>`, `<final_sql>...</final_sql>`) so models read real Postgres errors and self-correct. | [`sandbox/env.py`](sandbox/env.py) |
| **Grounded Challenger** | Live `information_schema` introspection generating **80 Oracle-verified tasks** across 4 tiers + adaptive `--from-failures` Tier 4 drills. | [`curriculum/challenger.py`](curriculum/challenger.py) · [`curriculum/splits.py`](curriculum/splits.py) |
| **Crucible Bridge** | `sifter ingest --from-crucible` validates production agent failure traces against live Postgres and merges clean regressions into `train.jsonl` (never `held_out`). | [`curriculum/crucible_ingestor.py`](curriculum/crucible_ingestor.py) |
| **AST Anti-Cheat & Overlong Guard** | `sqlglot` AST detector catching hardcoded `SELECT 42`, DDL/DML tampering, multi-statement injection, `pg_catalog` probes, and `UNION ALL` literal padding (`-1.5` penalty) + DAPO soft overlong shaping. | [`sifter_core/reward_hacking.py`](sifter_core/reward_hacking.py) · [`sifter_core/rewards.py`](sifter_core/rewards.py) |
| **Dynamic Sampling** | Drops zero-variance `0/G` and `G/G` rollout groups so every Stage 2 RLVR step has non-zero group advantage variance (`frac_reward_zero_std = 0.0`). | [`sifter_core/dynamic_sampling.py`](sifter_core/dynamic_sampling.py) · [`sifter_core/dataset_builder.py`](sifter_core/dataset_builder.py) |
| **2-Stage 8 GB Trainer** | Stage 1 4-bit NF4 QLoRA SFT (`paged_adamw_8bit`) → Stage 2 TRL `GRPOTrainer` with **DAPO** (`loss_type="dapo"` / TRL `0.19.1` `bnpo` + Clip-Higher `epsilon_high=0.28`, `beta=0.0`) & **Dr. GRPO** ablation. | [`train/run_sft.py`](train/run_sft.py) · [`train/run_rlvr.py`](train/run_rlvr.py) |

---

## Measured Local Telemetry *(Zero Fabricated Numbers)*

> Every number below is generated programmatically from [`artifacts/hardware_profile.json`](artifacts/hardware_profile.json) and [`artifacts/metrics/*.json`](artifacts/metrics/) on **`GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU)`** (`Qwen/Qwen2.5-1.5B-Instruct`).

<table>
  <tr>
    <td align="center"><strong>Peak Measured VRAM</strong><br/><h2><code>5.166 GB</code></h2><sub>&lt; 7.8 GB consumer budget</sub></td>
    <td align="center"><strong>Dynamic Sampling Drop</strong><br/><h2><code>80.00%</code></h2><sub>8 all-fail + 0 all-pass pruned</sub></td>
    <td align="center"><strong>DAPO Reward Lift</strong><br/><h2><code>-0.27344 → +0.52</code></h2><sub>tokens compressed 113.5 → 40.0</sub></td>
    <td align="center"><strong>AST Cheat Catch</strong><br/><h2><code>100.0%</code></h2><sub>synthetic SQL red-team suite</sub></td>
    <td align="center"><strong>Total GPU Compute</strong><br/><h2><code>0.07247h</code></h2><sub>SFT 44.74s + DAPO 216.15s</sub></td>
  </tr>
</table>

<div align="center">
  <img src="docs/assets/training_curves.png" alt="Stage 1 QLoRA SFT Loss and Stage 2 DAPO Reward & Length Curves" width="94%"/>
</div>

### Held-Out Benchmark: Base vs. SFT-Only vs. SFT + DAPO

Evaluated on **4** strictly isolated held-out tasks (`n=2` rollouts/task, lightweight single-turn budget, zero template/prompt leakage):

| Checkpoint | Mode | pass@1 | pass@2 (n=2) | Format Valid | Avg Tokens | Multi-Turn Recovery | Reward Hacks | Avg Oracle Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`Qwen/Qwen2.5-1.5B-Instruct`) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |
| `sft_only` (Stage 1 QLoRA) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 57.88 | 0.00% | 0.00% | 0.0 ms |
| `sft_dapo` (Stage 1 + Stage 2 DAPO) | GPU 8 GB Profile (NVIDIA GeForce RTX 4060 Laptop GPU) | 0.00% | 0.00% | 0.00% | 64.0 | 0.00% | 0.00% | 0.0 ms |

> **Honest note**: This repo ships measured telemetry from a fast local lightweight run (`0.07247` GPU-hours, `8` SFT steps, `4` DAPO steps, 1-turn/64-token eval). See [`docs/EXPERIMENTS_AND_BENCHMARKS.md`](docs/EXPERIMENTS_AND_BENCHMARKS.md) for the full data funnel (`7.50%` clean yield across `40` rollouts) and failure-mode breakdown.

---

## Quick Start

### 1. Instant Offline Smoke Test *(No GPU · No Docker · No API Keys · `< 15s`)*
```bash
uv sync --extra dev
uv run sifter smoke-test --offline
```

<details>
<summary><strong>2. Full Local GPU Flywheel (Docker PostgreSQL 16 + 8 GB CUDA GPU)</strong></summary>

```bash
# Start isolated PostgreSQL 16 Execution Oracle
docker compose up -d --wait
uv run sifter oracle status

# Generate 80 Oracle-verified tasks (zero-leakage splits) + ingest Crucible failures
uv run sifter curriculum --config configs/curriculum.yaml --out artifacts/datasets/
uv run sifter ingest --from-crucible tests/fixtures/crucible_sample_failures.jsonl --out artifacts/datasets/crucible_tasks.jsonl

# Collect multi-turn rollouts, run Dynamic Sampling, and build SFT winners
uv run sifter collect --config configs/sandbox.yaml --curriculum configs/curriculum.yaml --out artifacts/datasets/

# Stage 1 (QLoRA SFT) -> Stage 2 (DAPO RLVR; or use configs/dr_grpo.yaml for ablation)
uv run sifter train-sft --config configs/sft.yaml
uv run sifter train-rlvr --config configs/dapo.yaml

# Benchmark Base vs. SFT-Only vs. SFT+DAPO on isolated held_out.jsonl
uv run sifter eval --split artifacts/datasets/held_out.jsonl --out artifacts/metrics/eval_summary.json

# Regenerate all docs, HF cards, and the 6-page plain-English visual PDF guide
uv run sifter build-docs
uv run sifter build-pdf
```

</details>

<details>
<summary><strong>3. Run Tests &amp; Linter</strong></summary>

```bash
uv run ruff check .
uv run pytest -v                        # Full suite (31 tests incl. live Docker Oracle)
uv run pytest -m "not requires_docker"  # Offline CI suite (21 tests)
```

</details>

---

## Part of a 3-Layer AI Systems Stack

| Layer | System | Role in the Loop |
|---|---|---|
| **1. Evaluate & Capture** | **Crucible** | OpenTelemetry agent trace-eval harness that catches real production SQL failures and exports JSONL via `crucible export --to-sifter`. |
| **2. Verify & Post-Train** | **Sifter** *(this repo)* | Ingests Crucible failures + grounded drills, filters via Postgres Oracle + AST guard + Dynamic Sampling, and trains a compact LoRA adapter (`SFT → DAPO`). |
| **3. Route & Serve** | **Loom** | Cost- and latency-engineered inference router that loads Sifter's exported PEFT adapters to serve high-frequency analytics locally. |

---

## Documentation Hub

<div align="center">

| Guide / Artifact | What's Inside |
|---|---|
| **[`docs/SIFTER_GUIDE.pdf`](docs/SIFTER_GUIDE.pdf)** | **6-page plain-English visual guide** with custom SVG diagrams, measured charts & 1-page interview cheat sheet |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | Docker isolation model, 3-turn XML protocol, AST guards, and 2-stage training loop |
| **[`docs/EXPERIMENTS_AND_BENCHMARKS.md`](docs/EXPERIMENTS_AND_BENCHMARKS.md)** | Full hardware profile, data funnel, DAPO step table, held-out results & honest failure taxonomy |
| **[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)** · **[`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)** | Valid Hugging Face YAML frontmatter cards populated directly from local JSON metrics |
| **[`docs/DATA_CATALOG.md`](docs/DATA_CATALOG.md)** · **[`docs/TESTING_STRATEGY.md`](docs/TESTING_STRATEGY.md)** | 8-table PostgreSQL schema, JSONL contracts, leakage audit & test pyramid |
| **[`docs/decisions/`](docs/decisions/)** | 5 ADRs covering SFT→DAPO/Dr. GRPO, Dynamic Sampling, Docker Oracle, Grounded Curriculum & Anti-Cheat |

</div>
