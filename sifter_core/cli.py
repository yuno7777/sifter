"""Sifter CLI entrypoint built with Typer."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(
    name="sifter",
    help=(
        "Verifier-backed synthetic data generation and 2-stage post-training "
        "(SFT -> DAPO / Dr. GRPO) flywheel."
    ),
    no_args_is_help=True,
)
console = Console()


@app.command()
def oracle(
    action: Annotated[
        str, typer.Argument(help="Action: status | up | down | schema")
    ] = "status",
    config: Annotated[
        Path, typer.Option("--config", help="Sandbox YAML config.")
    ] = Path("configs/sandbox.yaml"),
) -> None:
    """Manage and inspect the Dockerized PostgreSQL Execution Oracle."""
    import subprocess

    from sandbox.oracle import OracleSandbox
    from sifter_core.config import load_sandbox_config

    cfg = load_sandbox_config(config)
    if action == "up":
        subprocess.run(["docker", "compose", "up", "-d", "--wait"], check=True)
        console.print("[green]Oracle container is up and healthy.[/green]")
    elif action == "down":
        subprocess.run(["docker", "compose", "down"], check=True)
        console.print("[yellow]Oracle container stopped.[/yellow]")
    elif action == "status":
        sb = OracleSandbox(cfg)
        ok = sb.healthcheck()
        console.print(f"Oracle healthcheck: {'[green]OK[/green]' if ok else '[red]FAILED[/red]'}")
        if not ok:
            raise typer.Exit(code=1)
    elif action == "schema":
        sb = OracleSandbox(cfg)
        console.print(sb.describe_schema())
    else:
        console.print(f"[red]Unknown oracle action: {action}[/red]")
        raise typer.Exit(code=2)


@app.command()
def curriculum(
    config: Annotated[
        Path, typer.Option("--config", help="Curriculum YAML.")
    ] = Path("configs/curriculum.yaml"),
    sandbox_config: Annotated[
        Path, typer.Option("--sandbox-config", help="Sandbox YAML.")
    ] = Path("configs/sandbox.yaml"),
    out: Annotated[
        Path, typer.Option("--out", help="Output directory.")
    ] = Path("artifacts/datasets"),
    from_failures: Annotated[
        Path | None,
        typer.Option(
            "--from-failures",
            help="Optional solver failure log JSONL for adaptive Tier 4 synthesis.",
        ),
    ] = None,
) -> None:
    """Generate schema-grounded, Oracle-verified curriculum tasks with zero-leakage splits."""
    from curriculum.challenger import build_curriculum_datasets
    from sifter_core.config import load_curriculum_config, load_sandbox_config

    summary = build_curriculum_datasets(
        curriculum_cfg=load_curriculum_config(config),
        sandbox_cfg=load_sandbox_config(sandbox_config),
        out_dir=out,
        from_failures_path=from_failures,
    )
    console.print("[green]Curriculum generation complete:[/green]", summary)


@app.command()
def ingest(
    from_crucible: Annotated[
        Path, typer.Option("--from-crucible", help="Path to Crucible failure JSONL.")
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Output JSONL.")
    ] = Path("artifacts/datasets/crucible_tasks.jsonl"),
    sandbox_config: Annotated[
        Path, typer.Option("--sandbox-config", help="Sandbox YAML.")
    ] = Path("configs/sandbox.yaml"),
    merge_train: Annotated[
        Path | None,
        typer.Option("--merge-train", help="Optional train split to merge into."),
    ] = Path("artifacts/datasets/train.jsonl"),
) -> None:
    """Ingest and Oracle-verify failure traces exported from Crucible."""
    from curriculum.crucible_ingestor import ingest_crucible_failures
    from sifter_core.config import load_sandbox_config

    report = ingest_crucible_failures(
        input_path=from_crucible,
        out_path=out,
        sandbox_cfg=load_sandbox_config(sandbox_config),
        merge_train_path=merge_train,
    )
    console.print("[green]Crucible ingestion complete:[/green]", report)


@app.command()
def collect(
    config: Annotated[
        Path, typer.Option("--config", help="Sandbox YAML.")
    ] = Path("configs/sandbox.yaml"),
    curriculum_cfg: Annotated[
        Path, typer.Option("--curriculum", help="Curriculum YAML.")
    ] = Path("configs/curriculum.yaml"),
    out: Annotated[
        Path, typer.Option("--out", help="Output directory.")
    ] = Path("artifacts/datasets"),
    mode: Annotated[
        str, typer.Option("--mode", help="Execution mode: auto | gpu | smoke.")
    ] = "auto",
    num_rollouts: Annotated[
        int, typer.Option("--num-rollouts", help="Override rollouts per prompt (G).")
    ] = 0,
    tasks_limit: Annotated[
        int, typer.Option("--tasks-limit", help="Limit number of train prompts collected.")
    ] = 0,
) -> None:
    """Collect multi-turn rollouts, run Dynamic Sampling, and build SFT/RLVR datasets."""
    from sifter_core.rollout_collector import run_collection_pipeline

    report = run_collection_pipeline(
        sandbox_cfg_path=config,
        curriculum_cfg_path=curriculum_cfg,
        out_dir=out,
        mode=mode,
        num_rollouts_override=num_rollouts if num_rollouts > 0 else None,
        tasks_limit=tasks_limit if tasks_limit > 0 else None,
    )
    console.print("[green]Trajectory collection & Dynamic Sampling complete:[/green]", report)


@app.command("train-sft")
def train_sft(
    config: Annotated[
        Path, typer.Option("--config", help="SFT YAML config.")
    ] = Path("configs/sft.yaml"),
    mode: Annotated[
        str, typer.Option("--mode", help="Execution mode: auto | gpu | smoke.")
    ] = "auto",
    dataset: Annotated[
        Path, typer.Option("--dataset", help="SFT JSONL.")
    ] = Path("artifacts/datasets/sft_winners.jsonl"),
) -> None:
    """Stage 1: Brief 4-bit QLoRA SFT warm-up on verified hack-free trajectories."""
    from train.run_sft import run_sft_training

    metrics = run_sft_training(config_path=config, dataset_path=dataset, mode=mode)
    console.print("[green]Stage 1 SFT complete:[/green]", metrics)


@app.command("train-rlvr")
def train_rlvr(
    config: Annotated[
        Path, typer.Option("--config", help="RLVR (DAPO/Dr. GRPO) YAML.")
    ] = Path("configs/dapo.yaml"),
    sandbox_config: Annotated[
        Path, typer.Option("--sandbox-config", help="Sandbox YAML.")
    ] = Path("configs/sandbox.yaml"),
    dataset: Annotated[
        Path, typer.Option("--dataset", help="Dynamic-sampled prompts JSONL.")
    ] = Path("artifacts/datasets/rlvr_dynamic_prompts.jsonl"),
    mode: Annotated[
        str, typer.Option("--mode", help="Execution mode: auto | gpu | smoke.")
    ] = "auto",
) -> None:
    """Stage 2: RLVR post-training via TRL GRPOTrainer (DAPO or Dr. GRPO)."""
    from train.run_rlvr import run_rlvr_training

    metrics = run_rlvr_training(
        config_path=config,
        sandbox_config_path=sandbox_config,
        dataset_path=dataset,
        mode=mode,
    )
    console.print("[green]Stage 2 RLVR complete:[/green]", metrics)


@app.command("eval")
def evaluate(
    split: Annotated[
        Path, typer.Option("--split", help="Held-out JSONL.")
    ] = Path("artifacts/datasets/held_out.jsonl"),
    out: Annotated[
        Path, typer.Option("--out", help="Output metrics JSON.")
    ] = Path("artifacts/metrics/eval_summary.json"),
    sandbox_config: Annotated[
        Path, typer.Option("--sandbox-config", help="Sandbox YAML.")
    ] = Path("configs/sandbox.yaml"),
    k: Annotated[
        int, typer.Option("--k", help="Number of rollouts per task for pass@k.")
    ] = 5,
    mode: Annotated[
        str, typer.Option("--mode", help="Execution mode: auto | gpu | smoke.")
    ] = "auto",
    tasks_limit: Annotated[
        int, typer.Option("--tasks-limit", help="Optional stratified limit on held-out tasks.")
    ] = 0,
) -> None:
    """Benchmark Base vs. SFT-Only vs. SFT+DAPO on strictly isolated held-out tasks."""
    from evals.run_eval import run_heldout_evaluation

    summary = run_heldout_evaluation(
        split_path=split,
        out_path=out,
        sandbox_cfg_path=sandbox_config,
        n_rollouts=k,
        mode=mode,
        tasks_limit=tasks_limit,
    )
    console.print("[green]Held-out evaluation complete:[/green]", summary)


@app.command("build-docs")
def build_docs() -> None:
    """Generate README, HF Model/Dataset Cards, ADRs, and technical docs from measured metrics."""
    from scripts.generate_docs import generate_all_docs

    generated = generate_all_docs()
    console.print(f"[green]Generated {len(generated)} documentation files.[/green]")


@app.command("build-pdf")
def build_pdf(
    out: Annotated[
        Path, typer.Option("--out", help="Output PDF path.")
    ] = Path("docs/SIFTER_GUIDE.pdf"),
) -> None:
    """Generate the plain-English visual PDF guide from real measured metrics."""
    from scripts.build_pdf_guide import build_guide_pdf

    pdf_path = build_guide_pdf(out_path=out)
    console.print(f"[green]Built visual PDF guide -> {pdf_path}[/green]")


@app.command("smoke-test")
def smoke_test(
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Run fast offline CI smoke test without Docker or network."),
    ] = False,
) -> None:
    """Run fast end-to-end smoke test verifying curriculum, hack-guard, dynamic sampling & eval."""
    from sifter_core.smoke_runner import run_smoke_test

    result = run_smoke_test(offline=offline)
    console.print("[green]Smoke test PASSED:[/green]", result)


if __name__ == "__main__":
    app()
