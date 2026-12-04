"""Phase 3 tests for grounded curriculum, zero-leakage splits, and Crucible ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

from curriculum.challenger import build_curriculum_datasets
from curriculum.crucible_ingestor import ingest_crucible_failures
from curriculum.schemas import TaskSpec, compute_template_fingerprint, extract_required_tables
from curriculum.splits import assert_zero_leakage, assign_zero_leakage_splits
from sandbox.oracle import OracleSandbox
from sifter_core.config import load_curriculum_config, load_sandbox_config


def test_template_fingerprint_ignores_literals() -> None:
    fp1 = compute_template_fingerprint("SELECT COUNT(*) FROM customers WHERE region = 'US-EAST';")
    fp2 = compute_template_fingerprint(
        "SELECT COUNT(*) FROM customers WHERE region = 'EU-CENTRAL';"
    )
    fp3 = compute_template_fingerprint("SELECT COUNT(*) FROM orders WHERE status = 'shipped';")
    assert fp1 == fp2
    assert fp1 != fp3


def test_extract_required_tables_excludes_ctes() -> None:
    sql = (
        "WITH active AS (SELECT * FROM customers WHERE deleted_at IS NULL) "
        "SELECT a.customer_id, COUNT(o.order_id) FROM active a "
        "JOIN orders o ON a.customer_id = o.customer_id GROUP BY a.customer_id;"
    )
    assert extract_required_tables(sql) == ["customers", "orders"]


def test_zero_leakage_splitter_groups_identical_templates() -> None:
    tasks = []
    for i in range(10):
        # Pairs share identical SQL structure with different literal values
        pair_idx = i // 2
        if pair_idx == 0:
            sql = f"SELECT COUNT(*) FROM customers WHERE region = 'R{i}';"
        elif pair_idx == 1:
            sql = f"SELECT SUM(discount_cents) FROM orders WHERE currency = 'C{i}';"
        elif pair_idx == 2:
            sql = f"SELECT COUNT(*) FROM products WHERE category = 'CAT{i}';"
        elif pair_idx == 3:
            sql = f"SELECT SUM(amount_due_cents) FROM invoices WHERE status = 'S{i}';"
        else:
            sql = f"SELECT SUM(refund_cents) FROM refunds WHERE reason = 'RSN{i}';"
        tasks.append(
            TaskSpec(
                task_id=f"t_{i}",
                tier="tier_1_basic_nulls",
                prompt=f"Distinct question number {i} about metric {pair_idx}",
                reference_sql=sql,
                required_tables=extract_required_tables(sql),
                template_fingerprint=compute_template_fingerprint(sql),
            )
        )

    train, val, held_out = assign_zero_leakage_splits(tasks, seed=42)
    assert_zero_leakage(train, val, held_out)
    assert len(train) + len(val) + len(held_out) == 10
    assert len(held_out) >= 2


def test_assert_zero_leakage_raises_on_leaked_fingerprint() -> None:
    t1 = TaskSpec(
        task_id="a",
        tier="tier_1_basic_nulls",
        prompt="Count active US customers",
        reference_sql="SELECT COUNT(*) FROM customers WHERE region = 'US-EAST';",
        template_fingerprint="abc123",
        split="train",
    )
    t2 = TaskSpec(
        task_id="b",
        tier="tier_1_basic_nulls",
        prompt="Count active EU customers",
        reference_sql="SELECT COUNT(*) FROM customers WHERE region = 'EU-CENTRAL';",
        template_fingerprint="abc123",
        split="held_out",
    )
    with pytest.raises(AssertionError, match="Template fingerprint leakage"):
        assert_zero_leakage([t1], [], [t2])


@pytest.mark.requires_docker
def test_curriculum_generation_and_crucible_ingestion(tmp_path: Path) -> None:
    sb_cfg = load_sandbox_config("configs/sandbox.yaml")
    oracle = OracleSandbox(sb_cfg)
    if not oracle.healthcheck():
        pytest.skip("PostgreSQL Docker Execution Oracle not running.")

    cur_cfg = load_curriculum_config("configs/curriculum.yaml")
    summary = build_curriculum_datasets(cur_cfg, sb_cfg, out_dir=tmp_path)
    assert summary["total_verified_tasks"] == 80
    assert summary["zero_leakage_verified"] is True
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "val.jsonl").exists()
    assert (tmp_path / "held_out.jsonl").exists()

    # Test Crucible ingestion with both valid fixture and a broken trace
    bad_file = tmp_path / "mixed_crucible.jsonl"
    fixture_text = Path("tests/fixtures/crucible_sample_failures.jsonl").read_text(encoding="utf-8")
    broken_line = (
        '{"trace_id": "bad_01", "task_prompt": "Broken query", '
        '"expected_sql": "SELECT * FROM nonexistent_table_xyz;"}\n'
    )
    bad_file.write_text(fixture_text + broken_line, encoding="utf-8")

    report = ingest_crucible_failures(
        input_path=bad_file,
        out_path=tmp_path / "crucible_tasks.jsonl",
        sandbox_cfg=sb_cfg,
        merge_train_path=tmp_path / "train.jsonl",
        held_out_path=tmp_path / "held_out.jsonl",
    )
    assert report["ingested_valid"] == 6
    assert report["rejected_count"] == 1
