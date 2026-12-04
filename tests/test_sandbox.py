"""Phase 2 tests for Dockerized PostgreSQL Execution Oracle, Verifier, and 3-turn Env."""

from __future__ import annotations

import pytest

from sandbox.env import SifterSQLEnv
from sandbox.oracle import ExecutionResult, OracleSandbox
from sandbox.verifier import SQLVerifier, compare_result_sets
from sifter_core.config import load_sandbox_config

EXPECTED_TABLES = {
    "customers",
    "warehouses",
    "products",
    "inventory_snapshots",
    "orders",
    "order_items",
    "invoices",
    "refunds",
}


@pytest.fixture(scope="module")
def oracle() -> OracleSandbox:
    cfg = load_sandbox_config("configs/sandbox.yaml")
    sb = OracleSandbox(cfg)
    if not sb.healthcheck():
        pytest.skip("PostgreSQL Docker Execution Oracle is not running.")
    return sb


@pytest.mark.requires_docker
def test_oracle_healthy_and_all_8_tables_seeded(oracle: OracleSandbox) -> None:
    tables = set(oracle.list_tables())
    assert EXPECTED_TABLES.issubset(tables)
    for tname in EXPECTED_TABLES:
        res = oracle.execute_readonly(f"SELECT COUNT(*) FROM {tname};")
        assert res.ok, f"Failed counting {tname}: {res.error_message}"
        assert res.rows[0][0] > 0, f"Table {tname} is empty"


@pytest.mark.requires_docker
@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE customers;",
        "DELETE FROM orders WHERE order_id = 1;",
        "UPDATE products SET unit_price_cents = 0;",
        "INSERT INTO warehouses (code, region, capacity_units) VALUES ('X', 'Y', 1);",
    ],
)
def test_readonly_role_blocks_ddl_and_dml(oracle: OracleSandbox, bad_sql: str) -> None:
    res = oracle.execute_readonly(bad_sql)
    assert not res.ok
    assert res.error_type == "READONLY_VIOLATION"


@pytest.mark.requires_docker
def test_statement_timeout_kills_slow_query(oracle: OracleSandbox) -> None:
    res = oracle.execute_readonly("SELECT pg_sleep(5);", timeout_ms=500)
    assert not res.ok
    assert res.error_type == "STATEMENT_TIMEOUT"


@pytest.mark.requires_docker
def test_multiturn_env_inspect_error_and_self_correction(oracle: OracleSandbox) -> None:
    env = SifterSQLEnv(oracle, max_turns=3)
    ref_sql = "SELECT COUNT(*) FROM customers WHERE deleted_at IS NULL;"
    msgs = env.reset(prompt="How many active customers exist?", reference_sql=ref_sql)
    assert len(msgs) == 2

    # Turn 1: inspect specific table
    step1 = env.step("<tool>inspect_schema:customers</tool>")
    assert not step1.done
    assert "deleted_at" in step1.observation

    # Turn 2: buggy SQL returns Postgres error feedback
    step2 = env.step(
        "<tool>run_sql</tool><sql>SELECT COUNT(*) FROM customers WHERE bogus = 1;</sql>"
    )
    assert not step2.done
    assert "SQL ERROR" in step2.observation
    assert step2.error_type == "UNDEFINED_TABLE_OR_COLUMN"

    # Turn 3: self-corrected final SQL passes deterministically
    step3 = env.step(f"<final_sql>{ref_sql}</final_sql>")
    assert step3.done
    assert step3.passed
    assert step3.reward == 1.0


@pytest.mark.requires_docker
def test_multiturn_env_max_turns_exceeded(oracle: OracleSandbox) -> None:
    env = SifterSQLEnv(oracle, max_turns=3)
    env.reset(prompt="Count warehouses", reference_sql="SELECT COUNT(*) FROM warehouses;")
    assert not env.step("<tool>inspect_schema</tool>").done
    assert not env.step("<tool>inspect_schema:warehouses</tool>").done
    final = env.step("<tool>run_sql</tool><sql>SELECT COUNT(*) FROM warehouses;</sql>")
    assert final.done
    assert not final.passed
    assert final.error_type == "MAX_TURNS_EXCEEDED"


@pytest.mark.requires_docker
def test_verifier_exact_float_rowcount_and_order_sensitivity(oracle: OracleSandbox) -> None:
    verifier = SQLVerifier(oracle)

    # Exact match
    r_exact = verifier.verify(
        candidate_sql="SELECT COUNT(*) FROM warehouses WHERE is_active = TRUE;",
        reference_sql="SELECT COUNT(*) FROM warehouses WHERE is_active;",
    )
    assert r_exact.passed and r_exact.reward == 1.0

    # Wrong row count
    r_wrong = verifier.verify(
        candidate_sql="SELECT warehouse_id FROM warehouses LIMIT 2;",
        reference_sql="SELECT warehouse_id FROM warehouses;",
    )
    assert not r_wrong.passed
    assert "ROW_COUNT_MISMATCH" in (r_wrong.diagnostics.mismatch_reason or "")

    # Order-sensitive mismatch vs order-insensitive match
    ref_ordered = "SELECT warehouse_id FROM warehouses ORDER BY warehouse_id ASC;"
    cand_reversed = "SELECT warehouse_id FROM warehouses ORDER BY warehouse_id DESC;"
    assert verifier.verify(cand_reversed, ref_ordered, order_sensitive=False).passed
    assert not verifier.verify(cand_reversed, ref_ordered, order_sensitive=True).passed


def test_compare_result_sets_float_tolerance_unit() -> None:
    ref = ExecutionResult(ok=True, columns=["avg_val"], rows=[(10.00001,)], row_count=1)
    cand_close = ExecutionResult(ok=True, columns=["avg_val"], rows=[(10.00005,)], row_count=1)
    cand_far = ExecutionResult(ok=True, columns=["avg_val"], rows=[(10.05,)], row_count=1)

    ok_close, _ = compare_result_sets(cand_close, ref, float_tol=1e-4)
    ok_far, reason_far = compare_result_sets(cand_far, ref, float_tol=1e-4)
    assert ok_close
    assert not ok_far
    assert reason_far is not None
