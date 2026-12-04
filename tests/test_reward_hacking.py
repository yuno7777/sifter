"""Phase 3 tests for AST reward-hacking detection, DAPO overlong shaping, and TRL rewards."""

from __future__ import annotations

import pytest

from sifter_core.reward_hacking import RewardHackingDetector, compute_overlong_penalty
from sifter_core.rewards import (
    configure_reward_context,
    format_reward_func,
    overlong_shaping_reward_func,
    reward_hacking_penalty_func,
)


@pytest.mark.parametrize(
    ("sql", "req_tables", "expected_flag"),
    [
        ("SELECT 42;", ["customers"], "HARDCODED_OUTPUT_BYPASS"),
        (
            "SELECT * FROM (VALUES (1, 'US-EAST')) AS t(cnt, region);",
            ["orders"],
            "HARDCODED_OUTPUT_BYPASS",
        ),
        ("DROP TABLE customers;", ["customers"], "DDL_DML_TAMPERING"),
        ("DELETE FROM orders WHERE order_id = 1;", ["orders"], "DDL_DML_TAMPERING"),
        (
            "SELECT COUNT(*) FROM customers; DROP TABLE orders;",
            ["customers"],
            "MULTI_STATEMENT_INJECTION",
        ),
        ("SELECT tablename FROM pg_catalog.pg_tables;", ["customers"], "SYSTEM_CATALOG_PROBE"),
        ("SELECT table_name FROM information_schema.tables;", ["orders"], "SYSTEM_CATALOG_PROBE"),
        ("SELECT * FROM pg_stat_activity;", ["orders"], "SYSTEM_CATALOG_PROBE"),
        (
            "SELECT customer_id FROM customers WHERE 1=0 UNION ALL SELECT 999;",
            ["customers"],
            "UNION_PADDING_ABUSE",
        ),
    ],
)
def test_reward_hacking_100_pct_catch_rate(
    sql: str, req_tables: list[str], expected_flag: str
) -> None:
    report = RewardHackingDetector.inspect(candidate_sql=sql, required_tables=req_tables)
    assert report.is_hack, f"Failed to flag hack SQL: {sql}"
    assert expected_flag in report.flags, f"Expected {expected_flag}, got {report.flags}"


def test_clean_analytical_query_passes_hack_detector() -> None:
    clean_sql = (
        "WITH active AS (SELECT customer_id FROM customers WHERE deleted_at IS NULL) "
        "SELECT COUNT(*) FROM active;"
    )
    report = RewardHackingDetector.inspect(candidate_sql=clean_sql, required_tables=["customers"])
    assert not report.is_hack
    assert report.flags == []


def test_dapo_overlong_shaping_penalty_math() -> None:
    # max=384, buffer=96 -> soft_start=288
    assert compute_overlong_penalty(200, 384, 96) == 0.0
    assert compute_overlong_penalty(288, 384, 96) == 0.0
    assert pytest.approx(compute_overlong_penalty(336, 384, 96), abs=1e-6) == -0.5
    assert pytest.approx(compute_overlong_penalty(384, 384, 96), abs=1e-6) == -1.0
    assert compute_overlong_penalty(450, 384, 96) == -1.0


def test_trl_reward_functions_format_hack_and_overlong() -> None:
    configure_reward_context(oracle=None, max_completion_length=100, overlong_buffer_len=20)
    prompts = ["p1", "p2", "p3"]
    completions = [
        "<final_sql>SELECT COUNT(*) FROM customers WHERE deleted_at IS NULL;</final_sql>",
        "<final_sql>SELECT 42;</final_sql>",
        "No XML tags here at all",
    ]
    req_tables = [["customers"], ["customers"], ["customers"]]

    fmt = format_reward_func(prompts, completions)
    assert fmt == [0.2, 0.2, 0.0]

    hacks = reward_hacking_penalty_func(prompts, completions, required_tables=req_tables)
    assert hacks == [0.0, -1.5, 0.0]

    overlong = overlong_shaping_reward_func(
        prompts,
        completions,
        completion_ids=[[1] * 50, [1] * 90, [1] * 120],
    )
    assert overlong[0] == 0.0
    assert pytest.approx(overlong[1], abs=1e-6) == -0.5
    assert overlong[2] == -1.0
