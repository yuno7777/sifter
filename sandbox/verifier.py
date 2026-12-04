"""Deterministic SQL result-set verifier backed by PostgreSQL Execution Oracle."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sandbox.oracle import ExecutionResult, OracleSandbox


@dataclass
class ExecutionDiagnostics:
    candidate_ok: bool
    reference_ok: bool
    candidate_row_count: int = 0
    reference_row_count: int = 0
    candidate_col_count: int = 0
    reference_col_count: int = 0
    error_type: str | None = None
    error_message: str | None = None
    latency_ms: float = 0.0
    mismatch_reason: str | None = None
    candidate_preview: list[tuple[Any, ...]] = field(default_factory=list)


@dataclass
class VerificationResult:
    passed: bool
    reward: float
    diagnostics: ExecutionDiagnostics


def _normalize_cell(value: Any, float_tol: float) -> Any:
    if value is None:
        return ("__NULL__", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, Decimal)):
        fval = float(value)
        decimals = max(0, int(round(-_log10(float_tol)))) if float_tol > 0 else 4
        return ("num", round(fval, decimals))
    if isinstance(value, (datetime, date)):
        return ("dt", value.isoformat())
    return ("str", str(value).strip())


def _log10(x: float) -> float:
    import math

    return math.log10(x)


def _cells_equal(a: tuple[str, Any], b: tuple[str, Any], float_tol: float) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "num":
        return abs(float(a[1]) - float(b[1])) <= float_tol
    return a[1] == b[1]


def _rows_equal(
    row_a: tuple[tuple[str, Any], ...],
    row_b: tuple[tuple[str, Any], ...],
    float_tol: float,
) -> bool:
    if len(row_a) != len(row_b):
        return False
    return all(_cells_equal(ca, cb, float_tol) for ca, cb in zip(row_a, row_b, strict=True))


def _sort_key(row: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, str], ...]:
    return tuple((kind, "" if val is None else str(val)) for kind, val in row)


def compare_result_sets(
    candidate: ExecutionResult,
    reference: ExecutionResult,
    order_sensitive: bool = False,
    float_tol: float = 1e-4,
) -> tuple[bool, str | None]:
    """Compare two ExecutionResults deterministically."""
    if not reference.ok:
        return False, f"REFERENCE_SQL_FAILED: {reference.error_message}"
    if not candidate.ok:
        return False, f"CANDIDATE_EXECUTION_FAILED: {candidate.error_type}"
    if len(candidate.columns) != len(reference.columns):
        return (
            False,
            f"COLUMN_COUNT_MISMATCH: expected {len(reference.columns)}, "
            f"got {len(candidate.columns)}",
        )
    if candidate.row_count != reference.row_count:
        return (
            False,
            f"ROW_COUNT_MISMATCH: expected {reference.row_count}, got {candidate.row_count}",
        )

    cand_norm = [tuple(_normalize_cell(c, float_tol) for c in row) for row in candidate.rows]
    ref_norm = [tuple(_normalize_cell(c, float_tol) for c in row) for row in reference.rows]

    if not order_sensitive:
        cand_norm.sort(key=_sort_key)
        ref_norm.sort(key=_sort_key)

    for idx, (crow, rrow) in enumerate(zip(cand_norm, ref_norm, strict=True)):
        if not _rows_equal(crow, rrow, float_tol):
            reason = "ORDER_OR_VALUE_MISMATCH" if order_sensitive else "VALUE_MISMATCH"
            return False, f"{reason} at row {idx}"

    return True, None


class SQLVerifier:
    """Deterministic Execution-Oracle SQL Verifier."""

    def __init__(self, oracle: OracleSandbox) -> None:
        self.oracle = oracle
        self._ref_cache: dict[str, ExecutionResult] = {}

    def verify(
        self,
        candidate_sql: str,
        reference_sql: str,
        order_sensitive: bool = False,
        float_tol: float | None = None,
    ) -> VerificationResult:
        tol = float_tol if float_tol is not None else self.oracle.config.float_tolerance

        if reference_sql in self._ref_cache:
            ref_res = self._ref_cache[reference_sql]
        else:
            ref_res = self.oracle.execute_readonly(reference_sql)
            if ref_res.ok:
                self._ref_cache[reference_sql] = ref_res

        cand_res = self.oracle.execute_readonly(candidate_sql)
        passed, mismatch = compare_result_sets(
            candidate=cand_res,
            reference=ref_res,
            order_sensitive=order_sensitive,
            float_tol=tol,
        )

        diag = ExecutionDiagnostics(
            candidate_ok=cand_res.ok,
            reference_ok=ref_res.ok,
            candidate_row_count=cand_res.row_count,
            reference_row_count=ref_res.row_count,
            candidate_col_count=len(cand_res.columns),
            reference_col_count=len(ref_res.columns),
            error_type=cand_res.error_type,
            error_message=cand_res.error_message,
            latency_ms=cand_res.latency_ms,
            mismatch_reason=mismatch,
            candidate_preview=cand_res.rows[:5],
        )
        return VerificationResult(passed=passed, reward=1.0 if passed else 0.0, diagnostics=diag)
