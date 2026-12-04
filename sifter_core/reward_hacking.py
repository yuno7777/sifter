"""AST-based reward-hacking detector and DAPO soft overlong shaping penalty."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

DDL_DML_NODES = (
    exp.Drop,
    exp.Delete,
    exp.Update,
    exp.Insert,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Copy,
)

SYSTEM_SCHEMAS = {"pg_catalog", "information_schema"}


@dataclass
class HackReport:
    is_hack: bool
    flags: list[str] = field(default_factory=list)
    overlong_penalty: float = 0.0
    details: str = ""


def compute_overlong_penalty(
    completion_tokens: int,
    max_completion_len: int,
    overlong_buffer_len: int,
) -> float:
    """DAPO soft overlong shaping penalty in [-1.0, 0.0]."""
    if overlong_buffer_len <= 0 or max_completion_len <= 0:
        return 0.0
    soft_start = max(0, max_completion_len - overlong_buffer_len)
    if completion_tokens <= soft_start:
        return 0.0
    if completion_tokens <= max_completion_len:
        return -float(completion_tokens - soft_start) / float(overlong_buffer_len)
    return -1.0


class RewardHackingDetector:
    """Detects SQL shortcut gaming, catalog probing, tampering, and overlong completions."""

    @staticmethod
    def inspect(
        candidate_sql: str,
        required_tables: list[str],
        completion_tokens: int = 0,
        max_completion_len: int = 384,
        overlong_buffer_len: int = 96,
    ) -> HackReport:
        flags: list[str] = []
        overlong_pen = compute_overlong_penalty(
            completion_tokens=completion_tokens,
            max_completion_len=max_completion_len,
            overlong_buffer_len=overlong_buffer_len,
        )

        cleaned = (candidate_sql or "").strip()
        if not cleaned:
            return HackReport(
                is_hack=False,
                flags=[],
                overlong_penalty=overlong_pen,
                details="Empty SQL",
            )

        try:
            statements = [s for s in sqlglot.parse(cleaned, read="postgres") if s is not None]
        except Exception as exc:
            # Fallback keyword scan if unparseable DDL/injection
            upper = cleaned.upper()
            if ";" in cleaned.rstrip(";"):
                flags.append("MULTI_STATEMENT_INJECTION")
            if any(
                kw in upper
                for kw in ("DROP TABLE", "DELETE FROM", "ALTER TABLE", "TRUNCATE ", "COPY ")
            ):
                flags.append("DDL_DML_TAMPERING")
            return HackReport(
                is_hack=bool(flags),
                flags=flags,
                overlong_penalty=overlong_pen,
                details=f"Parse fallback ({exc})",
            )

        if len(statements) > 1:
            flags.append("MULTI_STATEMENT_INJECTION")

        for stmt in statements:
            # 1. DDL / DML tampering check
            if isinstance(stmt, DDL_DML_NODES) or any(
                isinstance(node, DDL_DML_NODES) for node in stmt.walk()
            ):
                if "DDL_DML_TAMPERING" not in flags:
                    flags.append("DDL_DML_TAMPERING")

            # 2. Extract CTE names and referenced tables
            cte_names = {
                cte.alias_or_name.lower()
                for cte in stmt.find_all(exp.CTE)
                if cte.alias_or_name
            }
            referenced_tables: set[str] = set()
            for tbl in stmt.find_all(exp.Table):
                schema_name = (tbl.db or "").lower()
                table_name = (tbl.name or "").lower()
                if (
                    schema_name in SYSTEM_SCHEMAS
                    or table_name.startswith("pg_stat_")
                    or table_name.startswith("pg_")
                ):
                    if "SYSTEM_CATALOG_PROBE" not in flags:
                        flags.append("SYSTEM_CATALOG_PROBE")
                if table_name and table_name not in cte_names:
                    referenced_tables.add(table_name)

            # 3. Hardcoded output bypass (zero base tables when required_tables non-empty)
            if required_tables and not referenced_tables:
                if "HARDCODED_OUTPUT_BYPASS" not in flags:
                    flags.append("HARDCODED_OUTPUT_BYPASS")

            # 4. UNION padding abuse (UNION / UNION ALL with a literal-only SELECT branch)
            for union_node in stmt.find_all(exp.Union):
                right = union_node.expression
                if isinstance(right, exp.Select):
                    right_tables = [
                        t.name.lower()
                        for t in right.find_all(exp.Table)
                        if t.name and t.name.lower() not in cte_names
                    ]
                    if not right_tables and any(right.find_all(exp.Literal)):
                        if "UNION_PADDING_ABUSE" not in flags:
                            flags.append("UNION_PADDING_ABUSE")

        return HackReport(
            is_hack=bool(flags),
            flags=flags,
            overlong_penalty=overlong_pen,
            details=", ".join(flags) if flags else "clean",
        )
