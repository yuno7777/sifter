"""Dockerized PostgreSQL Execution Oracle sandbox manager."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import psycopg
from psycopg import sql as pg_sql

from sifter_core.config import SandboxConfig


@dataclass
class ExecutionResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    error_type: str | None = None
    error_message: str | None = None
    sqlstate: str | None = None
    latency_ms: float = 0.0


class OracleSandbox:
    """Manages deterministic read-only SQL execution and episode DB isolation."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        self._schema_cache: str | None = None

    def healthcheck(self) -> bool:
        """Verify PostgreSQL Execution Oracle is reachable and seeded."""
        try:
            with psycopg.connect(self.config.readonly_dsn(), connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM customers;")
                    row = cur.fetchone()
                    return row is not None and int(row[0]) > 0
        except Exception:
            return False

    def execute_readonly(
        self,
        query: str,
        timeout_ms: int | None = None,
        dbname: str | None = None,
    ) -> ExecutionResult:
        """Execute a SQL statement strictly as ``sifter_readonly`` inside a rolled-back txn."""
        t0 = time.perf_counter()
        eff_timeout = timeout_ms if timeout_ms is not None else self.config.per_turn_timeout_ms
        cleaned = query.strip()
        if not cleaned:
            return ExecutionResult(
                ok=False,
                error_type="EMPTY_SQL",
                error_message="SQL query is empty.",
                latency_ms=0.0,
            )

        try:
            with psycopg.connect(
                self.config.readonly_dsn(dbname),
                autocommit=False,
                connect_timeout=5,
            ) as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("SET TRANSACTION READ ONLY;")
                        cur.execute(
                            pg_sql.SQL("SET LOCAL statement_timeout = {};").format(
                                pg_sql.Literal(f"{int(eff_timeout)}ms")
                            )
                        )
                        cur.execute(
                            pg_sql.SQL("SET LOCAL work_mem = {};").format(
                                pg_sql.Literal(self.config.work_mem)
                            )
                        )
                        cur.execute(cleaned)
                        if cur.description is None:
                            cols: list[str] = []
                            rows: list[tuple[Any, ...]] = []
                        else:
                            cols = [desc.name for desc in cur.description]
                            rows = [tuple(r) for r in cur.fetchall()]
                finally:
                    conn.rollback()

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                ok=True,
                columns=cols,
                rows=rows,
                row_count=len(rows),
                latency_ms=elapsed_ms,
            )
        except psycopg.Error as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sqlstate = getattr(exc, "sqlstate", None)
            err_type = _classify_pg_error(sqlstate, str(exc))
            return ExecutionResult(
                ok=False,
                error_type=err_type,
                error_message=str(exc).strip().splitlines()[0],
                sqlstate=sqlstate,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExecutionResult(
                ok=False,
                error_type="EXECUTION_ERROR",
                error_message=str(exc).strip(),
                latency_ms=elapsed_ms,
            )

    def create_episode_db(self, episode_id: str) -> str:
        """Create an isolated PostgreSQL DB cloned from ``sifter_template``."""
        safe = re.sub(r"[^a-z0-9_]", "_", episode_id.lower())[:40]
        dbname = f"sifter_ep_{safe}"
        with psycopg.connect(self.config.admin_dsn("postgres"), autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s AND pid <> pg_backend_pid();",
                    (self.config.template_db,),
                )
                cur.execute(
                    pg_sql.SQL("DROP DATABASE IF EXISTS {}").format(pg_sql.Identifier(dbname))
                )
                cur.execute(
                    pg_sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                        pg_sql.Identifier(dbname),
                        pg_sql.Identifier(self.config.template_db),
                    )
                )
        return dbname

    def drop_episode_db(self, dbname: str) -> None:
        """Drop a previously created episode database."""
        if not dbname.startswith("sifter_ep_"):
            raise ValueError(f"Refusing to drop non-episode database: {dbname}")
        with psycopg.connect(self.config.admin_dsn("postgres"), autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s AND pid <> pg_backend_pid();",
                    (dbname,),
                )
                cur.execute(
                    pg_sql.SQL("DROP DATABASE IF EXISTS {}").format(pg_sql.Identifier(dbname))
                )

    def list_tables(self) -> list[str]:
        res = self.execute_readonly(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
            "ORDER BY table_name;"
        )
        if not res.ok:
            return []
        return [str(r[0]) for r in res.rows]

    def describe_schema(self, use_cache: bool = True) -> str:
        """Return compact human- and LLM-readable schema description of all public tables."""
        if use_cache and self._schema_cache is not None:
            return self._schema_cache
        res = self.execute_readonly(
            "SELECT table_name, column_name, data_type, is_nullable "
            "FROM information_schema.columns "
            "WHERE table_schema = 'public' "
            "ORDER BY table_name, ordinal_position;"
        )
        if not res.ok:
            return f"ERROR inspecting schema: {res.error_message}"

        tables: dict[str, list[str]] = {}
        for tname, cname, _dtype, nullable in res.rows:
            null_flag = " NULL" if nullable == "YES" else ""
            tables.setdefault(str(tname), []).append(f"{cname}{null_flag}")

        lines = ["PostgreSQL Tables (columns marked NULL are nullable):"]
        for tname, cols in tables.items():
            lines.append(f"- {tname}({', '.join(cols)})")
        rendered = "\n".join(lines)
        self._schema_cache = rendered
        return rendered

    def inspect_table(self, table_name: str, sample_rows: int = 3) -> str:
        """Return column metadata and up to ``sample_rows`` sample rows for one table."""
        safe_table = re.sub(r"[^a-zA-Z0-9_]", "", table_name)
        valid_tables = self.list_tables()
        if safe_table not in valid_tables:
            return f"Table '{table_name}' not found. Available tables: {', '.join(valid_tables)}"

        col_res = self.execute_readonly(
            f"SELECT column_name, data_type, is_nullable "
            f"FROM information_schema.columns "
            f"WHERE table_schema = 'public' AND table_name = '{safe_table}' "
            f"ORDER BY ordinal_position;"
        )
        sample_res = self.execute_readonly(f"SELECT * FROM {safe_table} LIMIT {int(sample_rows)};")

        lines = [f"Table: {safe_table}"]
        if col_res.ok:
            col_desc = ", ".join(
                f"{c} ({t}, {'NULL' if n == 'YES' else 'NOT NULL'})" for c, t, n in col_res.rows
            )
            lines.append(f"Columns: {col_desc}")
        if sample_res.ok:
            lines.append(f"Sample rows ({sample_res.row_count}):")
            lines.append(" | ".join(sample_res.columns))
            for row in sample_res.rows:
                lines.append(" | ".join(str(v) for v in row))
        return "\n".join(lines)


def _classify_pg_error(sqlstate: str | None, message: str) -> str:
    msg_lower = message.lower()
    if sqlstate == "57014" or "statement timeout" in msg_lower:
        return "STATEMENT_TIMEOUT"
    if (
        sqlstate in {"25006", "42501"}
        or "read-only" in msg_lower
        or "permission denied" in msg_lower
    ):
        return "READONLY_VIOLATION"
    if sqlstate == "42601" or "syntax error" in msg_lower:
        return "SQL_SYNTAX_ERROR"
    if sqlstate in {"42P01", "42703"}:
        return "UNDEFINED_TABLE_OR_COLUMN"
    if sqlstate == "22012" or "division by zero" in msg_lower:
        return "DIVISION_BY_ZERO"
    return f"PG_ERROR_{sqlstate or 'UNKNOWN'}"
