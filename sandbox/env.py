"""3-turn interactive SQL environment for multi-turn rollouts and TRL GRPOTrainer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sandbox.oracle import ExecutionResult, OracleSandbox
from sandbox.verifier import SQLVerifier, VerificationResult

FINAL_SQL_RE = re.compile(r"<final_sql>(.*?)</final_sql>", re.DOTALL | re.IGNORECASE)
TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.DOTALL | re.IGNORECASE)
SQL_BLOCK_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a PostgreSQL analytics engineer working against a live enterprise database.\n"
    "You have up to 3 turns to inspect tables, test SQL, and submit your final PostgreSQL query.\n"
    "Reply with ONE of these exact XML formats:\n"
    "- Test a query: <tool>run_sql</tool><sql>SELECT ...</sql>\n"
    "- Inspect a table: <tool>inspect_schema:table_name</tool>\n"
    "- Submit final answer (ends episode): <final_sql>SELECT ...</final_sql>\n"
    "Example final reply: <final_sql>SELECT COUNT(*) FROM customers WHERE deleted_at IS NULL;"
    "</final_sql>\n"
    "Always wrap your final SQL query inside <final_sql>...</final_sql>. "
    "Use COALESCE for NULL columns and filter deleted_at IS NULL when asked for active records."
)


def extract_final_sql(text: str) -> str | None:
    """Extract SQL from ``<final_sql>...</final_sql>`` tag."""
    match = FINAL_SQL_RE.search(text)
    if not match:
        return None
    sql = match.group(1).strip()
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql)
    return sql.strip() or None


def extract_tool_call(text: str) -> tuple[str | None, str | None]:
    """Return ``(tool_name, sql_payload)`` if a ``<tool>`` block is present."""
    match = TOOL_RE.search(text)
    if not match:
        return None, None
    tool_spec = match.group(1).strip()
    sql_match = SQL_BLOCK_RE.search(text)
    sql_payload = sql_match.group(1).strip() if sql_match else None
    return tool_spec, sql_payload


@dataclass
class StepOutcome:
    observation: str
    done: bool
    passed: bool = False
    reward: float = 0.0
    turn: int = 0
    error_type: str | None = None
    final_sql: str | None = None
    verification: VerificationResult | None = None


@dataclass
class EpisodeTranscript:
    task_id: str
    prompt: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = False
    reward: float = 0.0
    final_sql: str | None = None
    error_type: str | None = None
    had_turn1_error: bool = False
    recovered_after_error: bool = False


class SifterSQLEnv:
    """Multi-turn SQL execution environment with deterministic PostgreSQL feedback."""

    def __init__(
        self,
        oracle: OracleSandbox,
        verifier: SQLVerifier | None = None,
        max_turns: int | None = None,
    ) -> None:
        self.oracle = oracle
        self.verifier = verifier or SQLVerifier(oracle)
        self.max_turns = max_turns or oracle.config.max_turns
        self.current_turn = 0
        self.done = False
        self.reference_sql: str = ""
        self.order_sensitive: bool = False
        self.had_turn1_error: bool = False
        self.history: list[dict[str, Any]] = []

    def reset(
        self,
        prompt: str,
        reference_sql: str,
        order_sensitive: bool = False,
    ) -> list[dict[str, str]]:
        """Reset episode state and return initial chat messages."""
        self.current_turn = 0
        self.done = False
        self.reference_sql = reference_sql
        self.order_sensitive = order_sensitive
        self.had_turn1_error = False
        self.history = []
        schema_summary = self.oracle.describe_schema()
        user_msg = f"{schema_summary}\n\nQuestion: {prompt}"
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def _format_exec_preview(self, res: ExecutionResult) -> str:
        if not res.ok:
            state = f" [SQLSTATE {res.sqlstate}]" if res.sqlstate else ""
            return f"SQL ERROR ({res.error_type}{state}): {res.error_message}"
        limit = self.oracle.config.max_rows_preview
        lines = [f"Query succeeded ({res.row_count} rows, {res.latency_ms:.1f} ms)."]
        if res.columns:
            lines.append(" | ".join(res.columns))
            for row in res.rows[:limit]:
                lines.append(" | ".join(str(v) for v in row))
            if res.row_count > limit:
                lines.append(f"... ({res.row_count - limit} more rows truncated)")
        return "\n".join(lines)

    def step(self, assistant_text: str) -> StepOutcome:
        """Process one assistant turn and return observation + terminal status."""
        if self.done:
            return StepOutcome(
                observation="Episode already terminated.",
                done=True,
                turn=self.current_turn,
            )

        self.current_turn += 1
        final_sql = extract_final_sql(assistant_text)

        if final_sql is not None:
            ver = self.verifier.verify(
                candidate_sql=final_sql,
                reference_sql=self.reference_sql,
                order_sensitive=self.order_sensitive,
            )
            self.done = True
            obs = (
                "FINAL_VERIFICATION: PASSED"
                if ver.passed
                else f"FINAL_VERIFICATION: FAILED ({ver.diagnostics.mismatch_reason})"
            )
            self.history.append(
                {
                    "turn": self.current_turn,
                    "action": "final_sql",
                    "sql": final_sql,
                    "observation": obs,
                    "passed": ver.passed,
                }
            )
            return StepOutcome(
                observation=obs,
                done=True,
                passed=ver.passed,
                reward=ver.reward,
                turn=self.current_turn,
                error_type=ver.diagnostics.error_type if not ver.passed else None,
                final_sql=final_sql,
                verification=ver,
            )

        tool_name, sql_payload = extract_tool_call(assistant_text)
        obs: str
        err_type: str | None = None

        if tool_name is None:
            obs = (
                "FORMAT_ERROR: Expected <tool>inspect_schema</tool>, "
                "<tool>run_sql</tool><sql>...</sql>, or <final_sql>...</final_sql>."
            )
            err_type = "FORMAT_ERROR"
            if self.current_turn == 1:
                self.had_turn1_error = True
        elif tool_name.lower() == "inspect_schema":
            obs = self.oracle.describe_schema()
        elif tool_name.lower().startswith("inspect_schema:"):
            table = tool_name.split(":", 1)[1].strip()
            obs = self.oracle.inspect_table(table)
        elif tool_name.lower() == "run_sql":
            if not sql_payload:
                obs = "FORMAT_ERROR: <tool>run_sql</tool> requires a <sql>...</sql> block."
                err_type = "FORMAT_ERROR"
                if self.current_turn == 1:
                    self.had_turn1_error = True
            else:
                res = self.oracle.execute_readonly(sql_payload)
                obs = self._format_exec_preview(res)
                if not res.ok:
                    err_type = res.error_type
                    if self.current_turn == 1:
                        self.had_turn1_error = True
        else:
            obs = f"UNKNOWN_TOOL: '{tool_name}'."
            err_type = "UNKNOWN_TOOL"
            if self.current_turn == 1:
                self.had_turn1_error = True

        self.history.append(
            {
                "turn": self.current_turn,
                "action": tool_name or "invalid",
                "sql": sql_payload,
                "observation": obs,
                "error_type": err_type,
            }
        )

        if self.current_turn >= self.max_turns:
            self.done = True
            return StepOutcome(
                observation=f"{obs}\nMAX_TURNS_EXCEEDED ({self.max_turns}). Episode failed.",
                done=True,
                passed=False,
                reward=0.0,
                turn=self.current_turn,
                error_type="MAX_TURNS_EXCEEDED",
            )

        return StepOutcome(
            observation=obs,
            done=False,
            passed=False,
            reward=0.0,
            turn=self.current_turn,
            error_type=err_type,
        )
