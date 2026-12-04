"""Curriculum task schemas and sqlglot AST fingerprinting helpers."""

from __future__ import annotations

import hashlib
from typing import Literal

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

TierName = Literal[
    "tier_1_basic_nulls",
    "tier_2_joins_soft_delete",
    "tier_3_ctes_windows",
    "tier_4_adversarial_edge_cases",
    "crucible_ingested",
]

TaskSource = Literal["challenger_grounded", "crucible_failure_trace"]
SplitName = Literal["train", "val", "held_out"]


class TaskSpec(BaseModel):
    task_id: str
    tier: TierName
    source: TaskSource = "challenger_grounded"
    prompt: str
    reference_sql: str
    required_tables: list[str] = Field(default_factory=list)
    order_sensitive: bool = False
    template_fingerprint: str = ""
    split: SplitName = "train"


def extract_required_tables(sql: str) -> list[str]:
    """Extract sorted unique base table names referenced by a PostgreSQL query."""
    try:
        parsed = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return []

    cte_names = {
        cte.alias_or_name.lower()
        for cte in parsed.find_all(exp.CTE)
        if cte.alias_or_name
    }
    tables: set[str] = set()
    for tbl in parsed.find_all(exp.Table):
        name = tbl.name.lower()
        if name and name not in cte_names:
            tables.add(name)
    return sorted(tables)


def compute_template_fingerprint(sql: str) -> str:
    """Compute canonical normalized AST hash by replacing literals with placeholders."""
    try:
        parsed = sqlglot.parse_one(sql, read="postgres")

        def _normalize(node: exp.Expression) -> exp.Expression:
            if isinstance(node, exp.Literal):
                return exp.Placeholder()
            return node

        normalized = parsed.transform(_normalize)
        canonical = normalized.sql(dialect="postgres")
    except Exception:
        canonical = " ".join(sql.lower().split())

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
