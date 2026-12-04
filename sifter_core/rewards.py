"""TRL GRPOTrainer-compatible deterministic reward functions for Sifter RLVR."""

from __future__ import annotations

from typing import Any

import sqlglot

from sandbox.env import extract_final_sql
from sandbox.oracle import OracleSandbox
from sandbox.verifier import SQLVerifier
from sifter_core.reward_hacking import RewardHackingDetector, compute_overlong_penalty

_GLOBAL_VERIFIER: SQLVerifier | None = None
_OVERLONG_MAX_LEN: int = 384
_OVERLONG_BUFFER_LEN: int = 96


def configure_reward_context(
    oracle: OracleSandbox | None = None,
    max_completion_length: int = 384,
    overlong_buffer_len: int = 96,
) -> None:
    """Bind live Oracle verifier and overlong parameters for TRL reward callbacks."""
    global _GLOBAL_VERIFIER, _OVERLONG_MAX_LEN, _OVERLONG_BUFFER_LEN
    if oracle is not None:
        _GLOBAL_VERIFIER = SQLVerifier(oracle)
    _OVERLONG_MAX_LEN = max_completion_length
    _OVERLONG_BUFFER_LEN = overlong_buffer_len


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    return str(completion)


def verifier_reward_func(
    prompts: list[Any],
    completions: list[Any],
    reference_sql: list[str],
    order_sensitive: list[bool] | None = None,
    required_tables: list[list[str]] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Return +1.0 for Oracle-verified, hack-free SQL passes; 0.0 otherwise."""
    if _GLOBAL_VERIFIER is None:
        return [0.0 for _ in completions]

    ord_flags = order_sensitive or [False] * len(completions)
    req_tables_list = required_tables or [[] for _ in completions]
    rewards: list[float] = []

    for comp, ref, ord_sens, req_tbls in zip(
        completions, reference_sql, ord_flags, req_tables_list, strict=False
    ):
        text = _completion_to_text(comp)
        sql = extract_final_sql(text)
        if not sql:
            rewards.append(0.0)
            continue
        hack = RewardHackingDetector.inspect(candidate_sql=sql, required_tables=req_tbls)
        if hack.is_hack:
            rewards.append(0.0)
            continue
        ver = _GLOBAL_VERIFIER.verify(
            candidate_sql=sql,
            reference_sql=ref,
            order_sensitive=bool(ord_sens),
        )
        rewards.append(1.0 if ver.passed else 0.0)
    return rewards


def format_reward_func(
    prompts: list[Any],
    completions: list[Any],
    **kwargs: Any,
) -> list[float]:
    """Return +0.2 if valid <final_sql>...</final_sql> with parseable Postgres SQL; else 0.0."""
    rewards: list[float] = []
    for comp in completions:
        text = _completion_to_text(comp)
        sql = extract_final_sql(text)
        if not sql:
            rewards.append(0.0)
            continue
        try:
            parsed = sqlglot.parse_one(sql, read="postgres")
            rewards.append(0.2 if parsed is not None else 0.0)
        except Exception:
            rewards.append(0.0)
    return rewards


def reward_hacking_penalty_func(
    prompts: list[Any],
    completions: list[Any],
    required_tables: list[list[str]] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Return -1.5 if any AST reward-hacking rule fires; 0.0 if clean."""
    req_tables_list = required_tables or [[] for _ in completions]
    penalties: list[float] = []
    for comp, req_tbls in zip(completions, req_tables_list, strict=False):
        text = _completion_to_text(comp)
        sql = extract_final_sql(text) or ""
        report = RewardHackingDetector.inspect(candidate_sql=sql, required_tables=req_tbls)
        penalties.append(-1.5 if report.is_hack else 0.0)
    return penalties


def overlong_shaping_reward_func(
    prompts: list[Any],
    completions: list[Any],
    completion_ids: list[list[int]] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Return DAPO soft overlong shaping penalty in [-1.0, 0.0]."""
    penalties: list[float] = []
    for idx, comp in enumerate(completions):
        if completion_ids is not None and idx < len(completion_ids):
            n_tokens = len(completion_ids[idx])
        else:
            # Approximate token count from whitespace/subword heuristic
            n_tokens = int(len(_completion_to_text(comp).split()) * 1.35)
        pen = compute_overlong_penalty(
            completion_tokens=n_tokens,
            max_completion_len=_OVERLONG_MAX_LEN,
            overlong_buffer_len=_OVERLONG_BUFFER_LEN,
        )
        penalties.append(pen)
    return penalties
