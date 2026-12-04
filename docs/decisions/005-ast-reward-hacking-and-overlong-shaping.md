# ADR-005: AST Reward-Hacking Guard & DAPO Soft Overlong Shaping

## Status
Accepted

## Context
Under RL optimization, small models quickly exploit verification shortcuts — hardcoding scalar constants (`SELECT 42`), querying `pg_catalog`, appending `UNION ALL` literal rows, or padding completions with verbose reasoning up to the context limit.

## Decision
Parse every final SQL query via `sqlglot` (`sifter_core/reward_hacking.py`) to enforce a `-1.5` penalty (overriding `+1.0` pass reward) whenever any of 5 AST hack rules fires, paired with DAPO's smooth linear overlong buffer penalty `[-1.0, 0.0]`.

## Consequences
Achieved 100% catch rate across the synthetic SQL cheat test suite and visibly compressed DAPO completion length during training without breaking SQL syntax.
