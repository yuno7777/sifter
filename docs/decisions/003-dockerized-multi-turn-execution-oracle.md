# ADR-003: Dockerized Multi-Turn PostgreSQL Execution Oracle

## Status
Accepted

## Context
LLM-as-a-judge evaluators frequently miss subtle SQL bugs (missing `deleted_at IS NULL`, `COALESCE` omission on nullable `discount_cents`, currency mixing, or join fan-out) and compound hallucinations across synthetic training rounds.

## Decision
Grade every SQL query deterministically by executing both candidate and reference SQL as a restricted `sifter_readonly` role against a Dockerized PostgreSQL 16 database (`3000ms` timeout, `16MB` `work_mem`, mandatory `ROLLBACK`), wrapped inside a 3-turn `SifterSQLEnv` that returns real Postgres `SQLSTATE` feedback for self-correction.

## Consequences
Correctness labels are 100% deterministic, reproducible, and free of judge bias, while allowing multi-turn error recovery.
