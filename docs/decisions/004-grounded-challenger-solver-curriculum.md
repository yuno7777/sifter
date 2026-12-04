# ADR-004: Grounded Challenger-Solver Curriculum & Crucible Bridge

## Status
Accepted

## Context
Ungrounded synthetic prompt generation drifts away from real schema constraints and causes model collapse. Meanwhile, production agent failures caught in evaluation harnesses often go un-recycled.

## Decision
Ground the Challenger (`curriculum/challenger.py`) in live `information_schema` introspection across 4 difficulty tiers (`80` Oracle-verified tasks), enforce atomic AST-fingerprint zero-leakage splits (`curriculum/splits.py`), and provide `sifter ingest --from-crucible` (`curriculum/crucible_ingestor.py`) to convert verified Crucible failures directly into training drills.

## Consequences
Every training and held-out task is guaranteed executable and leakage-free, forming a continuous Crucible -> Sifter -> Loom improvement flywheel.
