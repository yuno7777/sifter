# Sifter Testing Strategy

## Test Pyramid
1. **Execution Oracle & Sandbox Isolation (`tests/test_sandbox.py`)**:
   - Verifies all 8 PostgreSQL tables boot healthy and seeded.
   - Confirms `sifter_readonly` blocks `DROP`, `DELETE`, `UPDATE`, and `INSERT` (`READONLY_VIOLATION`).
   - Confirms `statement_timeout` terminates `SELECT pg_sleep(5)` (`STATEMENT_TIMEOUT`).
   - Verifies 3-turn self-correction (`inspect_schema` -> bad SQL stderr -> corrected `<final_sql>` -> `passed=True`) and `MAX_TURNS_EXCEEDED`.
   - Verifies exact result-set comparison, float tolerance (`1e-4`), row-count mismatches, and order-sensitive checks.
2. **Curriculum Grounding, Zero-Leakage & Crucible Ingest (`tests/test_curriculum.py`)**:
   - Proves AST `template_fingerprint` ignores SQL literal changes.
   - Proves `assert_zero_leakage` raises on any template or prompt overlap into `held_out`.
   - Verifies all 80 grounded tasks execute against live Postgres and tests Crucible ingestion rejecting broken queries.
3. **Reward-Hacking Guard & TRL Rewards (`tests/test_reward_hacking.py`)**:
   - Parametrized 100% catch-rate test across all 5 AST hack categories (`HARDCODED_OUTPUT_BYPASS`, `DDL_DML_TAMPERING`, `MULTI_STATEMENT_INJECTION`, `SYSTEM_CATALOG_PROBE`, `UNION_PADDING_ABUSE`).
   - Verifies DAPO soft overlong shaping math and TRL reward callbacks.
4. **Dynamic Sampling & Rejection Funnel (`tests/test_dynamic_sampling.py`)**:
   - Verifies `0/G` and `G/G` drop-rate math, hack exclusion, and canonical AST deduplication.
5. **Offline End-to-End CI Smoke Test (`tests/test_smoke_pipeline.py` & `sifter smoke-test --offline`)**:
   - Runs in GitHub Actions without Docker, GPUs, or API keys in under 15 seconds.
