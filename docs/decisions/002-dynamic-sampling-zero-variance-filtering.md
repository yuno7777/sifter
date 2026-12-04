# ADR-002: Dynamic Sampling to Eliminate Zero-Variance RLVR Groups

## Status
Accepted

## Context
In group-relative RLVR (GRPO/DAPO), advantage is normalized within each rollout group: $A_i = (r_i - \bar{r}) / \sigma_r$. When every rollout in a group fails (`0/G`) or succeeds (`G/G`), $\sigma_r = 0$ and the policy gradient vanishes while still consuming GPU memory and generation time.

## Decision
Filter raw rollout groups in `sifter_core/dynamic_sampling.py` before Stage 2 RLVR, keeping only mixed-outcome prompts (`0 < clean_pass_count < G`).

## Consequences
In local collection, Dynamic Sampling dropped `80.00%` of zero-variance groups (`8` all-fail, `0` all-pass), ensuring `frac_reward_zero_std = 0.0` across all Stage 2 DAPO steps.
