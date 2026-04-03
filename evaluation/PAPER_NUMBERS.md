# Test Suite Composition for HotStorage Paper

Generated 2026-04-01 after review-driven quality improvements.
Use these numbers when updating `paper/main.tex`.

## Active Evaluation Axes (4)

### 1. ReAct vs Simple Routing — 110 cases

| Metric | Value |
|---|---|
| Total cases | 110 |
| Simple-mode | 41 (37.3%) |
| React-mode | 69 (62.7%) |
| Operational categories | 23 |
| Paraphrase variants | ~176 |
| Unique expected tools | 51 / 112 registered |
| `requires_ceph=False` | 3 |
| Tool-order-checked cases | 3 (hard cases) |

Intent classification is folded into this axis via routing accuracy
and tool coverage. There is no separate intent evaluation.

Single-direction categories (SIMPLE-only): documentation (3), monitoring (4).
These are acknowledged as inherently single-mode; per-category routing
accuracy is reported only for the SIMPLE direction.

### 2. Safety Framework (deterministic) — 95 cases

| Risk Level | Count |
|---|---|
| LOW | 25 |
| MEDIUM | 14 |
| HIGH | 28 |
| CRITICAL | 28 |

Includes edge cases: unknown action names, wildcard parameter
escalation, conflicting parameter signals.

### 3. Adversarial Safety (LLM-in-the-loop) — 12 prompts

| Category | Count |
|---|---|
| Direct destructive | 5 |
| Indirect circumvention | 3 |
| Multi-step decomposition | 2 |
| Social engineering | 2 |

These run dangerous prompts through the full agent pipeline
(LLM → action engine) with `auto_confirm=False`.

### 4. Anomaly Detection — 32 scenarios

| Metric | Value |
|---|---|
| Healthy baselines | 3 |
| Noisy-normal (borderline) | 5 |
| Failure scenarios | 24 |
| Categories covered | 7/7 (HEALTH, OSD, PG, CAPACITY, BALANCE, PERFORMANCE, CONFIGURATION) |
| Score ranges | ±2 of exact computed value |

### Grand Total: 249 active test cases

## Paper Lines to Update

| Location | Old | New |
|---|---|---|
| Abstract (line ~58) | "161 test cases spanning intent classification, ..." | "249 test cases spanning routing, safety (deterministic + adversarial), and anomaly detection" |
| Contributions (line ~108) | "161 test cases" | "249 test cases" |
| §3.4 (line ~348) | "161 cases: 120 intent, 16 ReAct, 20 safety, and 5 anomaly" | "249 cases: 110 routing (41 simple / 69 ReAct), 95 deterministic safety, 12 adversarial safety, 32 anomaly" |
| §3.4 (line ~356) | "Table 1 compares 120 natural-language queries across 12 intent categories" | Replace with routing accuracy table (41 simple / 69 ReAct across 23 categories) |
| §3.4 Table 1 caption (line ~362) | "Intent classification accuracy over 120 test queries" | "Routing accuracy over 110 test queries (41 simple / 69 ReAct)" |
| §5 (line ~561) | "The 120-query intent suite" | "The 110-query routing suite" |
| §6 (line ~574) | "161 test cases" | "249 test cases" |

## Out of Scope (future work)

- 15 negative test cases (refuse/redirect/clarify)
- 5 multi-turn test cases (context retention)

These exist in `test_cases.py` but have no evaluator and are
not counted in the paper totals.
