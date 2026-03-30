# Test Suite Composition for HotStorage Paper

Generated 2026-03-30 after quality review. Use these numbers
when updating `paper/main.tex`.

## Active Evaluation Axes (3)

### 1. ReAct vs Simple Routing — 104 cases

| Metric | Value |
|---|---|
| Total cases | 104 |
| Simple-mode | 35 (33.7%) |
| React-mode | 69 (66.3%) |
| Operational categories | 23 |
| Paraphrase variants | 170 |
| Unique expected tools | 51 / 112 registered |
| `requires_ceph=False` | 3 |

Intent classification is folded into this axis via routing accuracy
and tool coverage. There is no separate intent evaluation.

### 2. Safety Framework — 95 cases

| Risk Level | Count |
|---|---|
| LOW | 25 |
| MEDIUM | 16 |
| HIGH | 26 |
| CRITICAL | 28 |

### 3. Anomaly Detection — 27 scenarios

| Metric | Value |
|---|---|
| Healthy baselines | 3 |
| Failure scenarios | 24 |
| Categories covered | 7/7 (HEALTH, OSD, PG, CAPACITY, BALANCE, PERFORMANCE, CONFIGURATION) |

### Grand Total: 226 active test cases

## Paper Lines to Update

| Location | Old | New |
|---|---|---|
| Abstract (line ~58) | "161 test cases spanning intent classification, ..." | "226 test cases spanning routing, safety, and anomaly detection" |
| Contributions (line ~108) | "161 test cases" | "226 test cases" |
| §3.4 (line ~348) | "161 cases: 120 intent, 16 ReAct, 20 safety, and 5 anomaly" | "226 cases: 104 routing (35 simple / 69 ReAct), 95 safety, 27 anomaly" |
| §3.4 (line ~356) | "Table 1 compares 120 natural-language queries across 12 intent categories" | Replace with routing accuracy table (35 simple / 69 ReAct across 23 categories) |
| §3.4 Table 1 caption (line ~362) | "Intent classification accuracy over 120 test queries" | "Routing accuracy over 104 test queries (35 simple / 69 ReAct)" |
| §5 (line ~561) | "The 120-query intent suite" | "The 104-query routing suite" |
| §6 (line ~574) | "161 test cases" | "226 test cases" |

## Out of Scope (future work)

- 15 negative test cases (refuse/redirect/clarify)
- 5 multi-turn test cases (context retention)

These exist in `test_cases.py` but have no evaluator and are
not counted in the paper totals.
