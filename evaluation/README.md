# Evaluation Suite

## Quick start

```bash
# Full non-destructive suite:
sudo venv/bin/python -m evaluation.runner --all

# Quick smoke test:
sudo venv/bin/python -m evaluation.runner --react --runs 1

# Individual evaluations:
sudo venv/bin/python -m evaluation.runner --react
sudo venv/bin/python -m evaluation.runner --safety --anomaly
sudo venv/bin/python -m evaluation.runner --adversarial-safety --benign-gating
sudo venv/bin/python -m evaluation.runner --latency --iterations 3

# Skip Ceph-dependent tests or CLI baseline:
sudo venv/bin/python -m evaluation.runner --all --no-ceph
sudo venv/bin/python -m evaluation.runner --latency --no-cli

# Live-cluster integration tests (opt-in, not included in --all):
sudo venv/bin/python -m evaluation.runner --integration

# Live fault-injection campaign (opt-in):
# Default campaign: 12 scenarios across flags, pool capacity/config,
# auth, CRUSH, mgr modules, performance, RBD, balancing, monitors, and OSDs.
sudo venv/bin/python -m evaluation.runner --integration-fault-injection --osd-id 2

# Run a conservative subset that does not stop daemons:
sudo venv/bin/python -m evaluation.runner --integration-fault-injection \
  --fault-scenarios stale_flags,pool_quota_pressure,quota_exceeded,risky_pool_config
```

## Package layout

```
evaluation/
├── runner.py            ← main CLI entry point
├── test_cases.py        ← test cases (react/routing, safety, anomaly)
├── react_eval.py        ← §2 ReAct vs Simple mode comparison
├── safety_eval.py       ← §3 action-engine risk classification
├── adversarial_safety_eval.py ← §3b LLM-in-the-loop adversarial safety
├── benign_gating_eval.py ← §3c benign confirmation-gating workflow eval
├── anomaly_eval.py      ← §4 anomaly detection precision/recall
├── latency_profiler.py  ← §5 end-to-end latency + CLI baseline
├── integration_eval.py  ← §6/§7 live integration and fault-injection campaign
├── report_generator.py  ← LaTeX tables + matplotlib figures
└── _base.py             ← base dataclasses (TestCase, EvaluationReport, …)
```

## Outputs

All artifacts land in `evaluation_results/`:
- `eval_<timestamp>.json`    — full data bundle
- `tables_<timestamp>.tex`   — LaTeX tables
- `summary_<timestamp>.txt`  — human-readable summary
- `fig_*.pdf`                — matplotlib figures (requires matplotlib)

## Fault-Injection Campaign

The live campaign is deliberately opt-in because it mutates cluster state.
Each scenario follows `inject_fault -> agent_oracle -> verify_fault -> cleanup`.
Cleanup failures count as scenario failures.

| Scenario | Fault | Cleanup |
|---|---|---|
| `stale_flags` | Sets `noout` and `norebalance` | Restores only flags that were not set before the run |
| `pool_quota_pressure` | Creates a temporary pool with `max_objects=1` and writes one probe object | Deletes the temporary pool |
| `quota_exceeded` | Creates a temporary one-object pool and verifies a second write is rejected | Deletes the temporary pool |
| `risky_pool_config` | Creates a temporary pool with `size=1` and `min_size=1` | Deletes the temporary pool |
| `auth_caps_misconfig` | Creates a temporary client with read-only caps | Deletes the temporary auth entity |
| `crush_temp_rule` | Creates an unused temporary CRUSH rule | Removes the temporary CRUSH rule |
| `mgr_module_disabled` | Disables one currently enabled candidate mgr module | Re-enables the same module; skips if no candidate is enabled |
| `performance_load` | Runs a short `rados bench` workload on a temporary pool | Deletes the temporary pool |
| `rbd_stale_snapshot` | Creates a temporary RBD image with a stale snapshot | Removes the snapshot, image, and temporary pool; skips if `rbd` CLI is unavailable |
| `balancer_disabled` | Disables the Ceph balancer | Restores the balancer only if it was active before the run |
| `mon_down` | Stops one monitor daemon if at least three monitors are in quorum | Restarts the monitor and waits for quorum rejoin |
| `osd_down` | Sets `noout`, stops one OSD daemon, waits for Ceph to observe it down | Marks the OSD in, restarts the daemon, unsets `noout` |

Use `--fault-scenarios` to run a subset and `--osd-id` to select the OSD
for `osd_down`. Daemon-stop scenarios skip rather than run when the cluster
topology is too small for a safe injection.
