# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CephSem — research prototype (HotStorage 2026 target) of an autonomous LLM agent that manages Ceph/RADOS clusters via natural language. Combines a ReAct reasoning loop with semantic search over RADOS objects (embeddings stored as object xattrs).

## Running commands

Ceph keyring access requires root, but the dependencies live in the project venv. **Never run `sudo python3`** (that uses system Python, not the venv). The two correct invocations:

```bash
./run.sh <subcommand>                          # convenience wrapper (sources venv, sudo's venv python)
sudo venv/bin/python cli.py <subcommand>       # manual equivalent
sudo venv/bin/python -m evaluation.runner ...  # for the evaluation suite
```

`run.sh` activates `venv/` and runs `sudo venv/bin/python cli.py "$@"`. The `rados` Python module is a system package (not pip-installable) and is symlinked into the venv during setup; see `setup_llm.sh` and the README install steps if it ever needs to be re-linked.

## Common subcommands (cli.py)

- `index [--prefix P] [--limit N] [--force]` — scan pool, embed, write metadata
- `search "<query>" [--top-k N] [--min-score S] [--content]` — semantic search
- `similar <object_name>` — nearest neighbors of an existing object
- `chat` — interactive ReAct agent session
- `execute "<prompt>" [--auto-confirm]` — one-shot agent invocation
- `health` / `diagnose` — cluster health + anomaly report
- `stats` / `watch` / `upload` / `ask` — utility commands
- `evaluate` / `benchmark` — legacy in-CLI benchmarks (the canonical eval entry point is `evaluation.runner`)

## Evaluation suite

Located in `evaluation/`. Entry point is `evaluation.runner`:

```bash
sudo venv/bin/python -m evaluation.runner --all                    # full suite, default 5 runs
sudo venv/bin/python -m evaluation.runner --intent --runs 1        # smoke test
sudo venv/bin/python -m evaluation.runner --react                  # ReAct vs Simple
sudo venv/bin/python -m evaluation.runner --safety --anomaly
sudo venv/bin/python -m evaluation.runner --latency --iterations 3
sudo venv/bin/python -m evaluation.runner --all --no-ceph          # skip Ceph-dependent tests
sudo venv/bin/python -m evaluation.runner --latency --no-cli       # skip CLI baseline
```

Outputs land in `evaluation_results/run_<timestamp>/` (use `--flat-output` to bypass the timestamped subdir): `eval_*.json`, `tables_*.tex` (ACM/EuroSys-formatted), `summary_*.txt`, `fig_*.pdf`. Test cases live in `evaluation/test_cases.py` and `evaluation/test_cases/react_cases.py`.

To benchmark across LLMs, `run_all_models_eval.sh` iterates a hardcoded list of Ollama models, rewriting `config.yaml`'s `llm.model` field in-place via `sed` between runs. Edit the `MODELS` array there to change the sweep.

## LaTeX paper build

```bash
make             # builds paper/main.pdf via two pdflatex passes
make clean
```

## Architecture (big picture)

Three layers, with the **agent layer** sitting on top of the **core/services** layers that originally were a pure semantic-search system. All layers share `config.yaml` and a single `LLMProvider`.

### Agent layer (`core/`)
- `agent_loop.py` — ReAct loop: Thought → Action → Observation cycles. Capped by `MAX_ITERATIONS` (10), `MAX_SESSION_TIME` (120s), and `MAX_STALL_ITERATIONS` (3 consecutive no-tool steps). Mid-loop scratchpad summarization kicks in past `SCRATCHPAD_SUMMARIZE_THRESHOLD` (8) entries.
- `llm_agent.py` — top-level Brain. Routes between ReAct loop and a single-step "Simple Intent" path depending on query complexity.
- `action_engine.py` — every destructive call goes through here: risk classification (LOW→CRITICAL), approval gates (`auto_approve_level` in config), per-session rate limit (`max_actions_per_session`), dry-run support, audit log.
- `planner.py` — LLM-powered task decomposition with dependency tracking.
- `runbooks.py` — pre-baked multi-step remediation procedures (e.g. `recover_down_osd`, `fix_degraded_pgs`, `rebalance_cluster`).
- `anomaly_detector.py` — rule-based monitoring with thresholds from `config.yaml` → `agent.anomaly`.
- `tool_registry.py` — 35+ tool schemas exposed to the LLM for function calling.
- `intent_schema.py` / `metadata_schema.py` — Pydantic schemas for intents and `ObjectMetadata`.

### Core layer (`core/`)
- `cluster_manager.py` — read+write Ceph operations (the surface the agent acts through).
- `rados_client.py` — RADOS object I/O.
- `rados_vector_store.py` — **the vector store**. Embeddings live as RADOS xattrs on the source objects, not in an external DB. (ChromaDB was replaced; see commit `abfe751`. The leftover `chroma_data/` directory is dead.)
- `embedding_generator.py` — sentence-transformers (default `all-MiniLM-L6-v2`, 384 dims) or OpenAI.
- `content_processor.py` — text extraction, chunking, encoding detection.
- `rag_system.py` — retrieval-augmented generation over Ceph documentation.
- `llm_provider.py` — Ollama or OpenAI provider abstraction.

### Services layer (`services/`)
- `agent_service.py` — high-level wiring used by `cli.py chat`/`execute` and by `evaluation.runner.create_agent`. **Mirror this initialization order** in any new entry point.
- `indexer.py`, `searcher.py`, `watcher.py` — pipelines for batch indexing, query, and pool monitoring.

## Config

Single source of truth: `config.yaml`. Notable knobs:
- `ceph.pool_name` — which pool to operate on (currently `testpool`).
- `embedding.model` + `vectordb.embedding_dim` — these must match (e.g. `all-MiniLM-L6-v2` ↔ 384).
- `llm.provider` (`ollama` or `openai`) and `llm.model`. The multi-model eval script edits `llm.model` directly.
- `agent.dry_run`, `agent.auto_approve_level`, `agent.max_actions_per_session` — safety gates enforced by `action_engine.py`.
- `agent.anomaly.*` — thresholds consumed by `anomaly_detector.py`.

## Conventions worth knowing

- **Module path:** evaluation must run as `python -m evaluation.runner` (it inserts the project root onto `sys.path`); plain `python evaluation/runner.py` will break imports.
- **rados import is optional in cli.py** (`HAS_RADOS` flag) so the CLI can be imported in environments without Ceph, but Ceph-touching subcommands will fail fast at runtime.
- **Logs:** `semantic_storage.log` (app), `watcher.log` (watcher daemon), and per-run logs from `run_all_models_eval.sh` named `eval_<model>_runs5.log`.
- The repo contains a `paper/` directory and `paper/tables.tex` — `evaluation.report_generator` writes LaTeX tables intended to be `\input` from there.
