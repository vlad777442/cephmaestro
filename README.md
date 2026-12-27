# CephMaestro

**A safety-gated AI agent for managing Ceph storage clusters in natural language.**

[![Paper: IEEE ICPADS 2026](https://img.shields.io/badge/paper-IEEE%20ICPADS%202026-00629B)](https://ieeexplore.ieee.org/document/11843112)
[![arXiv](https://img.shields.io/badge/arXiv-2611.35236-b31b1b)](https://arxiv.org/abs/2611.35236)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICPADS70961.2026.00179-blue)](https://doi.org/10.1109/ICPADS70961.2026.00179)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

CephMaestro turns requests such as *"why is my cluster slow?"* or *"create a pool with 128 PGs"* into audited Ceph operations. The LLM plans and selects tools. A deterministic action engine decides what is allowed to reach the cluster.

This repository contains the code and evaluation data for our IEEE ICPADS 2026 paper, [*CEPHMAESTRO: A Safety-Gated AI Agent for Natural-Language Ceph Storage Management*](https://ieeexplore.ieee.org/document/11843112) ([free version on arXiv](https://arxiv.org/abs/2611.35236)). If you use it in your research, please [cite it](#citation).

## Features

- **Typed tools instead of shell access.** The model chooses from 112 registered Ceph tools covering OSDs, pools, PGs, CRUSH, monitors, managers, RBD, CephFS and more. It never writes raw shell commands.
- **Two execution paths.** An LLM router sends direct requests to a fast single-tool path and diagnostic work to a bounded ReAct loop.
- **Deterministic safety gates.** Cluster actions are classified by risk, and anything above low risk needs confirmation by default. Dry-run mode, session limits and an audit log are built in.
- **Anomaly detection and runbooks.** Rule-based health scoring, plus five predefined workflows for common problems.
- **Semantic object search.** Find RADOS objects by meaning, with embeddings stored as object xattrs rather than in a separate vector database.
- **Local or hosted models.** Works with SGLang, Ollama and OpenAI.

## Architecture

<p align="center">
  <img src="docs/architecture.png" alt="CephMaestro architecture: an LLM router selects a fast path or a ReAct path; both use the tool registry and pass through the safety gate before reaching Ceph" width="620">
</p>

## Quick start

### Requirements

- A running Ceph cluster and a client keyring
- Linux with Python 3.9 or later
- An LLM served by SGLang or Ollama, or an OpenAI API key

### Install

```bash
sudo apt-get install -y ceph-common python3-rados python3-venv libmagic1

git clone https://github.com/vlad777442/cephmaestro.git
cd cephmaestro
python3 -m venv --system-site-packages venv   # makes the system rados module available
source venv/bin/activate
pip install -r requirements.txt
```

### Configure

Set your pool and model in [`config.yaml`](config.yaml):

```yaml
ceph:
  config_file: /etc/ceph/ceph.conf
  pool_name: your-pool

llm:
  provider: sglang        # sglang, ollama or openai
  model: qwen35-9b
```

Then start a model server:

- **SGLang:** install SGLang in its own environment, then run `scripts/launch_sglang.sh qwen35-9b`. Run the script without arguments to list the supported models.
- **Ollama:** run `ollama pull llama3.1:8b`, then set `provider: ollama` and `model: llama3.1:8b`.

### Run

```bash
./run.sh health
./run.sh chat
```

`run.sh` uses `sudo` with the virtual environment's Python, because Ceph keyrings are usually readable only by root.

## Usage

```bash
# Ask the agent
./run.sh execute "why are my placement groups degraded?"
./run.sh execute "show OSD status"

# Check the cluster
./run.sh health
./run.sh diagnose

# Search objects by meaning
./run.sh index --limit 100
./run.sh search "quarterly sales reports" --top-k 5
./run.sh similar my-object.txt
```

| Command | Description |
|---|---|
| `chat` | Interactive agent session |
| `execute` | Run a single natural-language request |
| `health`, `diagnose` | Cluster health and diagnostic report |
| `ask` | Answer questions from Ceph documentation |
| `index`, `search`, `similar` | Semantic search over RADOS objects |
| `upload`, `watch` | Add objects, or index new ones automatically |
| `stats` | Index and cluster statistics |

Run `./run.sh <command> --help` to see all options.

## Safety model

| Risk | Examples | Default policy |
|---|---|---|
| Low | Health, status, statistics | Runs automatically |
| Medium | Scrub a PG, set a cluster flag | Needs confirmation |
| High | Restart or reweight an OSD, create a pool | Needs confirmation |
| Critical | Delete a pool, purge an OSD | Needs confirmation |

Some parameters raise the risk level. For example, setting a pool's `size` to 1 is treated as critical.

To try the agent without changing the cluster, set `agent.dry_run: true` in `config.yaml`.

> [!WARNING]
> CephMaestro is a research prototype. `--auto-confirm` skips the confirmation gates and lets predefined shortcuts run without LLM reasoning. Do not use it on a production cluster.

## Evaluation

The suite covers routing and workflows, safety, anomaly detection, latency and live fault injection.

```bash
# Quick check
sudo venv/bin/python -m evaluation.runner --react --runs 1

# Full suite, without fault injection
sudo venv/bin/python -m evaluation.runner --all

# ReAct without the predefined shortcuts (ablation)
sudo venv/bin/python -m evaluation.runner --react --disable-shortcuts
```

See [`evaluation/README.md`](evaluation/README.md) for every option, including fault injection, which changes the live cluster. Recorded runs are in [`evaluation_results/`](evaluation_results/).

## Repository layout

```
cli.py               Command-line interface
config.yaml          Cluster, model and agent settings
core/                Agent loop, action engine, tools and Ceph access
services/            Agent wiring, indexing, search and pool watching
evaluation/          Evaluation suite and test cases
evaluation_results/  Recorded evaluation runs
scripts/             Model server and fault-injection scripts
```

## Citation

```bibtex
@inproceedings{esaulov2026cephmaestro,
  author    = {Esaulov, Vladislav and Wan, Lipeng},
  title     = {{CEPHMAESTRO}: A Safety-Gated {AI} Agent for Natural-Language {Ceph} Storage Management},
  booktitle = {2026 IEEE 32nd International Conference on Parallel and Distributed Systems (ICPADS)},
  address   = {Tokyo, Japan},
  year      = {2026},
  pages     = {1394--1401},
  doi       = {10.1109/ICPADS70961.2026.00179}
}
```

## License

Released under the [MIT License](LICENSE).
