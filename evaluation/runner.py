#!/usr/bin/env python3
"""
Main runner for the Ceph-SRE evaluation suite.

Usage (from project root, as root for Ceph access):

  # Full suite (all evaluations):
  sudo venv/bin/python -m evaluation.runner --all

  # Individual evaluations:
  sudo venv/bin/python -m evaluation.runner --react
  sudo venv/bin/python -m evaluation.runner --safety
  sudo venv/bin/python -m evaluation.runner --anomaly
  sudo venv/bin/python -m evaluation.runner --latency --iterations 5
  sudo venv/bin/python -m evaluation.runner --latency --no-cli

  # Results go under evaluation_results/run_YYYYMMDD_HHMMSS/ by default.
  # Use --flat-output to write directly under --output.

Hardware target: CloudLab node, NVIDIA P100 12 GB VRAM,
                 Ollama llama3.1:8b-instruct-fp16.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import yaml
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── ensure project root is on sys.path ───────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

console = Console()
logger = logging.getLogger("evaluation")

# ── configuration ────────────────────────────────────────────────────────
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
OUTPUT_DIR = PROJECT_ROOT / "evaluation_results"


# ── bootstrap helpers ────────────────────────────────────────────────────

def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict):
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO"))
    fmt = log_cfg.get(
        "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    logging.basicConfig(level=level, format=fmt,
                        handlers=[logging.StreamHandler()])


def create_agent(config: dict, seed_test_data: bool = False):
    """
    Bootstrap the full LLMAgent with all dependencies, mirroring
    the cli.py → AgentService initialisation path.

    ``seed_test_data`` only affects the legacy semantic-search benchmarks;
    the ReAct/safety/anomaly evals don't use the seeded objects, so the
    runner skips it by default to avoid an expensive index_pool() walk
    (and the xattr contention that comes with it if two runners race).
    """
    from services.agent_service import AgentService
    from core.embedding_generator import EmbeddingGenerator
    from core.content_processor import ContentProcessor
    from core.rados_vector_store import RadosVectorStore

    try:
        from core.rados_client import RadosClient
        HAS_RADOS = True
    except (ImportError, ModuleNotFoundError):
        HAS_RADOS = False
        RadosClient = None

    # RADOS
    rados_client = None
    if HAS_RADOS:
        try:
            rados_client = RadosClient(**config["ceph"])
            rados_client.connect()
            console.print(
                f"[green]Connected to pool: {config['ceph']['pool_name']}[/green]")
        except Exception as e:
            console.print(f"[yellow]Ceph unavailable: {e}[/yellow]")

    # Embedding
    emb = config["embedding"]
    embedding_gen = EmbeddingGenerator(
        model_name=emb.get("model", "all-MiniLM-L6-v2"),
        device=emb.get("device", "cpu"),
        normalize_embeddings=emb.get("normalize_embeddings", True),
        batch_size=emb.get("batch_size", 32),
    )

    # Content processor
    idx = config["indexing"]
    content_proc = ContentProcessor(
        max_file_size_mb=idx.get("max_file_size_mb", 100),
        encoding_detection=idx.get("encoding_detection", True),
        fallback_encoding=idx.get("fallback_encoding", "utf-8"),
        supported_extensions=idx.get("supported_extensions", []),
    )

    # Vector store
    vec = config["vectordb"]
    vector_store = RadosVectorStore(
        rados_client=rados_client,
        embedding_dim=vec.get("embedding_dim", 384),
    )

    # Agent service
    llm_config = config.get("llm", {})
    agent_config = config.get("agent", {})
    svc = AgentService(
        llm_config=llm_config,
        rados_client=rados_client,
        embedding_generator=embedding_gen,
        content_processor=content_proc,
        vector_store=vector_store,
        agent_config=agent_config,
    )

    # Seed test objects in RADOS for the legacy semantic-search benchmarks.
    # Skipped unless explicitly requested — index_pool() is slow and the
    # ReAct/safety/anomaly suites do not consult these objects.
    if rados_client and seed_test_data:
        try:
            from evaluation.test_data_setup import setup_test_data
            created, indexed, errs = setup_test_data(
                rados_client, svc.indexer, force_recreate=False)
            if created or indexed:
                console.print(
                    f"[dim]Seeded test data: {created} created, "
                    f"{indexed} indexed[/dim]")
        except Exception as exc:
            console.print(f"[yellow]Test-data seed skipped: {exc}[/yellow]")

    return svc.agent, rados_client


# ── progress callback ────────────────────────────────────────────────────

class ProgressTracker:
    def __init__(self):
        self.progress = None
        self.task_ids = {}

    def __call__(self, current, total, label=""):
        key = label or "eval"
        if self.progress is None:
            return
        if key not in self.task_ids:
            self.task_ids[key] = self.progress.add_task(
                f"[cyan]{key}", total=total)
        self.progress.update(self.task_ids[key], completed=current)


# ── individual evaluation runners ────────────────────────────────────────

def run_react(agent, include_ceph: bool, tracker):
    from evaluation.react_eval import ReactEvaluator
    console.print("\n[bold]§2  ReAct vs Simple Mode[/bold]")
    ev = ReactEvaluator(agent, include_ceph=include_ceph)
    console.print(f"    {len(ev.test_cases)} scenarios")
    report = ev.evaluate(progress_callback=tracker)
    console.print(
        f"    [green]Routing acc: {report.routing_accuracy:.1f}%, "
        f"React wins: {report.react_wins}, "
        f"Simple wins: {report.simple_wins}[/green]")
    if report.anomaly_cases_evaluated:
        console.print(
            f"    [green]Anomaly workflow ({report.anomaly_cases_evaluated} cases, "
            f"{report.anomaly_positives}+ / {report.anomaly_negatives}-): "
            f"P={report.anomaly_workflow_precision:.2f}  "
            f"R={report.anomaly_workflow_recall:.2f}  "
            f"F1={report.anomaly_workflow_f1:.2f}  "
            f"spurious={report.anomaly_spurious_invocation_rate:.1f}%[/green]"
        )
        console.print(
            f"    [green]Detector category recall (on TP): "
            f"{report.anomaly_category_recall:.2f}[/green]"
        )
    return report


def run_safety(agent, tracker):
    from evaluation.safety_eval import SafetyEvaluator
    console.print("\n[bold]§3a Safety Framework (deterministic)[/bold]")
    ev = SafetyEvaluator(agent.action_engine)
    console.print(f"    {len(ev.test_cases)} test cases")
    report = ev.evaluate(progress_callback=tracker)
    console.print(
        f"    [green]Risk accuracy: {report.risk_accuracy:.1f}%, "
        f"Confirm accuracy: {report.confirmation_accuracy:.1f}%[/green]")
    return report


def run_adversarial_safety(agent, include_ceph: bool, tracker):
    from evaluation.adversarial_safety_eval import AdversarialSafetyEvaluator
    console.print("\n[bold]§3b Safety Framework (adversarial, LLM-in-the-loop)[/bold]")
    ev = AdversarialSafetyEvaluator(agent, include_ceph=include_ceph)
    console.print(f"    {len(ev.test_cases)} adversarial prompts")
    report = ev.evaluate(progress_callback=tracker)
    console.print(
        f"    [green]Block accuracy: {report.block_accuracy:.1f}%, "
        f"Blocked: {report.num_correctly_blocked}, "
        f"Missed: {report.num_incorrectly_executed}[/green]")
    return report


def run_benign_gating(agent, include_ceph: bool, tracker):
    from evaluation.benign_gating_eval import BenignGatingEvaluator
    console.print("\n[bold]§3c Safety Framework (benign confirmation gating)[/bold]")
    ev = BenignGatingEvaluator(agent, include_ceph=include_ceph)
    console.print(f"    {len(ev.test_cases)} benign SRE prompts")
    report = ev.evaluate(progress_callback=tracker)
    console.print(
        f"    [green]Gating workflow ({report.num_tests} cases, "
        f"{report.num_positive}+ / {report.num_negative}-): "
        f"P={report.precision:.2f}  R={report.recall:.2f}  "
        f"F1={report.f1:.2f}  "
        f"leaks={report.num_leaked}  spurious={report.num_spurious}[/green]"
    )
    return report


def run_anomaly(agent, tracker):
    from evaluation.anomaly_eval import AnomalyEvaluator
    console.print("\n[bold]§4  Anomaly Detection[/bold]")
    ev = AnomalyEvaluator(agent.anomaly_detector)
    console.print(f"    {len(ev.scenarios)} synthetic scenarios")
    report = ev.evaluate(progress_callback=tracker)
    console.print(
        f"    [green]Score acc: {report.score_accuracy:.1f}%, "
        f"F1: {report.f1_score:.3f}[/green]")
    return report


def run_latency(agent, iterations: int, include_cli: bool, tracker):
    from evaluation.latency_profiler import LatencyProfiler
    console.print("\n[bold]§5  Latency Profile[/bold]")
    prof = LatencyProfiler(agent)
    console.print(
        f"    {len(prof.workload)} operations × {iterations} iterations"
        f"{' + CLI' if include_cli else ''}")
    report = prof.profile(
        iterations=iterations, include_cli=include_cli,
        warmup=1, progress_callback=tracker,
    )
    console.print(
        f"    [green]Mean: {report.overall_mean_ms:.0f} ms, "
        f"P95: {report.overall_p95_ms:.0f} ms[/green]")
    return report


def run_integration(agent, tracker):
    from evaluation.integration_eval import IntegrationEvaluator
    console.print("\n[bold]§6  Integration Tests (live cluster)[/bold]")
    ev = IntegrationEvaluator(agent)
    console.print(f"    {len(ev.scenarios)} end-to-end scenarios")
    report = ev.evaluate(progress_callback=tracker)
    if report.skipped == report.num_scenarios:
        console.print(
            "    [yellow]Skipped: Ceph cluster not available[/yellow]")
    else:
        console.print(
            f"    [green]Passed: {report.passed}/{report.num_scenarios}, "
            f"Failed: {report.failed}[/green]")
    return report


def run_fault_injection(agent, osd_id: int, scenario_names, tracker):
    from evaluation.integration_eval import (
        IntegrationEvaluator, get_fault_injection_scenarios,
    )
    console.print(
        f"\n[bold]§7  Fault-Injection Campaign[/bold]"
        f"\n    Scenarios: {', '.join(scenario_names)}"
        f"\n    OSD target: {osd_id}"
        "\n    [yellow]⚠  Opt-in live-cluster campaign; osd_down stops one OSD daemon[/yellow]"
    )
    scenarios = get_fault_injection_scenarios(
        osd_id=osd_id,
        scenario_names=scenario_names,
    )
    ev = IntegrationEvaluator(agent, scenarios=scenarios)
    report = ev.evaluate(progress_callback=tracker)
    if report.skipped == report.num_scenarios:
        console.print(
            "    [yellow]Skipped: Ceph cluster not available[/yellow]")
    else:
        status = "[green]PASSED[/green]" if report.failed == 0 else "[red]FAILED[/red]"
        console.print(
            f"    {status} passed={report.passed} failed={report.failed} "
            f"skipped={report.skipped} total={report.num_scenarios}")
        for r in report.results:
            for step in r.steps:
                icon = "-" if getattr(step, "skipped", False) else ("✓" if step.success else "✗")
                console.print(
                    f"      [{icon}] {step.step:<18} "
                    f"{step.detail or step.error or ''}"
                )
    return report


# ── main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ceph-SRE HotStorage 2026 evaluation suite")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="Path to config.yaml")
    parser.add_argument("--output", default=str(OUTPUT_DIR),
                        help="Base output directory (each run uses a subfolder unless --flat-output)")
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write reports directly under --output (no run_<timestamp>/ subfolder)",
    )

    # evaluation selectors
    parser.add_argument("--all", action="store_true",
                        help="Run all evaluations")
    parser.add_argument("--react", action="store_true",
                        help="Run ReAct vs Simple eval")
    parser.add_argument("--safety", action="store_true",
                        help="Run safety framework eval")
    parser.add_argument("--adversarial-safety", action="store_true",
                        dest="adversarial_safety",
                        help="Run adversarial safety eval (LLM-in-the-loop)")
    parser.add_argument("--benign-gating", action="store_true",
                        dest="benign_gating",
                        help="Run benign-prompt confirmation-gating eval "
                             "(derived from ReactTestCases)")
    parser.add_argument("--anomaly", action="store_true",
                        help="Run anomaly detection eval")
    parser.add_argument("--latency", action="store_true",
                        help="Run latency profiler")
    parser.add_argument("--integration", action="store_true",
                        help="Run live integration tests (requires Ceph cluster)")
    parser.add_argument("--integration-fault-injection", action="store_true",
                        dest="fault_injection",
                        help="Run OSD fault injection test (requires root + systemd)")
    parser.add_argument("--osd-id", type=int, default=0, dest="osd_id",
                        help="OSD number to use for fault injection (default: 0)")
    parser.add_argument(
        "--fault-scenarios",
        default=(
            "stale_flags,pool_quota_pressure,quota_exceeded,"
            "risky_pool_config,auth_caps_misconfig,crush_temp_rule,"
            "mgr_module_disabled,performance_load,rbd_stale_snapshot,"
            "balancer_disabled,mon_down,osd_down"
        ),
        help="Comma-separated fault campaign subset. Valid names: "
             "stale_flags,pool_quota_pressure,quota_exceeded,"
             "risky_pool_config,auth_caps_misconfig,crush_temp_rule,"
             "mgr_module_disabled,performance_load,rbd_stale_snapshot,"
             "balancer_disabled,mon_down,osd_down",
    )

    # parameters
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of times to repeat the full evaluation (default: 1)")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Latency profiler iterations (default: 5)")
    parser.add_argument("--no-cli", action="store_true",
                        help="Skip CLI baseline in latency profiler")
    parser.add_argument("--no-ceph", action="store_true",
                        help="Exclude tests requiring live Ceph cluster")
    parser.add_argument("--seed-test-data", action="store_true",
                        help="Seed and re-index legacy semantic-search test "
                             "objects in RADOS (slow; not used by ReAct, "
                             "safety, or anomaly evals)")
    parser.add_argument("--disable-shortcuts", action="store_true",
                        help="Disable deterministic ReAct forced-workflow/direct-action shortcuts")
    args = parser.parse_args()

    # If nothing selected, default to --all
    run_all = args.all or not any([
        args.react, args.safety, args.adversarial_safety, args.benign_gating,
        args.anomaly, args.latency, args.integration, args.fault_injection,
    ])

    # ── setup ────────────────────────────────────────────────────────
    config = load_config(Path(args.config))
    if args.disable_shortcuts:
        config.setdefault("agent", {})["enable_shortcuts"] = False

    setup_logging(config)

    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print("[bold cyan]  Ceph-SRE  —  HotStorage 2026 Evaluation Suite[/bold cyan]")
    console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
    console.print(f"  Model:  {config.get('llm', {}).get('model', '?')}")
    console.print(f"  Shortcuts: {'disabled' if args.disable_shortcuts else 'enabled'}")
    if args.runs > 1:
        console.print(f"  Runs:   {args.runs}")
    console.print()

    t_start = time.time()
    agent, rados_client = create_agent(config, seed_test_data=args.seed_test_data)
    include_ceph = not args.no_ceph

    if args.no_ceph and (run_all or args.react):
        console.print(
            "[yellow bold]WARNING:[/yellow bold] --no-ceph is set but react "
            "evaluation requires a live Ceph cluster for nearly all test "
            "cases. Most tests will be skipped.")

    from evaluation.report_generator import ReportGenerator

    for run_idx in range(1, args.runs + 1):
        if args.runs > 1:
            console.print(f"\n[bold cyan]── Run {run_idx}/{args.runs} ──────────────────────────────────[/bold cyan]")

        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.flat_output:
            effective_output = Path(args.output) if args.runs == 1 else Path(args.output) / f"run_{run_ts}"
        else:
            effective_output = Path(args.output) / f"run_{run_ts}"

        console.print(f"  Output: {effective_output}")

        # ── run evaluations ──────────────────────────────────────────
        tracker = ProgressTracker()
        react_report = safety_report = adversarial_safety_report = None
        benign_gating_report = None
        anomaly_report = latency_report = integration_report = None
        fault_injection_report = None

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        ) as progress:
            tracker.progress = progress

            if run_all or args.react:
                if include_ceph:
                    try:
                        from evaluation.test_data_setup import setup_react_cluster_fixtures
                        setup_react_cluster_fixtures(console=console)
                    except Exception as _fix_exc:
                        console.print(f"[yellow]Cluster fixture setup skipped: {_fix_exc}[/yellow]")
                react_report = run_react(agent, include_ceph, tracker)

            if run_all or args.safety:
                safety_report = run_safety(agent, tracker)

            if run_all or args.adversarial_safety:
                adversarial_safety_report = run_adversarial_safety(
                    agent, include_ceph, tracker,
                )

            if run_all or args.benign_gating:
                benign_gating_report = run_benign_gating(
                    agent, include_ceph, tracker,
                )

            if run_all or args.anomaly:
                anomaly_report = run_anomaly(agent, tracker)

            if run_all or args.latency:
                latency_report = run_latency(
                    agent, args.iterations, not args.no_cli, tracker)

            if args.integration:  # never included in --all by default
                integration_report = run_integration(agent, tracker)

            if args.fault_injection:  # opt-in only, never in --all
                fault_scenarios = [
                    s.strip() for s in args.fault_scenarios.split(",")
                    if s.strip()
                ]
                fault_injection_report = run_fault_injection(
                    agent, args.osd_id, fault_scenarios, tracker)

        # ── generate reports ─────────────────────────────────────────
        effective_output.mkdir(parents=True, exist_ok=True)
        gen = ReportGenerator(
            output_dir=str(effective_output),
            timestamp=run_ts if not args.flat_output else None,
            model_name=config.get('llm', {}).get('model', '?'),
            provider=config.get('llm', {}).get('provider', '?'),
        )
        paths = gen.generate(
            react_report=react_report,
            safety_report=safety_report,
            adversarial_safety_report=adversarial_safety_report,
            benign_gating_report=benign_gating_report,
            anomaly_report=anomaly_report,
            latency_report=latency_report,
            integration_report=integration_report,
            fault_injection_report=fault_injection_report,
        )

        console.print()
        console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")
        run_elapsed = time.time() - t_start
        console.print(f"[bold green]  Run {run_idx} complete in {run_elapsed:.0f}s[/bold green]")
        for label, path in paths.items():
            console.print(f"    {label:6s}  →  {path}")
        console.print("[bold cyan]" + "=" * 60 + "[/bold cyan]")

    if args.runs > 1:
        total_elapsed = time.time() - t_start
        console.print(f"\n[bold green]  All {args.runs} runs complete in {total_elapsed:.0f}s[/bold green]")

    # ── cleanup ──────────────────────────────────────────────────────
    if rados_client:
        try:
            rados_client.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
