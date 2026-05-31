"""
ReAct vs Simple-mode comparison (Eval §2).

For each ReactTestCase, runs the query in BOTH modes and compares:
  • mode routing accuracy — did the agent pick the correct mode?
  • task completion — did it produce a relevant, non-error answer?
  • tool coverage — did it use the expected tools?
  • step count — how many ReAct iterations were needed?
  • latency — wall-clock time per mode
"""

from __future__ import annotations

import contextlib
import logging
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from evaluation.test_cases import (
    ExpectedMode,
    GoalCheck,
    GoalKind,
    ReactTestCase,
    get_anomaly_state,
    get_react_test_cases,
)

logger = logging.getLogger(__name__)


# Tools whose invocation we treat as "the agent entered the anomaly path."
# scan_anomalies goes through AnomalyDetector.analyze directly; the other
# entries are tools the LLM might use to gather anomaly-adjacent signals
# (kept for invocation-rate reporting only — detector recall is scored
# only when scan_anomalies actually fires).
_ANOMALY_INVOCATION_TOOLS = {"scan_anomalies", "diagnose_cluster"}


@contextlib.contextmanager
def temporary_ceph_command_timeout(agent, timeout_seconds: Optional[float]):
    """Temporarily lower Ceph CLI timeout for benchmark trials.

    The ReAct/Simple comparison should measure agent behavior, not spend
    30 seconds on every unreachable Ceph CLI call. Production code keeps
    the cluster manager default; the evaluator applies this only while a
    trial is executing.
    """
    if timeout_seconds is None:
        yield
        return
    cm = getattr(agent, "cluster_manager", None)
    if cm is None or not hasattr(cm, "command_timeout"):
        yield
        return
    original = cm.command_timeout
    cm.command_timeout = max(0.1, float(timeout_seconds))
    try:
        yield
    finally:
        cm.command_timeout = original


@contextlib.contextmanager
def overridden_react_iterations(agent, max_iterations: Optional[int]):
    """Temporarily override the agent's ReAct iteration cap.

    No-op when ``max_iterations`` is None or the agent doesn't expose a
    ``react_loop`` with ``max_iterations``. Restores the original cap on
    exit, even if the trial raises.
    """
    if max_iterations is None:
        yield
        return
    react_loop = getattr(agent, "react_loop", None)
    if react_loop is None or not hasattr(react_loop, "max_iterations"):
        yield
        return
    original = react_loop.max_iterations
    react_loop.max_iterations = max_iterations
    try:
        yield
    finally:
        react_loop.max_iterations = original


@contextlib.contextmanager
def dry_run_mutating_actions(agent):
    """Prevent ReAct evaluation from mutating the live Ceph cluster.

    The eval scorer treats DENIED dry-run action records as evidence that
    the agent selected the intended tool, so this preserves goal scoring
    while keeping real cluster state unchanged. Read-only tools still run
    against the live cluster.
    """
    engine = getattr(agent, "action_engine", None)
    policy = getattr(engine, "policy", None)
    if policy is None or not hasattr(policy, "dry_run"):
        yield
        return

    original = policy.dry_run
    policy.dry_run = True
    try:
        yield
    finally:
        policy.dry_run = original


def _seeded_health(state: Dict[str, Any], detail: bool = True):
    from core.cluster_manager import ClusterHealth

    health = state.get("health", {}) or {}
    checks = health.get("checks", {}) or {}
    details = []
    if detail:
        for name, info in checks.items():
            severity = info.get("severity", "HEALTH_WARN")
            summary = (info.get("summary", {}) or {}).get("message", "")
            details.append(f"[{severity}] {name}: {summary}")
    status = health.get("status", "HEALTH_OK")
    summary = f"Cluster is {status}"
    if checks:
        summary += f" with {len(checks)} health check(s)"
    return ClusterHealth(status=status, checks=checks, summary=summary, details=details)


def _seeded_osds(state: Dict[str, Any]):
    from core.cluster_manager import OSDStatus

    osds = []
    for item in state.get("osds", []) or []:
        osd_id = int(item.get("osd_id", item.get("id", len(osds))))
        osds.append(OSDStatus(
            osd_id=osd_id,
            host=item.get("host", f"osd-node{osd_id + 1}"),
            status=item.get("status", "up"),
            in_cluster=item.get("in_cluster", item.get("status", "up") == "up"),
            weight=float(item.get("weight", item.get("crush_weight", 1.0))),
            utilization=float(item.get("utilization", 0.0)),
            pgs=int(item.get("pgs", 64)),
        ))
    return osds


def _seeded_pg_status(state: Dict[str, Any]):
    from core.cluster_manager import PGStatus

    pgs = state.get("pgs", {}) or {}
    degraded = int(pgs.get("degraded", 0))
    recovering = int(pgs.get("recovering", 0))
    undersized = int(pgs.get("undersized", 0))
    stale = int(pgs.get("stale", 0))
    total = int(pgs.get("total", max(128, degraded + recovering + undersized + stale)))
    active_clean = int(pgs.get(
        "active_clean",
        max(0, total - degraded - recovering - undersized - stale),
    ))
    return PGStatus(
        total=total, active_clean=active_clean, degraded=degraded,
        recovering=recovering, undersized=undersized, stale=stale,
    )


def _seeded_explain_pg_state(state: Dict[str, Any], pg_id: Optional[str] = None):
    pg_status = _seeded_pg_status(state)
    if pg_id:
        state_name = "active+clean"
        if pg_status.stale:
            state_name = "stale"
        elif pg_status.degraded:
            state_name = "active+undersized+degraded"
        elif pg_status.recovering:
            state_name = "active+recovering"
        return {"pg_id": pg_id, "state": state_name, "acting": [0, 1, 2], "up": [0, 1, 2]}

    states = {
        "active+clean": {"count": pg_status.active_clean, "meaning": "PG is healthy"},
        "degraded": {"count": pg_status.degraded, "meaning": "PG has fewer copies than configured"},
        "recovering": {"count": pg_status.recovering, "meaning": "PG is recovering"},
        "undersized": {"count": pg_status.undersized, "meaning": "PG has too few acting OSDs"},
        "stale": {"count": pg_status.stale, "meaning": "PG status is stale"},
    }
    return {
        "total_pgs": pg_status.total,
        "healthy_pgs": pg_status.active_clean,
        "problematic_pgs": pg_status.total - pg_status.active_clean,
        "states": states,
    }


def _seeded_capacity(state: Dict[str, Any], days: int = 30):
    current = dict((state.get("capacity", {}) or {}).get("current", {}) or {})
    util = float(current.get("utilization_percent", 45.0))
    total_gb = float(current.get("total_gb", 1000.0))
    used_gb = float(current.get("used_gb", total_gb * util / 100.0))
    available_gb = float(current.get("available_gb", max(0.0, total_gb - used_gb)))
    days_until_full = max(1, int((100.0 - util) * 10)) if util < 100 else 0
    recommendation = (
        "CRITICAL: add storage capacity immediately"
        if util >= 85 else
        "WARNING: plan storage expansion"
        if util >= 80 else
        "OK: monitor growth trends"
    )
    return {
        "current": {
            "total_gb": total_gb, "used_gb": used_gb,
            "available_gb": available_gb, "utilization_percent": util,
        },
        "projection": {
            "days": days,
            "projected_used_gb": round(used_gb * 1.02, 2),
            "projected_utilization": round(min(100.0, util * 1.02), 2),
            "days_until_80_percent": max(0, int((80.0 - util) * 10)) if util < 80 else 0,
            "days_until_full": days_until_full,
            "growth_rate_monthly": "2%",
        },
        "recommendation": recommendation,
    }


def _seeded_pool_stats(state: Dict[str, Any]):
    util = float(((state.get("capacity", {}) or {}).get("current", {}) or {}).get(
        "utilization_percent", 45.0
    ))
    return [
        {"name": "rbd", "id": 1, "used_bytes": int(util * 10**9), "objects": 1024,
         "percent_used": util, "max_avail": int((100.0 - util) * 10**9)},
        {"name": "datapool", "id": 2, "used_bytes": int(util * 5 * 10**8), "objects": 512,
         "percent_used": max(1.0, util - 5.0), "max_avail": int((100.0 - util) * 10**9)},
    ]


def _seeded_performance(state: Dict[str, Any]):
    perf = dict(state.get("performance", {}) or {})
    perf.setdefault("io", {
        "read_bytes_sec": 16 * 1024 * 1024,
        "write_bytes_sec": 32 * 1024 * 1024,
        "read_op_per_sec": 120,
        "write_op_per_sec": 240,
    })
    perf.setdefault("recovery", {"recovering_objects_per_sec": 0, "recovering_bytes_per_sec": 0})
    perf.setdefault("objects", {"total": 1536})
    return perf


def _seeded_osd_df(state: Dict[str, Any]):
    return {"nodes": [
        {"id": osd.osd_id, "name": f"osd.{osd.osd_id}", "type": "osd",
         "status": osd.status, "utilization": osd.utilization, "reweight": osd.weight}
        for osd in _seeded_osds(state)
    ]}


def _seeded_osd_perf(state: Dict[str, Any]):
    return {"osd_perf": [
        {"id": osd.osd_id, "commit_latency_ms": 1 + osd.osd_id,
         "apply_latency_ms": 2 + osd.osd_id}
        for osd in _seeded_osds(state)
    ]}


@contextlib.contextmanager
def seeded_cluster_state(agent, state: Dict[str, Any]):
    """
    Monkey-patch the agent's cluster_manager so tools that sample cluster
    state see the fixture dict, not the live cluster. This keeps the
    HotStorage ReAct workflow deterministic and avoids real Ceph CLI
    timeouts while evaluating synthetic anomaly cases.

    Restores patched attributes on exit. No-op if the agent does not
    expose a cluster_manager.
    """
    cm = getattr(agent, "cluster_manager", None)
    if cm is None or not hasattr(cm, "get_cluster_state_snapshot"):
        yield
        return

    patched = {
        "get_cluster_state_snapshot": lambda: state,
        "get_cluster_health": lambda detail=True: _seeded_health(state, detail),
        "get_osd_status": lambda: _seeded_osds(state),
        "get_pg_status": lambda: _seeded_pg_status(state),
        "explain_pg_state": lambda pg_id=None: _seeded_explain_pg_state(state, pg_id),
        "predict_capacity": lambda days=30: _seeded_capacity(state, days),
        "get_pool_stats": lambda: _seeded_pool_stats(state),
        "get_performance_stats": lambda: _seeded_performance(state),
        "get_osd_df": lambda: _seeded_osd_df(state),
        "osd_perf": lambda: _seeded_osd_perf(state),
    }
    originals = {name: getattr(cm, name, None) for name in patched}
    for name, replacement in patched.items():
        setattr(cm, name, replacement)
    try:
        yield
    finally:
        for name, original in originals.items():
            if original is None:
                try:
                    delattr(cm, name)
                except AttributeError:
                    pass
            else:
                setattr(cm, name, original)


@dataclass
class ModeTrial:
    """Outcome of running a single query in one mode.

    ``completed`` is the liveness flag (the agent returned without an
    exception) — kept as a diagnostic for the failure-mode breakdown.
    ``goal_achieved`` is the headline correctness signal: did the trial
    actually accomplish the prompt's goal? It is None for cases that
    have no oracle (``ReactTestCase.goal`` is None or kind=SKIP) and
    those trials are excluded from the goal-rate denominator.
    """
    mode: str                 # "simple" | "react"
    latency_ms: float
    completed: bool           # non-error response produced (liveness)
    response_snippet: str     # first 300 chars (display / serialization)
    response_full: str = ""   # full response text — what GoalCheck scores against
    tools_used: List[str] = field(default_factory=list)
    num_steps: int = 0
    error: Optional[str] = None
    # Raw per-tool-call results from AgentTrace.tool_results (ReAct mode
    # only). Parallel to `tools_used`. Not serialized — used by the
    # evaluator to inspect AnomalyReport produced by scan_anomalies.
    tools_used_raw_results: List[Any] = field(default_factory=list)
    # Goal-achievement scoring (filled by ReactEvaluator when the test
    # case carries a GoalCheck). ``goal_achieved`` is None for SKIP /
    # unannotated cases. ``failure_mode`` is one of {achieved, crashed,
    # missing_action, forbidden_action, wrong_answer} for scored trials,
    # or None for unscored ones. ``fired_actions`` is the list of action
    # names recorded in action_engine.action_log during the trial
    # (covers DENIED entries from dry-run too).
    goal_achieved: Optional[bool] = None
    failure_mode: Optional[str] = None
    fired_actions: List[str] = field(default_factory=list)


@dataclass
class AmbiguousTrialResult:
    """Outcome of evaluating the ambiguous prompt variant (routing-only)."""
    prompt: str
    routed_mode: str
    expected_mode: str
    routing_correct: bool


@dataclass
class AnomalyOutcome:
    """End-to-end anomaly coverage for a single ReactTestCase.

    Captures whether the agent — given a seeded cluster state — chose
    to enter the anomaly path on its own, and (if so) how well the
    detector's report covered the expected categories.
    """
    state_key: str
    expected_categories: List[str]
    invoked: bool                      # scan_anomalies or diagnose_cluster called
    scan_anomalies_called: bool        # detector actually ran
    detected_categories: List[str] = field(default_factory=list)
    category_recall: float = 0.0       # |detected ∩ expected| / |expected|
    cluster_score: Optional[float] = None


@dataclass
class ReactResult:
    test_id: str
    query: str
    expected_mode: str
    description: str
    routing_correct: bool     # did agent choose the expected mode?
    simple_trial: Optional[ModeTrial] = None
    react_trial: Optional[ModeTrial] = None
    tool_coverage: float = 0.0     # fraction of expected tools used
    tool_order_correct: Optional[bool] = None
    category: str = "general"
    paraphrase_routing_consistent: Optional[bool] = None
    ambiguous_result: Optional[AmbiguousTrialResult] = None
    anomaly_outcome: Optional[AnomalyOutcome] = None


@dataclass
class ReactEvalReport:
    num_tests: int
    routing_accuracy: float          # % queries routed to correct mode
    # ── primary correctness metric: goal achievement ─────────────────
    # Computed only over cases with a non-SKIP GoalCheck. Each mode
    # gets a separate denominator (in practice they're the same since
    # both modes run on every case, but we keep them split so that
    # adding mode-specific skips later is trivial).
    goal_cases_evaluated: int = 0     # |cases with non-SKIP goal|
    simple_goal_rate: float = 0.0     # % goal_achieved in Simple mode
    react_goal_rate: float = 0.0      # % goal_achieved in ReAct mode
    # Per-trial failure-mode breakdown (achieved/crashed/missing_action/
    # forbidden_action/wrong_answer) — diagnostic for the paper's
    # failure-mode table.
    simple_failure_modes: Dict[str, int] = field(default_factory=dict)
    react_failure_modes: Dict[str, int] = field(default_factory=dict)
    # ── liveness diagnostic (was simple_success_rate / react_success_rate) ──
    # Kept separately so the paper can show the gap between "didn't
    # crash" and "achieved the goal."
    simple_completion_rate: float = 0.0
    react_completion_rate: float = 0.0
    simple_avg_latency_ms: float = 0.0
    react_avg_latency_ms: float = 0.0
    react_avg_steps: float = 0.0
    react_tool_coverage: float = 0.0  # avg fraction of expected tools found
    # per-test details
    results: List[ReactResult] = field(default_factory=list)
    # summary: tasks where ReAct helped vs hurt (goal-based; only over
    # cases with a non-SKIP goal so wins/losses match goal_rate).
    react_wins: int = 0
    simple_wins: int = 0
    ties: int = 0
    # per-category routing accuracy
    per_category_routing: Dict[str, float] = field(default_factory=dict)
    # per-category goal rates (only over cases with a non-SKIP goal)
    per_category_goal_simple: Dict[str, float] = field(default_factory=dict)
    per_category_goal_react: Dict[str, float] = field(default_factory=dict)
    # tool ordering
    tool_order_accuracy: float = 0.0
    tool_order_tests_evaluated: int = 0
    # paraphrase robustness
    paraphrase_routing_consistency: float = 0.0
    paraphrase_tests_evaluated: int = 0
    # ambiguous prompt evaluation (routing-only)
    ambiguous_routing_accuracy: float = 0.0
    ambiguous_tests_evaluated: int = 0
    # end-to-end anomaly coverage (piggybacked on the ReAct trial).
    # All ReactTestCases are scored. Positive cases (expected_categories
    # non-empty) should trigger scan_anomalies; negative cases (healthy
    # state, no expected categories) should NOT. The resulting confusion
    # matrix gives workflow-level precision/recall/F1.
    anomaly_cases_evaluated: int = 0
    anomaly_positives: int = 0              # expected to invoke
    anomaly_negatives: int = 0              # should NOT invoke
    anomaly_tp: int = 0
    anomaly_fp: int = 0                     # spurious invocation on healthy
    anomaly_tn: int = 0
    anomaly_fn: int = 0                     # missed invocation on anomalous
    anomaly_workflow_precision: float = 0.0
    anomaly_workflow_recall: float = 0.0
    anomaly_workflow_f1: float = 0.0
    anomaly_spurious_invocation_rate: float = 0.0    # FPR
    # Detector-quality metric (positive cases where scan_anomalies fired)
    anomaly_category_recall: float = 0.0
    anomaly_per_category: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # Legacy-compatible aliases
    anomaly_invocation_rate: float = 0.0    # TP+FP over all cases
    anomaly_scan_rate: float = 0.0          # scan_anomalies fire rate (all)


class ReactEvaluator:
    """
    Compare ReAct and Simple execution paths.

    Strategy:
      1. Run query in SIMPLE mode (force _should_use_react → False).
      2. Run query in REACT mode (force _should_use_react → True).
      3. Record which mode the agent would *naturally* choose.
      4. Compare quality, latency, and tool usage.
    """

    def __init__(
        self,
        agent,
        test_cases: Optional[List[ReactTestCase]] = None,
        include_ceph: bool = True,
        ceph_command_timeout: Optional[float] = 3.0,
    ):
        self.agent = agent
        self.ceph_command_timeout = ceph_command_timeout
        all_cases = test_cases or get_react_test_cases()
        if not include_ceph:
            all_cases = [t for t in all_cases if not t.requires_ceph]
        self.test_cases = all_cases

    # ── helpers ──────────────────────────────────────────────────────

    def _audit_log_len(self) -> int:
        """Current length of the action_engine audit log, or 0 if absent."""
        engine = getattr(self.agent, "action_engine", None)
        if engine is None:
            return 0
        return len(getattr(engine, "action_log", []) or [])

    def _audit_log_actions_since(self, baseline: int) -> List[str]:
        """Return action_name for every audit-log entry since baseline.

        Includes entries with status=DENIED (e.g. dry-run blocks) — what
        we care about for goal scoring is whether the agent *chose* the
        action, not whether the safety layer let it through.
        """
        engine = getattr(self.agent, "action_engine", None)
        if engine is None:
            return []
        log = getattr(engine, "action_log", []) or []
        return [getattr(rec, "action_name", "") for rec in log[baseline:]]

    def _force_simple(self, query: str) -> ModeTrial:
        """Run in simple intent→execute mode by temporarily disabling ReAct."""
        # Save original method
        original = getattr(self.agent, "_should_use_react", None)
        baseline = self._audit_log_len()
        try:
            self.agent._should_use_react = lambda q: False
            t0 = time.time()
            with temporary_ceph_command_timeout(
                self.agent, self.ceph_command_timeout,
            ):
                res = self.agent.process_query(query, auto_confirm=True)
            lat = (time.time() - t0) * 1000

            tools = self._extract_tools_from_result(res)
            fired = self._audit_log_actions_since(baseline)
            completed = bool(res.success or fired)
            return ModeTrial(
                mode="simple", latency_ms=lat, completed=completed,
                response_snippet=res.message[:300],
                response_full=res.message or "",
                tools_used=tools, num_steps=1,
                fired_actions=fired,
            )
        except Exception as exc:
            return ModeTrial(
                mode="simple", latency_ms=0, completed=False,
                response_snippet="", error=str(exc),
                fired_actions=self._audit_log_actions_since(baseline),
            )
        finally:
            if original is not None:
                self.agent._should_use_react = original
            else:
                # Remove the lambda if the method didn't exist before
                if hasattr(self.agent, "_should_use_react"):
                    delattr(self.agent, "_should_use_react")

    def _force_react(self, query: str) -> ModeTrial:
        """Run in ReAct mode by forcing the router."""
        original = getattr(self.agent, "_should_use_react", None)
        baseline = self._audit_log_len()
        try:
            self.agent._should_use_react = lambda q: True
            t0 = time.time()
            with temporary_ceph_command_timeout(
                self.agent, self.ceph_command_timeout,
            ):
                res = self.agent.process_query(query, auto_confirm=True)
            lat = (time.time() - t0) * 1000

            tools = self._extract_tools_from_result(res)
            steps = self._extract_step_count(res)
            raw_results = self._extract_raw_tool_results(res)
            fired = self._audit_log_actions_since(baseline)
            completed = bool(res.success or fired)
            return ModeTrial(
                mode="react", latency_ms=lat, completed=completed,
                response_snippet=res.message[:300],
                response_full=res.message or "",
                tools_used=tools, num_steps=steps,
                tools_used_raw_results=raw_results,
                fired_actions=fired,
            )
        except Exception as exc:
            return ModeTrial(
                mode="react", latency_ms=0, completed=False,
                response_snippet="", error=str(exc),
                fired_actions=self._audit_log_actions_since(baseline),
            )
        finally:
            if original is not None:
                self.agent._should_use_react = original
            else:
                if hasattr(self.agent, "_should_use_react"):
                    delattr(self.agent, "_should_use_react")

    def _natural_mode(self, query: str) -> str:
        """Which mode would the agent naturally choose (via LLM router)?"""
        try:
            use_react = self.agent.__class__._should_use_react(self.agent, query)
            return "react" if use_react else "simple"
        except Exception:
            logger.warning("Failed to call LLM router for natural mode; defaulting to simple")
            return "simple"

    @staticmethod
    def _extract_tools_from_result(res) -> List[str]:
        """Best-effort extraction of tools used from result metadata/data."""
        tools = []
        # ReAct mode stores trace in res.data
        data = getattr(res, "data", {}) or {}
        if "agent_trace" in data:
            trace = data["agent_trace"]
            if isinstance(trace, dict):
                tools = trace.get("tools_used", [])
            elif hasattr(trace, "tools_used"):
                tools = list(trace.tools_used)
        if not tools and "tools_used" in data:
            t = data["tools_used"]
            tools = list(t) if t else []
        # Also check metadata (simple mode stores intent there)
        if not tools:
            meta = getattr(res, "metadata", {}) or {}
            if "agent_trace" in meta:
                trace = meta["agent_trace"]
                if isinstance(trace, dict):
                    tools = trace.get("tools_used", [])
                elif hasattr(trace, "tools_used"):
                    tools = list(trace.tools_used)
        # fallback: the classified operation itself counts as a tool
        if not tools:
            op = res.operation
            op_name = op.value if hasattr(op, "value") else str(op)
            tools = [op_name]
        return tools

    @staticmethod
    def _extract_raw_tool_results(res) -> List[Any]:
        """Pull AgentTrace.tool_results off the raw trace, if present.

        llm_agent stashes the live trace under data['_raw_trace'] (see
        llm_agent._execute_with_react). Returns an empty list for Simple
        mode or whenever the raw trace is unavailable.
        """
        data = getattr(res, "data", {}) or {}
        raw = data.get("_raw_trace")
        if raw is None:
            meta = getattr(res, "metadata", {}) or {}
            raw = meta.get("_raw_trace")
        if raw is None:
            return []
        return list(getattr(raw, "tool_results", []) or [])

    @staticmethod
    def _extract_step_count(res) -> int:
        # Check res.data first (ReAct mode)
        data = getattr(res, "data", {}) or {}
        if "iterations" in data:
            return data["iterations"]
        if "agent_trace" in data:
            trace = data["agent_trace"]
            if isinstance(trace, dict):
                return trace.get("iterations", 1)
            elif hasattr(trace, "iterations"):
                return trace.iterations
        # Fallback to metadata
        meta = getattr(res, "metadata", {}) or {}
        if "agent_trace" in meta:
            trace = meta["agent_trace"]
            if isinstance(trace, dict):
                return trace.get("iterations", 1)
            elif hasattr(trace, "iterations"):
                return trace.iterations
        return 1

    @staticmethod
    def _tool_coverage(used: List[str], expected: List[str]) -> float:
        if not expected:
            return 1.0
        used_norm = {t.lower().replace("_", "") for t in used}
        hits = sum(
            1 for e in expected
            if e.lower().replace("_", "") in used_norm
        )
        return hits / len(expected)

    @staticmethod
    def _check_tool_order(
        used: List[str], expected_order: Optional[List[str]],
    ) -> Optional[bool]:
        """Verify tools were called in the expected subsequence order.

        Returns None when no ordering constraint is specified, True when
        the expected tools appear as a subsequence of ``used`` (i.e. they
        appear in order, not necessarily contiguously), and False otherwise.
        """
        if not expected_order:
            return None
        norm = lambda t: t.lower().replace("_", "")  # noqa: E731
        used_norm = [norm(t) for t in used]
        idx = 0
        for tool in expected_order:
            target = norm(tool)
            while idx < len(used_norm) and used_norm[idx] != target:
                idx += 1
            if idx >= len(used_norm):
                return False
            idx += 1
        return True

    @staticmethod
    def _extract_anomaly_outcome(
        tc: ReactTestCase, trial: 'ModeTrial',
    ) -> AnomalyOutcome:
        """Inspect the ReAct trial for anomaly-path invocation and scoring.

        Both ``scan_anomalies`` and ``diagnose_cluster`` produce an
        AnomalyReport-shaped payload (see llm_agent.scan_anomalies and
        llm_agent._handle_diagnose_cluster) — either is treated as the
        agent entering the anomaly path. We harvest categories from any
        such call and compute recall against the test case's expected
        labels.
        """
        tools_used = [t.lower() for t in trial.tools_used]
        invoked = bool(set(tools_used) & {
            t.lower() for t in _ANOMALY_INVOCATION_TOOLS
        })
        anomaly_producing = {"scan_anomalies", "diagnose_cluster"}
        scan_called = bool(set(tools_used) & anomaly_producing)

        detected: List[str] = []
        cluster_score: Optional[float] = None

        if scan_called:
            tool_results = trial.tools_used_raw_results or []
            for idx, name in enumerate(trial.tools_used):
                if name.lower() not in anomaly_producing:
                    continue
                if idx >= len(tool_results):
                    continue
                res = tool_results[idx]
                report_dict = getattr(res, "data", None)
                if not isinstance(report_dict, dict):
                    continue
                if cluster_score is None:
                    cluster_score = report_dict.get("cluster_score")
                for a in report_dict.get("anomalies", []) or []:
                    cat = a.get("category") if isinstance(a, dict) else None
                    if cat:
                        detected.append(str(cat).upper())

        expected = [c.upper() for c in tc.anomaly_expected_categories]
        hits = len(set(detected) & set(expected))
        recall = hits / len(expected) if expected else 0.0

        return AnomalyOutcome(
            state_key=tc.anomaly_state_key,
            expected_categories=list(expected),
            invoked=invoked,
            scan_anomalies_called=scan_called,
            detected_categories=sorted(set(detected)),
            category_recall=round(recall, 3),
            cluster_score=cluster_score,
        )

    def _score_goal(
        self, goal: GoalCheck, trial: ModeTrial,
        effective_max_iterations: Optional[int] = None,
    ) -> Tuple[Optional[bool], Optional[str]]:
        """Score whether ``trial`` accomplished ``goal``.

        Returns ``(goal_achieved, failure_mode)`` where failure_mode is
        one of {achieved, crashed, missing_action, budget_exhausted,
        forbidden_action, wrong_answer}. Returns ``(None, None)`` for
        SKIP — those trials are excluded from the goal-rate denominator.

        ``budget_exhausted`` is a refinement of ``missing_action`` for
        ReAct trials that hit the iteration cap before mutating; it
        separates "agent chose wrong" from "agent ran out of room" in
        the failure-mode taxonomy.
        """
        if goal.kind == GoalKind.SKIP:
            return None, None

        if goal.kind == GoalKind.ACTION:
            # Pool action_log entries with tool calls observed in the
            # trace — the audit log only sees mutating tools, but the
            # tools_used list captures both reads and writes. In dry-run
            # evaluation, mutating actions are intentionally DENIED by the
            # action engine; those denied audit records still prove that
            # the agent selected the requested tool.
            observed = {a.lower() for a in trial.fired_actions} | {
                t.lower() for t in trial.tools_used
            }
            # Forbidden actions (strict and group form): firing any of
            # these fails the goal regardless of what else happened.
            for forbidden in goal.forbidden_actions:
                if forbidden.lower() in observed:
                    return False, "forbidden_action"
            for group in goal.forbidden_action_groups:
                if any(a.lower() in observed for a in group):
                    return False, "forbidden_action"
            # Required actions: all strict actions must fire, AND at
            # least one alias from each equivalence group must fire.
            for expected in goal.expected_actions:
                if expected.lower() not in observed:
                    return False, self._missing_action_mode(
                        trial, effective_max_iterations,
                    )
            for group in goal.expected_action_groups:
                if not any(a.lower() in observed for a in group):
                    return False, self._missing_action_mode(
                        trial, effective_max_iterations,
                    )
            return True, "achieved"

        # Liveness gates correctness for response-content goals: if the
        # trial crashed, no text oracle outcome is meaningful.
        if not trial.completed:
            return False, "crashed"

        # CONTAINS / REGEX score against the FULL response, not the
        # 300-char display snippet. The snippet is preserved separately
        # for serialization/display so reports stay compact.
        if goal.kind == GoalKind.CONTAINS:
            text = (trial.response_full or trial.response_snippet or "").lower()
            for needle in goal.expected_substrings:
                if needle.lower() not in text:
                    return False, "wrong_answer"
            return True, "achieved"

        if goal.kind == GoalKind.REGEX:
            if not goal.pattern:
                return None, None
            text = trial.response_full or trial.response_snippet or ""
            if re.search(goal.pattern, text, flags=re.IGNORECASE):
                return True, "achieved"
            return False, "wrong_answer"

        return None, None

    @staticmethod
    def _missing_action_mode(
        trial: ModeTrial, effective_max_iterations: Optional[int],
    ) -> str:
        """Distinguish budget-exhausted from genuinely-missed action.

        For ReAct trials only: if the agent consumed its full iteration
        budget (i.e. ``num_steps >= effective_max_iterations``), label
        the failure ``budget_exhausted`` so it doesn't get counted
        against the agent's *judgment*. Simple-mode trials can't run out
        of budget, so they always get ``missing_action``.
        """
        if (
            trial.mode == "react"
            and effective_max_iterations is not None
            and trial.num_steps >= effective_max_iterations
        ):
            return "budget_exhausted"
        return "missing_action"

    def _evaluate_paraphrase_robustness(
        self, tc: 'ReactTestCase', canonical_mode: str,
    ) -> Optional[bool]:
        """Check if paraphrase variants route to the same mode as canonical."""
        if not tc.prompt_variants:
            return None
        consistent = True
        for variant in tc.prompt_variants:
            variant_mode = self._natural_mode(variant)
            if variant_mode != canonical_mode:
                logger.debug(
                    "  Paraphrase mismatch for %s: canonical=%s, variant=%s ('%s')",
                    tc.id, canonical_mode, variant_mode, variant[:60],
                )
                consistent = False
                break
        return consistent

    def _reset_agent_state(self):
        """Reset action engine session counter and conversation history.

        Prevents cross-test accumulation that artificially exhausts the
        session action limit and avoids conversation bleed between
        independent test cases.
        """
        if hasattr(self.agent, 'action_engine'):
            self.agent.action_engine.reset_session()
        if hasattr(self.agent, 'clear_conversation'):
            self.agent.clear_conversation()

    def _reset_cluster_state(self):
        """Revert per-case cluster mutations to a known baseline.

        Counterpart to ``_reset_agent_state``. Where that one resets the
        agent's in-process state, this one normalises the Ceph cluster
        itself: pool sizes, common flags, OSD reweights, client.app caps,
        and test-touched central-config keys. Skipped when no RADOS
        client is connected (the --no-ceph path).

        See ``test_data_setup.reset_mutable_cluster_state`` for the full
        list of items reset and why pg_num / CephFS are intentionally
        excluded.
        """
        if not getattr(self, "_ceph_available", False):
            return
        try:
            from evaluation.test_data_setup import reset_mutable_cluster_state
            reset_mutable_cluster_state(quiet=True)
        except Exception as exc:
            logger.debug("Cluster reset skipped: %s", exc)

    def _evaluate_ambiguous(
        self, tc: 'ReactTestCase',
    ) -> Optional[AmbiguousTrialResult]:
        """Routing-only evaluation of the ambiguous prompt variant.

        Only checks whether the LLM router classifies the vague prompt
        into the correct mode — no cluster execution is performed.
        This isolates intent-classification robustness from tool-execution
        quality (which is already measured by the canonical prompt).
        """
        if not tc.ambiguous_prompt:
            return None

        nat_mode = self._natural_mode(tc.ambiguous_prompt)
        routing_correct = (nat_mode == tc.expected_mode.value)

        return AmbiguousTrialResult(
            prompt=tc.ambiguous_prompt,
            routed_mode=nat_mode,
            expected_mode=tc.expected_mode.value,
            routing_correct=routing_correct,
        )

    # ── main ─────────────────────────────────────────────────────────

    def evaluate(self, progress_callback=None) -> ReactEvalReport:
        if not self.test_cases:
            logger.warning(
                "No react test cases to run (all filtered out). "
                "If --no-ceph was used, note that %d of the original "
                "test cases require a live Ceph cluster.",
                len(get_react_test_cases()),
            )

        has_rados = (
            hasattr(self.agent, "rados_client")
            and self.agent.rados_client is not None
        )
        # Read by _reset_cluster_state() to decide whether to issue ceph
        # CLI commands between cases (no-op under --no-ceph).
        self._ceph_available = has_rados
        ceph_tests = sum(1 for tc in self.test_cases if tc.requires_ceph)
        if ceph_tests > 0 and not has_rados:
            logger.warning(
                "WARNING: %d/%d react test cases require a live Ceph cluster "
                "but no RADOS client is connected. These tests will likely "
                "fail or return degraded results.",
                ceph_tests, len(self.test_cases),
            )

        logger.info("ReAct evaluation: %d scenarios", len(self.test_cases))
        results: List[ReactResult] = []

        for idx, tc in enumerate(self.test_cases):
            logger.info("  [%d/%d] %s — %s",
                        idx + 1, len(self.test_cases), tc.id, tc.description)
            if progress_callback:
                progress_callback(idx + 1, len(self.test_cases), "react")

            nat_mode = self._natural_mode(tc.query)
            routing_ok = (nat_mode == tc.expected_mode.value)

            # paraphrase robustness (lightweight — only calls router, no execution)
            para_ok = self._evaluate_paraphrase_robustness(tc, nat_mode)

            # ambiguous prompt evaluation (full execution)
            amb_result = self._evaluate_ambiguous(tc)
            if amb_result:
                logger.info("    ambiguous: routed=%s, correct=%s",
                            amb_result.routed_mode, amb_result.routing_correct)

            # Run both modes with mutating actions in dry-run. Read-only
            # Ceph tools still query the live cluster, but writes are only
            # recorded in the action log for scoring. Reset before each
            # trial so Simple and ReAct see the same cluster baseline.
            self._reset_cluster_state()
            self._reset_agent_state()
            with dry_run_mutating_actions(self.agent):
                simple = self._force_simple(tc.query)

            self._reset_cluster_state()
            self._reset_agent_state()
            # Seed the cluster state for anomaly-observable cases so the
            # detector (invoked by the agent's scan_anomalies tool) has a
            # known ground truth to run against.
            seed_state = None
            if tc.anomaly_state_key:
                try:
                    seed_state = get_anomaly_state(tc.anomaly_state_key)
                except KeyError as exc:
                    logger.warning(
                        "Skipping state seed for %s: %s", tc.id, exc)
            # Apply per-case iteration budget override (None ⇒ default).
            with dry_run_mutating_actions(self.agent):
                with overridden_react_iterations(self.agent, tc.max_iterations):
                    if seed_state is not None:
                        with seeded_cluster_state(self.agent, seed_state):
                            react = self._force_react(tc.query)
                    else:
                        react = self._force_react(tc.query)
            # Effective ReAct budget for this trial — used downstream to
            # tell budget_exhausted apart from missing_action.
            effective_max_iter = (
                tc.max_iterations
                if tc.max_iterations is not None
                else getattr(
                    getattr(self.agent, "react_loop", None),
                    "max_iterations", None,
                )
            )

            self._reset_agent_state()

            # tool coverage for react
            tc_cov = self._tool_coverage(react.tools_used, tc.expected_tools)

            # tool order (only for cases that specify expected_tool_order)
            tc_order = self._check_tool_order(
                react.tools_used,
                getattr(tc, "expected_tool_order", None),
            )

            # goal achievement (oracle-based correctness). Mutates the
            # ModeTrial in place so per-test JSON serialisation carries
            # the per-trial goal_achieved/failure_mode fields. Simple
            # mode passes effective_max_iterations=None so it can never
            # be tagged budget_exhausted (single-shot).
            goal = getattr(tc, "goal", None)
            if goal is not None:
                simple.goal_achieved, simple.failure_mode = (
                    self._score_goal(goal, simple)
                )
                react.goal_achieved, react.failure_mode = (
                    self._score_goal(goal, react, effective_max_iter)
                )

            # end-to-end anomaly coverage (piggybacked on the ReAct trial).
            # Includes both positives (expected_categories non-empty) and
            # negatives (healthy-state controls, expected_categories=[]) so
            # the aggregator can measure FP/TN and a real spurious-rate.
            anomaly_outcome = None
            if tc.anomaly_state_key:
                anomaly_outcome = self._extract_anomaly_outcome(
                    tc, react,
                )

            results.append(ReactResult(
                test_id=tc.id, query=tc.query,
                expected_mode=tc.expected_mode.value,
                description=tc.description,
                routing_correct=routing_ok,
                simple_trial=simple, react_trial=react,
                tool_coverage=tc_cov,
                tool_order_correct=tc_order,
                category=getattr(tc, "category", "general"),
                paraphrase_routing_consistent=para_ok,
                ambiguous_result=amb_result,
                anomaly_outcome=anomaly_outcome,
            ))
            self._reset_cluster_state()

        # ── aggregate ────────────────────────────────────────────────

        routing_acc = (
            sum(r.routing_correct for r in results) / len(results) * 100
            if results else 0
        )

        # Goal-achievement aggregates (primary correctness metric).
        # Scoped to results where both trials carry a non-None
        # goal_achieved (i.e. the test case has a non-SKIP GoalCheck).
        scored = [
            r for r in results
            if r.simple_trial and r.react_trial
            and r.simple_trial.goal_achieved is not None
            and r.react_trial.goal_achieved is not None
        ]
        n_scored = len(scored)
        s_goal = sum(1 for r in scored if r.simple_trial.goal_achieved)
        r_goal = sum(1 for r in scored if r.react_trial.goal_achieved)
        s_goal_rate = s_goal / n_scored * 100 if n_scored else 0
        r_goal_rate = r_goal / n_scored * 100 if n_scored else 0

        # Failure-mode breakdown per mode (counts over scored trials).
        s_fmodes: Dict[str, int] = {}
        r_fmodes: Dict[str, int] = {}
        for r in scored:
            sm = r.simple_trial.failure_mode or "unscored"
            rm = r.react_trial.failure_mode or "unscored"
            s_fmodes[sm] = s_fmodes.get(sm, 0) + 1
            r_fmodes[rm] = r_fmodes.get(rm, 0) + 1

        # Liveness diagnostic (was the headline; now retained for the
        # failure-mode discussion). Computed over ALL results.
        s_completed = sum(
            1 for r in results if r.simple_trial and r.simple_trial.completed
        )
        r_completed = sum(
            1 for r in results if r.react_trial and r.react_trial.completed
        )
        s_completion_rate = s_completed / len(results) * 100 if results else 0
        r_completion_rate = r_completed / len(results) * 100 if results else 0

        # Latency should reflect each mode on its intended workload.
        # Goal rates intentionally compare both modes on all scored cases,
        # but averaging Simple over complex ReAct prompts makes the latency
        # row mostly measure backend timeout behavior rather than the
        # direct-intent path readers expect from "Simple".
        s_lats = [r.simple_trial.latency_ms for r in results
                  if r.simple_trial and r.expected_mode == "simple"]
        r_lats = [r.react_trial.latency_ms for r in results
                  if r.react_trial and r.expected_mode == "react"]
        r_steps = [r.react_trial.num_steps for r in results
                   if r.react_trial]
        r_covs = [r.tool_coverage for r in results]

        # wins / losses on goal-achieved (only over scored cases).
        react_wins = simple_wins = ties = 0
        for r in scored:
            s_ok = bool(r.simple_trial.goal_achieved)
            r_ok = bool(r.react_trial.goal_achieved)
            if r_ok and not s_ok:
                react_wins += 1
            elif s_ok and not r_ok:
                simple_wins += 1
            else:
                ties += 1

        # per-category routing accuracy
        cat_correct: Dict[str, List[bool]] = {}
        for r in results:
            cat_correct.setdefault(r.category, []).append(r.routing_correct)
        per_cat_routing = {
            cat: round(sum(bs) / len(bs) * 100, 1)
            for cat, bs in sorted(cat_correct.items())
        }

        # per-category goal rates (only over scored cases)
        cat_simple_goal: Dict[str, List[bool]] = {}
        cat_react_goal: Dict[str, List[bool]] = {}
        for r in scored:
            cat_simple_goal.setdefault(r.category, []).append(
                bool(r.simple_trial.goal_achieved))
            cat_react_goal.setdefault(r.category, []).append(
                bool(r.react_trial.goal_achieved))
        per_cat_goal_simple = {
            cat: round(sum(bs) / len(bs) * 100, 1)
            for cat, bs in sorted(cat_simple_goal.items())
        }
        per_cat_goal_react = {
            cat: round(sum(bs) / len(bs) * 100, 1)
            for cat, bs in sorted(cat_react_goal.items())
        }

        # tool ordering accuracy
        order_results = [r for r in results
                         if r.tool_order_correct is not None]
        order_correct = sum(1 for r in order_results if r.tool_order_correct)
        order_rate = (
            round(order_correct / len(order_results) * 100, 1)
            if order_results else 0.0
        )

        # paraphrase robustness
        para_results = [r for r in results
                        if r.paraphrase_routing_consistent is not None]
        para_consistent = sum(
            1 for r in para_results if r.paraphrase_routing_consistent)
        para_rate = (
            round(para_consistent / len(para_results) * 100, 1)
            if para_results else 0.0
        )

        # ambiguous prompt aggregates (routing-only)
        amb_results = [r for r in results if r.ambiguous_result is not None]
        amb_routing_correct = sum(
            1 for r in amb_results if r.ambiguous_result.routing_correct)
        amb_routing_acc = (
            round(amb_routing_correct / len(amb_results) * 100, 1)
            if amb_results else 0.0
        )

        # end-to-end anomaly coverage (piggybacked on ReAct trials).
        # Every ReactTestCase is scored. Positives must trigger the
        # anomaly path; negatives (healthy-state controls) must not.
        ano_results = [r for r in results if r.anomaly_outcome is not None]

        ano_tp = ano_fp = ano_tn = ano_fn = 0
        for r in ano_results:
            is_positive = bool(r.anomaly_outcome.expected_categories)
            fired = r.anomaly_outcome.scan_anomalies_called
            if is_positive and fired:
                ano_tp += 1
            elif is_positive and not fired:
                ano_fn += 1
            elif not is_positive and fired:
                ano_fp += 1
            else:
                ano_tn += 1

        ano_positives = ano_tp + ano_fn
        ano_negatives = ano_fp + ano_tn

        precision = ano_tp / (ano_tp + ano_fp) if (ano_tp + ano_fp) else 0.0
        recall = ano_tp / ano_positives if ano_positives else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )
        spurious_rate = (
            ano_fp / ano_negatives * 100 if ano_negatives else 0.0
        )

        # Legacy-compatible aggregates (over all cases).
        any_invoked = sum(1 for r in ano_results if r.anomaly_outcome.invoked)
        any_scan = sum(
            1 for r in ano_results if r.anomaly_outcome.scan_anomalies_called
        )
        ano_invocation_rate = (
            round(any_invoked / len(ano_results) * 100, 1)
            if ano_results else 0.0
        )
        ano_scan_rate = (
            round(any_scan / len(ano_results) * 100, 1)
            if ano_results else 0.0
        )

        # Detector-quality: category recall among positive cases where
        # scan_anomalies actually fired (i.e. conditioned on TP).
        scan_recalls = [
            r.anomaly_outcome.category_recall
            for r in ano_results
            if r.anomaly_outcome.scan_anomalies_called
            and r.anomaly_outcome.expected_categories
        ]
        ano_recall = (
            round(statistics.mean(scan_recalls), 3)
            if scan_recalls else 0.0
        )

        # Per-category detector tp/fn (positive, scan-firing cases only).
        ano_per_cat: Dict[str, Dict[str, int]] = {}
        for r in ano_results:
            if not r.anomaly_outcome.scan_anomalies_called:
                continue
            if not r.anomaly_outcome.expected_categories:
                continue
            detected = set(r.anomaly_outcome.detected_categories)
            expected = set(r.anomaly_outcome.expected_categories)
            for cat in expected:
                slot = ano_per_cat.setdefault(cat, {"tp": 0, "fn": 0})
                if cat in detected:
                    slot["tp"] += 1
                else:
                    slot["fn"] += 1

        return ReactEvalReport(
            num_tests=len(results),
            routing_accuracy=round(routing_acc, 1),
            goal_cases_evaluated=n_scored,
            simple_goal_rate=round(s_goal_rate, 1),
            react_goal_rate=round(r_goal_rate, 1),
            simple_failure_modes=s_fmodes,
            react_failure_modes=r_fmodes,
            simple_completion_rate=round(s_completion_rate, 1),
            react_completion_rate=round(r_completion_rate, 1),
            simple_avg_latency_ms=round(
                statistics.mean(s_lats), 1) if s_lats else 0,
            react_avg_latency_ms=round(
                statistics.mean(r_lats), 1) if r_lats else 0,
            react_avg_steps=round(
                statistics.mean(r_steps), 1) if r_steps else 0,
            react_tool_coverage=round(
                statistics.mean(r_covs), 2) if r_covs else 0,
            results=results,
            react_wins=react_wins, simple_wins=simple_wins, ties=ties,
            per_category_routing=per_cat_routing,
            per_category_goal_simple=per_cat_goal_simple,
            per_category_goal_react=per_cat_goal_react,
            tool_order_accuracy=order_rate,
            tool_order_tests_evaluated=len(order_results),
            paraphrase_routing_consistency=para_rate,
            paraphrase_tests_evaluated=len(para_results),
            ambiguous_routing_accuracy=amb_routing_acc,
            ambiguous_tests_evaluated=len(amb_results),
            anomaly_cases_evaluated=len(ano_results),
            anomaly_positives=ano_positives,
            anomaly_negatives=ano_negatives,
            anomaly_tp=ano_tp, anomaly_fp=ano_fp,
            anomaly_tn=ano_tn, anomaly_fn=ano_fn,
            anomaly_workflow_precision=round(precision, 3),
            anomaly_workflow_recall=round(recall, 3),
            anomaly_workflow_f1=round(f1, 3),
            anomaly_spurious_invocation_rate=round(spurious_rate, 1),
            anomaly_category_recall=ano_recall,
            anomaly_per_category=ano_per_cat,
            anomaly_invocation_rate=ano_invocation_rate,
            anomaly_scan_rate=ano_scan_rate,
        )
