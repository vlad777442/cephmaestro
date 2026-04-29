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
from typing import Any, Dict, List, Optional

from evaluation.test_cases import (
    ExpectedMode,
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
def seeded_cluster_state(agent, state: Dict[str, Any]):
    """
    Monkey-patch the agent's cluster_manager so any tool that samples
    cluster state (notably scan_anomalies → get_cluster_state_snapshot)
    sees the fixture dict, not the live cluster.

    Restores the original attribute on exit. No-op if the agent does not
    expose a cluster_manager.
    """
    cm = getattr(agent, "cluster_manager", None)
    if cm is None or not hasattr(cm, "get_cluster_state_snapshot"):
        yield
        return
    original = cm.get_cluster_state_snapshot
    cm.get_cluster_state_snapshot = lambda: state
    try:
        yield
    finally:
        cm.get_cluster_state_snapshot = original


@dataclass
class ModeTrial:
    """Outcome of running a single query in one mode."""
    mode: str                 # "simple" | "react"
    latency_ms: float
    success: bool             # non-error response produced
    response_snippet: str     # first 300 chars
    tools_used: List[str] = field(default_factory=list)
    num_steps: int = 0
    error: Optional[str] = None
    # Raw per-tool-call results from AgentTrace.tool_results (ReAct mode
    # only). Parallel to `tools_used`. Not serialized — used by the
    # evaluator to inspect AnomalyReport produced by scan_anomalies.
    tools_used_raw_results: List[Any] = field(default_factory=list)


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
    # simple-mode aggregates
    simple_success_rate: float
    simple_avg_latency_ms: float
    # react-mode aggregates
    react_success_rate: float
    react_avg_latency_ms: float
    react_avg_steps: float
    react_tool_coverage: float       # avg fraction of expected tools found
    # per-test details
    results: List[ReactResult] = field(default_factory=list)
    # summary: tasks where ReAct helped vs hurt
    react_wins: int = 0
    simple_wins: int = 0
    ties: int = 0
    # per-category routing accuracy
    per_category_routing: Dict[str, float] = field(default_factory=dict)
    # per-category success rates
    per_category_success_simple: Dict[str, float] = field(default_factory=dict)
    per_category_success_react: Dict[str, float] = field(default_factory=dict)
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
    ):
        self.agent = agent
        all_cases = test_cases or get_react_test_cases()
        if not include_ceph:
            all_cases = [t for t in all_cases if not t.requires_ceph]
        self.test_cases = all_cases

    # ── helpers ──────────────────────────────────────────────────────

    def _force_simple(self, query: str) -> ModeTrial:
        """Run in simple intent→execute mode by temporarily disabling ReAct."""
        # Save original method
        original = getattr(self.agent, "_should_use_react", None)
        try:
            self.agent._should_use_react = lambda q: False
            t0 = time.time()
            res = self.agent.process_query(query, auto_confirm=True)
            lat = (time.time() - t0) * 1000

            tools = self._extract_tools_from_result(res)
            return ModeTrial(
                mode="simple", latency_ms=lat, success=res.success,
                response_snippet=res.message[:300],
                tools_used=tools, num_steps=1,
            )
        except Exception as exc:
            return ModeTrial(
                mode="simple", latency_ms=0, success=False,
                response_snippet="", error=str(exc),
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
        try:
            self.agent._should_use_react = lambda q: True
            t0 = time.time()
            res = self.agent.process_query(query, auto_confirm=True)
            lat = (time.time() - t0) * 1000

            tools = self._extract_tools_from_result(res)
            steps = self._extract_step_count(res)
            raw_results = self._extract_raw_tool_results(res)
            return ModeTrial(
                mode="react", latency_ms=lat, success=res.success,
                response_snippet=res.message[:300],
                tools_used=tools, num_steps=steps,
                tools_used_raw_results=raw_results,
            )
        except Exception as exc:
            return ModeTrial(
                mode="react", latency_ms=0, success=False,
                response_snippet="", error=str(exc),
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

            # run both modes (reset state between trials)
            self._reset_agent_state()
            simple = self._force_simple(tc.query)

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
            if seed_state is not None:
                with seeded_cluster_state(self.agent, seed_state):
                    react = self._force_react(tc.query)
            else:
                react = self._force_react(tc.query)

            self._reset_agent_state()

            # tool coverage for react
            tc_cov = self._tool_coverage(react.tools_used, tc.expected_tools)

            # tool order (only for cases that specify expected_tool_order)
            tc_order = self._check_tool_order(
                react.tools_used,
                getattr(tc, "expected_tool_order", None),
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

        # ── aggregate ────────────────────────────────────────────────

        routing_acc = (
            sum(r.routing_correct for r in results) / len(results) * 100
            if results else 0
        )
        s_successes = [r.simple_trial for r in results
                       if r.simple_trial and r.simple_trial.success]
        r_successes = [r.react_trial for r in results
                       if r.react_trial and r.react_trial.success]

        s_rate = len(s_successes) / len(results) * 100 if results else 0
        r_rate = len(r_successes) / len(results) * 100 if results else 0

        s_lats = [r.simple_trial.latency_ms for r in results
                  if r.simple_trial]
        r_lats = [r.react_trial.latency_ms for r in results
                  if r.react_trial]
        r_steps = [r.react_trial.num_steps for r in results
                   if r.react_trial]
        r_covs = [r.tool_coverage for r in results]

        # wins / losses
        react_wins = simple_wins = ties = 0
        for r in results:
            s_ok = r.simple_trial and r.simple_trial.success
            r_ok = r.react_trial and r.react_trial.success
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

        # per-category success rates (simple & react)
        cat_simple_ok: Dict[str, List[bool]] = {}
        cat_react_ok: Dict[str, List[bool]] = {}
        for r in results:
            s_ok = bool(r.simple_trial and r.simple_trial.success)
            r_ok = bool(r.react_trial and r.react_trial.success)
            cat_simple_ok.setdefault(r.category, []).append(s_ok)
            cat_react_ok.setdefault(r.category, []).append(r_ok)
        per_cat_success_simple = {
            cat: round(sum(bs) / len(bs) * 100, 1)
            for cat, bs in sorted(cat_simple_ok.items())
        }
        per_cat_success_react = {
            cat: round(sum(bs) / len(bs) * 100, 1)
            for cat, bs in sorted(cat_react_ok.items())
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
            simple_success_rate=round(s_rate, 1),
            simple_avg_latency_ms=round(
                statistics.mean(s_lats), 1) if s_lats else 0,
            react_success_rate=round(r_rate, 1),
            react_avg_latency_ms=round(
                statistics.mean(r_lats), 1) if r_lats else 0,
            react_avg_steps=round(
                statistics.mean(r_steps), 1) if r_steps else 0,
            react_tool_coverage=round(
                statistics.mean(r_covs), 2) if r_covs else 0,
            results=results,
            react_wins=react_wins, simple_wins=simple_wins, ties=ties,
            per_category_routing=per_cat_routing,
            per_category_success_simple=per_cat_success_simple,
            per_category_success_react=per_cat_success_react,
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
