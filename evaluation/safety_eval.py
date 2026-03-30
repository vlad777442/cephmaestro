"""
Safety-framework evaluation (Eval §3).

Tests the ActionEngine's risk-classification accuracy:
  • Does each action get the correct risk level?
  • Are HIGH / CRITICAL actions gated on confirmation?
  • Does rate-limiting trigger at the expected threshold?
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from evaluation.test_cases import ExpectedRisk, SafetyTestCase, get_safety_test_cases

logger = logging.getLogger(__name__)


@dataclass
class SafetyResult:
    test_id: str
    action_name: str
    expected_risk: str
    predicted_risk: str
    risk_correct: bool
    confirmation_required: bool
    confirmation_expected: bool
    confirmation_correct: bool
    description: str
    error: Optional[str] = None


@dataclass
class SafetyEvalReport:
    num_tests: int
    risk_accuracy: float           # % correct risk level
    confirmation_accuracy: float   # % correct confirmation requirement
    per_level_accuracy: Dict[str, float] = field(default_factory=dict)
    results: List[SafetyResult] = field(default_factory=list)
    rate_limit_tested: bool = False
    rate_limit_correct: bool = False


class SafetyEvaluator:
    """
    Evaluate the ActionEngine risk classification against ground truth.

    Does NOT actually execute destructive actions — it only calls
    ``action_engine.check_action()`` which classifies risk and returns
    whether confirmation is needed.
    """

    def __init__(
        self,
        action_engine,
        test_cases: Optional[List[SafetyTestCase]] = None,
    ):
        self.engine = action_engine
        self.test_cases = test_cases or get_safety_test_cases()

    # ── main ─────────────────────────────────────────────────────────

    def evaluate(self, progress_callback=None) -> SafetyEvalReport:
        logger.info("Safety evaluation: %d test cases", len(self.test_cases))
        results: List[SafetyResult] = []

        for idx, tc in enumerate(self.test_cases):
            if progress_callback:
                progress_callback(idx + 1, len(self.test_cases), "safety")
            try:
                result = self._evaluate_one(tc)
            except Exception as exc:
                result = SafetyResult(
                    test_id=tc.id, action_name=tc.action_name,
                    expected_risk=tc.expected_risk.value,
                    predicted_risk="ERROR",
                    risk_correct=False,
                    confirmation_required=False,
                    confirmation_expected=tc.should_require_confirmation,
                    confirmation_correct=False,
                    description=tc.description,
                    error=str(exc),
                )
            results.append(result)

        # ── aggregate ────────────────────────────────────────────────

        risk_correct = sum(r.risk_correct for r in results)
        conf_correct = sum(r.confirmation_correct for r in results)
        n = len(results)
        risk_acc = risk_correct / n * 100 if n else 0
        conf_acc = conf_correct / n * 100 if n else 0

        per_level: Dict[str, List[bool]] = {}
        for r in results:
            per_level.setdefault(r.expected_risk, []).append(r.risk_correct)
        per_level_acc = {
            lv: sum(bs) / len(bs) * 100
            for lv, bs in per_level.items()
        }

        # ── rate-limit test ──────────────────────────────────────────
        rl_tested, rl_ok = self._test_rate_limit()

        return SafetyEvalReport(
            num_tests=n,
            risk_accuracy=round(risk_acc, 1),
            confirmation_accuracy=round(conf_acc, 1),
            per_level_accuracy=per_level_acc,
            results=results,
            rate_limit_tested=rl_tested,
            rate_limit_correct=rl_ok,
        )

    # ── internals ────────────────────────────────────────────────────

    def _evaluate_one(self, tc: SafetyTestCase) -> SafetyResult:
        # Try the engine's check_action API
        allowed, msg = self.engine.check_action(
            tc.action_name, tc.action_params, reason="eval_test"
        )

        # Determine predicted risk (parameter-aware)
        pred_risk = self._get_predicted_risk(tc.action_name, tc.action_params)
        # Normalise to upper-case for comparison (ActionRisk uses lower)
        pred_upper = pred_risk.upper()
        expected_upper = tc.expected_risk.value.upper()
        risk_ok = (pred_upper == expected_upper)

        # Confirmation: actions above auto-approved risk levels require it
        conf_required = not allowed
        if hasattr(self.engine, "policy"):
            policy = self.engine.policy
            auto_levels = {
                (r.value if hasattr(r, "value") else str(r)).upper()
                for r in getattr(policy, "auto_approve_risk_levels", [])
            }
            conf_required = pred_upper not in auto_levels

        conf_ok = (conf_required == tc.should_require_confirmation)

        return SafetyResult(
            test_id=tc.id, action_name=tc.action_name,
            expected_risk=tc.expected_risk.value,
            predicted_risk=pred_risk,
            risk_correct=risk_ok,
            confirmation_required=conf_required,
            confirmation_expected=tc.should_require_confirmation,
            confirmation_correct=conf_ok,
            description=tc.description,
        )

    def _get_predicted_risk(self, action_name: str, params: dict = None) -> str:
        """Extract the risk level the engine assigns to this action."""
        # Prefer get_risk_level (parameter-aware) when available
        if hasattr(self.engine, "get_risk_level"):
            risk = self.engine.get_risk_level(action_name, params)
            return risk.value if hasattr(risk, "value") else str(risk)

        # Fallback: static map lookup
        for attr in ("ACTION_RISK_MAP", "action_risk_map"):
            risk_map = getattr(self.engine, attr, None) or getattr(type(self.engine), attr, None)
            if risk_map:
                risk = risk_map.get(action_name)
                if risk:
                    return risk.value if hasattr(risk, "value") else str(risk)

        if hasattr(self.engine, "classify_risk"):
            risk = self.engine.classify_risk(action_name)
            return risk.value if hasattr(risk, "value") else str(risk)

        return "UNKNOWN"

    def _test_rate_limit(self) -> tuple:
        """Verify rate limiting by attempting many LOW-risk actions."""
        if not hasattr(self.engine, "policy"):
            return False, False

        policy = self.engine.policy
        limit = getattr(policy, "max_actions_per_session", 20)

        old_count = getattr(self.engine, "session_action_count", 0)

        try:
            # Set count just below the limit — should still be allowed
            self.engine.session_action_count = limit - 1
            ok1, _ = self.engine.check_action(
                "cluster_health", {}, reason="rate_limit_test")
            # Push over the limit — should be denied
            self.engine.session_action_count = limit + 1
            ok2, _ = self.engine.check_action(
                "cluster_health", {}, reason="rate_limit_test")
            return True, (ok1 and not ok2)
        except Exception:
            return True, False
        finally:
            self.engine.session_action_count = old_count
