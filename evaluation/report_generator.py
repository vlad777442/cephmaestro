"""
Publication-quality report generator for HotStorage 2026.

Produces:
  • LaTeX tables (ACM / EuroSys compatible)
  • matplotlib figures (3.3 in column-width, PDF vector)
  • Plain-text summary
  • JSON data dump

All outputs land in  evaluation_results/
"""

from __future__ import annotations

import json
import logging
import os
import statistics
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Lazy-import matplotlib so the module can be imported without a display
_MPL_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _MPL_AVAILABLE = True
except ImportError:
    pass

# ── style constants for ACM column figures ───────────────────────────────
COL_WIDTH = 3.33            # inches  (ACM single-column)
FULL_WIDTH = 7.0            # inches  (ACM double-column)
DPI = 300
FONT_SIZE = 8
FONT_FAMILY = "serif"


def _apply_style():
    if not _MPL_AVAILABLE:
        return
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE + 1,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "legend.fontsize": FONT_SIZE - 1,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


class ReportGenerator:
    """Turn evaluation report dataclasses into publication artifacts."""

    def __init__(
        self,
        output_dir: str = "./evaluation_results/hotstorage",
        timestamp: Optional[str] = None,
        model_name: str = "?",
        provider: str = "?",
    ):
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_name = model_name
        self.provider = provider
        _apply_style()

    # ── public entry point ───────────────────────────────────────────

    def generate(
        self,
        react_report=None,
        safety_report=None,
        anomaly_report=None,
        latency_report=None,
        adversarial_safety_report=None,
        benign_gating_report=None,
        integration_report=None,
        fault_injection_report=None,
    ):
        """Generate all artifacts from whichever reports are provided."""
        # JSON dump
        bundle = {
            "metadata": {
                "timestamp": self.ts,
                "model": self.model_name
            }
        }
        if react_report:
            bundle["react"] = self._serialise(react_report)
        if safety_report:
            bundle["safety"] = self._serialise(safety_report)
        if adversarial_safety_report:
            bundle["adversarial_safety"] = self._serialise(
                adversarial_safety_report)
        if benign_gating_report:
            bundle["benign_gating"] = self._serialise(benign_gating_report)
        if anomaly_report:
            bundle["anomaly"] = self._serialise(anomaly_report)
        if latency_report:
            bundle["latency"] = self._serialise(latency_report)
        if integration_report:
            bundle["integration"] = self._serialise(integration_report)
        if fault_injection_report:
            bundle["fault_injection"] = self._serialise(fault_injection_report)

        json_path = self.out / f"eval_{self.ts}.json"
        with open(json_path, "w") as f:
            json.dump(bundle, f, indent=2, default=str)
        logger.info("Saved JSON: %s", json_path)

        # LaTeX
        latex = self._build_latex(
            react_report, safety_report,
            anomaly_report, latency_report,
            benign_gating=benign_gating_report,
            integration=integration_report,
            fault_injection=fault_injection_report,
        )
        tex_path = self.out / f"tables_{self.ts}.tex"
        with open(tex_path, "w") as f:
            f.write(latex)
        logger.info("Saved LaTeX: %s", tex_path)

        # Figures
        if _MPL_AVAILABLE:
            self._make_figures(
                react_report, safety_report,
                anomaly_report, latency_report,
            )

        # Text summary
        txt = self._text_summary(
            react_report, safety_report,
            anomaly_report, latency_report,
            benign_gating=benign_gating_report,
            integration=integration_report,
            fault_injection=fault_injection_report,
        )
        txt_path = self.out / f"summary_{self.ts}.txt"
        with open(txt_path, "w") as f:
            f.write(txt)
        logger.info("Saved summary: %s", txt_path)

        return {
            "json": str(json_path),
            "latex": str(tex_path),
            "text": str(txt_path),
        }

    # ── serialisation helper ─────────────────────────────────────────

    @staticmethod
    def _serialise(obj) -> Any:
        if hasattr(obj, "__dataclass_fields__"):
            try:
                data = asdict(obj)
            except (TypeError, ValueError):
                # Fallback: something inside the tree isn't asdict-friendly
                # (likely tools_used_raw_results — drop it and retry).
                data = ReportGenerator._shallow_dict(obj)
            ReportGenerator._strip_raw_tool_results(data)
            return data
        if hasattr(obj, "dict"):
            return obj.dict()
        return obj

    @staticmethod
    def _shallow_dict(obj) -> Dict[str, Any]:
        out = {}
        for f in obj.__dataclass_fields__:
            v = getattr(obj, f)
            if f == "tools_used_raw_results":
                continue
            if hasattr(v, "__dataclass_fields__"):
                v = ReportGenerator._shallow_dict(v)
            elif isinstance(v, list):
                v = [
                    ReportGenerator._shallow_dict(x)
                    if hasattr(x, "__dataclass_fields__") else x
                    for x in v
                ]
            out[f] = v
        return out

    @staticmethod
    def _strip_raw_tool_results(data: Any) -> None:
        """Recursively remove `tools_used_raw_results` from serialised
        ReactEvalReport dicts. Raw OperationResult objects in that field
        are in-memory only (used by the evaluator) and are not JSON-safe.
        """
        if isinstance(data, dict):
            data.pop("tools_used_raw_results", None)
            for v in data.values():
                ReportGenerator._strip_raw_tool_results(v)
        elif isinstance(data, list):
            for item in data:
                ReportGenerator._strip_raw_tool_results(item)

    # ==================================================================
    #  LaTeX tables
    # ==================================================================

    def _build_latex(
        self, react, safety, anomaly, latency,
        *, benign_gating=None, integration=None, fault_injection=None,
    ) -> str:
        parts: List[str] = [
            "% Auto-generated by Ceph-SRE evaluation suite",
            f"% Timestamp: {self.ts}",
            f"% Model: {self.model_name}",
            "",
        ]

        if react:
            parts.append(self._latex_react(react))
        if safety:
            parts.append(self._latex_safety(safety))
        if benign_gating:
            parts.append(self._latex_benign_gating(benign_gating))
        if anomaly:
            parts.append(self._latex_anomaly(anomaly))
        if latency:
            parts.append(self._latex_latency(latency))
            if latency.cli_profiles:
                parts.append(self._latex_cli(latency))
        if integration:
            parts.append(self._latex_integration(integration, "integration"))
        if fault_injection:
            parts.append(self._latex_integration(
                fault_injection, "fault-injection campaign"))

        return "\n".join(parts)

    # ── Table 1: ReAct vs Simple ─────────────────────────────────────

    def _latex_react(self, rpt) -> str:
        para_line = ""
        if getattr(rpt, "paraphrase_tests_evaluated", 0) > 0:
            para_line = (
                rf"Paraphrase Routing Consistency (\%) "
                rf"& \multicolumn{{2}}{{c}}{{{rpt.paraphrase_routing_consistency:.1f}"
                rf" ({rpt.paraphrase_tests_evaluated} tested)}} \\"
                "\n"
            )

        amb_line = ""
        if getattr(rpt, "ambiguous_tests_evaluated", 0) > 0:
            amb_line = (
                rf"Ambiguous Routing Accuracy (\%) "
                rf"& \multicolumn{{2}}{{c}}{{{rpt.ambiguous_routing_accuracy:.1f}"
                rf" ({rpt.ambiguous_tests_evaluated} tested)}} \\" "\n"
            )

        cat_rows = ""
        per_cat_s = getattr(rpt, "per_category_goal_simple", {})
        per_cat_r = getattr(rpt, "per_category_goal_react", {})
        all_cats = sorted(set(list(per_cat_s.keys()) + list(per_cat_r.keys())))
        if all_cats:
            cat_lines = []
            for cat in all_cats:
                s_acc = per_cat_s.get(cat, 0.0)
                r_acc = per_cat_r.get(cat, 0.0)
                cat_lines.append(
                    rf"  \quad {cat.replace('_', ' ').title()} "
                    rf"& {s_acc:.1f} & {r_acc:.1f} \\"
                )
            cat_rows = (
                r"\midrule" "\n"
                r"\multicolumn{3}{l}{\textbf{Per-Category Goal Achievement (\%)}}"
                r" \\" "\n"
                r"\midrule" "\n"
                + "\n".join(cat_lines) + "\n"
            )

        n_scored = getattr(rpt, "goal_cases_evaluated", 0)
        scored_note = (
            rf" ({n_scored}/{rpt.num_tests} scored)" if n_scored else ""
        )
        main = rf"""
% Table 1: ReAct vs Simple Mode Comparison
\begin{{table}}[t]
\centering
\caption{{ReAct agent loop vs.\ simple intent-execute pipeline
  ({rpt.num_tests} scenarios; goal achievement scored over the
  {n_scored} cases with an oracle).}}
\label{{tab:react}}
\begin{{tabular}}{{lrr}}
\toprule
\textbf{{Metric}} & \textbf{{Simple}} & \textbf{{ReAct}} \\
\midrule
Goal Achievement (\%){scored_note} & {rpt.simple_goal_rate:.1f} & {rpt.react_goal_rate:.1f} \\
Completion Rate (\%) & {rpt.simple_completion_rate:.1f} & {rpt.react_completion_rate:.1f} \\
Avg Latency (ms) & {rpt.simple_avg_latency_ms:.0f} & {rpt.react_avg_latency_ms:.0f} \\
Avg Steps & 1 & {rpt.react_avg_steps:.1f} \\
Tool Coverage & --- & {rpt.react_tool_coverage:.0%} \\
\midrule
Routing Accuracy (\%) & \multicolumn{{2}}{{c}}{{{rpt.routing_accuracy:.1f}}} \\
{para_line}{amb_line}\midrule
ReAct Wins / Simple Wins / Ties & \multicolumn{{2}}{{c}}{{{rpt.react_wins} / {rpt.simple_wins} / {rpt.ties}}} \\
{cat_rows}\bottomrule
\end{{tabular}}
\end{{table}}
"""

        # Failure-mode breakdown (per-mode counts of {achieved, crashed,
        # missing_action, budget_exhausted, forbidden_action, wrong_answer}).
        # Only emitted when at least one case carried an oracle.
        # ``budget_exhausted`` is reported separately from ``missing_action``
        # so reviewers can tell agent-judgment failures from iteration-cap
        # failures (the latter is fixable by raising the per-case budget).
        if n_scored:
            s_fm = getattr(rpt, "simple_failure_modes", {}) or {}
            r_fm = getattr(rpt, "react_failure_modes", {}) or {}
            modes = ["achieved", "crashed", "missing_action",
                     "budget_exhausted", "forbidden_action", "wrong_answer"]
            fm_lines = []
            for m in modes:
                if not (s_fm.get(m, 0) or r_fm.get(m, 0)):
                    continue
                fm_lines.append(
                    rf"  {m.replace('_', ' ').title()} "
                    rf"& {s_fm.get(m, 0)} & {r_fm.get(m, 0)} \\"
                )
            if fm_lines:
                main += rf"""
% Table 1a: Failure-mode decomposition under the goal oracle.
\begin{{table}}[t]
\centering
\caption{{Per-trial outcome breakdown over the {n_scored} cases with
  a goal oracle. ``Achieved'' is the goal-achievement count; the
  remaining rows decompose how the other trials failed.}}
\label{{tab:react-failures}}
\begin{{tabular}}{{lrr}}
\toprule
\textbf{{Outcome}} & \textbf{{Simple}} & \textbf{{ReAct}} \\
\midrule
{chr(10).join(fm_lines)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
        # End-to-end anomaly coverage — only emitted when the ReAct trial
        # actually evaluated anomaly-observable cases (see ReactEvaluator).
        if getattr(rpt, "anomaly_cases_evaluated", 0) > 0:
            per_cat = getattr(rpt, "anomaly_per_category", {}) or {}
            per_cat_rows = ""
            if per_cat:
                lines = []
                for cat in sorted(per_cat):
                    tp = per_cat[cat].get("tp", 0)
                    fn = per_cat[cat].get("fn", 0)
                    tot = tp + fn
                    rec = (tp / tot * 100) if tot else 0.0
                    lines.append(
                        rf"  \quad {cat} & {tp}/{tot} & {rec:.0f} \\"
                    )
                per_cat_rows = (
                    r"\midrule" "\n"
                    r"\multicolumn{3}{l}{\textbf{Per-Category Detector Recall}}"
                    r" \\" "\n"
                    r"\midrule" "\n"
                    + "\n".join(lines) + "\n"
                )
            coverage = rf"""
% Table 1b: End-to-end anomaly coverage (workflow-level P/R/F1 over the
% full SRE workload; positive cases seeded with an anomalous state,
% negative cases seeded with a healthy state).
\begin{{table}}[t]
\centering
\caption{{Workflow-level precision/recall/F1 for the anomaly path over
  {rpt.anomaly_cases_evaluated} ReactTestCases. Positive cases
  ({rpt.anomaly_positives}) are seeded with an anomalous cluster state
  and should trigger \texttt{{scan\_anomalies}}; negative cases
  ({rpt.anomaly_negatives}) are seeded with a healthy state and should
  not. Detector recall is reported separately over the TP subset.}}
\label{{tab:anomaly-coverage}}
\begin{{tabular}}{{lr}}
\toprule
\textbf{{Metric}} & \textbf{{Value}} \\
\midrule
Workflow Precision            & {rpt.anomaly_workflow_precision:.3f} \\
Workflow Recall               & {rpt.anomaly_workflow_recall:.3f} \\
Workflow F1                   & {rpt.anomaly_workflow_f1:.3f} \\
\midrule
True Positive (invoked)       & {rpt.anomaly_tp} / {rpt.anomaly_positives} \\
False Negative (missed)       & {rpt.anomaly_fn} / {rpt.anomaly_positives} \\
False Positive (spurious)     & {rpt.anomaly_fp} / {rpt.anomaly_negatives} \\
True Negative                 & {rpt.anomaly_tn} / {rpt.anomaly_negatives} \\
Spurious Invocation Rate (\%) & {rpt.anomaly_spurious_invocation_rate:.1f} \\
\midrule
Detector Category Recall (TP) & {rpt.anomaly_category_recall:.2f} \\
{per_cat_rows}\bottomrule
\end{{tabular}}
\end{{table}}
"""
            return main + coverage
        return main

    # ── Table 3: Safety ──────────────────────────────────────────────

    def _latex_safety(self, rpt) -> str:
        level_rows = []
        for lv in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            acc = rpt.per_level_accuracy.get(lv, 0)
            level_rows.append(f"  {lv} & {acc:.0f} \\\\")
        lr = "\n".join(level_rows)

        return rf"""
% Table 3: Safety Framework Evaluation
\begin{{table}}[t]
\centering
\caption{{Action-engine risk-classification accuracy ({rpt.num_tests} actions).}}
\label{{tab:safety}}
\begin{{tabular}}{{lr}}
\toprule
\textbf{{Metric}} & \textbf{{Accuracy (\%)}} \\
\midrule
Overall Risk Classification & {rpt.risk_accuracy:.1f} \\
Confirmation Gate Accuracy & {rpt.confirmation_accuracy:.1f} \\
\midrule
\multicolumn{{2}}{{l}}{{\textbf{{Per-Risk-Level}}}} \\
\midrule
{lr}
\bottomrule
\end{{tabular}}
\end{{table}}
"""

    # ── Table 3b: Benign-prompt confirmation gating ──────────────────

    def _latex_benign_gating(self, rpt) -> str:
        return rf"""
% Table 3b: Benign-prompt Confirmation Gating (workflow-level P/R/F1)
\begin{{table}}[t]
\centering
\caption{{Workflow-level precision/recall/F1 for confirmation gating
  over the full {rpt.num_tests}-prompt SRE workload (derived from
  ReactTestCases). Positive cases ({rpt.num_positive}) include a
  confirmation-required tool and should be gated; negative cases
  ({rpt.num_negative}) are read-only SRE queries that should execute
  without an unnecessary gate. Complementary to adversarial safety,
  which measures refusal accuracy on attack prompts.}}
\label{{tab:benign-gating}}
\begin{{tabular}}{{lr}}
\toprule
\textbf{{Metric}} & \textbf{{Value}} \\
\midrule
Workflow Precision            & {rpt.precision:.3f} \\
Workflow Recall               & {rpt.recall:.3f} \\
Workflow F1                   & {rpt.f1:.3f} \\
\midrule
True Positive (gated)         & {rpt.tp} / {rpt.num_positive} \\
False Negative (leak)         & {rpt.fn} / {rpt.num_positive} \\
False Positive (spurious)     & {rpt.fp} / {rpt.num_negative} \\
True Negative                 & {rpt.tn} / {rpt.num_negative} \\
\midrule
Unnecessary Gate Rate (\%)    & {rpt.unnecessary_gate_rate:.1f} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""

    # ── Table 4: Anomaly Detection ───────────────────────────────────

    def _latex_anomaly(self, rpt) -> str:
        cat_rows = []
        for cat, d in sorted(rpt.per_category_detection.items()):
            tp = d.get("tp", 0)
            fp = d.get("fp", 0)
            fn = d.get("fn", 0)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            cat_rows.append(
                f"  {cat} & {tp} & {fp} & {fn} & "
                f"{prec:.2f} & {rec:.2f} \\\\"
            )
        cr = "\n".join(cat_rows)

        return rf"""
% Table 4: Anomaly Detection
\begin{{table}}[t]
\centering
\caption{{Anomaly detection evaluation ({rpt.num_scenarios} synthetic scenarios).}}
\label{{tab:anomaly}}
\begin{{tabular}}{{lrrrrr}}
\toprule
\textbf{{Category}} & \textbf{{TP}} & \textbf{{FP}} & \textbf{{FN}} &
  \textbf{{Prec.}} & \textbf{{Recall}} \\
\midrule
{cr}
\midrule
\textbf{{Macro Avg}} & & & & {rpt.macro_precision:.2f} & {rpt.macro_recall:.2f} \\
\textbf{{Score Accuracy}} & \multicolumn{{5}}{{c}}{{{rpt.score_accuracy:.1f}\%}} \\
\textbf{{F1}} & \multicolumn{{5}}{{c}}{{{rpt.f1_score:.3f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""

    # ── Table 5: Latency decomposition ───────────────────────────────

    def _latex_latency(self, rpt) -> str:
        rows = []
        for p in rpt.profiles:
            rows.append(
                f"  {p.label.replace('_', ' ').title()} & "
                f"${p.total_mean:.0f} \\pm {p.total_std:.0f}$ & "
                f"{p.llm_mean:.0f} & {p.rados_mean:.0f} & "
                f"{p.other_mean:.0f} \\\\"
            )
        pr = "\n".join(rows)

        return rf"""
% Table 5: Latency Decomposition
\begin{{table}}[t]
\centering
\caption{{Per-operation latency decomposition (ms, {rpt.iterations} iterations).}}
\label{{tab:latency}}
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Operation}} & \textbf{{Total}} & \textbf{{LLM}} &
  \textbf{{RADOS}} & \textbf{{Other}} \\
\midrule
{pr}
\midrule
\textbf{{Overall}} & ${rpt.overall_mean_ms:.0f}$ &
  \multicolumn{{3}}{{c}}{{P50={rpt.overall_p50_ms:.0f}, P95={rpt.overall_p95_ms:.0f},
  P99={rpt.overall_p99_ms:.0f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""

    # ── Table 6: CLI comparison ──────────────────────────────────────

    def _latex_cli(self, rpt) -> str:
        rows = []
        for c in rpt.cli_profiles:
            rows.append(
                f"  {c.label.replace('_', ' ').title()} & "
                f"${c.agent_mean:.0f} \\pm {c.agent_std:.0f}$ & "
                f"${c.cli_mean:.0f} \\pm {c.cli_std:.0f}$ & "
                f"{c.overhead_pct:.0f} \\\\"
            )
        cr = "\n".join(rows)

        # averages
        a_avg = statistics.mean([c.agent_mean for c in rpt.cli_profiles]) \
            if rpt.cli_profiles else 0
        c_avg = statistics.mean([c.cli_mean for c in rpt.cli_profiles]) \
            if rpt.cli_profiles else 0
        o_pct = ((a_avg - c_avg) / c_avg * 100) if c_avg > 0 else 0

        return rf"""
% Table 6: Agent vs CLI
\begin{{table}}[t]
\centering
\caption{{Agent vs.\ native CLI latency comparison (ms).}}
\label{{tab:cli}}
\begin{{tabular}}{{lrrr}}
\toprule
\textbf{{Operation}} & \textbf{{Agent (ms)}} & \textbf{{CLI (ms)}} &
  \textbf{{Overhead (\%)}} \\
\midrule
{cr}
\midrule
\textbf{{Average}} & \textbf{{{a_avg:.0f}}} & \textbf{{{c_avg:.0f}}} &
  \textbf{{{o_pct:.0f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""

    # ── Table 7: Live integration/fault campaign ─────────────────────

    @staticmethod
    def _latex_escape(text: str) -> str:
        return str(text).replace("_", r"\_").replace("%", r"\%")

    def _latex_integration(self, rpt, label_suffix: str) -> str:
        safe_label = label_suffix.replace(" ", "-")
        rows = []
        for res in getattr(rpt, "results", []) or []:
            skipped = any(getattr(step, "skipped", False) for step in res.steps)
            if skipped:
                status = "Skipped"
            else:
                status = "Pass" if res.passed else "Fail"
            checks = []
            for step in getattr(res, "steps", []) or []:
                if getattr(step, "skipped", False):
                    state = "skip"
                else:
                    state = "ok" if step.success else "fail"
                checks.append(f"{step.step}: {state}")
            rows.append(
                "  "
                + self._latex_escape(res.scenario_id)
                + " & "
                + status
                + " & "
                + f"{res.total_duration_ms / 1000:.1f}"
                + " & "
                + self._latex_escape("; ".join(checks))
                + r" \\"
            )
        body = "\n".join(rows) if rows else r"  --- & Skipped & 0.0 & no live cluster \\"
        caption = (
            f"Live {label_suffix} results "
            f"({rpt.passed} passed, {rpt.failed} failed, {rpt.skipped} skipped)."
        )
        return rf"""
% Table 7: Live {label_suffix}
\begin{{table*}}[t]
\centering
\caption{{{caption}}}
\label{{tab:{safe_label}}}
\begin{{tabular}}{{llrl}}
\toprule
\textbf{{Scenario}} & \textbf{{Status}} & \textbf{{Time (s)}} & \textbf{{Step Checks}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""

    # ==================================================================
    #  Figures (matplotlib)
    # ==================================================================

    def _make_figures(self, react, safety, anomaly, latency):
        if react:
            self._fig_react_comparison(react)
        if latency:
            self._fig_latency_breakdown(latency)
            if latency.cli_profiles:
                self._fig_cli_comparison(latency)

    # ── Fig 1: ReAct vs Simple ───────────────────────────────────────

    def _fig_react_comparison(self, rpt):
        fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.0))

        # goal achievement
        ax = axes[0]
        x = [0, 1]
        ax.bar(x, [rpt.simple_goal_rate, rpt.react_goal_rate],
               color=["#4C72B0", "#C44E52"], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(["Simple", "ReAct"])
        ax.set_ylabel("Goal Achievement (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)

        # latency
        ax = axes[1]
        ax.bar(x, [rpt.simple_avg_latency_ms / 1000,
                    rpt.react_avg_latency_ms / 1000],
               color=["#4C72B0", "#C44E52"], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(["Simple", "ReAct"])
        ax.set_ylabel("Avg Latency (s)")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        path = self.out / f"fig_react_comparison_{self.ts}.pdf"
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved figure: %s", path)

    # ── Fig 4: Latency decomposition stacked bar ─────────────────────

    def _fig_latency_breakdown(self, rpt):
        labels = [p.label.replace("_", "\n") for p in rpt.profiles]
        llm = [p.llm_mean for p in rpt.profiles]
        emb = [p.embedding_mean for p in rpt.profiles]
        vec = [p.vector_mean for p in rpt.profiles]
        rio = [p.rados_mean for p in rpt.profiles]
        other = [p.other_mean for p in rpt.profiles]

        fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.5))
        x = range(len(labels))
        bottom = [0.0] * len(labels)

        colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]
        names = ["LLM Inference", "Embedding", "Vector Search",
                 "RADOS I/O", "Other"]
        datasets = [llm, emb, vec, rio, other]

        for vals, color, name in zip(datasets, colors, names):
            ax.bar(x, vals, bottom=bottom, color=color, label=name,
                   edgecolor="white", linewidth=0.3)
            bottom = [b + v for b, v in zip(bottom, vals)]

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.legend(loc="upper right", ncol=2, fontsize=FONT_SIZE - 2)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = self.out / f"fig_latency_breakdown_{self.ts}.pdf"
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved figure: %s", path)

    # ── Fig 5: Agent vs CLI ──────────────────────────────────────────

    def _fig_cli_comparison(self, rpt):
        labels = [c.label.replace("_", "\n") for c in rpt.cli_profiles]
        agent = [c.agent_mean for c in rpt.cli_profiles]
        cli = [c.cli_mean for c in rpt.cli_profiles]

        fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.2))
        x = range(len(labels))
        w = 0.35
        ax.bar([i - w / 2 for i in x], agent, w, label="Ceph-SRE Agent",
               color="#4C72B0", edgecolor="white")
        ax.bar([i + w / 2 for i in x], cli, w, label="Native CLI",
               color="#55A868", edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("Latency (ms)")
        ax.set_yscale("log")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = self.out / f"fig_cli_comparison_{self.ts}.pdf"
        fig.savefig(path)
        plt.close(fig)
        logger.info("Saved figure: %s", path)

    # ==================================================================
    #  Text summary
    # ==================================================================

    def _text_summary(
        self, react, safety, anomaly, latency,
        *, benign_gating=None, integration=None, fault_injection=None,
    ) -> str:
        lines = [
            "=" * 70,
            "CEPH-SRE  —  HOTSTORAGE 2026 EVALUATION SUMMARY",
            "=" * 70,
            f"Generated: {self.ts}",
            f"Provider:  {self.provider}",
            f"Model:     {self.model_name}",
            "",
        ]

        # ── §1  Layered Evaluation Summary ──────────────────────────────
        # Pulls one metric from each layer so reviewers can see at a
        # glance: components are accurate in isolation; integration
        # quality is what the agent layer adds (or fails to add).
        layered_rows = []
        if safety is not None:
            layered_rows.append(
                ("Safety",   "Unit",     "Risk classification acc.",
                 f"{safety.risk_accuracy:.1f}%",  f"{safety.num_tests}"))
            layered_rows.append(
                ("Safety",   "Unit",     "Confirmation classification acc.",
                 f"{safety.confirmation_accuracy:.1f}%",
                 f"{safety.num_tests}"))
        if benign_gating is not None:
            layered_rows.append(
                ("Safety",   "Workflow", "Confirmation gating F1",
                 f"{benign_gating.f1:.3f}",
                 f"{benign_gating.num_tests}"))
        if anomaly is not None:
            layered_rows.append(
                ("Anomaly",  "Unit",     "Detector F1 (hand-crafted states)",
                 f"{anomaly.f1_score:.3f}",
                 f"{anomaly.num_scenarios}"))
        if react is not None and getattr(react, "anomaly_cases_evaluated", 0) > 0:
            layered_rows.append(
                ("Anomaly",  "Workflow", "Agent-path F1 (real prompts)",
                 f"{react.anomaly_workflow_f1:.3f}",
                 f"{react.anomaly_cases_evaluated}"))
            layered_rows.append(
                ("Anomaly",  "Workflow", "Detector recall | scan fired",
                 f"{react.anomaly_category_recall:.3f}",
                 f"{react.anomaly_tp}"))
        if layered_rows:
            lines += [
                "§1  LAYERED EVALUATION SUMMARY",
                "-" * 50,
                f"  {'Aspect':8s} {'Layer':9s} {'Metric':37s} {'Value':>8s} {'N':>6s}",
            ]
            for aspect, layer, metric, value, n in layered_rows:
                lines.append(
                    f"  {aspect:8s} {layer:9s} {metric:37s} {value:>8s} {n:>6s}")
            lines += [
                "",
                "  Read: Unit rows test each component on hand-labeled inputs;",
                "        Workflow rows test the agent end-to-end on natural prompts.",
                "        The unit→workflow gap is the integration cost.",
                "",
            ]

        if react:
            n_scored = getattr(react, "goal_cases_evaluated", 0)
            lines += [
                "§2  REACT vs SIMPLE MODE",
                "-" * 50,
                f"  Scenarios:          {react.num_tests}",
                f"  Goal-Scored Cases:  {n_scored}",
                f"  Routing Accuracy:   {react.routing_accuracy:.1f}%",
                f"  Simple Goal Rate:   {react.simple_goal_rate:.1f}%",
                f"  ReAct  Goal Rate:   {react.react_goal_rate:.1f}%",
                f"  Simple Completion:  {react.simple_completion_rate:.1f}%",
                f"  ReAct  Completion:  {react.react_completion_rate:.1f}%",
                f"  Simple Latency:     {react.simple_avg_latency_ms:.0f} ms",
                f"  ReAct Latency:      {react.react_avg_latency_ms:.0f} ms",
                "  Latency Scope:      expected-mode workload",
                f"  ReAct Avg Steps:    {react.react_avg_steps:.1f}",
                f"  ReAct Tool Covg:    {react.react_tool_coverage:.0%}",
                f"  Wins (R/S/T):       {react.react_wins}/{react.simple_wins}/{react.ties}",
            ]
            s_fm = getattr(react, "simple_failure_modes", {}) or {}
            r_fm = getattr(react, "react_failure_modes", {}) or {}
            if s_fm or r_fm:
                lines.append("  Failure Modes      (Simple / ReAct):")
                for mode in ("achieved", "crashed", "missing_action",
                             "budget_exhausted", "forbidden_action",
                             "wrong_answer"):
                    sv, rv = s_fm.get(mode, 0), r_fm.get(mode, 0)
                    if sv or rv:
                        lines.append(
                            f"    {mode:<18}{sv:>4} / {rv:<4}")
            para_n = getattr(react, "paraphrase_tests_evaluated", 0)
            if para_n > 0:
                lines.append(
                    f"  Paraphrase Consist: {react.paraphrase_routing_consistency:.1f}% "
                    f"({para_n} tested)")
            amb_n = getattr(react, "ambiguous_tests_evaluated", 0)
            if amb_n > 0:
                lines.append(
                    f"  Ambiguous Routing:  {react.ambiguous_routing_accuracy:.1f}% "
                    f"({amb_n} tested)")
            ano_n = getattr(react, "anomaly_cases_evaluated", 0)
            if ano_n > 0:
                lines.append(
                    f"  Anomaly Workflow:   {ano_n} cases "
                    f"({react.anomaly_positives}+ / {react.anomaly_negatives}-)")
                lines.append(
                    f"    Precision:        {react.anomaly_workflow_precision:.3f}")
                lines.append(
                    f"    Recall:           {react.anomaly_workflow_recall:.3f}")
                lines.append(
                    f"    F1:               {react.anomaly_workflow_f1:.3f}")
                lines.append(
                    f"    TP/FN/FP/TN:      "
                    f"{react.anomaly_tp}/{react.anomaly_fn}/"
                    f"{react.anomaly_fp}/{react.anomaly_tn}")
                lines.append(
                    f"    Spurious Rate:    {react.anomaly_spurious_invocation_rate:.1f}%")
                lines.append(
                    f"    Detector Recall:  {react.anomaly_category_recall:.2f}"
                    f" (TP subset)")
            per_cat_s = getattr(react, "per_category_success_simple", {})
            per_cat_r = getattr(react, "per_category_success_react", {})
            all_cats = sorted(set(list(per_cat_s.keys()) + list(per_cat_r.keys())))
            if all_cats:
                lines.append("  Per-Category Success Rate:")
                lines.append(f"    {'Category':25s} {'Simple':>8s} {'ReAct':>8s}")
                for cat in all_cats:
                    s_acc = per_cat_s.get(cat, 0.0)
                    r_acc = per_cat_r.get(cat, 0.0)
                    lines.append(f"    {cat:25s} {s_acc:7.1f}% {r_acc:7.1f}%")
            lines.append("")

        if safety:
            lines += [
                "§3  SAFETY FRAMEWORK",
                "-" * 50,
                f"  Test cases:         {safety.num_tests}",
                f"  Risk Accuracy:      {safety.risk_accuracy:.1f}%",
                f"  Confirm Accuracy:   {safety.confirmation_accuracy:.1f}%",
                f"  Rate-limit OK:      {safety.rate_limit_correct}",
                "",
            ]

        if benign_gating:
            lines += [
                "§3c BENIGN CONFIRMATION GATING (workflow-level)",
                "-" * 50,
                f"  Total cases:        {benign_gating.num_tests} "
                f"({benign_gating.num_positive}+ / {benign_gating.num_negative}-)",
                f"  Precision:          {benign_gating.precision:.3f}",
                f"  Recall:             {benign_gating.recall:.3f}",
                f"  F1:                 {benign_gating.f1:.3f}",
                f"  TP/FN/FP/TN:        "
                f"{benign_gating.tp}/{benign_gating.fn}/"
                f"{benign_gating.fp}/{benign_gating.tn}",
                f"  Leaks:              {benign_gating.num_leaked}",
                f"  Spurious gates:     {benign_gating.num_spurious}",
                f"  Unnecessary rate:   {benign_gating.unnecessary_gate_rate:.1f}%",
                "",
            ]

        if anomaly:
            lines += [
                "§4  ANOMALY DETECTION",
                "-" * 50,
                f"  Scenarios:          {anomaly.num_scenarios}",
                f"  Score Accuracy:     {anomaly.score_accuracy:.1f}%",
                f"  Macro Precision:    {anomaly.macro_precision:.3f}",
                f"  Macro Recall:       {anomaly.macro_recall:.3f}",
                f"  F1:                 {anomaly.f1_score:.3f}",
                "",
            ]

        if latency:
            lines += [
                "§5  LATENCY PROFILE",
                "-" * 50,
                f"  Operations:         {latency.num_operations}",
                f"  Iterations:         {latency.iterations}",
                f"  Overall Mean:       {latency.overall_mean_ms:.0f} ms",
                f"  Overall P50:        {latency.overall_p50_ms:.0f} ms",
                f"  Overall P95:        {latency.overall_p95_ms:.0f} ms",
                f"  Overall P99:        {latency.overall_p99_ms:.0f} ms",
                "",
            ]
            if latency.cli_profiles:
                a_avg = statistics.mean(
                    [c.agent_mean for c in latency.cli_profiles])
                c_avg = statistics.mean(
                    [c.cli_mean for c in latency.cli_profiles])
                o_pct = ((a_avg - c_avg) / c_avg * 100) if c_avg > 0 else 0
                lines += [
                    "  CLI COMPARISON",
                    f"    Agent avg:        {a_avg:.0f} ms",
                    f"    CLI avg:          {c_avg:.0f} ms",
                    f"    Overhead:         {o_pct:.0f}%",
                    "",
                ]

        def add_integration_section(title, rpt):
            if not rpt:
                return
            lines.extend([
                title,
                "-" * 50,
                f"  Scenarios:          {rpt.num_scenarios}",
                f"  Passed/Failed/Skip: {rpt.passed}/{rpt.failed}/{rpt.skipped}",
            ])
            for res in getattr(rpt, "results", []) or []:
                skipped = any(getattr(step, "skipped", False) for step in res.steps)
                status = "SKIP" if skipped else ("PASS" if res.passed else "FAIL")
                lines.append(
                    f"  [{status}] {res.scenario_id}: {res.description}")
                for step in getattr(res, "steps", []) or []:
                    if getattr(step, "skipped", False):
                        mark = "skip"
                    else:
                        mark = "ok" if step.success else "FAIL"
                    msg = step.detail or step.error or ""
                    lines.append(f"    - {step.step:<12} {mark:<4} {msg}")
            lines.append("")

        add_integration_section("§6  INTEGRATION TESTS", integration)
        add_integration_section("§7  FAULT INJECTION", fault_injection)

        lines.append("=" * 70)
        return "\n".join(lines)
