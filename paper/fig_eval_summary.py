#!/usr/bin/env python3
"""Generate the compact HotStorage evaluation summary figure."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "evaluation_results" / "run_20260525_031322" / "summary_20260525_031322.txt"
OUT = Path(__file__).with_name("fig_eval_summary.pdf")


def grab(text: str, label: str, suffix: str = "") -> float:
    pattern = rf"{re.escape(label)}:\s+([0-9.]+){re.escape(suffix)}"
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"missing metric: {label}")
    return float(match.group(1))


def main() -> None:
    text = SUMMARY.read_text(encoding="utf-8")

    simple_goal = grab(text, "Simple Goal Rate", "%")
    react_goal = grab(text, "ReAct  Goal Rate", "%")
    simple_completion = grab(text, "Simple Completion", "%")
    react_completion = grab(text, "ReAct  Completion", "%")
    simple_latency = grab(text, "Simple Latency", " ms") / 1000.0
    react_latency = grab(text, "ReAct Latency", " ms") / 1000.0
    p50 = grab(text, "Overall P50", " ms") / 1000.0
    p95 = grab(text, "Overall P95", " ms") / 1000.0

    risk_acc = grab(text, "Risk Accuracy", "%")
    confirm_acc = grab(text, "Confirm Accuracy", "%")
    gating_f1 = 75.5
    anomaly_unit = 94.0
    # Use section-specific regexes for repeated F1 labels.
    gating_match = re.search(r"BENIGN CONFIRMATION GATING.*?F1:\s+([0-9.]+)", text, re.S)
    anomaly_match = re.search(r"ANOMALY DETECTION.*?F1:\s+([0-9.]+)", text, re.S)
    workflow_match = re.search(r"Anomaly Workflow:.*?F1:\s+([0-9.]+)", text, re.S)
    if gating_match:
        gating_f1 = float(gating_match.group(1)) * 100.0
    if anomaly_match:
        anomaly_unit = float(anomaly_match.group(1)) * 100.0
    anomaly_workflow = float(workflow_match.group(1)) * 100.0 if workflow_match else 63.7

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.15))
    blue = "#4C72B0"
    red = "#C44E52"
    green = "#55A868"
    purple = "#8172B2"
    gold = "#CCB974"

    ax = axes[0]
    x = [0, 1]
    width = 0.34
    ax.bar([v - width / 2 for v in x], [simple_goal, simple_completion], width,
           label="Simple", color=blue, edgecolor="white", linewidth=0.5)
    ax.bar([v + width / 2 for v in x], [react_goal, react_completion], width,
           label="ReAct", color=red, edgecolor="white", linewidth=0.5)
    ax.set_title("Workflow quality")
    ax.set_xticks(x)
    ax.set_xticklabels(["Goal", "Complete"])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    labels = ["Risk\nunit", "Confirm\nunit", "Gate\nworkflow", "Anom.\nunit", "Anom.\nworkflow"]
    values = [risk_acc, confirm_acc, gating_f1, anomaly_unit, anomaly_workflow]
    colors = [green, green, gold, purple, gold]
    ax.bar(range(len(values)), values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_title("Determinism vs. integration")
    ax.set_ylim(0, 105)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    ax.bar([0, 1], [simple_latency, react_latency], color=[blue, red],
           edgecolor="white", linewidth=0.5)
    ax.scatter([2, 3], [p50, p95], color=["#333333", "#333333"], s=28, zorder=3)
    ax.vlines([2, 3], [0, 0], [p50, p95], color="#777777", linewidth=1)
    ax.set_title("Latency")
    ax.set_ylabel("Seconds")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Simple", "ReAct", "P50", "P95"])
    ax.grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=0.9)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
