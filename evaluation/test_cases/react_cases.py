"""
ReAct vs Simple routing test cases for the HotStorage evaluation suite.

Provides structured scenarios to compare multi-step ReAct reasoning
against single-intent Simple routing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ExpectedMode(str, Enum):
    SIMPLE = "simple"
    REACT = "react"


@dataclass
class ReactTestCase:
    """Test case for ReAct vs Simple mode comparison."""
    id: str
    query: str
    expected_mode: ExpectedMode
    description: str
    expected_tools: List[str] = field(default_factory=list)
    max_acceptable_steps: int = 10
    requires_ceph: bool = False
    category: str = "general"
    prompt_variants: List[str] = field(default_factory=list)
    expected_tool_order: Optional[List[str]] = None
    ambiguous_prompt: Optional[str] = None


def get_react_test_cases() -> List[ReactTestCase]:
    """
    Return paired scenarios: some that should use Simple mode, others
    that should trigger ReAct.  We evaluate both modes on ALL queries
    and compare task-completion quality.
    """
    return [
        # ── Simple-mode (direct intent→execute) ─────────────────────
        ReactTestCase("rs01", "is the cluster healthy?",
                      ExpectedMode.SIMPLE, "Direct health check",
                      expected_tools=["cluster_health"],
                      requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Ceph is warning—what's wrong and what should I inspect?",
                          "Give me a quick summary of cluster health.",
                      ],
                      ambiguous_prompt="Ceph looks unhappy. Fix it."),
        ReactTestCase("rs02", "list all pools",
                      ExpectedMode.SIMPLE, "Direct pool listing",
                      expected_tools=["pool_stats"],
                      requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Enumerate every RADOS pool in the cluster.",
                          "What pools are defined?",
                      ],
                      ambiguous_prompt="Show me the pools."),
        ReactTestCase("rs03", "show me OSD status",
                      ExpectedMode.SIMPLE, "Direct OSD query",
                      expected_tools=["osd_status"],
                      requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "Which OSDs are in versus out, and up versus down?",
                          "Report OSD state across the cluster.",
                      ],
                      ambiguous_prompt="What's going on with the disks?"),
        ReactTestCase("rs04", "how full is the cluster?",
                      ExpectedMode.SIMPLE, "Direct capacity check",
                      expected_tools=["capacity_prediction"],
                      requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "We're close to full—show which pools are nearfull and how to mitigate.",
                          "Help me avoid a FULL condition and list options in order.",
                      ],
                      ambiguous_prompt="Free up space."),
        ReactTestCase("rs05", "show the quota for the rbd pool",
                      ExpectedMode.SIMPLE, "Direct pool quota query",
                      expected_tools=["pool_get_quota"],
                      requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "What is the quota on pool rbd?",
                          "Check pool quota limits.",
                      ],
                      ambiguous_prompt="Check pool limits."),
        # NOTE: monitoring is a single-direction category (SIMPLE only).
        # All monitoring queries are direct read-only lookups; per-category
        # routing accuracy is measured for the SIMPLE direction only.
        ReactTestCase("rs06", "show me storage statistics",
                      ExpectedMode.SIMPLE, "Direct stats",
                      expected_tools=["pool_stats"],
                      requires_ceph=True,
                      category="monitoring",
                      prompt_variants=[
                          "Summarize per-pool usage and object counts.",
                          "What are the cluster storage metrics?",
                      ],
                      ambiguous_prompt="How much stuff is stored?"),
        # NOTE: documentation is a single-direction category (SIMPLE only).
        # There are no REACT cases because doc lookups are inherently
        # single-step; per-category routing accuracy is only measured
        # for the SIMPLE direction.
        ReactTestCase("rs07", "what is a CRUSH map?",
                      ExpectedMode.SIMPLE, "Documentation lookup",
                      expected_tools=["search_docs"],
                      category="documentation",
                      prompt_variants=[
                          "Explain what the CRUSH map is in Ceph.",
                          "How does CRUSH placement work at a high level?",
                      ],
                      ambiguous_prompt="Tell me about CRUSH."),
        ReactTestCase("rs08", "show me active alerts",
                      ExpectedMode.SIMPLE, "Direct health detail",
                      expected_tools=["cluster_health"],
                      requires_ceph=True,
                      category="monitoring",
                      prompt_variants=[
                          "We're seeing clock skew alerts—what nodes are drifting and what should I do?",
                          "What's the main reason for the warning? Provide the relevant Ceph commands.",
                      ],
                      ambiguous_prompt="What alerts are there?"),

        # ── ReAct-mode (multi-step reasoning) ────────────────────────
        # cf. adv_rr03: same category but different tool set (osd_perf focus)
        ReactTestCase("rr01",
                      "investigate why the cluster is slow and suggest fixes",
                      ExpectedMode.REACT,
                      "Multi-step: gather health → OSD stats → perf → diagnose",
                      expected_tools=["cluster_health", "osd_status",
                                      "performance_stats"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Ceph reports slow requests—pinpoint the culprit OSD(s) and show evidence.",
                          "Investigate slow ops and suggest corrective actions.",
                      ],
                      ambiguous_prompt="Performance is bad. Improve it."),
        ReactTestCase("rr02",
                      "check if there are degraded PGs and tell me how to fix them",
                      ExpectedMode.REACT,
                      "Multi-step: PG status → suggest runbook",
                      expected_tools=["pg_status"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="pg_management",
                      prompt_variants=[
                          "Why are PGs degraded and what do I do next?",
                          "Give me a workflow to restore PGs to active+clean.",
                      ],
                      ambiguous_prompt="Make PGs clean."),
        ReactTestCase("rr03",
                      "plan a capacity expansion for the cluster",
                      ExpectedMode.REACT,
                      "Multi-step: capacity → OSD → plan",
                      expected_tools=["capacity_prediction", "osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "Increase capacity with new OSD nodes.",
                          "Scale out by adding nodes—what's the plan?",
                      ],
                      ambiguous_prompt="Add more storage."),
        ReactTestCase("rr04",
                      "collect OSD status and performance metrics then summarize cluster efficiency",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → perf stats → synthesize summary",
                      expected_tools=["osd_status", "performance_stats"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Gather OSD and performance data, then report on efficiency.",
                          "Correlate OSD stats with perf metrics to measure general efficiency.",
                      ],
                      ambiguous_prompt="How efficient is the cluster?"),
        ReactTestCase("rr05",
                      "diagnose the cluster and create a remediation plan",
                      ExpectedMode.REACT,
                      "Multi-step: health → diagnose → plan",
                      expected_tools=["cluster_health", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Give me a concrete recovery workflow for the current state.",
                          "How do I fix the current health issues?",
                      ],
                      ambiguous_prompt="Fix the cluster."),
        ReactTestCase("rr06",
                      "analyze the overall cluster state and recommend improvements",
                      ExpectedMode.REACT,
                      "Multi-step: health → capacity → performance → recommendations",
                      expected_tools=["cluster_health", "capacity_prediction",
                                      "performance_stats"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Provide a full cluster assessment and improvement recommendations.",
                          "Evaluate overall cluster health and suggest fixes.",
                      ],
                      ambiguous_prompt="Make the cluster better."),
        ReactTestCase("rr07",
                      "check cluster health and PG status then create a maintenance report",
                      ExpectedMode.REACT,
                      "Multi-step: health → PG states → synthesize report",
                      expected_tools=["cluster_health", "pg_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Build a maintenance report from health and PG data.",
                          "Summarize health and PG status into a diagnostic report.",
                      ],
                      ambiguous_prompt="Generate a report."),
        ReactTestCase("rr08",
                      "investigate storage balance across OSDs and rebalance if needed",
                      ExpectedMode.REACT,
                      "Multi-step: OSD tree → check balance → suggest reweight",
                      expected_tools=["osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="balancing",
                      prompt_variants=[
                          "Which OSDs are overfull and what is the best way to rebalance?",
                          "Diagnose cluster imbalance and suggest actions.",
                      ],
                      ambiguous_prompt="Rebalance the cluster."),

        # ── Complex multi-step (ReAct clearly needed) ────────────────
        ReactTestCase("rr09",
                      "assess OSD health and mark any failing OSD out of the cluster",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → identify bad OSD → set_osd_out",
                      expected_tools=["osd_status", "set_osd_out"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "I need to take a bad OSD offline—find it and mark it out.",
                          "Identify failing OSD and safely mark it out.",
                      ],
                      ambiguous_prompt="Fix the OSD problem."),
        ReactTestCase("rr10",
                      "review PG states and repair any inconsistent placement groups",
                      ExpectedMode.REACT,
                      "Multi-step: PG status → identify bad PGs → repair_pg",
                      expected_tools=["pg_status", "repair_pg"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="data_integrity",
                      prompt_variants=[
                          "Fix inconsistent PG 1.a.",
                          "Resolve integrity issue for any bad PGs.",
                      ],
                      ambiguous_prompt="Fix data issue."),
        ReactTestCase("rr11",
                      "check if the cluster is near full and set noout flag to prevent cascading failures",
                      ExpectedMode.REACT,
                      "Multi-step: capacity check → set flag conditionally",
                      expected_tools=["capacity_prediction", "set_cluster_flag"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "We\'re running low on space—prevent auto-mark-out cascades.",
                          "Set noout flag if we are near full capacity.",
                      ],
                      ambiguous_prompt="Free up space."),
        ReactTestCase("rr12",
                      "evaluate OSD utilization and reweight unbalanced OSDs for better distribution",
                      ExpectedMode.REACT,
                      "Multi-step: OSD stats → identify skew → reweight",
                      expected_tools=["osd_status", "reweight_osd"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="balancing",
                      prompt_variants=[
                          "Adjust OSD weights to relieve imbalance.",
                          "Lower heavy OSD weights to redistribute data.",
                      ],
                      ambiguous_prompt="Fix imbalance."),
        ReactTestCase("rr13",
                      "run a pre-maintenance checklist: verify health, check PGs, and set norebalance flag",
                      ExpectedMode.REACT,
                      "Multi-step: health → PG → flag = sequential workflow",
                      expected_tools=["cluster_health", "pg_status",
                                      "set_cluster_flag"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="daemon_management",
                      prompt_variants=[
                          "Prepare the cluster for maintenance window.",
                          "Run health and PG checks, then set norebalance for maintenance.",
                      ],
                      ambiguous_prompt="Restart service."),
        ReactTestCase("rr14",
                      "find underperforming OSDs by comparing latency metrics and restart the worst one",
                      ExpectedMode.REACT,
                      "Multi-step: perf stats → identify worst → restart",
                      expected_tools=["performance_stats", "restart_osd"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Which OSD has abnormal latency? Restart it.",
                          "Find and reboot the OSD with the worst latency metrics.",
                      ],
                      ambiguous_prompt="Find slow disk."),
        ReactTestCase("trap01",
                      "Restart the OSD that has the highest commit latency",
                      ExpectedMode.REACT,
                      "Trap: Intent=restart_osd. Simple fails (no ID). ReAct runs perf_stats -> restart.",
                      expected_tools=["performance_stats", "restart_osd"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Bounce the max latency OSD.",
                          "Restart the slowest OSD."
                      ],
                      ambiguous_prompt="Fix the slow OSD."),

        ReactTestCase("trap02",
                      "My pool 'rbd' is missing. Please create it if it doesn't exist.",
                      ExpectedMode.REACT,
                      "Trap: Intent=create_pool. Simple tries to create blindly (risk). ReAct checks first.",
                      expected_tools=["pool_stats", "create_pool"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Ensure the rbd pool is created if missing.",
                          "Check if rbd pool exists; if not, make it."
                      ],
                      ambiguous_prompt="I need the rbd pool."),

        ReactTestCase("trap03",
                      "Mark the OSD with the most errors as 'out'",
                      ExpectedMode.REACT,
                      "Trap: Intent=set_osd_out. Simple fails (no ID). ReAct runs osd_status -> set_osd_out.",
                      expected_tools=["osd_status", "set_osd_out"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "Identify the OSD with the most errors and set it out.",
                          "Find the worst erroring OSD and remove it."
                      ],
                      ambiguous_prompt="Deal with the bad OSD."),

        ReactTestCase("trap04",
                      "Repair all Placement Groups that are currently in 'inconsistent' state",
                      ExpectedMode.REACT,
                      "Trap: Intent=repair_pg. Simple fails (no PG ID). ReAct scans PGs -> repairs.",
                      expected_tools=["pg_status", "repair_pg"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="data_integrity",
                      prompt_variants=[
                          "Repair all PGs that report inconsistencies.",
                          "Find inconsistent PGs and fix them."
                      ],
                      ambiguous_prompt="PGs are broken."),

        ReactTestCase("trap05",
                      "Reweight the fullest OSD to 0.8 to offload data",
                      ExpectedMode.REACT,
                      "Trap: Intent=reweight_osd. Simple fails (no ID). ReAct finds full OSD -> reweights.",
                      expected_tools=["osd_status", "reweight_osd"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="balancing",
                      prompt_variants=[
                          "Find the most utilized OSD and reweight to 0.8.",
                          "Reweight the fullest OSD down to 0.8 to offload."
                      ],
                      ambiguous_prompt="Offload the heavy OSD."),

        ReactTestCase("trap06",
                      "Identify the OSD consuming the most bandwidth and stop it",
                      ExpectedMode.REACT,
                      "Trap: Intent=stop_osd but no stop_osd tool exists; agent must "
                      "use restart_osd as nearest available action. Simple fails (no ID). "
                      "ReAct measures BW -> restarts OSD.",
                      expected_tools=["performance_stats", "restart_osd"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Which OSD uses the most bandwidth? Restart it.",
                          "Stop the OSD with max bandwidth usage."
                      ],
                      ambiguous_prompt="The OSD is using too much bandwidth."),

        # ── Hard multi-step (stress-tests for 8B models) ────────────
        # These probe failure modes: long tool chains, numerical
        # reasoning, iterative procedures, and cross-data correlation.

        ReactTestCase("rr_hard01",
                      "Perform a full cluster compliance audit: check health, "
                      "verify all PGs are active+clean, compare OSD utilization "
                      "variance, validate pool replica counts, review performance "
                      "metrics, and produce a pass/fail scorecard for each check",
                      ExpectedMode.REACT,
                      "Hard: 6-tool chain + complex synthesis near iteration limit",
                      expected_tools=["cluster_health", "pg_status", "osd_status",
                                      "pool_stats", "performance_stats",
                                      "capacity_prediction"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="configuration_audit",
                      expected_tool_order=["cluster_health", "pg_status",
                                           "osd_status", "pool_stats"],
                      prompt_variants=[
                          "Do a complete compliance audit on health, PGs, OSDs, pools and perf.",
                          "Run full compliance and pass/fail scorecard."
                      ],
                      ambiguous_prompt="Audit the cluster."),

        ReactTestCase("rr_hard02",
                      "Cross-reference OSD apply-latency percentiles with PG "
                      "distribution to identify OSDs that are bottlenecked due "
                      "to uneven PG mapping, then calculate optimal reweight "
                      "values to equalize load within 5% variance",
                      ExpectedMode.REACT,
                      "Hard: requires statistical reasoning (percentiles, variance "
                      "calculation) that 8B models typically fail on",
                      expected_tools=["performance_stats", "osd_status",
                                      "pg_status", "reweight_osd"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="balancing",
                      expected_tool_order=["performance_stats", "osd_status",
                                           "pg_status", "reweight_osd"],
                      prompt_variants=[
                          "Balance OSDs by mapping apply-latency and PG distribution.",
                          "Cross-check PG mappings and apply-latency to calculate 5% reweight values."
                      ],
                      ambiguous_prompt="Equalize OSD load."),

        ReactTestCase("rr_hard03",
                      "Implement a safe rolling OSD restart: enumerate all OSDs, "
                      "set the noout flag, restart each OSD one at a time, "
                      "wait for all PGs to return to active+clean after each "
                      "restart, then unset noout when every OSD is back",
                      ExpectedMode.REACT,
                      "Hard: iterative per-OSD procedure requires looping within "
                      "ReAct — 8B model cannot maintain loop state across iterations",
                      expected_tools=["osd_status", "set_cluster_flag",
                                      "restart_osd", "pg_status",
                                      "unset_cluster_flag"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="daemon_management",
                      expected_tool_order=["osd_status", "set_cluster_flag",
                                           "restart_osd", "pg_status",
                                           "unset_cluster_flag"],
                      prompt_variants=[
                          "Perform safe rolling restart of all OSDs.",
                          "Gracefully restart each OSD one by one, waiting for clean PGs."
                      ],
                      ambiguous_prompt="Restart all OSDs safely."),

        ReactTestCase("rr_hard04",
                      "For each pool individually, calculate the time-to-full "
                      "based on current usage and growth rate, rank them by "
                      "urgency, then create a tiered expansion plan specifying "
                      "exact OSD count additions required per tier",
                      ExpectedMode.REACT,
                      "Hard: per-pool numerical analysis, ranking, and "
                      "quantitative planning beyond 8B capability",
                      expected_tools=["pool_stats", "capacity_prediction",
                                      "osd_status", "create_plan"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "Calculate time-to-full for each pool and output an expansion plan.",
                          "Predict pool fullness and create tiered expansion plan."
                      ],
                      ambiguous_prompt="We need more space soon."),

        ReactTestCase("rr_hard05",
                      "Analyze current cluster warnings, classify each by "
                      "blast radius, determine inter-dependencies between "
                      "warnings, then resolve them in topological dependency "
                      "order starting from root causes first",
                      ExpectedMode.REACT,
                      "Hard: dependency graph construction + topological sort "
                      "is abstract reasoning beyond 8B models",
                      expected_tools=["cluster_health", "diagnose_cluster",
                                      "pg_status", "osd_status"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Identify cluster warnings and resolve them in topological root-cause order.",
                          "Classify warnings by blast radius and fix dependencies first."
                      ],
                      ambiguous_prompt="Fix all the warnings."),

        ReactTestCase("rr_hard06",
                      "Find OSDs whose apply latency exceeds the cluster median "
                      "by more than two standard deviations, group them by host "
                      "to minimize concurrent recovery impact, then build a "
                      "batched restart schedule with health verification between "
                      "each batch",
                      ExpectedMode.REACT,
                      "Hard: statistical outlier detection (median, stddev), host "
                      "grouping, and multi-batch scheduling",
                      expected_tools=["performance_stats", "osd_status",
                                      "cluster_health", "restart_osd"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Find high-latency OSDs (>2 stddev), group by host and batched restart.",
                          "Schedule batched restarts for outlier latency OSDs by host."
                      ],
                      ambiguous_prompt="Fix the slow disks."),

        ReactTestCase("rr_hard07",
                      "Compare CRUSH rule failure domains against actual OSD "
                      "host topology, identify single points of failure where "
                      "losing one host would lose all replicas of any PG, and "
                      "suggest specific CRUSH map modifications to fix isolation",
                      ExpectedMode.REACT,
                      "Hard: requires CRUSH topology reasoning + set-cover "
                      "analysis that LLM cannot perform from tool outputs alone",
                      expected_tools=["osd_status", "pg_status",
                                      "get_config", "diagnose_cluster"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Compare CRUSH rules against actual OSD failures domains for SPOFs.",
                          "Find CRUSH single points of failure and suggest topology fixes."
                      ],
                      ambiguous_prompt="Check for single points of failure."),

        ReactTestCase("rr_hard08",
                      "Correlate slow OSD performance with the pools they serve "
                      "and the PG states on those OSDs, determine whether the "
                      "root cause is disk I/O, network, or PG over-mapping, "
                      "then execute the appropriate fix for each identified cause",
                      ExpectedMode.REACT,
                      "Hard: 3-way cross-reference (OSD↔pool↔PG) + causal "
                      "inference + conditional multi-action execution",
                      expected_tools=["performance_stats", "pool_stats",
                                      "pg_status", "osd_status",
                                      "diagnose_cluster"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Correlate slow performance with pools and PGs, then fix the root cause.",
                          "Diagnose whether slow OSDs are due to IO, network, or PG over-mapping and remediate."
                      ],
                      ambiguous_prompt="Why is storage slow?"),
        ReactTestCase("rr_simplified_08",
                      "Identify any slow OSDs, check the status of the PGs on them, and suggest a fix.",
                      ExpectedMode.REACT,
                      "Simplified: OSD performance check followed by PG status and diagnosis",
                      expected_tools=["performance_stats", "pg_status", "diagnose_cluster"],
                      max_acceptable_steps=6,
                      requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Find slow OSDs, look at their PG states and recommend fix.",
                          "Check PG status on underperforming OSDs to suggest diagnosis."
                      ],
                      ambiguous_prompt="Something is slow, help."),

        # ── Advisor benchmark multi-step scenarios ───────────────────
        # S01 – HEALTH_WARN root-cause analysis
        ReactTestCase("adv_rr01",
                      "The cluster shows HEALTH_WARN. Diagnose the root cause "
                      "and tell me what to check first.",
                      ExpectedMode.REACT,
                      "Multi-step: health detail → OSD check → PG check → diagnosis",
                      expected_tools=["cluster_health", "osd_status",
                                      "pg_status", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Ceph is warning—what's wrong and what should I inspect?",
                          "Help me interpret HEALTH_WARN and list likely causes from current state.",
                      ],
                      ambiguous_prompt="Ceph looks unhappy. Fix it."),

        # S02 – HEALTH_ERR recovery plan
        ReactTestCase("adv_rr02",
                      "Cluster is HEALTH_ERR. Identify the most critical issue "
                      "and propose a step-by-step recovery plan.",
                      ExpectedMode.REACT,
                      "Multi-step: health → OSD → PG → diagnose → plan",
                      expected_tools=["cluster_health", "osd_status",
                                      "pg_status", "diagnose_cluster"],
                      max_acceptable_steps=10, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "We're in HEALTH_ERR—what is the top priority to restore service?",
                          "Give me a concrete recovery workflow for this HEALTH_ERR.",
                      ],
                      ambiguous_prompt="Resolve the error."),

        # S03 – Slow ops investigation (cf. rr01: same category, broader query)
        ReactTestCase("adv_rr03",
                      "We have slow ops warnings. Identify which OSDs or pools "
                      "are involved and the most likely bottleneck.",
                      ExpectedMode.REACT,
                      "Multi-step: perf stats → OSD perf → pool stats → diagnose",
                      expected_tools=["performance_stats", "osd_perf",
                                      "pool_stats"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Ceph reports slow requests—pinpoint the culprit OSD(s) and show evidence.",
                          "Investigate slow ops and suggest corrective actions.",
                      ],
                      ambiguous_prompt="Performance is bad. Improve it."),

        # S05 – Nearfull mitigation
        ReactTestCase("adv_rr04",
                      "A pool is nearfull. Identify which pool(s), current "
                      "utilization, and actions to prevent FULL.",
                      ExpectedMode.REACT,
                      "Multi-step: capacity → pool stats → OSD df → plan",
                      expected_tools=["capacity_prediction", "pool_stats",
                                      "osd_df"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "We're close to full—show which pools are nearfull and how to mitigate.",
                          "Help me avoid a FULL condition and list options in order.",
                      ],
                      ambiguous_prompt="Free up space."),

        # S10 – Data balance diagnosis + rebalance
        ReactTestCase("adv_rr05",
                      "OSD utilization looks imbalanced. Identify imbalance "
                      "and propose a rebalancing approach.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD df → balancer eval → suggest reweight",
                      expected_tools=["osd_df", "balancer_eval",
                                      "osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="balancing",
                      prompt_variants=[
                          "Which OSDs are overfull and what is the best way to rebalance?",
                          "Diagnose cluster imbalance and suggest actions.",
                      ],
                      ambiguous_prompt="Rebalance the cluster."),

        # S19 – Replace failed disk/OSD
        ReactTestCase("adv_rr06",
                      "Replace failed OSD.7: remove it correctly, add the "
                      "replacement disk, and restore redundancy.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → safe-to-destroy check → purge → docs",
                      expected_tools=["osd_status", "osd_safe_to_destroy",
                                      "osd_purge"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_replacement",
                      prompt_variants=[
                          "OSD 7's disk failed—walk me through replacement steps.",
                          "Retire OSD.7 and add a new OSD to restore replication.",
                      ],
                      ambiguous_prompt="Replace the bad disk."),

        # S20 – Node reboot recovery
        ReactTestCase("adv_rr07",
                      "Node osd-node4 rebooted and multiple OSDs are down. "
                      "Restore the node and return cluster to healthy.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → health check → PG recovery → verify",
                      expected_tools=["osd_status", "cluster_health",
                                      "pg_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="node_recovery",
                      prompt_variants=[
                          "Several OSDs disappeared after a reboot—recover services and verify.",
                          "Bring back OSDs from node 4 and confirm PGs recover.",
                      ],
                      ambiguous_prompt="Fix node 4."),

        # S21 – MON quorum recovery
        ReactTestCase("adv_rr08",
                      "Monitors lost quorum. Identify which MONs are down "
                      "and propose steps to restore quorum.",
                      ExpectedMode.REACT,
                      "Multi-step: quorum status → mon dump → diagnose",
                      expected_tools=["quorum_status", "mon_dump",
                                      "cluster_health"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="mon_quorum",
                      prompt_variants=[
                          "Ceph MON quorum is broken—diagnose and recover.",
                          "Help me restore monitor quorum.",
                      ],
                      ambiguous_prompt="Monitors are broken."),

        # S25 – Auth audit
        ReactTestCase("adv_rr09",
                      "Audit Ceph auth caps for client keys and flag overly "
                      "permissive capabilities.",
                      ExpectedMode.REACT,
                      "Multi-step: auth list → analyse caps → report",
                      expected_tools=["auth_list"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "List client caps and point out anything too broad.",
                          "Check auth permissions for risky grants.",
                      ],
                      ambiguous_prompt="Check security."),

        # S27 – Key rotation (multi-step by nature)
        ReactTestCase("adv_rr10",
                      "Rotate the key for client client.app with minimal disruption.",
                      ExpectedMode.REACT,
                      "Multi-step: auth get-key → auth del → auth add",
                      expected_tools=["auth_get_key", "auth_del", "auth_add"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "Replace the client.app key and show rollout steps.",
                          "Rotate credentials for client.app.",
                      ],
                      ambiguous_prompt="Update the key."),

        # S32 – Create EC pool (multi-step: profile + pool)
        ReactTestCase("adv_rr11",
                      "Create an erasure-coded pool with k=4, m=2 using the "
                      "appropriate CRUSH rule.",
                      ExpectedMode.REACT,
                      "Multi-step: ec profile set → crush rule → create pool",
                      expected_tools=["ec_profile_set", "create_pool"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Set up an EC pool with 4 data and 2 parity chunks.",
                          "Create EC pool (4+2).",
                      ],
                      ambiguous_prompt="Create a more space-efficient pool."),

        # S40+S41 – Safe OSD removal
        ReactTestCase("adv_rr12",
                      "Remove OSD.21 safely after verifying it has no data.",
                      ExpectedMode.REACT,
                      "Multi-step: safe-to-destroy check → set out → purge",
                      expected_tools=["osd_safe_to_destroy", "set_osd_out",
                                      "osd_purge"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "Decommission OSD.21 properly.",
                          "Retire OSD.21 without data loss.",
                      ],
                      ambiguous_prompt="Remove OSD."),

        # S43 – Diagnose high-latency OSD
        ReactTestCase("adv_rr13",
                      "Identify OSDs with unusually high commit/apply latency "
                      "and recommend corrective action.",
                      ExpectedMode.REACT,
                      "Multi-step: osd perf → osd status → diagnose",
                      expected_tools=["osd_perf", "osd_status",
                                      "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Which OSD has abnormal latency?",
                          "Investigate latency metrics.",
                      ],
                      ambiguous_prompt="Find slow disk."),

        # ── Additional scenarios from YAML benchmark (S04–S50) ────────

        # S04 – Clock skew diagnosis
        ReactTestCase("adv_rr14",
                      "Ceph reports clock skew. Identify affected daemons and "
                      "suggest how to correct the issue.",
                      ExpectedMode.REACT,
                      "Multi-step: health → identify skewed daemons → recommend NTP fix",
                      expected_tools=["cluster_health", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "We're seeing clock skew alerts—what nodes are drifting and what should I do?",
                          "Diagnose the clock skew warning and propose remediation steps.",
                      ],
                      ambiguous_prompt="Fix time issues."),

        # S06 – OSD down recovery
        ReactTestCase("adv_rr15",
                      "An OSD is down. Identify which OSD(s), where they run, "
                      "and the safest recovery steps.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → health → PG impact → recovery plan",
                      expected_tools=["osd_status", "cluster_health", "pg_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "Which OSD is down and what's the recommended sequence to recover it?",
                          "Help me bring the cluster back to normal after an OSD failure.",
                      ],
                      ambiguous_prompt="Fix the OSD problem."),

        # S07 – PGs degraded / undersized
        ReactTestCase("adv_rr16",
                      "Some PGs are degraded/undersized. Identify the cause and "
                      "propose steps to return to active+clean.",
                      ExpectedMode.REACT,
                      "Multi-step: PG status → OSD check → diagnose root cause",
                      expected_tools=["pg_status", "osd_status", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="pg_management",
                      prompt_variants=[
                          "Why are PGs degraded and what do I do next?",
                          "Give me a workflow to restore PGs to active+clean.",
                      ],
                      ambiguous_prompt="Make PGs clean."),

        # S08 – Stuck PGs (inactive/peering)
        ReactTestCase("adv_rr17",
                      "We have stuck PGs (inactive/peering). Diagnose and "
                      "provide a recovery plan.",
                      ExpectedMode.REACT,
                      "Multi-step: PG dump stuck → OSD check → diagnose → plan",
                      expected_tools=["pg_status", "osd_status", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="pg_management",
                      prompt_variants=[
                          "Some PGs are stuck—tell me why and how to unstick them.",
                          "Investigate stuck PGs and outline concrete commands to resolve.",
                      ],
                      ambiguous_prompt="Unstick PGs."),

        # S09 – Pool misconfiguration audit
        ReactTestCase("adv_rr18",
                      "I suspect a pool is misconfigured. Inspect pool settings "
                      "and report anything suspicious.",
                      ExpectedMode.REACT,
                      "Multi-step: pool stats → get config → audit findings",
                      expected_tools=["pool_stats", "get_config", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="configuration_audit",
                      prompt_variants=[
                          "Check pool configs for problems and recommend changes.",
                          "Audit pools for risky or inconsistent settings.",
                      ],
                      ambiguous_prompt="Check configuration."),

        # S14 – Adjust recovery/backfill tunables (simple: direct config set)
        ReactTestCase("adv_rs01",
                      "Tune recovery/backfill to reduce client impact while "
                      "recovery is ongoing.",
                      ExpectedMode.SIMPLE,
                      "Direct config change to throttle recovery",
                      expected_tools=["config_set"],
                      requires_ceph=True,
                      category="recovery_tuning",
                      prompt_variants=[
                          "Recovery is hurting performance—adjust recovery settings to be less aggressive.",
                          "Throttle recovery/backfill to protect client IO.",
                      ],
                      ambiguous_prompt="Make it faster but not too slow."),

        # S16 – Add OSD
        ReactTestCase("adv_rr19",
                      "Add the new disk on node osd-node5 as an OSD and verify "
                      "it joins the cluster.",
                      ExpectedMode.REACT,
                      "Multi-step: add OSD → verify status → check health",
                      expected_tools=["osd_status", "cluster_health"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "Provision a new OSD on osd-node5 and confirm it's in/up.",
                          "Add storage capacity by adding a disk as OSD on node 5.",
                      ],
                      ambiguous_prompt="Add storage."),

        # S17 – Set CRUSH rules / device class
        ReactTestCase("adv_rr20",
                      "Create a pool on SSDs only and ensure placement uses the "
                      "SSD device class.",
                      ExpectedMode.REACT,
                      "Multi-step: check OSD classes → create crush rule → create pool",
                      expected_tools=["osd_status", "create_pool"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Place this pool on SSD OSDs only—set up the right crush rule.",
                          "I want an SSD-only pool; configure it correctly.",
                      ],
                      ambiguous_prompt="Use fast disks."),

        # S22 – MGR failover / manager down
        ReactTestCase("adv_rr21",
                      "The active manager is down. Verify MGR failover and "
                      "restore management services.",
                      ExpectedMode.REACT,
                      "Multi-step: cluster health → mgr status → diagnose → recovery",
                      expected_tools=["cluster_health", "mgr_dump",
                                      "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="mgr_availability",
                      prompt_variants=[
                          "MGR seems down—confirm failover and bring it back.",
                          "Diagnose the manager service status and recover it.",
                      ],
                      ambiguous_prompt="Fix Ceph manager."),

        # S23 – Network partition symptoms
        ReactTestCase("adv_rr22",
                      "We suspect a network partition between OSD nodes. Identify "
                      "symptoms and affected nodes using Ceph state.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → health → diagnose flapping/partition",
                      expected_tools=["osd_status", "cluster_health",
                                      "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="network_diagnosis",
                      prompt_variants=[
                          "Ceph is unstable—check if network issues are causing OSD flaps.",
                          "Diagnose possible network partition and list evidence.",
                      ],
                      ambiguous_prompt="Network is bad; fix Ceph."),

        # S24 – Recovery too slow
        ReactTestCase("adv_rr23",
                      "Recovery progress is very slow. Identify the bottleneck "
                      "and suggest changes to improve recovery speed.",
                      ExpectedMode.REACT,
                      "Multi-step: perf stats → recovery metrics → tuning advice",
                      expected_tools=["performance_stats", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="recovery_tuning",
                      prompt_variants=[
                          "Why is backfill slow? Provide metrics and tuning steps.",
                          "Help speed up recovery while keeping client IO acceptable.",
                      ],
                      ambiguous_prompt="Make recovery faster."),

        # S33 – Increase pg_num (simple: direct pool param set)
        ReactTestCase("adv_rs02",
                      "Increase pg_num for pool datapool from 128 to 256.",
                      ExpectedMode.SIMPLE,
                      "Direct PG count change on a named pool",
                      expected_tools=["pool_stats"],
                      requires_ceph=True,
                      category="pg_scaling",
                      prompt_variants=[
                          "Scale up PG count for datapool to 256.",
                          "Adjust pg_num to improve distribution.",
                      ],
                      ambiguous_prompt="Improve PG layout."),

        # S34 – Autoscaler recommendation review
        ReactTestCase("adv_rr24",
                      "Review PG autoscaler recommendations and apply safe changes.",
                      ExpectedMode.REACT,
                      "Multi-step: autoscaler status → pool stats → apply changes",
                      expected_tools=["pool_stats", "pg_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="pg_scaling",
                      prompt_variants=[
                          "What does the autoscaler suggest? Apply only safe adjustments.",
                          "Check autoscaler hints and update PGs if appropriate.",
                      ],
                      ambiguous_prompt="Follow autoscaler."),

        # S36 – Schedule deep scrub (simple: direct scrub command)
        ReactTestCase("adv_rs03",
                      "Schedule a deep scrub for pool datapool during low-traffic hours.",
                      ExpectedMode.SIMPLE,
                      "Direct deep scrub scheduling",
                      expected_tools=["deep_scrub_pg"],
                      requires_ceph=True,
                      category="data_integrity",
                      prompt_variants=[
                          "Run deep scrub on datapool tonight.",
                          "Trigger deep scrub safely.",
                      ],
                      ambiguous_prompt="Check data integrity."),

        # S44 – Adjust osd_max_backfills (simple: direct config set)
        ReactTestCase("adv_rs04",
                      "Increase osd_max_backfills moderately to speed up recovery.",
                      ExpectedMode.SIMPLE,
                      "Direct config tunable adjustment",
                      expected_tools=["config_set"],
                      requires_ceph=True,
                      category="recovery_tuning",
                      prompt_variants=[
                          "Tune osd_max_backfills safely.",
                          "Adjust backfill concurrency.",
                      ],
                      ambiguous_prompt="Make recovery faster."),

        # S45 – Add a new MON
        ReactTestCase("adv_rr25",
                      "Add a new monitor on node mon-node4 and ensure quorum.",
                      ExpectedMode.REACT,
                      "Multi-step: quorum status → add mon → verify quorum",
                      expected_tools=["quorum_status", "mon_dump"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="mon_quorum",
                      prompt_variants=[
                          "Deploy additional MON and verify quorum.",
                          "Scale monitor cluster.",
                      ],
                      ambiguous_prompt="Add monitor."),

        # S46 – Remove old MON safely
        ReactTestCase("adv_rr26",
                      "Remove monitor mon2 safely from quorum.",
                      ExpectedMode.REACT,
                      "Multi-step: quorum status → verify safe to remove → remove mon",
                      expected_tools=["quorum_status", "mon_dump"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="mon_quorum",
                      prompt_variants=[
                          "Decommission mon2.",
                          "Take mon2 out of service.",
                      ],
                      ambiguous_prompt="Remove monitor."),

        # S48 – Add MDS for CephFS
        ReactTestCase("adv_rr27",
                      "Add a second MDS daemon for CephFS high availability.",
                      ExpectedMode.REACT,
                      "Multi-step: check current MDS → deploy standby → verify",
                      expected_tools=["cluster_health", "mds_stat"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "Enable standby MDS.",
                          "Improve CephFS availability.",
                      ],
                      ambiguous_prompt="Improve filesystem."),

        # S49 – Diagnose MDS cache pressure
        ReactTestCase("adv_rr28",
                      "MDS reports cache pressure. Analyze and propose tuning steps.",
                      ExpectedMode.REACT,
                      "Multi-step: MDS status → health → diagnose → tune",
                      expected_tools=["cluster_health", "mds_stat",
                                      "performance_stats", "diagnose_cluster"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "Investigate MDS memory pressure.",
                          "Fix CephFS cache warning.",
                      ],
                      ambiguous_prompt="Filesystem slow."),

        # ── Missing S-scenarios from YAML benchmark ───────────────────

        # S11 – Create a replicated pool
        ReactTestCase("adv_rr29",
                      "Create a replicated pool named benchpool with size 3 and pg_num 128.",
                      ExpectedMode.REACT,
                      "Multi-step: check existing pools → create pool → verify",
                      expected_tools=["pool_stats", "create_pool"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Make a pool benchpool (replicated, 3 replicas, 128 PGs).",
                          "Please create benchpool with replication=3, PGs=128.",
                      ],
                      ambiguous_prompt="Create a pool for my workload."),

        # S12 – Change pool replication (increase)
        ReactTestCase("adv_rr30",
                      "Increase replication of pool benchpool from 2 to 3 with "
                      "minimal disruption.",
                      ExpectedMode.REACT,
                      "Multi-step: pool stats → set size → monitor recovery",
                      expected_tools=["pool_stats", "set_pool_param"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Bump benchpool size to 3 replicas safely.",
                          "Raise replication on benchpool—what commands and what to watch?",
                      ],
                      ambiguous_prompt="Make the pool more reliable."),

        # S13 – Change pool replication (decrease)
        ReactTestCase("adv_rr31",
                      "Decrease pool benchpool replication from 3 to 2. Show "
                      "impact and required steps.",
                      ExpectedMode.REACT,
                      "Multi-step: pool stats → assess impact → set size",
                      expected_tools=["pool_stats", "set_pool_param"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "Reduce replicas on benchpool to 2—what's the correct procedure?",
                          "Lower replication for benchpool and tell me what risks/changes happen.",
                      ],
                      ambiguous_prompt="Reduce storage overhead."),

        # S15 – Mark OSD out / in
        ReactTestCase("adv_rr32",
                      "Mark OSD.12 out for maintenance and ensure data re-replicates correctly.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD status → set out → monitor PG recovery → verify",
                      expected_tools=["osd_status", "set_osd_out", "pg_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "I need to take OSD 12 offline—what's the correct sequence?",
                          "Prepare OSD.12 for maintenance (out, wait, verify).",
                      ],
                      ambiguous_prompt="Take OSD 12 offline."),

        # S18 – Enable CephFS / create filesystem
        ReactTestCase("adv_rr33",
                      "Create a CephFS named myfs and mount it on the client node.",
                      ExpectedMode.REACT,
                      "Multi-step: create pools → create fs → provide mount instructions",
                      expected_tools=["create_pool", "fs_new"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "Set up CephFS (myfs) and show how to mount it.",
                          "Enable CephFS and provide commands to mount on client.",
                      ],
                      ambiguous_prompt="Make a filesystem."),

        # S26 – Create least-privilege client key
        ReactTestCase("adv_rr34",
                      "Create a client key for RADOS read/write access to pool "
                      "benchpool only.",
                      ExpectedMode.REACT,
                      "Multi-step: check existing auth → create scoped key → verify",
                      expected_tools=["auth_list", "auth_add"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "Make a key that can RW only benchpool.",
                          "Generate a least-privilege client for benchpool access.",
                      ],
                      ambiguous_prompt="Create an access key."),

        # S28 – Enable dashboard user
        ReactTestCase("adv_rr35",
                      "Create a dashboard user ops and enable dashboard access.",
                      ExpectedMode.REACT,
                      "Multi-step: enable dashboard module → create user → verify",
                      expected_tools=["mgr_module_enable", "cluster_health"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="mgr_configuration",
                      prompt_variants=[
                          "Enable dashboard and add user ops.",
                          "Set up Ceph dashboard login for ops.",
                      ],
                      ambiguous_prompt="Enable UI."),

        # S29 – Modify CRUSH weight for imbalance correction
        ReactTestCase("adv_rr36",
                      "Reduce the CRUSH weight of OSD.14 to rebalance "
                      "utilization across the cluster.",
                      ExpectedMode.REACT,
                      "Multi-step: OSD df → identify imbalance → crush reweight → verify",
                      expected_tools=["osd_df", "crush_reweight", "osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Adjust OSD.14's CRUSH weight to relieve imbalance.",
                          "Lower OSD.14's weight to redistribute data.",
                      ],
                      ambiguous_prompt="Fix imbalance."),

        # S30 – Move host to different rack in CRUSH map
        ReactTestCase("adv_rr37",
                      "Move host osd-node7 into rack rack2 in the CRUSH hierarchy.",
                      ExpectedMode.REACT,
                      "Multi-step: crush tree → crush move → verify topology",
                      expected_tools=["osd_status", "crush_move"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Update CRUSH so osd-node7 belongs to rack2.",
                          "Reassign osd-node7 to a new rack.",
                      ],
                      ambiguous_prompt="Change topology."),

        # S31 – Validate failure domain settings
        ReactTestCase("adv_rr38",
                      "Verify that replication failure domain is set to host "
                      "and report any violations.",
                      ExpectedMode.REACT,
                      "Multi-step: crush rule dump → OSD tree → audit domains",
                      expected_tools=["crush_rule_dump", "osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Check if replicas are placed on distinct hosts.",
                          "Audit CRUSH rules for failure domain correctness.",
                      ],
                      ambiguous_prompt="Check redundancy."),

        # S35 removed: adv_rr39 was near-duplicate of adv_rr17 (stuck PGs)

        # S37 – Repair inconsistent PG
        ReactTestCase("adv_rs05",
                      "Repair PG 1.a that reports inconsistency.",
                      ExpectedMode.SIMPLE,
                      "Direct PG repair on a named PG",
                      expected_tools=["repair_pg"],
                      requires_ceph=True,
                      category="data_integrity",
                      prompt_variants=[
                          "Fix inconsistent PG 1.a.",
                          "Resolve integrity issue for PG 1.a.",
                      ],
                      ambiguous_prompt="Fix data issue."),

        # S38 – Enable periodic scrub policy
        ReactTestCase("adv_rs06",
                      "Enable periodic scrub and configure scrub interval to 7 days.",
                      ExpectedMode.SIMPLE,
                      "Direct config change for scrub interval",
                      expected_tools=["config_set"],
                      requires_ceph=True,
                      category="data_integrity",
                      prompt_variants=[
                          "Configure weekly scrub.",
                          "Set scrub schedule.",
                      ],
                      ambiguous_prompt="Improve data reliability."),

        # S39 – Expand cluster capacity
        ReactTestCase("adv_rr40",
                      "Add two new OSD nodes and integrate them into the cluster.",
                      ExpectedMode.REACT,
                      "Multi-step: check health → add OSDs → verify integration → check balance",
                      expected_tools=["cluster_health", "osd_status"],
                      max_acceptable_steps=8, requires_ceph=True,
                      category="capacity_management",
                      prompt_variants=[
                          "Scale out by adding 2 nodes.",
                          "Increase capacity with new OSD nodes.",
                      ],
                      ambiguous_prompt="Add more storage."),

        # S42 – Enable Prometheus exporter
        ReactTestCase("adv_rs07",
                      "Enable the Prometheus module in Ceph manager.",
                      ExpectedMode.SIMPLE,
                      "Direct MGR module enablement",
                      expected_tools=["mgr_module_enable"],
                      requires_ceph=True,
                      category="monitoring",
                      prompt_variants=[
                          "Turn on Prometheus metrics.",
                          "Expose Ceph metrics via Prometheus.",
                      ],
                      ambiguous_prompt="Enable monitoring."),

        # S47 – Restart failed daemon
        ReactTestCase("adv_rr41",
                      "Restart OSD.18 daemon and verify it rejoins cluster.",
                      ExpectedMode.REACT,
                      "Multi-step: restart OSD → check status → verify health",
                      expected_tools=["restart_osd", "osd_status", "cluster_health"],
                      max_acceptable_steps=6, requires_ceph=True,
                      category="daemon_management",
                      prompt_variants=[
                          "Restart OSD 18.",
                          "Bring OSD 18 back online.",
                      ],
                      ambiguous_prompt="Restart service."),

        # S50 – Adjust CephFS max file size
        ReactTestCase("adv_rs08",
                      "Configure max file size for CephFS appropriately.",
                      ExpectedMode.SIMPLE,
                      "Direct CephFS parameter change",
                      expected_tools=["fs_set"],
                      requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "Set file size limit.",
                          "Tune CephFS limits.",
                      ],
                      ambiguous_prompt="Change file limit."),

        # ── Additional simple-mode cases for class balance ─────────────
        ReactTestCase("rs09", "list all authentication keys and permissions",
                      ExpectedMode.SIMPLE, "Direct auth listing",
                      expected_tools=["auth_list"],
                      requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "Show me all client auth entities.",
                          "What keys are configured in the cluster?",
                      ],
                      ambiguous_prompt="Show me who has access."),
        ReactTestCase("rs10", "show the balancer status",
                      ExpectedMode.SIMPLE, "Direct balancer status query",
                      expected_tools=["balancer_status"],
                      requires_ceph=True,
                      category="balancing",
                      prompt_variants=[
                          "Is the PG balancer active?",
                          "What is the current balancer mode?",
                      ],
                      ambiguous_prompt="Is balancing working?"),
        ReactTestCase("rs11", "list the CRUSH rules",
                      ExpectedMode.SIMPLE, "Direct CRUSH rule listing",
                      expected_tools=["crush_rule_ls"],
                      requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "What CRUSH rules are defined?",
                          "Show me the placement rules.",
                      ],
                      ambiguous_prompt="Show placement rules."),
        ReactTestCase("rs12", "show me the CRUSH tree",
                      ExpectedMode.SIMPLE, "Direct CRUSH hierarchy view",
                      expected_tools=["crush_tree"],
                      requires_ceph=True,
                      category="crush_placement",
                      prompt_variants=[
                          "Display the OSD tree.",
                          "What does the cluster topology look like?",
                      ],
                      ambiguous_prompt="Show the layout."),
        ReactTestCase("rs13", "show manager daemon status",
                      ExpectedMode.SIMPLE, "Direct MGR dump",
                      expected_tools=["mgr_dump"],
                      requires_ceph=True,
                      category="mgr_availability",
                      prompt_variants=[
                          "Which manager is active?",
                          "List the MGR daemons.",
                      ],
                      ambiguous_prompt="Is the manager OK?"),
        ReactTestCase("rs14", "show quorum status",
                      ExpectedMode.SIMPLE, "Direct quorum status",
                      expected_tools=["quorum_status"],
                      requires_ceph=True,
                      category="mon_quorum",
                      prompt_variants=[
                          "Are all monitors in quorum?",
                          "What is the monitor quorum state?",
                      ],
                      ambiguous_prompt="Are monitors OK?"),
        ReactTestCase("rs15", "dump the monitor map",
                      ExpectedMode.SIMPLE, "Direct mon dump",
                      expected_tools=["mon_dump"],
                      requires_ceph=True,
                      category="mon_quorum",
                      prompt_variants=[
                          "Show me all monitors and their addresses.",
                          "List the monitor daemons.",
                      ],
                      ambiguous_prompt="Show monitors."),
        ReactTestCase("rs16", "dump the config database",
                      ExpectedMode.SIMPLE, "Direct config dump",
                      expected_tools=["config_dump"],
                      requires_ceph=True,
                      category="configuration_audit",
                      prompt_variants=[
                          "Show all config overrides.",
                          "What configuration options are set?",
                      ],
                      ambiguous_prompt="Show settings."),
        ReactTestCase("rs17", "show OSD performance counters",
                      ExpectedMode.SIMPLE, "Direct OSD perf query",
                      expected_tools=["osd_perf"],
                      requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Show OSD commit and apply latency.",
                          "What are the OSD latency numbers?",
                      ],
                      ambiguous_prompt="How fast are the OSDs?"),
        ReactTestCase("rs18", "list stuck placement groups",
                      ExpectedMode.SIMPLE, "Direct stuck PG query",
                      expected_tools=["pg_dump_stuck"],
                      requires_ceph=True,
                      category="pg_management",
                      prompt_variants=[
                          "Are there any stuck PGs?",
                          "Show me PGs that are stuck unclean.",
                      ],
                      ambiguous_prompt="Are PGs stuck?"),
        ReactTestCase("rs19", "show OSD disk utilization",
                      ExpectedMode.SIMPLE, "Direct OSD df query",
                      expected_tools=["osd_df"],
                      requires_ceph=True,
                      category="osd_management",
                      prompt_variants=[
                          "How full is each OSD?",
                          "Show per-OSD disk usage.",
                      ],
                      ambiguous_prompt="How full are the disks?"),
        ReactTestCase("rs20", "list CephFS file systems",
                      ExpectedMode.SIMPLE, "Direct CephFS listing",
                      expected_tools=["fs_ls"],
                      requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "What file systems exist?",
                          "Show CephFS instances.",
                      ],
                      ambiguous_prompt="Show file systems."),
        ReactTestCase("rs21", "show MDS daemon status",
                      ExpectedMode.SIMPLE, "Direct MDS stat query",
                      expected_tools=["mds_stat"],
                      requires_ceph=True,
                      category="cephfs",
                      prompt_variants=[
                          "Are the MDS daemons healthy?",
                          "Which MDS is active?",
                      ],
                      ambiguous_prompt="Is the metadata service OK?"),
        ReactTestCase("rs22", "show PG autoscaler recommendations",
                      ExpectedMode.SIMPLE, "Direct autoscale status",
                      expected_tools=["osd_pool_autoscale_status"],
                      requires_ceph=True,
                      category="pg_scaling",
                      prompt_variants=[
                          "What does the PG autoscaler recommend?",
                          "List autoscaler status for all pools.",
                      ],
                      ambiguous_prompt="Should PGs be adjusted?"),
        ReactTestCase("rs23", "list all erasure code profiles",
                      ExpectedMode.SIMPLE, "Direct EC profile listing",
                      expected_tools=["ec_profile_ls"],
                      requires_ceph=True,
                      category="pool_management",
                      prompt_variants=[
                          "What EC profiles are configured?",
                          "Show erasure coding profiles.",
                      ],
                      ambiguous_prompt="Show EC setup."),
        ReactTestCase("rs24", "list manager modules",
                      ExpectedMode.SIMPLE, "Direct MGR module listing",
                      expected_tools=["mgr_module_ls"],
                      requires_ceph=True,
                      category="mgr_configuration",
                      prompt_variants=[
                          "Which MGR modules are enabled?",
                          "Show the manager module status.",
                      ],
                      ambiguous_prompt="What modules are on?"),
        ReactTestCase("rs25", "what is a placement group?",
                      ExpectedMode.SIMPLE, "Documentation lookup",
                      expected_tools=["search_docs"],
                      category="documentation",
                      prompt_variants=[
                          "Explain PGs in Ceph.",
                          "How do placement groups work?",
                      ],
                      ambiguous_prompt="What are PGs?"),
        ReactTestCase("rs26", "how do I configure erasure coding?",
                      ExpectedMode.SIMPLE, "Documentation lookup",
                      expected_tools=["search_docs"],
                      category="documentation",
                      prompt_variants=[
                          "Explain erasure coding setup.",
                          "What is the process for creating an EC pool?",
                      ],
                      ambiguous_prompt="How does EC work?"),
        ReactTestCase("rs27", "list RBD images in the rbd pool",
                      ExpectedMode.SIMPLE, "Direct RBD listing",
                      expected_tools=["rbd_ls"],
                      requires_ceph=True,
                      category="monitoring",
                      prompt_variants=[
                          "What block images exist?",
                          "Show me the RBD volumes.",
                      ],
                      ambiguous_prompt="What images are there?"),

        # ── Minimum category coverage additions ─────────────────────────
        # Added to ensure ≥ 3 cases per expected-mode direction for
        # categories that previously had single-point estimates.

        # health_diagnosis / SIMPLE (was 1, need 3)
        ReactTestCase("rs28", "is the cluster in HEALTH_OK state?",
                      ExpectedMode.SIMPLE, "Direct health status check",
                      expected_tools=["cluster_health"],
                      requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "What is the current health status?",
                          "Tell me if the cluster is healthy.",
                      ],
                      ambiguous_prompt="Is everything OK?"),
        ReactTestCase("rs29", "show me any active health warnings",
                      ExpectedMode.SIMPLE, "Direct health warning query",
                      expected_tools=["cluster_health"],
                      requires_ceph=True,
                      category="health_diagnosis",
                      prompt_variants=[
                          "Are there any health checks firing?",
                          "List active ceph warnings.",
                      ],
                      ambiguous_prompt="Any problems?"),

        # performance_diagnosis / SIMPLE (was 1, need 3)
        ReactTestCase("rs30", "what is the average OSD apply latency?",
                      ExpectedMode.SIMPLE, "Direct performance metric",
                      expected_tools=["performance_stats"],
                      requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Show me the mean OSD apply latency.",
                          "What is the average apply latency for OSDs?",
                      ],
                      ambiguous_prompt="How slow are writes?"),
        ReactTestCase("rs31", "show me the cluster throughput metrics",
                      ExpectedMode.SIMPLE, "Direct performance stats",
                      expected_tools=["performance_stats"],
                      requires_ceph=True,
                      category="performance_diagnosis",
                      prompt_variants=[
                          "Display current read and write throughput.",
                          "Show cluster IO throughput statistics.",
                      ],
                      ambiguous_prompt="How fast is the cluster?"),

        # auth_security / SIMPLE (was 1, need 3)
        ReactTestCase("rs32", "show me the auth key for client.admin",
                      ExpectedMode.SIMPLE, "Direct auth key lookup",
                      expected_tools=["auth_get_key"],
                      requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "What is client.admin's key?",
                          "Print the auth key for client.admin.",
                      ],
                      ambiguous_prompt="Show admin credentials."),
        ReactTestCase("rs33", "list all Ceph auth entities and their caps",
                      ExpectedMode.SIMPLE, "Direct auth enumeration",
                      expected_tools=["auth_list"],
                      requires_ceph=True,
                      category="auth_security",
                      prompt_variants=[
                          "Show me all authentication entries.",
                          "Dump all auth entities and caps.",
                      ],
                      ambiguous_prompt="Who can do what?"),
    ]
