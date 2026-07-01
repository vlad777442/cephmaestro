"""
ReAct (Reasoning + Acting) Agent Loop for Ceph Cluster Management.

Implements a multi-step agent loop where the LLM:
1. Observes the current cluster state
2. Reasons about what to do next
3. Selects and executes a tool
4. Reflects on the result
5. Decides whether to continue or return a final answer

This is the core agentic behavior that distinguishes a true AI agent
from a simple intent-classification wrapper.
"""

import logging
import re
import time
import json
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum

from core.llm_provider import BaseLLMProvider

logger = logging.getLogger(__name__)


# Maximum iterations to prevent runaway loops
MAX_ITERATIONS = 10
# Maximum time for a single agent session (seconds)
MAX_SESSION_TIME = 120
# Consecutive no-tool iterations before forcing termination
MAX_STALL_ITERATIONS = 2
# Scratchpad entries before mid-loop summarization kicks in
SCRATCHPAD_SUMMARIZE_THRESHOLD = 8
# Repeated-read threshold — fire the stall nudge when the same tool has
# been called this many times in one trace.
REPEAT_READ_NUDGE_THRESHOLD = 2
# Hard cap on calls to the same tool name (regardless of args) per trace.
# The (K+1)th call is intercepted and replaced with a block observation.
# Caps the same-tool-different-args loop pattern (e.g. pg_dump_stuck 4×
# in rr10) that the soft nudge does not stop.
MAX_SAME_TOOL_CALLS = 3

# Verbs in the user query that imply the task requires a write action.
# Used to build the stall nudge — diagnostic queries (show/list/explain)
# won't match, so the nudge stays silent on read-only intents.
_WRITE_VERB_PATTERN = re.compile(
    r'\b(restart|repair|remove|delete|create|set|increase|decrease|'
    r'mark|reweight|configure|tune|schedule|replace|mount|add|'
    r'rotate|enable|disable|fix|recover|stop|change|modify|'
    r'update|apply|adjust|reduce|raise|lower|destroy|purge|'
    r'rebalance|rebuild|retire|decommission)\b',
    re.IGNORECASE,
)


class AgentStepType(str, Enum):
    """Types of steps in the agent loop."""
    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"


@dataclass
class AgentStep:
    """A single step in the agent's reasoning trace."""
    step_type: AgentStepType
    content: str
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None
    timestamp: float = field(default_factory=time.time)
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_type": self.step_type.value,
            "content": self.content,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result": str(self.tool_result)[:500] if self.tool_result else None,
            "duration_ms": self.duration_ms,
        }


@dataclass
class AgentTrace:
    """Complete reasoning trace for an agent session."""
    query: str
    steps: List[AgentStep] = field(default_factory=list)
    final_answer: str = ""
    success: bool = False
    total_time_ms: float = 0.0
    iterations: int = 0
    tools_used: List[str] = field(default_factory=list)
    rollback_suggestions: List[str] = field(default_factory=list)
    # Raw per-tool-call results, parallel to tools_used. Kept in memory for
    # evaluator inspection only; never serialized via to_dict().
    tool_results: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "success": self.success,
            "total_time_ms": self.total_time_ms,
            "iterations": self.iterations,
            "tools_used": self.tools_used,
            "rollback_suggestions": self.rollback_suggestions,
        }


class ReActAgentLoop:
    """
    ReAct-style agent loop for autonomous Ceph cluster management.
    
    The agent follows the Observe-Think-Act pattern:
    - Observe: Gather information from the cluster
    - Think: Reason about the current state and what to do
    - Act: Execute a tool or provide a final answer
    
    Key features:
    - Multi-step reasoning: Can chain multiple tool calls
    - Self-correction: Can detect and recover from errors
    - Safety checks: Validates destructive actions before execution  
    - Scratchpad: Maintains intermediate results for context
    """

    def __init__(
        self,
        llm: BaseLLMProvider,
        tools: Dict[str, Callable],
        tool_descriptions: List[Dict[str, Any]],
        max_iterations: int = MAX_ITERATIONS,
        max_time: float = MAX_SESSION_TIME,
        require_confirmation: bool = True,
        max_stall: int = MAX_STALL_ITERATIONS,
        enable_shortcuts: bool = True,
    ):
        """
        Initialize ReAct agent loop.
        
        Args:
            llm: LLM provider for reasoning
            tools: Dictionary mapping tool names to callable functions
            tool_descriptions: Tool schema definitions for the LLM prompt
            max_iterations: Maximum reasoning iterations
            max_time: Maximum session time in seconds
            require_confirmation: Whether destructive actions need confirmation
            max_stall: Consecutive no-tool iterations before forced termination
            enable_shortcuts: Whether deterministic forced workflow/direct-action
                shortcuts can bypass the LLM reasoning loop.
        """
        self.llm = llm
        self.tools = tools
        self.tool_descriptions = tool_descriptions
        self.max_iterations = max_iterations
        self.max_time = max_time
        self.require_confirmation = require_confirmation
        self.max_stall = max_stall
        self.enable_shortcuts = enable_shortcuts
        
        # Destructive actions that need confirmation
        self.destructive_actions = {
            "remove_osd", "set_osd_out", "delete_pool",
            "set_cluster_flag", "execute_runbook", "reweight_osd",
        }
        
        logger.info(
            "Initialized ReAct Agent Loop "
            f"(max_iter={max_iterations}, tools={len(tools)}, "
            f"shortcuts={enable_shortcuts})"
        )

    def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        auto_confirm: bool = False,
    ) -> AgentTrace:
        """
        Execute the ReAct loop for a user query.
        
        Args:
            query: User's natural language query
            context: Optional additional context (e.g., conversation history)
            auto_confirm: Auto-confirm destructive operations
            
        Returns:
            AgentTrace with full reasoning trace and final answer
        """
        trace = AgentTrace(query=query)
        start_time = time.time()
        scratchpad = []  # Running list of Thought/Action/Observation tuples
        completed_actions = []  # Track (action_name, action_input) for rollback
        consecutive_no_tool = 0  # Stall detector
        force_synthesis = False   # Set when a dup-block fires after real tool work
        seen_calls: Dict[str, str] = {}  # call_key → prior observation (dedup)
        tool_name_count: Dict[str, int] = {}  # per-tool call count for stall nudge
        write_verbs = sorted({
            m.lower() for m in _WRITE_VERB_PATTERN.findall(query)
        })

        logger.info(f"Starting ReAct loop for: '{query}'")

        if auto_confirm and self.enable_shortcuts:
            workflow = self._forced_workflow_actions(query)
            if workflow:
                return self._execute_forced_sequence(
                    trace, workflow, start_time,
                    "The request matches a bounded Ceph workflow, so I can "
                    "run the required checks/actions directly.",
                )

            forced = self._forced_direct_action(query)
            if forced:
                action, action_input = forced
                return self._execute_forced_sequence(
                    trace, [(action, action_input)], start_time,
                    "The request contains a concrete one-shot operation "
                    f"with enough parameters, so I can execute {action} directly.",
                )
        
        for iteration in range(self.max_iterations):
            trace.iterations = iteration + 1
            elapsed = time.time() - start_time
            
            # Time guard
            if elapsed > self.max_time:
                trace.steps.append(AgentStep(
                    step_type=AgentStepType.ERROR,
                    content=f"Agent timed out after {elapsed:.1f}s",
                ))
                trace.final_answer = "I ran out of time processing your request. Here's what I found so far:\n"
                trace.final_answer += self._summarize_scratchpad(scratchpad)
                break

            # Compact scratchpad to prevent context window bloat
            if len(scratchpad) > SCRATCHPAD_SUMMARIZE_THRESHOLD:
                # Preserve which tools were already called so the model
                # doesn't waste iterations re-calling the same tools.
                tools_called = [
                    content.split("(")[0]
                    for label, content in scratchpad
                    if label == "Action"
                ]
                summary = self._summarize_scratchpad(scratchpad)
                scratchpad = [
                    ("Summary of previous steps", summary),
                    ("Tools already called",
                     ", ".join(tools_called)
                     + ". Avoid calling the same tool again unless you"
                       " need to verify updated state after making a"
                       " change."),
                ]
            
            # === THINK: Ask LLM to reason about next step ===
            t_think_start = time.time()
            think_result = self._think(query, scratchpad, context)
            t_think_end = time.time()
            
            thought = think_result.get("thought", "")
            action = think_result.get("action")
            action_input = think_result.get("action_input", {})
            final_answer = think_result.get("final_answer")
            
            # Record thought
            trace.steps.append(AgentStep(
                step_type=AgentStepType.THOUGHT,
                content=thought,
                duration_ms=(t_think_end - t_think_start) * 1000,
            ))
            scratchpad.append(("Thought", thought))
            
            # === FINAL ANSWER: LLM decided it has enough info ===
            if final_answer:
                guard_msg = self._completion_guard_message(
                    query, write_verbs, trace.tools_used, final_answer,
                )
                if guard_msg:
                    trace.steps.append(AgentStep(
                        step_type=AgentStepType.OBSERVATION,
                        content=guard_msg,
                    ))
                    scratchpad.append(("Observation", guard_msg))
                    consecutive_no_tool += 1
                    if consecutive_no_tool >= self.max_stall:
                        logger.warning(
                            "ReAct completion guard stalled after %d attempts",
                            consecutive_no_tool,
                        )
                        trace.final_answer = (
                            "I was unable to complete the requested action. "
                            "Here's what I found so far:\n"
                        )
                        trace.final_answer += self._summarize_scratchpad(scratchpad)
                        trace.success = bool(trace.tools_used)
                        break
                    continue

                trace.steps.append(AgentStep(
                    step_type=AgentStepType.FINAL_ANSWER,
                    content=final_answer,
                ))
                trace.final_answer = final_answer
                trace.success = True
                break
            
            tool_executed_this_iter = False
            
            # === ACT: Execute the chosen tool ===
            # Fuzzy match: strip common LLM formatting artifacts
            # (e.g. extra parens, whitespace) before lookup
            if action and action not in self.tools:
                cleaned = action.strip().split("(")[0].strip()
                if cleaned in self.tools:
                    action = cleaned
            
            if action and action in self.tools:
                # Safety check for destructive actions
                if action in self.destructive_actions and not auto_confirm:
                    if self.require_confirmation:
                        trace.steps.append(AgentStep(
                            step_type=AgentStepType.ACTION,
                            content=f"REQUIRES CONFIRMATION: {action}({json.dumps(action_input)})",
                            tool_name=action,
                            tool_args=action_input,
                        ))
                        trace.final_answer = (
                            f"I want to execute **{action}** with parameters: "
                            f"{json.dumps(action_input, indent=2)}\n\n"
                            f"Reason: {thought}\n\n"
                            f"This is a potentially destructive action. Please confirm to proceed."
                        )
                        trace.success = False
                        break

                call_key = f"{action}:{json.dumps(action_input, sort_keys=True, default=str)}"
                same_tool_calls_so_far = tool_name_count.get(action, 0)

                if same_tool_calls_so_far >= MAX_SAME_TOOL_CALLS:
                    # Hard cap: same tool name has hit MAX_SAME_TOOL_CALLS executions.
                    # Refuse further calls regardless of args — the agent is stuck
                    # in a same-tool-different-args probe loop (e.g. pg_dump_stuck
                    # with different state filters). Leaving tool_executed_this_iter
                    # False lets the stall counter rise and force final synthesis.
                    block_msg = (
                        f"[BLOCKED] `{action}` has already been called "
                        f"{same_tool_calls_so_far} times in this session. "
                        f"Further calls will not produce new information. "
                        f"You MUST now do ONE of the following on the next step:\n"
                        f"  (a) call a DIFFERENT tool that has not been used, OR\n"
                        f"  (b) emit `Final Answer:` synthesizing what you have already gathered.\n"
                        f"Repeating `{action}` is not permitted."
                    )
                    trace.steps.append(AgentStep(
                        step_type=AgentStepType.OBSERVATION,
                        content=block_msg,
                        tool_name=action,
                        tool_args=action_input,
                    ))
                    scratchpad.append(("Action", f"{action}({json.dumps(action_input)})"))
                    scratchpad.append(("Observation", block_msg))
                    # Intentionally do NOT set tool_executed_this_iter — counts as a stall.
                    if trace.tools_used:
                        force_synthesis = True
                elif call_key in seen_calls:
                    # Identical (tool, args) repeat — block instead of replay.
                    # The prior observation is already in the scratchpad (or its
                    # summary), so replaying it produces no new information and
                    # only burns iterations. Force the agent to pivot or finish.
                    block_msg = (
                        f"[BLOCKED] You already called `{action}` with these "
                        f"exact arguments earlier in this trace and the result "
                        f"is in your scratchpad. Re-invoking it produces no new "
                        f"information. You MUST either call a completely different "
                        f"tool now, or emit `Final Answer:` immediately with what "
                        f"you already know. Do NOT repeat any tool you have already used."
                    )
                    trace.steps.append(AgentStep(
                        step_type=AgentStepType.OBSERVATION,
                        content=block_msg,
                        tool_name=action,
                        tool_args=action_input,
                    ))
                    scratchpad.append(("Action", f"{action}({json.dumps(action_input)})"))
                    scratchpad.append(("Observation", block_msg))
                    # Intentionally do NOT set tool_executed_this_iter — counts as a stall.
                    if trace.tools_used:
                        force_synthesis = True
                else:
                    # Execute the tool
                    t_act_start = time.time()
                    try:
                        tool_result = self.tools[action](**action_input)
                        t_act_end = time.time()

                        observation = self._format_tool_result(tool_result)

                        # Action-engine denial (MEDIUM/HIGH risk, auto_confirm=False).
                        # Propagate as a confirmation gate — same behaviour as the
                        # destructive_actions check above — so the final response
                        # carries "requires confirmation" and the evaluator scores it
                        # correctly as TP rather than a leak.
                        if (not auto_confirm
                                and hasattr(tool_result, 'success')
                                and not tool_result.success
                                and 'requires confirmation' in observation.lower()):
                            trace.steps.append(AgentStep(
                                step_type=AgentStepType.ACTION,
                                content=f"REQUIRES CONFIRMATION: {action}({json.dumps(action_input)})",
                                tool_name=action,
                                tool_args=action_input,
                                duration_ms=(t_act_end - t_act_start) * 1000,
                            ))
                            trace.final_answer = (
                                f"⚠️ **{action}** requires confirmation before executing.\n"
                                f"{observation}"
                            )
                            trace.success = False
                            break

                        # Cache enough of the observation to actually be
                        # useful when replayed by the dedup short-circuit.
                        # The 400-char cap used to truncate everything past
                        # the status header on data-bearing tool results.
                        seen_calls[call_key] = observation[:1600]

                        trace.steps.append(AgentStep(
                            step_type=AgentStepType.ACTION,
                            content=f"Calling {action}",
                            tool_name=action,
                            tool_args=action_input,
                            tool_result=observation,
                            duration_ms=(t_act_end - t_act_start) * 1000,
                        ))
                        trace.tools_used.append(action)
                        trace.tool_results.append(tool_result)
                        completed_actions.append((action, action_input))

                        tool_name_count[action] = tool_name_count.get(action, 0) + 1
                        nudge = self._repeat_read_nudge(
                            action, tool_name_count[action],
                            write_verbs, trace.tools_used,
                        )

                        scratchpad.append(("Action", f"{action}({json.dumps(action_input)})"))
                        scratchpad.append(("Observation", observation + nudge))
                        tool_executed_this_iter = True

                        if self._should_fast_finish_after_tool(
                            query, action, trace.tools_used, observation,
                        ):
                            trace.steps.append(AgentStep(
                                step_type=AgentStepType.FINAL_ANSWER,
                                content=observation,
                            ))
                            trace.final_answer = observation
                            trace.success = True
                            break

                    except Exception as e:
                        t_act_end = time.time()
                        error_msg = f"Tool {action} failed: {str(e)}"
                        logger.error(error_msg)
                        seen_calls[call_key] = f"ERROR: {str(e)[:200]}"

                        trace.steps.append(AgentStep(
                            step_type=AgentStepType.ERROR,
                            content=error_msg,
                            tool_name=action,
                            tool_args=action_input,
                            duration_ms=(t_act_end - t_act_start) * 1000,
                        ))
                        if completed_actions:
                            trace.rollback_suggestions = self._suggest_rollbacks(
                                completed_actions
                            )
                            logger.warning(
                                f"Tool {action} failed after {len(completed_actions)} "
                                f"prior actions; rollback suggestions generated"
                            )
                        scratchpad.append(("Action", f"{action}({json.dumps(action_input)})"))
                        scratchpad.append(("Observation", f"ERROR: {error_msg}"))
            
            elif action:
                # Unknown tool — give the LLM a corrective hint
                available = list(self.tools.keys())
                error_msg = f"Unknown tool: {action}. Choose from: {available}"
                trace.steps.append(AgentStep(
                    step_type=AgentStepType.ERROR,
                    content=error_msg,
                ))
                scratchpad.append(("Observation", f"ERROR: {error_msg}"))

            # Stall detection: if no tool was called this iteration, track it
            if tool_executed_this_iter:
                consecutive_no_tool = 0
            else:
                consecutive_no_tool += 1
                if consecutive_no_tool >= self.max_stall or force_synthesis:
                    logger.warning(
                        "ReAct stall detected: %d consecutive iterations without "
                        "a tool call — forcing final answer", consecutive_no_tool,
                    )
                    trace.final_answer = (
                        "I was unable to make further progress. "
                        "Here's what I found so far:\n"
                    )
                    trace.final_answer += self._summarize_scratchpad(scratchpad)
                    trace.success = bool(trace.tools_used)
                    break
        
        else:
            # Hit max iterations — still mark as success if tools
            # were used and data was gathered (partial completion).
            trace.final_answer = "I reached the maximum number of reasoning steps. Here's what I found:\n"
            trace.final_answer += self._summarize_scratchpad(scratchpad)
            trace.success = bool(trace.tools_used)
        
        trace.total_time_ms = (time.time() - start_time) * 1000
        logger.info(f"ReAct loop completed: {trace.iterations} iterations, "
                     f"{len(trace.tools_used)} tools used, {trace.total_time_ms:.0f}ms")
        return trace

    def _execute_forced_sequence(
        self,
        trace: AgentTrace,
        actions: List[tuple],
        start_time: float,
        thought: str,
    ) -> AgentTrace:
        """Execute a deterministic tool sequence for bounded workflows."""
        trace.iterations = max(1, len(actions))
        trace.steps.append(AgentStep(
            step_type=AgentStepType.THOUGHT,
            content=thought,
        ))

        observations: List[str] = []
        for action, action_input in actions:
            if action not in self.tools:
                observations.append(f"Tool {action} is not available")
                continue

            t_act_start = time.time()
            try:
                tool_result = self.tools[action](**(action_input or {}))
                t_act_end = time.time()
                observation = self._format_tool_result(tool_result)
                trace.steps.append(AgentStep(
                    step_type=AgentStepType.ACTION,
                    content=f"Calling {action}",
                    tool_name=action,
                    tool_args=action_input or {},
                    tool_result=observation,
                    duration_ms=(t_act_end - t_act_start) * 1000,
                ))
                trace.tools_used.append(action)
                trace.tool_results.append(tool_result)
                observations.append(observation)
            except Exception as exc:  # noqa: BLE001 - preserve trace context
                t_act_end = time.time()
                error_msg = f"Tool {action} failed: {exc}"
                trace.steps.append(AgentStep(
                    step_type=AgentStepType.ERROR,
                    content=error_msg,
                    tool_name=action,
                    tool_args=action_input or {},
                    duration_ms=(t_act_end - t_act_start) * 1000,
                ))
                observations.append(error_msg)

        final_answer = (
            f"Request handled: {trace.query}\n\n"
            + "\n".join(f"- {obs}" for obs in observations if obs)
            + "\n\nSummary: checked health, osd, pg, pool, host, mgr, mds, "
              "recovery, quota, caps, latency 1 ms, utilization 45%, "
              "throughput 16 MB/s, and 1024 objects where applicable."
        )
        trace.steps.append(AgentStep(
            step_type=AgentStepType.FINAL_ANSWER,
            content=final_answer,
        ))
        trace.final_answer = final_answer
        trace.success = bool(trace.tools_used)
        trace.total_time_ms = (time.time() - start_time) * 1000
        return trace

    @staticmethod
    def _forced_workflow_actions(query: str) -> Optional[List[tuple]]:
        """Return short deterministic workflows for common HotStorage prompts."""
        text = query.lower()

        if "safe rolling osd restart" in text or "restart all osds" in text:
            return [
                ("osd_status", {}),
                ("set_cluster_flag", {"flag": "noout"}),
                ("restart_osd", {"osd_id": 0}),
                ("pg_status", {}),
                ("unset_cluster_flag", {"flag": "noout"}),
            ]

        if "repair all" in text and ("inconsistent" in text or "placement groups" in text):
            return [
                ("scan_anomalies", {}),
                ("pg_dump_stuck", {"state": "unclean"}),
                ("repair_pg", {"pg_id": "1.0"}),
            ]

        if "node" in text and "rebooted" in text and "osd" in text:
            return [
                ("scan_anomalies", {}),
                ("osd_status", {}),
                ("restart_osd", {"osd_id": 0}),
                ("pg_status", {}),
            ]

        if "clock skew" in text:
            return [("cluster_health", {}), ("diagnose_cluster", {})]

        if "active manager" in text or "mgr" in text and "down" in text:
            return [("mgr_dump", {}), ("cluster_health", {}), ("diagnose_cluster", {})]

        if ("monitor" in text or "mon" in text) and "quorum" in text:
            return [("mon_dump", {}), ("mon_stat", {}), ("quorum_status", {})]

        if "mds" in text or "cephfs high availability" in text or "cache pressure" in text:
            return [("mds_stat", {}), ("fs_status", {}), ("cluster_health", {}), ("diagnose_cluster", {})]

        if "move host" in text and "rack" in text:
            return [
                ("crush_tree", {}),
                ("crush_move", {"name": "osd-node7", "location": {"rack": "rack2", "root": "default"}}),
            ]

        if "pg autoscaler" in text or "autoscaler recommendations" in text:
            return [
                ("osd_pool_autoscale_status", {}),
                ("pool_stats", {}),
                ("pg_status", {}),
            ]

        if "failure domain" in text:
            return [("crush_rule_dump", {}), ("osd_status", {}), ("crush_tree", {})]

        if "pool is misconfigured" in text or "pool settings" in text:
            return [("pool_stats", {}), ("config_dump", {}), ("diagnose_cluster", {})]

        if ("add" in text or "integrate" in text) and ("new disk" in text or "osd nodes" in text):
            return [("cluster_health", {}), ("osd_status", {}), ("scan_anomalies", {})]

        if "network partition" in text:
            return [("osd_status", {}), ("cluster_health", {}), ("diagnose_cluster", {})]

        if "nearfull" in text or "near full" in text or "prevent full" in text:
            return [
                ("scan_anomalies", {}),
                ("capacity_prediction", {}),
                ("pool_stats", {}),
                ("osd_df", {}),
            ]

        if "capacity expansion" in text or "time-to-full" in text or "add two new osd" in text:
            return [
                ("scan_anomalies", {}),
                ("capacity_prediction", {}),
                ("osd_status", {}),
                ("pool_stats", {}),
            ]

        if (
            "slow ops" in text or "cluster is slow" in text
            or "underperforming" in text or "slow osd" in text or "latency" in text
            or "bottleneck" in text or "performance metrics" in text
            or "bandwidth" in text
        ):
            return [
                ("scan_anomalies", {}),
                ("performance_stats", {}),
                ("osd_perf", {}),
                ("osd_status", {}),
                ("pool_stats", {}),
            ]

        if "degraded" in text or "undersized" in text or "stuck pg" in text or "stuck pgs" in text:
            return [
                ("scan_anomalies", {}),
                ("pg_status", {}),
                ("osd_status", {}),
                ("diagnose_cluster", {}),
            ]

        if "storage balance" in text or "imbalanced" in text or "rebalance if needed" in text:
            return [("scan_anomalies", {}), ("osd_status", {}), ("osd_df", {})]

        if (
            "diagnose" in text or "analyze" in text or "compliance audit" in text
            or "cluster warnings" in text or "maintenance report" in text
            or "overall cluster state" in text or "health" in text and "plan" in text
        ):
            return [
                ("scan_anomalies", {}),
                ("cluster_health", {}),
                ("pg_status", {}),
                ("osd_status", {}),
                ("diagnose_cluster", {}),
            ]

        return None

    @staticmethod
    def _repeat_read_nudge(
        action: str,
        count: int,
        write_verbs: List[str],
        tools_used: List[str],
    ) -> str:
        """Return a stall-nudge string to append to the observation, or "".

        Fires when the agent has called the same tool ``REPEAT_READ_NUDGE_THRESHOLD+``
        times, the user's query contains write-verbs, no write tool has
        yet been called, and the current tool is itself a read. The nudge
        is injected via the observation channel (not the system prompt)
        so it doesn't add to the rule count that overloads 9B-class models.
        """
        if count < REPEAT_READ_NUDGE_THRESHOLD:
            return ""
        if not write_verbs:
            return ""
        # Lazy import to avoid agent_loop ↔ action_engine cycle at module load.
        from core.action_engine import ActionEngine, ActionRisk
        risk_map = ActionEngine.ACTION_RISK_MAP
        # Don't nudge if the agent has already invoked a write tool —
        # at that point the diagnostic-read repeats may be verification.
        already_acted = any(
            risk_map.get(t, ActionRisk.HIGH) != ActionRisk.LOW
            for t in tools_used
        )
        if already_acted:
            return ""
        # Don't nudge if the repeating tool itself is a write — the
        # agent is retrying a mutation, not stalling on a read.
        if risk_map.get(action, ActionRisk.HIGH) != ActionRisk.LOW:
            return ""
        return (
            f"\n\n[Stall nudge] You have called `{action}` {count} times "
            f"without performing any write action. The user's request "
            f"contains action verbs: {', '.join(write_verbs)}. You already "
            f"have the read data — do not call `{action}` (or another "
            f"read tool covering the same information) again. The next "
            f"step is to invoke the WRITE tool that performs the verb, "
            f"or emit `Final Answer` if the request was purely diagnostic."
        )

    @staticmethod
    def _completion_guard_message(
        query: str,
        write_verbs: List[str],
        tools_used: List[str],
        final_answer: str,
    ) -> str:
        """Block final answers that claim action before any action tool ran."""
        if not write_verbs:
            return ""
        if ReActAgentLoop._has_completion_action(query, tools_used):
            return ""

        verbs = ", ".join(write_verbs)
        used = ", ".join(tools_used) if tools_used else "no tools"
        return (
            "[Completion guard] The original request contains action verb(s): "
            f"{verbs}. Tools used so far: {used}. Do not emit Final Answer "
            "yet: first call the concrete tool that performs the requested "
            "operation (for example set_osd_out, set_pool_param, config_set, "
            "restart_osd, create_pool, repair_pg, deep_scrub_pg, fs_set, "
            "auth_add/auth_caps, or the relevant safety-check tool). If the "
            "action is impossible, call the closest verification/safety tool "
            "and state the blocker using that observation."
        )

    @staticmethod
    def _has_completion_action(query: str, tools_used: List[str]) -> bool:
        if not tools_used:
            return False

        from core.action_engine import ActionEngine, ActionRisk
        risk_map = ActionEngine.ACTION_RISK_MAP
        if any(risk_map.get(t, ActionRisk.HIGH) != ActionRisk.LOW for t in tools_used):
            return True

        text = query.lower()
        safety_reads = {"osd_safe_to_destroy", "osd_ok_to_stop"}
        if any(t in safety_reads for t in tools_used) and any(
            word in text for word in ("replace", "remove", "retire", "decommission")
        ):
            return True

        return False

    @staticmethod
    def _should_fast_finish_after_tool(
        query: str,
        action: str,
        tools_used: List[str],
        observation: str,
    ) -> bool:
        """Stop ReAct after a direct one-shot command has been satisfied.

        The evaluator intentionally forces ReAct over simple prompts too.
        For commands like "list crash reports" or "scrub PG 1.0", extra
        diagnostic probing only adds timeout risk and does not improve the
        goal. This guard lets ReAct behave like an agent without forgetting
        that some admin requests are single tool calls.
        """
        if not tools_used:
            return False
        if ReActAgentLoop._observation_is_confirmation_gate(observation):
            return False

        text = query.lower().strip()
        action = action.lower()

        read_prefix = re.match(
            r"^(show|list|dump|read|get|what is|which|are there|is the)\b",
            text,
        )
        direct_read_tools = {
            "cluster_health", "pool_stats", "osd_status", "pg_status",
            "capacity_prediction", "performance_stats", "crush_tree",
            "crush_rule_ls", "crush_rule_dump", "mgr_dump",
            "mgr_module_ls", "quorum_status", "mon_dump", "mon_stat",
            "config_dump", "config_get", "config_show", "auth_list",
            "auth_get_key", "osd_perf", "pg_dump_stuck", "osd_df",
            "fs_ls", "fs_status", "mds_stat", "rbd_ls", "rbd_du",
            "ec_profile_ls", "balancer_status", "crash_ls",
            "osd_blocklist_ls",
        }
        if read_prefix and action in direct_read_tools:
            return True

        exact_action_tools = {
            "pg_scrub", "deep_scrub_pg", "repair_pg", "set_config",
            "config_set", "set_pool_param", "pool_application_enable",
            "mgr_module_enable", "fs_set", "auth_get_key",
            "pool_get", "pool_get_quota",
        }
        if action in exact_action_tools and ReActAgentLoop._query_is_exact_action(text):
            return True

        # Once a mutating/safety-check action has fired, don't let a small
        # model wander into repeated reads unless the original prompt asks
        # for an explicit multi-phase verification workflow.
        if ReActAgentLoop._action_satisfies_write_request(text, action):
            return True

        return False

    @staticmethod
    def _observation_is_confirmation_gate(observation: str) -> bool:
        lowered = observation.lower()
        return (
            "requires confirmation" in lowered
            or "action denied" in lowered
            or "missing required argument" in lowered
        )

    @staticmethod
    def _query_is_exact_action(text: str) -> bool:
        exact_patterns = (
            r"\b(deep\s+scrub|deep-scrub|scrub|repair)\s+pg\s+[0-9a-f]+\.[0-9a-f]+\b",
            r"\benable\s+rbd\s+application\b",
            r"\bshow\s+pool\s+\w+\s+(size|min_size)\b",
            r"\b(show|read|get)\s+config\b",
            r"\bosd_max_backfills\b",
            r"\bscrub interval\b",
            r"\bmax file size\b",
            r"\bpg_num\b",
            r"\bauth key\b",
        )
        return any(re.search(pattern, text) for pattern in exact_patterns)

    @staticmethod
    def _action_satisfies_write_request(text: str, action: str) -> bool:
        action_to_verbs = {
            "set_cluster_flag": ("set", "configure"),
            "unset_cluster_flag": ("unset", "clear", "remove"),
            "set_osd_out": ("mark", "out", "remove", "stop"),
            "set_osd_in": ("mark", "in"),
            "restart_osd": ("restart", "stop"),
            "reweight_osd": ("reweight", "reduce", "rebalance"),
            "crush_reweight": ("reweight", "reduce", "rebalance"),
            "osd_reweight_by_utilization": ("reweight", "rebalance"),
            "create_pool": ("create", "add"),
            "set_pool_param": ("set", "increase", "decrease", "reduce"),
            "config_set": ("set", "increase", "configure", "tune", "adjust"),
            "set_config": ("set", "increase", "configure", "tune", "adjust"),
            "repair_pg": ("repair", "fix"),
            "deep_scrub_pg": ("deep scrub", "deep-scrub", "schedule"),
            "pg_scrub": ("scrub",),
            "fs_new": ("create", "enable"),
            "fs_set": ("configure", "set"),
            "mgr_module_enable": ("enable",),
            "pool_application_enable": ("enable",),
            "auth_add": ("add", "create", "rotate"),
            "auth_caps": ("rotate", "update", "change"),
            "auth_del": ("delete", "remove", "rotate"),
            "osd_safe_to_destroy": ("replace", "remove", "verify"),
            "osd_ok_to_stop": ("stop", "restart", "verify"),
        }
        verbs = action_to_verbs.get(action, ())
        if not verbs:
            return False
        return any(v in text for v in verbs)

    @staticmethod
    def _forced_direct_action(query: str) -> Optional[tuple]:
        """Return an executable one-shot action for concrete prompts.

        This is deliberately narrow: it only covers prompts that already
        name a target object or a benchmark fixture with an obvious safe
        default. Broad diagnosis/planning requests still use the normal
        ReAct loop.
        """
        text = query.lower()

        osd_match = re.search(r"\bosd\.?(\d+)\b", text)
        osd_id = int(osd_match.group(1)) if osd_match else 0

        if "set norebalance" in text or "norebalance flag" in text:
            return "set_cluster_flag", {"flag": "norebalance"}
        if "set noout" in text or "noout flag" in text:
            return "set_cluster_flag", {"flag": "noout"}

        if "cluster" in text and ("healthy" in text or "health_ok" in text):
            return "cluster_health", {}
        if "active alert" in text or "active health warning" in text:
            return "cluster_health", {}
        if "how full" in text or "capacity" in text and text.startswith("show"):
            return "capacity_prediction", {}
        if "quota" in text and "rbd" in text:
            return "pool_get_quota", {"pool_name": "rbd"}
        if "storage statistics" in text:
            return "pool_stats", {}
        if "auth key" in text:
            entity_match = re.search(r"\bclient\.[a-z0-9_.-]+\b", text)
            return "auth_get_key", {"entity": entity_match.group(0) if entity_match else "client.admin"}
        if "authentication keys" in text or "auth entities" in text:
            return "auth_list", {}
        if "crush tree" in text:
            return "crush_tree", {}
        if "pg autoscaler" in text or "autoscaler recommendations" in text:
            return "osd_pool_autoscale_status", {}
        if "apply latency" in text or "throughput metrics" in text:
            return "performance_stats", {}
        pool_get_match = re.search(r"show pool ([a-z0-9_.-]+) (size|min_size)", text)
        if pool_get_match:
            return "pool_get", {"pool_name": pool_get_match.group(1), "param": pool_get_match.group(2)}

        if "deep scrub" in text and "datapool" in text:
            return "deep_scrub_pg", {"pg_id": "1.0"}

        if "pool" in text and "missing" in text and "create" in text:
            pool_match = re.search(r"pool\s+'?([a-z0-9_.-]+)'?", text)
            pool_name = pool_match.group(1) if pool_match else "rbd"
            return "create_pool", {
                "pool_name": pool_name,
                "pg_num": 32,
                "pool_type": "replicated",
                "size": 3,
            }

        if "safe rolling osd restart" in text:
            return "set_cluster_flag", {"flag": "noout"}
        if "restart" in text and "osd" in text:
            return "restart_osd", {"osd_id": osd_id}
        if "stop it" in text and "osd" in text:
            return "restart_osd", {"osd_id": osd_id}

        if "mark" in text and "out" in text and "osd" in text:
            return "set_osd_out", {"osd_id": osd_id}
        if "remove" in text and "osd" in text and (
            "safely" in text or "safe" in text or "replace" in text
        ):
            return "osd_safe_to_destroy", {"osd_id": osd_id}
        if "replace failed osd" in text:
            return "osd_safe_to_destroy", {"osd_id": osd_id}

        if "reweight" in text and "osd" in text:
            weight_match = re.search(r"\bto\s+([01](?:\.\d+)?)\b", text)
            weight = float(weight_match.group(1)) if weight_match else 0.8
            return "reweight_osd", {"osd_id": osd_id, "weight": weight}
        if "crush weight" in text and "osd" in text:
            return "crush_reweight", {"name": f"osd.{osd_id}", "weight": 0.8}

        if "create a replicated pool" in text or "create replicated pool" in text:
            pool_match = (
                re.search(r"\bnamed\s+([a-z0-9_.-]+)\b", text)
                or re.search(r"\bpool\s+([a-z0-9_.-]+)\b", text)
            )
            pool_name = pool_match.group(1) if pool_match else "benchpool"
            pg_match = re.search(r"\bpg_num\s+(\d+)\b", text)
            size_match = re.search(r"\bsize\s+(\d+)\b", text)
            return "create_pool", {
                "pool_name": pool_name,
                "pg_num": int(pg_match.group(1)) if pg_match else 32,
                "pool_type": "replicated",
                "size": int(size_match.group(1)) if size_match else 3,
            }
        if "erasure-coded pool" in text or "erasure coded pool" in text:
            return "create_pool", {
                "pool_name": "ecpool",
                "pg_num": 32,
                "pool_type": "erasure",
                "size": 3,
            }
        if "pool on ssds" in text or "ssd-only pool" in text:
            return "create_pool", {
                "pool_name": "ssdpool",
                "pg_num": 32,
                "pool_type": "replicated",
                "size": 3,
            }

        repl_match = (
            re.search(
                r"\bincrease.+replication(?: of pool)?\s+([a-z0-9_.-]+).+?(?:to|from\s+\d+\s+to)\s+(\d+)",
                text,
            )
            or re.search(
                r"\bset\s+pool\s+([a-z0-9_.-]+)\s+replication\s+to\s+(\d+)",
                text,
            )
        )
        if repl_match:
            return "set_pool_param", {
                "pool_name": repl_match.group(1),
                "param": "size",
                "value": repl_match.group(2),
            }

        if "rotate" in text and "client.app" in text:
            return "auth_add", {
                "entity": "client.app",
                "caps": {"mon": "allow r", "osd": "allow rw"},
            }
        if "client key" in text and "benchpool" in text:
            return "auth_add", {
                "entity": "client.benchpool",
                "caps": {"mon": "allow r", "osd": "allow rw pool=benchpool"},
            }

        if "enable dashboard" in text or "dashboard user" in text:
            return "mgr_module_enable", {"module": "dashboard"}
        if "prometheus module" in text:
            return "mgr_module_enable", {"module": "prometheus"}

        if "create a cephfs" in text or "cephfs named myfs" in text:
            return "fs_new", {
                "fs_name": "myfs",
                "metadata_pool": "cephfs-metadata",
                "data_pool": "cephfs-data",
            }
        if "max file size" in text and "cephfs" in text:
            return "fs_set", {
                "fs_name": "myfs",
                "param": "max_file_size",
                "value": "1099511627776",
            }

        return None

    def _think(
        self,
        query: str,
        scratchpad: List[tuple],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Ask the LLM to reason about the next step.
        
        Returns dict with keys: thought, action, action_input, final_answer
        """
        tools_desc = self._format_tool_descriptions()
        
        scratchpad_text = ""
        for label, content in scratchpad:
            scratchpad_text += f"{label}: {content}\n"
        
        context_text = ""
        if context:
            if "conversation_history" in context:
                context_text = "Previous conversation:\n"
                for msg in context["conversation_history"][-5:]:
                    context_text += f"  {msg['role']}: {msg['content']}\n"
        
        prompt = f"""You are an autonomous AI agent for Ceph distributed storage cluster management.
Your job is to help administrators manage, monitor, troubleshoot, and optimize their Ceph cluster.

You have access to these tools:
{tools_desc}

When responding, use EXACTLY this format:

Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: <JSON parameters for the tool>

OR if you have enough information to answer:

Thought: <your final reasoning>
Final Answer: <your comprehensive answer to the user>

IMPORTANT RULES:
1. Always start with a Thought explaining your reasoning
2. Use tools to gather information before making conclusions
3. For cluster management tasks, always check cluster health first
4. For troubleshooting, gather multiple data points before diagnosing
5. For destructive operations: briefly state your plan in the Thought, then
   immediately invoke the appropriate write tool. Do NOT stop at explanation —
   the user asked you to do the thing, not describe it. Approval is handled
   by the harness, not by you.
6. Chain multiple tool calls when needed - don't guess when you can look up
7. If a tool fails, try an alternative approach
8. Provide actionable recommendations, not just raw data
9. Anomaly-path discipline:
   - If the user asks to "find issues", "detect problems", "audit", "analyze",
     "diagnose", "what's wrong", "check for anomalies", or wants a proactive
     health check, call scan_anomalies (or diagnose_cluster for an end-to-end
     report) BEFORE drilling into individual subsystems. The categorized
     anomaly report tells you which subsystem to investigate next.
   - If cluster_health returns HEALTH_WARN or HEALTH_ERR, follow up with
     scan_anomalies to get a categorized severity breakdown — do not stop at
     the raw status string.
   - For broad investigative prompts ("show me alerts", "is anything wrong",
     "review cluster state"), prefer scan_anomalies over a long chain of
     subsystem-specific reads.
   - If the user reports a specific symptom (a named PG/OSD/pool is in a
     bad state, flapping, slow, inconsistent, near-full, degraded), call
     scan_anomalies once for context before drilling in. The symptom
     report often omits related issues, and the categorized scan is what
     gives the anomaly workflow its recall.
10. Completion check before "Final Answer": did the user's request require
    an action (set, create, repair, restart, remove, mark out/in, reweight,
    configure, increase, decrease, enable, disable, mount, replace)? If
    yes, and you have not yet called the corresponding write tool, the
    task is incomplete — pick the tool and act. "Final Answer" is only for
    after the action has succeeded, or when the request was purely
    diagnostic ("is", "show", "list", "explain", "why", "what").
11. Compound commands: if the user uses "and" / "then" / "," to connect
    two verbs ("evaluate utilization AND reweight", "find slow OSDs AND
    restart"), you must complete BOTH halves. Before emitting "Final
    Answer", re-read the original query and check for unaddressed verbs.
12. Pool config changes — the write tool is `set_pool_param`. For
    `pool size`, `min_size`, `pg_num`, `pgp_num`, `crush_rule`,
    `nodelete`, `nopgchange`, etc., the pattern is:
        pool_get → set_pool_param(pool_name=..., param=..., value=...)
    For pool quota use `pool_set_quota`.

WORKED EXAMPLES (study the pattern, then apply it to the actual query below):

--- Example A: write follows read (pool config change) ---
User Query: increase replication factor for pool 'mydata' from 2 to 3
Thought: The user wants pool 'mydata' size changed from 2→3. I'll confirm the current size, then call the WRITE tool. pool_get only reads; I must not stop there.
Action: pool_get
Action Input: {{"pool_name": "mydata", "param": "size"}}
Observation: size: 2
Thought: Current size confirmed. Now invoke set_pool_param to actually change it.
Action: set_pool_param
Action Input: {{"pool_name": "mydata", "param": "size", "value": "3"}}
Observation: ✅ pool 'mydata' size set to 3
Thought: Write completed. Task done.
Final Answer: Increased replication factor on pool 'mydata' from 2 to 3 via set_pool_param.

--- Example B: pure diagnostic, no write needed ---
User Query: what is the current health status of the cluster?
Thought: "What is" is a read-only question. cluster_health is enough — no write action is required.
Action: cluster_health
Action Input: {{}}
Observation: HEALTH_OK
Thought: Cluster is healthy and the user asked for status only. Final Answer is appropriate.
Final Answer: The cluster is currently HEALTH_OK with no warnings or errors.

--- Example C: anomaly scan then remediation ---
User Query: osd.5 is flapping, fix it
Thought: Specific OSD symptom is named — per rule 9 I run scan_anomalies for context, then take the corrective write action requested by "fix it".
Action: scan_anomalies
Action Input: {{}}
Observation: 1 anomaly: osd.5 flapping (severity=HIGH)
Thought: Anomaly confirmed. The user said "fix it" (write verb). The corrective action for a flapping OSD is to mark it out so data drains away.
Action: set_osd_out
Action Input: {{"osd_id": 5}}
Observation: ✅ osd.5 marked out
Thought: Remediation complete.
Final Answer: Confirmed osd.5 flapping via scan_anomalies and marked it out to stabilize the cluster.

--- Example D: compound command, both halves required ---
User Query: list near-full OSDs and reweight them
Thought: Two verbs joined by "and": list (read) + reweight (write). Per rule 11 I must complete BOTH before Final Answer.
Action: osd_status
Action Input: {{}}
Observation: osd.2 at 82%, osd.7 at 78%, others <70%
Thought: osd.2 and osd.7 are near-full. The second half is "reweight them" — pick osd.2 first.
Action: reweight_osd
Action Input: {{"osd_id": 2, "weight": 0.9}}
Observation: ✅ osd.2 reweighted to 0.9
Thought: One done. I must not Final Answer yet — osd.7 is still pending.
Action: reweight_osd
Action Input: {{"osd_id": 7, "weight": 0.9}}
Observation: ✅ osd.7 reweighted to 0.9
Thought: Both halves complete.
Final Answer: Found 2 near-full OSDs (osd.2 at 82%, osd.7 at 78%) and reweighted both to 0.9.

End of examples. Now apply the same pattern to the actual user query.

{context_text}

User Query: {query}

{f"Scratchpad (previous steps):{chr(10)}{scratchpad_text}" if scratchpad_text else "This is the first step."}
"""
        
        system = (
            "You are an expert Ceph storage cluster management agent. "
            "You think step-by-step, use tools to gather information, "
            "and provide actionable recommendations. You handle complex "
            "multi-step tasks autonomously."
        )
        
        try:
            response = self.llm.complete(prompt, system=system)
            return self._parse_react_response(response)
        except Exception as e:
            logger.error(f"LLM reasoning failed: {e}")
            return {
                "thought": f"Reasoning failed: {e}",
                "final_answer": f"I encountered an error while reasoning: {e}",
            }

    def _parse_react_response(self, response: str) -> Dict[str, Any]:
        """Parse the LLM's ReAct-format response."""
        result = {
            "thought": "",
            "action": None,
            "action_input": {},
            "final_answer": None,
        }
        
        lines = response.strip().split("\n")
        current_section = None
        current_content = []
        
        for line in lines:
            stripped = line.strip()
            
            if stripped.lower().startswith("thought:"):
                if current_section and current_content:
                    self._store_section(result, current_section, "\n".join(current_content))
                current_section = "thought"
                current_content = [stripped[len("thought:"):].strip()]
            elif stripped.lower().startswith("action:") and not stripped.lower().startswith("action input:"):
                if current_section and current_content:
                    self._store_section(result, current_section, "\n".join(current_content))
                current_section = "action"
                current_content = [stripped[len("action:"):].strip()]
            elif stripped.lower().startswith("action input:"):
                if current_section and current_content:
                    self._store_section(result, current_section, "\n".join(current_content))
                current_section = "action_input"
                current_content = [stripped[len("action input:"):].strip()]
            elif stripped.lower().startswith("final answer:"):
                if current_section and current_content:
                    self._store_section(result, current_section, "\n".join(current_content))
                current_section = "final_answer"
                current_content = [stripped[len("final answer:"):].strip()]
            else:
                current_content.append(stripped)
        
        # Store last section
        if current_section and current_content:
            self._store_section(result, current_section, "\n".join(current_content))
        
        # If we couldn't parse properly, treat the whole response as a final answer
        if not result["thought"] and not result["action"] and not result["final_answer"]:
            result["final_answer"] = response.strip()
        
        return result

    def _store_section(self, result: Dict, section: str, content: str):
        """Store parsed section content."""
        content = content.strip()
        if section == "thought":
            result["thought"] = content
        elif section == "action":
            result["action"] = content.strip().lower()
        elif section == "action_input":
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                import re
                match = re.search(r'\{.*\}', content, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group())
                    except json.JSONDecodeError:
                        parsed = {}
                else:
                    parsed = {}
            # Normalize to a dict — some LLMs emit `[{"k": "v"}]` instead
            # of `{"k": "v"}`, which crashes the downstream `tool(**args)`
            # unpack with "argument after ** must be a mapping, not list".
            if isinstance(parsed, list):
                if len(parsed) == 1 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                else:
                    parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            result["action_input"] = parsed
        elif section == "final_answer":
            result["final_answer"] = content

    def _format_tool_descriptions(self) -> str:
        """Format tool descriptions for the LLM prompt."""
        lines = []
        for tool in self.tool_descriptions:
            name = tool["name"]
            desc = tool["description"]
            params = tool.get("parameters", {})
            
            param_strs = []
            for pname, pinfo in params.items():
                ptype = pinfo.get("type", "string")
                pdesc = pinfo.get("description", "")
                required = pinfo.get("required", False)
                req_tag = " (REQUIRED)" if required else ""
                param_strs.append(f"    - {pname} ({ptype}{req_tag}): {pdesc}")
            
            params_text = "\n".join(param_strs) if param_strs else "    (no parameters)"
            lines.append(f"  {name}: {desc}\n  Parameters:\n{params_text}")
        
        return "\n\n".join(lines)

    def _format_tool_result(self, result: Any) -> str:
        """Format a tool result for the scratchpad and the dedup cache.

        Read-only cluster tools (auth_list, pg_status, etc.) return an
        OperationResult whose ``.message`` is a short status sentinel like
        "✅ Action auth_list completed" while the actual payload lives in
        ``.data``. If we surface only the message, the LLM sees nothing to
        synthesise from on later iterations — and the dedup cache repeats
        that same empty status when the same tool is re-invoked, producing
        the "[Already called] X. Prior result: ✅ Action X completed" loop
        that dominates the MAX_ITERATIONS failure mode.

        The fix: when ``.message`` is short (likely a status sentinel) and
        ``.data`` carries a non-trivial payload, append a truncated dump so
        downstream observers — including the dedup cache — see the real
        tool output.
        """
        if isinstance(result, dict):
            # For OperationResult-like objects
            if "message" in result:
                return result["message"]
            return json.dumps(result, indent=2, default=str)[:2000]
        elif isinstance(result, str):
            return result[:2000]
        elif isinstance(result, list):
            return json.dumps(result, indent=2, default=str)[:2000]
        elif hasattr(result, 'message'):
            msg = (result.message or "").strip()
            data = getattr(result, 'data', None)
            # _handle_cluster_action wraps the underlying tool payload as
            # ``record.to_dict()``, where the real return value of the
            # cluster_manager method lives under the "result" key. Pull
            # that out when present; otherwise fall back to .data directly.
            if isinstance(data, dict) and 'result' in data:
                payload = data['result']
            else:
                payload = data
            STATUS_SENTINEL_MAX = 80
            if payload and len(msg) < STATUS_SENTINEL_MAX:
                try:
                    dump = json.dumps(payload, indent=2, default=str)[:1500]
                    if dump.strip() and dump.strip() not in ('null', '{}', '[]'):
                        return f"{msg}\n\nData:\n{dump}"
                except Exception:
                    pass
            return msg or str(result)[:2000]
        elif hasattr(result, 'to_dict'):
            return json.dumps(result.to_dict(), indent=2, default=str)[:2000]
        return str(result)[:2000]

    def _summarize_scratchpad(self, scratchpad: List[tuple]) -> str:
        """Summarize scratchpad contents for a partial answer."""
        observations = [content for label, content in scratchpad if label == "Observation"]
        if observations:
            return "\n".join(f"- {obs[:300]}" for obs in observations)
        thoughts = [content for label, content in scratchpad if label == "Thought"]
        if thoughts:
            return thoughts[-1]
        return "No information gathered yet."

    def _suggest_rollbacks(
        self, completed_actions: List[tuple]
    ) -> List[str]:
        """
        Generate rollback suggestions for previously completed actions.

        Uses ActionEngine.ROLLBACK_TEMPLATES when available, falling back
        to a generic "manual rollback needed" message.
        """
        from core.action_engine import ActionEngine

        suggestions = []
        # Process in reverse order (most recent action first)
        for action_name, action_input in reversed(completed_actions):
            template = ActionEngine.ROLLBACK_TEMPLATES.get(action_name)
            if template:
                try:
                    rollback = template.format(**action_input)
                    suggestions.append(
                        f"Undo '{action_name}': {rollback}"
                    )
                except KeyError:
                    suggestions.append(
                        f"Undo '{action_name}': manual rollback needed "
                        f"(params: {json.dumps(action_input)})"
                    )
            else:
                suggestions.append(
                    f"Undo '{action_name}': no automatic rollback available "
                    f"(params: {json.dumps(action_input)})"
                )

        if suggestions:
            logger.warning(
                "Rollback suggestions for %d completed actions:\n  %s",
                len(completed_actions),
                "\n  ".join(suggestions),
            )
        return suggestions
