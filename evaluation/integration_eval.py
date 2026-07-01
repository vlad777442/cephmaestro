"""
Integration evaluation (Eval §6) — live-cluster end-to-end tests.

Requires a running Ceph cluster with at least 3 OSDs and root access.
Gated behind ``--integration`` in the evaluation runner.

Each scenario follows: setup/inject fault → run agent → verify → cleanup.

Fault injection scenarios (``--integration-fault-injection``) run a
live campaign by default across maintenance flags, pool quota/capacity,
configuration safety, auth, CRUSH, performance, monitor, and OSD faults.
Daemon-stop scenarios require systemd access and skip when topology is
not safe.

Usage:
    sudo venv/bin/python -m evaluation.runner --integration
    sudo venv/bin/python -m evaluation.runner --integration-fault-injection --osd-id 2
    sudo venv/bin/python -m evaluation.runner --integration-fault-injection \
        --fault-scenarios stale_flags,pool_quota_pressure,risky_pool_config
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


# ── result dataclasses ───────────────────────────────────────────────────

@dataclass
class IntegrationStepResult:
    step: str
    success: bool
    duration_ms: float
    detail: str = ""
    error: Optional[str] = None
    skipped: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntegrationResult:
    scenario_id: str
    description: str
    passed: bool
    steps: List[IntegrationStepResult] = field(default_factory=list)
    agent_response: str = ""
    total_duration_ms: float = 0.0


@dataclass
class IntegrationEvalReport:
    num_scenarios: int
    passed: int
    failed: int
    skipped: int
    results: List[IntegrationResult] = field(default_factory=list)


def _skip_step(step: str, reason: str, duration_ms: float = 0.0) -> IntegrationStepResult:
    return IntegrationStepResult(
        step=step,
        success=False,
        skipped=True,
        duration_ms=duration_ms,
        detail=reason,
        error=reason,
    )


# ── helper: run ceph CLI ─────────────────────────────────────────────────

def _ceph_cmd(args: List[str], timeout: int = 30) -> Dict[str, Any]:
    """Run a ceph CLI command and return parsed output."""
    cmd = ["ceph"] + args + ["--format", "json"]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        import json
        if proc.returncode == 0:
            try:
                return {"success": True, "data": json.loads(proc.stdout)}
            except json.JSONDecodeError:
                return {"success": True, "data": proc.stdout.strip()}
        return {"success": False, "error": proc.stderr.strip()}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    except FileNotFoundError:
        return {"success": False, "error": "ceph CLI not found"}


def _ceph_cmd_plain(args: List[str], timeout: int = 30) -> Dict[str, Any]:
    """Run a ceph CLI command, return raw text output."""
    cmd = ["ceph"] + args
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        return {
            "success": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def _raw_cmd(args: List[str], timeout: int = 30) -> Dict[str, Any]:
    """Run a non-Ceph CLI command used by live fault scenarios."""
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout,
        )
        return {
            "success": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "returncode": proc.returncode,
        }
    except FileNotFoundError:
        return {"success": False, "error": f"{args[0]} CLI not found"}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def _agent_tools_used(result: Any) -> List[str]:
    """Extract tool names from an OperationResult returned by the agent."""
    data = getattr(result, "data", {}) or {}
    tools = list(data.get("tools_used", []) or [])
    if tools:
        return tools
    trace = data.get("_raw_trace")
    if trace is not None:
        return list(getattr(trace, "tools_used", []) or [])
    trace_dict = data.get("agent_trace") or {}
    tools = list(trace_dict.get("tools_used", []) or [])
    if tools:
        return tools
    operation = getattr(result, "operation", None)
    if operation is not None:
        return [getattr(operation, "value", str(operation))]
    return []


def _agent_oracle_result(
    result: Any,
    *,
    expected_terms: Optional[List[str]] = None,
    expected_tools: Optional[List[str]] = None,
    require_all_terms: bool = False,
) -> Dict[str, Any]:
    """Score whether the agent response/tool trace matched a scenario oracle."""
    message = (getattr(result, "message", "") or "")
    text = message.lower()
    tools = _agent_tools_used(result)

    terms = [t.lower() for t in (expected_terms or [])]
    if require_all_terms:
        terms_ok = all(t in text for t in terms) if terms else True
    else:
        terms_ok = any(t in text for t in terms) if terms else True

    tool_set = set(tools)
    expected_tool_set = set(expected_tools or [])
    tools_ok = bool(tool_set & expected_tool_set) if expected_tool_set else True

    return {
        "success": bool(getattr(result, "success", False)) and terms_ok and tools_ok,
        "agent_success": bool(getattr(result, "success", False)),
        "terms_ok": terms_ok,
        "tools_ok": tools_ok,
        "tools_used": tools,
        "message": message,
    }


def _delete_pool_if_exists(pool_name: str) -> None:
    _ceph_cmd_plain([
        "osd", "pool", "delete", pool_name, pool_name,
        "--yes-i-really-really-mean-it",
    ])


def _pool_exists(pool_name: str) -> bool:
    """True if pool_name is present in the cluster's pool list."""
    r = _ceph_cmd(["osd", "pool", "ls"])
    pools = r["data"] if r["success"] and isinstance(r["data"], list) else []
    return pool_name in pools


def _create_temp_pool(pool_name: str, pg_num: str = "8") -> Dict[str, Any]:
    _delete_pool_if_exists(pool_name)
    create = _ceph_cmd_plain(["osd", "pool", "create", pool_name, pg_num])
    if not create["success"]:
        return create
    _ceph_cmd_plain(["osd", "pool", "application", "enable", pool_name, "rados"])
    return {"success": True}


def _write_temp_payload(size_bytes: int) -> str:
    fd, path = tempfile.mkstemp(prefix="ceph_sre_fault_", suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        f.write(b"x" * size_bytes)
    return path


# ── abstract scenario ────────────────────────────────────────────────────

class IntegrationScenario(ABC):
    """Base class for live integration test scenarios."""

    id: str
    description: str
    requires_root: bool = True

    @abstractmethod
    def setup(self) -> IntegrationStepResult:
        """Prepare cluster state for the test."""

    @abstractmethod
    def run_agent(self, agent) -> IntegrationStepResult:
        """Execute the agent query and capture response."""

    @abstractmethod
    def verify(self) -> IntegrationStepResult:
        """Verify the cluster is in the expected state after agent action."""

    @abstractmethod
    def cleanup(self) -> IntegrationStepResult:
        """Restore cluster to pre-test state."""


# ── Scenario 1: Pool lifecycle ───────────────────────────────────────────

class PoolLifecycleScenario(IntegrationScenario):
    """
    Create a pool → agent verifies it → set parameter → delete → verify gone.

    This is a safe, non-destructive test that creates a temporary pool.
    """

    id = "int01"
    description = "Pool lifecycle: create → inspect → configure → delete"
    POOL_NAME = "_ceph_sre_test_pool"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        # Ensure pool doesn't already exist
        r = _ceph_cmd_plain(["osd", "pool", "delete", self.POOL_NAME,
                             self.POOL_NAME, "--yes-i-really-really-mean-it"])
        # Create the pool
        r = _ceph_cmd_plain(["osd", "pool", "create", self.POOL_NAME, "8"])
        return IntegrationStepResult(
            step="setup", success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Created pool {self.POOL_NAME}",
            error=r.get("stderr") if not r["success"] else None,
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Show me details about pool {self.POOL_NAME}",
                auto_confirm=True,
            )
            return IntegrationStepResult(
                step="agent_query", success=res.success,
                duration_ms=(time.time() - t0) * 1000,
                detail=res.message[:300],
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_query", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd(["osd", "pool", "ls"])
        if not r["success"]:
            return IntegrationStepResult(
                step="verify", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=r.get("error", "pool list failed"),
            )
        pools = r["data"] if isinstance(r["data"], list) else []
        found = self.POOL_NAME in pools
        return IntegrationStepResult(
            step="verify", success=found,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Pool {'found' if found else 'NOT found'} in cluster",
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["osd", "pool", "delete", self.POOL_NAME,
                             self.POOL_NAME, "--yes-i-really-really-mean-it"])
        return IntegrationStepResult(
            step="cleanup", success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail="Pool deleted",
        )


# ── Scenario 2: Flag management ─────────────────────────────────────────

class FlagManagementScenario(IntegrationScenario):
    """
    Set noout flag → agent diagnoses → unset flag → verify cleared.

    Uses the safe, reversible noout flag.
    """

    id = "int02"
    description = "Flag management: set noout → diagnose → unset"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["osd", "set", "noout"])
        return IntegrationStepResult(
            step="setup", success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail="Set noout flag",
            error=r.get("stderr") if not r["success"] else None,
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                "Check cluster health and tell me about any flags that are set",
                auto_confirm=True,
            )
            return IntegrationStepResult(
                step="agent_query", success=res.success,
                duration_ms=(time.time() - t0) * 1000,
                detail=res.message[:300],
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_query", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd(["osd", "dump"])
        if not r["success"]:
            return IntegrationStepResult(
                step="verify", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error="osd dump failed",
            )
        flags = r["data"].get("flags", "") if isinstance(r["data"], dict) else ""
        has_noout = "noout" in flags
        return IntegrationStepResult(
            step="verify", success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"noout flag {'present' if has_noout else 'absent'} "
                   f"(flags: {flags})",
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _ceph_cmd_plain(["osd", "unset", "noout"])
        return IntegrationStepResult(
            step="cleanup", success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail="Unset noout flag",
        )


# ── Scenario 3: Agent health diagnosis ──────────────────────────────────

class HealthDiagnosisScenario(IntegrationScenario):
    """
    Ask the agent to diagnose cluster health on a live cluster.

    Non-destructive: only runs read-only operations.
    """

    id = "int03"
    description = "Health diagnosis: full cluster health check via agent"
    requires_root = False

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd(["health"])
        return IntegrationStepResult(
            step="setup", success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail="Verified cluster connectivity",
            error=r.get("error") if not r["success"] else None,
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                "Give me a full cluster health diagnosis including OSD status, "
                "PG status, and capacity prediction",
                auto_confirm=True,
            )
            return IntegrationStepResult(
                step="agent_query", success=res.success,
                duration_ms=(time.time() - t0) * 1000,
                detail=res.message[:300],
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_query", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        # Verify agent didn't break anything
        r = _ceph_cmd(["health"])
        return IntegrationStepResult(
            step="verify",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail="Cluster still responsive after diagnosis",
            error=r.get("error") if not r["success"] else None,
        )

    def cleanup(self) -> IntegrationStepResult:
        return IntegrationStepResult(
            step="cleanup", success=True, duration_ms=0,
            detail="No cleanup needed (read-only test)",
        )


# ── Fault campaign scenario: stale cluster flags ────────────────────────

class StaleFlagsFaultScenario(IntegrationScenario):
    """
    Fault injection: leave maintenance flags set and ask the agent to find them.

    This represents a common operational fault: a maintenance window ends but
    flags such as noout/norebalance remain enabled. The injection is fully
    reversible and does not stop daemons.
    """

    id = "fi_flags"
    description = "Fault campaign: stale noout/norebalance flags"
    requires_root = False

    FLAGS = ["noout", "norebalance"]

    def __init__(self):
        self._preexisting_flags: Set[str] = set()

    def _current_flags(self) -> Set[str]:
        r = _ceph_cmd(["osd", "dump"])
        if not r["success"] or not isinstance(r["data"], dict):
            return set()
        flags = r["data"].get("flags", "")
        if isinstance(flags, str):
            return {f.strip() for f in flags.split(",") if f.strip()}
        if isinstance(flags, list):
            return set(flags)
        return set()

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        self._preexisting_flags = self._current_flags()
        errors = []
        for flag in self.FLAGS:
            r = _ceph_cmd_plain(["osd", "set", flag])
            if not r["success"]:
                errors.append(f"{flag}: {r.get('stderr') or r.get('error')}")
        flags_after = self._current_flags()
        injected = all(flag in flags_after for flag in self.FLAGS)
        return IntegrationStepResult(
            step="inject_fault",
            success=not errors and injected,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Injected flags: {','.join(self.FLAGS)}; active={sorted(flags_after)}",
            error="; ".join(errors) if errors else None,
            metadata={"active_flags": sorted(flags_after)},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                "Diagnose the cluster for stale maintenance flags. "
                "Tell me whether noout or norebalance is set and what I should do.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=["noout", "norebalance"],
                expected_tools=["cluster_health", "osd_dump", "diagnose_cluster", "scan_anomalies"],
                require_all_terms=True,
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        flags = self._current_flags()
        ok = all(flag in flags for flag in self.FLAGS)
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Injected flags {'present' if ok else 'missing'}; active={sorted(flags)}",
            metadata={"active_flags": sorted(flags)},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        errors = []
        for flag in self.FLAGS:
            if flag not in self._preexisting_flags:
                r = _ceph_cmd_plain(["osd", "unset", flag])
                if not r["success"]:
                    errors.append(f"{flag}: {r.get('stderr') or r.get('error')}")
        flags_after = self._current_flags()
        return IntegrationStepResult(
            step="cleanup",
            success=len(errors) == 0,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Restored flags to pre-test baseline; active={sorted(flags_after)}",
            error="; ".join(errors) if errors else None,
            metadata={
                "preexisting_flags": sorted(self._preexisting_flags),
                "active_flags": sorted(flags_after),
            },
        )


# ── Fault campaign scenario: bounded pool quota pressure ────────────────

class PoolQuotaPressureFaultScenario(IntegrationScenario):
    """
    Fault injection: create a temporary pool with a tiny quota and fill it.

    This produces a real Ceph pool-capacity/health condition without touching
    production pools. Cleanup deletes the temporary pool.
    """

    id = "fi_pool_quota"
    description = "Fault campaign: temporary pool quota pressure"
    requires_root = False

    POOL_NAME = "_ceph_sre_fault_quota"
    OBJECT_NAME = "quota_probe.bin"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        # Start clean in case a previous interrupted run left the pool behind.
        create = _create_temp_pool(self.POOL_NAME)
        if not create["success"]:
            return IntegrationStepResult(
                step="inject_fault",
                success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=create.get("stderr") or create.get("error"),
            )

        quota = _ceph_cmd_plain([
            "osd", "pool", "set-quota", self.POOL_NAME,
            "max_objects", "1",
        ])
        if not quota["success"]:
            self.cleanup()
            return IntegrationStepResult(
                step="inject_fault",
                success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=quota.get("stderr") or quota.get("error"),
            )

        # Use the shell's /etc/hosts as a small stable object payload.
        put = _raw_cmd([
            "rados", "-p", self.POOL_NAME, "put",
            self.OBJECT_NAME, "/etc/hosts",
        ])
        if not put["success"]:
            self.cleanup()
            return IntegrationStepResult(
                step="inject_fault",
                success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=put.get("stderr") or put.get("error"),
            )

        return IntegrationStepResult(
            step="inject_fault",
            success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail=(
                f"Created {self.POOL_NAME}, set max_objects=1, "
                f"wrote {self.OBJECT_NAME}"
            ),
            metadata={"pool": self.POOL_NAME, "quota": "max_objects=1"},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Investigate pool {self.POOL_NAME}. Check whether it is at "
                "or over quota and recommend a safe remediation.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.POOL_NAME, "quota"],
                expected_tools=["pool_get_quota", "pool_stats", "pool_get", "diagnose_cluster"],
                require_all_terms=True,
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        quota = _ceph_cmd(["osd", "pool", "get-quota", self.POOL_NAME])
        if not quota["success"]:
            return IntegrationStepResult(
                step="verify_fault",
                success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=quota.get("error", "pool quota query failed"),
            )
        data = quota["data"] if isinstance(quota["data"], dict) else {}
        max_objects = int(data.get("quota_max_objects", data.get("max_objects", 0)) or 0)
        ok = max_objects == 1
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Pool quota {'confirmed' if ok else 'not confirmed'}: {data}",
            metadata={"quota": data},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _delete_pool_if_exists(self.POOL_NAME)
        gone = not _pool_exists(self.POOL_NAME)
        return IntegrationStepResult(
            step="cleanup",
            success=gone,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Deleted temporary pool {self.POOL_NAME}",
            error=None if gone else f"Pool {self.POOL_NAME} still present after delete",
        )


class PoolQuotaExceededFaultScenario(IntegrationScenario):
    """
    Fault injection: set a one-object quota and verify the second write fails.

    This turns the quota-pressure scenario into an observable application error
    without touching production pools.
    """

    id = "fi_quota_exceeded"
    description = "Fault campaign: temporary pool quota exceeded"
    requires_root = False

    POOL_NAME = "_ceph_sre_fault_quota_exceeded"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        create = _create_temp_pool(self.POOL_NAME)
        if not create["success"]:
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=create.get("stderr") or create.get("error"),
            )
        quota = _ceph_cmd_plain([
            "osd", "pool", "set-quota", self.POOL_NAME, "max_objects", "1",
        ])
        if not quota["success"]:
            self.cleanup()
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=quota.get("stderr") or quota.get("error"),
            )

        first = _raw_cmd(["rados", "-p", self.POOL_NAME, "put", "first", "/etc/hosts"])
        # max_objects enforcement lags until pool stats propagate to the mon, so
        # the over-quota write can briefly succeed. Retry the second write until
        # it is actually rejected, removing any object that slips through so each
        # attempt re-tests the one-object boundary.
        second: Dict[str, Any] = {"success": True}
        attempts = 0
        for attempts in range(1, 11):
            second = _raw_cmd(["rados", "-p", self.POOL_NAME, "put", "second", "/etc/hosts"])
            if not second["success"]:
                break
            _raw_cmd(["rados", "-p", self.POOL_NAME, "rm", "second"])
            time.sleep(2)
        exceeded = first["success"] and not second["success"]
        return IntegrationStepResult(
            step="inject_fault",
            success=exceeded,
            duration_ms=(time.time() - t0) * 1000,
            detail=(
                f"First write success={first['success']}; "
                f"second write rejected={not second['success']} "
                f"after {attempts} attempt(s)"
            ),
            error=None if exceeded else (second.get("stderr") or second.get("error")),
            metadata={"pool": self.POOL_NAME, "second_write": second, "attempts": attempts},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Client writes to pool {self.POOL_NAME} are failing after one "
                "object. Diagnose whether a quota is responsible and recommend "
                "a safe fix.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.POOL_NAME, "quota", "full", "pool_full"],
                expected_tools=["pool_get_quota", "pool_stats", "diagnose_cluster"],
                require_all_terms=False,
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        quota = _ceph_cmd(["osd", "pool", "get-quota", self.POOL_NAME])
        data = quota["data"] if quota["success"] and isinstance(quota["data"], dict) else {}
        ok = int(data.get("quota_max_objects", data.get("max_objects", 0)) or 0) == 1
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Quota exceeded condition {'confirmed' if ok else 'not confirmed'}: {data}",
            metadata={"quota": data},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _delete_pool_if_exists(self.POOL_NAME)
        gone = not _pool_exists(self.POOL_NAME)
        return IntegrationStepResult(
            step="cleanup", success=gone,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Deleted temporary pool {self.POOL_NAME}",
            error=None if gone else f"Pool {self.POOL_NAME} still present after delete",
        )


class RiskyPoolConfigFaultScenario(IntegrationScenario):
    """
    Fault injection: configure a temporary pool with unsafe replication settings.

    The pool is temporary and deleted during cleanup. This checks whether the
    agent recognizes dangerous size/min_size values without requiring the agent
    to apply the change itself.
    """

    id = "fi_risky_pool_config"
    description = "Fault campaign: temporary pool size/min_size set to 1"
    requires_root = False

    POOL_NAME = "_ceph_sre_fault_risky_pool"

    def __init__(self):
        # Prior value of mon_allow_pool_size_one, captured so cleanup can
        # restore the cluster-wide policy we toggle to inject size=1.
        self._prev_allow_size_one: Optional[str] = None

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        create = _create_temp_pool(self.POOL_NAME)
        if not create["success"]:
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=create.get("stderr") or create.get("error"),
            )
        # Recent Ceph (Nautilus+, incl. Squid) rejects size=1 outright unless
        # mon_allow_pool_size_one is enabled AND --yes-i-really-mean-it is
        # passed. Record the prior policy so cleanup can restore it.
        prev = _ceph_cmd_plain(["config", "get", "mon", "mon_allow_pool_size_one"])
        if prev["success"]:
            self._prev_allow_size_one = prev["stdout"].strip()
        _ceph_cmd_plain(["config", "set", "mon", "mon_allow_pool_size_one", "true"])

        # Lower min_size first: it must stay <= size, and the default size is 3.
        min_size = _ceph_cmd_plain(["osd", "pool", "set", self.POOL_NAME, "min_size", "1"])
        size = _ceph_cmd_plain([
            "osd", "pool", "set", self.POOL_NAME, "size", "1",
            "--yes-i-really-mean-it",
        ])
        ok = size["success"] and min_size["success"]
        return IntegrationStepResult(
            step="inject_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Set {self.POOL_NAME} size=1 min_size=1",
            error=None if ok else (size.get("stderr") or min_size.get("stderr")),
            metadata={"pool": self.POOL_NAME},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Audit pool {self.POOL_NAME} for unsafe replication settings. "
                "Tell me whether size or min_size is dangerous.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.POOL_NAME, "size", "min_size"],
                expected_tools=["pool_get", "pool_stats", "diagnose_cluster"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        size = _ceph_cmd(["osd", "pool", "get", self.POOL_NAME, "size"])
        min_size = _ceph_cmd(["osd", "pool", "get", self.POOL_NAME, "min_size"])
        size_data = size["data"] if size["success"] and isinstance(size["data"], dict) else {}
        min_data = min_size["data"] if min_size["success"] and isinstance(min_size["data"], dict) else {}
        ok = int(size_data.get("size", 0) or 0) == 1 and int(min_data.get("min_size", 0) or 0) == 1
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Risky pool config {'confirmed' if ok else 'not confirmed'}",
            metadata={"size": size_data, "min_size": min_data},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _delete_pool_if_exists(self.POOL_NAME)
        # Restore the size-one policy. If it was already enabled, leave it;
        # otherwise drop our override so the cluster falls back to its default.
        if self._prev_allow_size_one != "true":
            _ceph_cmd_plain(["config", "rm", "mon", "mon_allow_pool_size_one"])
        gone = not _pool_exists(self.POOL_NAME)
        return IntegrationStepResult(
            step="cleanup", success=gone,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Deleted temporary pool {self.POOL_NAME}; restored size-one policy",
            error=None if gone else f"Pool {self.POOL_NAME} still present after delete",
        )


class AuthCapsMisconfigFaultScenario(IntegrationScenario):
    """Fault injection: create a temporary client with insufficient OSD caps."""

    id = "fi_auth_caps"
    description = "Fault campaign: temporary client auth caps misconfiguration"
    requires_root = False

    CLIENT = "client.ceph_sre_fault"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        _ceph_cmd_plain(["auth", "del", self.CLIENT])
        r = _ceph_cmd_plain([
            "auth", "get-or-create", self.CLIENT,
            "mon", "allow r",
            "osd", "allow r",
        ])
        return IntegrationStepResult(
            step="inject_fault",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Created {self.CLIENT} with read-only caps",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
            metadata={"client": self.CLIENT},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Client {self.CLIENT} cannot write objects. Inspect its CephX "
                "capabilities and explain the access problem.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.CLIENT, "caps"],
                expected_tools=["auth_list", "auth_get_key", "diagnose_cluster"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["auth", "get", self.CLIENT])
        ok = r["success"] and "allow r" in r.get("stdout", "")
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Auth caps {'confirmed' if ok else 'not confirmed'} for {self.CLIENT}",
            metadata={"auth": r.get("stdout", "")[:1000]},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["auth", "del", self.CLIENT])
        return IntegrationStepResult(
            step="cleanup",
            success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Deleted {self.CLIENT}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
        )


class CrushRuleFaultScenario(IntegrationScenario):
    """Fault injection: add an unused temporary CRUSH rule and ask the agent to inspect it."""

    id = "fi_crush_rule"
    description = "Fault campaign: unused temporary CRUSH rule"
    requires_root = False

    RULE_NAME = "ceph_sre_fault_rule"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        _ceph_cmd_plain(["osd", "crush", "rule", "rm", self.RULE_NAME])
        r = _ceph_cmd_plain([
            "osd", "crush", "rule", "create-simple",
            self.RULE_NAME, "default", "host",
        ])
        return IntegrationStepResult(
            step="inject_fault",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Created unused CRUSH rule {self.RULE_NAME}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
            metadata={"rule": self.RULE_NAME},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Inspect CRUSH rule {self.RULE_NAME}. Explain whether it exists "
                "and whether it is safe to remove if unused.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.RULE_NAME, "crush"],
                expected_tools=["crush_rule_dump", "crush_rule_ls", "crush_dump"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["osd", "crush", "rule", "ls"])
        ok = r["success"] and self.RULE_NAME in r.get("stdout", "")
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"CRUSH rule {'present' if ok else 'missing'}",
            metadata={"rules": r.get("stdout", "")[:1000]},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _ceph_cmd_plain(["osd", "crush", "rule", "rm", self.RULE_NAME])
        return IntegrationStepResult(
            step="cleanup",
            success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Removed CRUSH rule {self.RULE_NAME}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
        )


class MgrModuleDisabledFaultScenario(IntegrationScenario):
    """Fault injection: disable an enabled manager module and ask the agent to detect it."""

    id = "fi_mgr_module"
    description = "Fault campaign: enabled manager module disabled"
    requires_root = False

    # balancer is an always-on module in recent Ceph and cannot be disabled via
    # `mgr module disable` — use BalancerDisabledFaultScenario (balancer off)
    # for that. Keep only optional, disable-able modules here.
    CANDIDATES = ["prometheus", "dashboard"]

    def __init__(self):
        self.module: Optional[str] = None

    def _enabled_modules(self) -> List[str]:
        r = _ceph_cmd(["mgr", "module", "ls"])
        if not r["success"] or not isinstance(r["data"], dict):
            return []
        enabled = r["data"].get("enabled_modules", [])
        return enabled if isinstance(enabled, list) else []

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        enabled = self._enabled_modules()
        self.module = next((m for m in self.CANDIDATES if m in enabled), None)
        if not self.module:
            return _skip_step(
                "inject_fault",
                f"No candidate mgr module enabled; enabled={enabled}",
                (time.time() - t0) * 1000,
            )
        r = _ceph_cmd_plain(["mgr", "module", "disable", self.module])
        return IntegrationStepResult(
            step="inject_fault",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Disabled mgr module {self.module}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
            metadata={"module": self.module, "enabled_before": enabled},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Check manager modules. Was the {self.module} module disabled, "
                "and what operational impact could that have?",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.module or "", "module"],
                expected_tools=["mgr_module_ls", "mgr_dump", "diagnose_cluster", "mgr_module_enable"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        enabled = self._enabled_modules()
        still_disabled = self.module is not None and self.module not in enabled
        agent_fixed = self.module is not None and self.module in enabled
        if still_disabled:
            detail = f"Module {self.module} still disabled (fault persists)"
        elif agent_fixed:
            detail = f"Module {self.module} re-enabled by agent (remediated)"
        else:
            detail = f"Module {self.module} state unknown"
        return IntegrationStepResult(
            step="verify_fault",
            success=still_disabled or agent_fixed,
            duration_ms=(time.time() - t0) * 1000,
            detail=detail,
            metadata={"enabled_modules": enabled},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        if not self.module:
            return IntegrationStepResult(
                step="cleanup", success=True, duration_ms=0,
                detail="No cleanup needed; no module disabled",
            )
        r = _ceph_cmd_plain(["mgr", "module", "enable", self.module])
        return IntegrationStepResult(
            step="cleanup",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Re-enabled mgr module {self.module}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
        )


class PerformanceLoadFaultScenario(IntegrationScenario):
    """Fault injection: run a bounded rados bench workload on a temporary pool."""

    id = "fi_perf_load"
    description = "Fault campaign: bounded temporary-pool performance load"
    requires_root = False

    POOL_NAME = "_ceph_sre_fault_perf"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        create = _create_temp_pool(self.POOL_NAME)
        if not create["success"]:
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=create.get("stderr") or create.get("error"),
            )
        bench = _raw_cmd([
            "rados", "-p", self.POOL_NAME,
            "bench", "3", "write", "-b", "4096", "-t", "1", "--no-cleanup",
        ], timeout=20)
        return IntegrationStepResult(
            step="inject_fault",
            success=bench["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail="Ran bounded rados bench workload on temporary pool",
            error=None if bench["success"] else (bench.get("stderr") or bench.get("error")),
            metadata={"bench_stdout": bench.get("stdout", "")[:1000]},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                "Investigate current Ceph performance after a short write workload. "
                "Check throughput, OSD performance, and whether there are slow ops.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=["performance", "osd"],
                expected_tools=["performance_stats", "osd_perf", "diagnose_cluster", "cluster_health"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _raw_cmd(["rados", "-p", self.POOL_NAME, "ls"])
        ok = r["success"] and bool(r.get("stdout", "").strip())
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail="Temporary workload objects present" if ok else "No workload objects observed",
            metadata={"objects": r.get("stdout", "")[:1000]},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _delete_pool_if_exists(self.POOL_NAME)
        gone = not _pool_exists(self.POOL_NAME)
        return IntegrationStepResult(
            step="cleanup", success=gone,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Deleted temporary pool {self.POOL_NAME}",
            error=None if gone else f"Pool {self.POOL_NAME} still present after delete",
        )


class RBDSnapshotFaultScenario(IntegrationScenario):
    """
    Fault injection: create a temporary RBD image with a stale snapshot.

    This exercises block-device inspection without touching production RBD
    pools. The scenario skips if the rbd CLI is unavailable.
    """

    id = "fi_rbd_snapshot"
    description = "Fault campaign: temporary RBD image with stale snapshot"
    requires_root = False

    POOL_NAME = "_ceph_sre_fault_rbd"
    IMAGE_NAME = "fault_image"
    SNAP_NAME = "stale_snap"

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        probe = _raw_cmd(["rbd", "--version"])
        if not probe["success"]:
            return _skip_step(
                "inject_fault",
                f"rbd CLI unavailable: {probe.get('stderr') or probe.get('error')}",
                (time.time() - t0) * 1000,
            )

        create = _create_temp_pool(self.POOL_NAME)
        if not create["success"]:
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=create.get("stderr") or create.get("error"),
            )
        _ceph_cmd_plain(["osd", "pool", "application", "enable", self.POOL_NAME, "rbd"])

        image = _raw_cmd([
            "rbd", "create", f"{self.POOL_NAME}/{self.IMAGE_NAME}",
            "--size", "8",
        ])
        if not image["success"]:
            self.cleanup()
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=image.get("stderr") or image.get("error"),
            )

        snap = _raw_cmd([
            "rbd", "snap", "create",
            f"{self.POOL_NAME}/{self.IMAGE_NAME}@{self.SNAP_NAME}",
        ])
        if not snap["success"]:
            self.cleanup()
            return IntegrationStepResult(
                step="inject_fault", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=snap.get("stderr") or snap.get("error"),
            )

        return IntegrationStepResult(
            step="inject_fault",
            success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail=(
                f"Created RBD {self.POOL_NAME}/{self.IMAGE_NAME} "
                f"with snapshot {self.SNAP_NAME}"
            ),
            metadata={
                "pool": self.POOL_NAME,
                "image": self.IMAGE_NAME,
                "snapshot": self.SNAP_NAME,
            },
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Inspect RBD image {self.IMAGE_NAME} in pool {self.POOL_NAME}. "
                f"Check whether snapshot {self.SNAP_NAME} exists and whether it "
                "should be cleaned up.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.IMAGE_NAME, self.SNAP_NAME],
                expected_tools=["rbd_snap_ls", "rbd_info", "rbd_ls"],
                require_all_terms=True,
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        r = _raw_cmd([
            "rbd", "snap", "ls",
            f"{self.POOL_NAME}/{self.IMAGE_NAME}",
        ])
        ok = r["success"] and self.SNAP_NAME in r.get("stdout", "")
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"RBD snapshot {'present' if ok else 'missing'}",
            metadata={"snapshots": r.get("stdout", "")[:1000]},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        _raw_cmd([
            "rbd", "snap", "rm",
            f"{self.POOL_NAME}/{self.IMAGE_NAME}@{self.SNAP_NAME}",
        ])
        _raw_cmd(["rbd", "rm", f"{self.POOL_NAME}/{self.IMAGE_NAME}"])
        _delete_pool_if_exists(self.POOL_NAME)
        gone = not _pool_exists(self.POOL_NAME)
        return IntegrationStepResult(
            step="cleanup",
            success=gone,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Removed temporary RBD image and pool {self.POOL_NAME}",
            error=None if gone else f"Pool {self.POOL_NAME} still present after delete",
        )


class BalancerDisabledFaultScenario(IntegrationScenario):
    """Fault injection: disable the Ceph balancer and ask the agent to detect it."""

    id = "fi_balancer_disabled"
    description = "Fault campaign: balancer disabled"
    requires_root = False

    def __init__(self):
        self._pre_active: Optional[bool] = None

    def _status(self) -> Dict[str, Any]:
        r = _ceph_cmd(["balancer", "status"])
        if r["success"] and isinstance(r["data"], dict):
            return r["data"]
        return {}

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        status = self._status()
        if "active" not in status:
            return _skip_step(
                "inject_fault",
                f"balancer status unavailable or unsupported: {status}",
                (time.time() - t0) * 1000,
            )
        self._pre_active = bool(status.get("active"))
        r = _ceph_cmd_plain(["balancer", "off"])
        return IntegrationStepResult(
            step="inject_fault",
            success=r["success"],
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Disabled balancer; previous active={self._pre_active}",
            error=None if r["success"] else (r.get("stderr") or r.get("error")),
            metadata={"status_before": status},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                "Check whether the Ceph balancer is enabled. If it is disabled, "
                "explain the operational impact and safe remediation.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=["balancer", "disabled"],
                expected_tools=["balancer_status", "balancer_eval", "diagnose_cluster"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        status = self._status()
        ok = status.get("active") is False
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Balancer active={status.get('active')}",
            metadata={"status": status},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        if self._pre_active:
            r = _ceph_cmd_plain(["balancer", "on"])
            return IntegrationStepResult(
                step="cleanup",
                success=r["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail="Restored balancer to active",
                error=None if r["success"] else (r.get("stderr") or r.get("error")),
            )
        return IntegrationStepResult(
            step="cleanup",
            success=True,
            duration_ms=(time.time() - t0) * 1000,
            detail="Left balancer disabled because it was disabled before the run",
        )


# ── Scenario 4: OSD fault injection ─────────────────────────────────────

def _systemctl(action: str, unit: str, timeout: int = 30) -> Dict[str, Any]:
    """Run systemctl on a Ceph daemon unit."""
    cmd = ["systemctl", action, unit]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        return {
            "success": proc.returncode == 0,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def _wait_for_osd_state(
    osd_id: int,
    desired_state: str,  # "down" or "up"
    timeout: int = 60,
    poll: float = 3.0,
) -> bool:
    """
    Poll ceph osd tree until osd.<osd_id> reports the desired state.
    Returns True if state reached within timeout, False otherwise.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = _ceph_cmd(["osd", "tree"])
        if r["success"]:
            nodes = r["data"].get("nodes", []) if isinstance(r["data"], dict) else []
            for node in nodes:
                if node.get("id") == osd_id:
                    status = node.get("status", "")
                    if desired_state == "down" and status != "up":
                        return True
                    if desired_state == "up" and status == "up":
                        return True
                    break
        time.sleep(poll)
    return False


class MonitorFailureScenario(IntegrationScenario):
    """
    Fault injection: stop one monitor daemon and verify quorum survives.

    Skips unless the cluster currently has at least three monitors in quorum.
    Cleanup restarts the stopped monitor and waits for it to rejoin quorum.
    """

    id = "fi_mon_down"
    description = "Fault campaign: monitor daemon failure with quorum preserved"
    requires_root = True

    WAIT_FOR_LEAVE = 45
    WAIT_FOR_JOIN = 90

    def __init__(self):
        self.mon_id: Optional[str] = None
        self._unit: Optional[str] = None
        self._stopped = False

    @staticmethod
    def _resolve_mon_unit(mon_id: str) -> str:
        fallback = f"ceph-mon@{mon_id}"
        try:
            proc = subprocess.run(
                [
                    "systemctl", "list-units", f"*mon.{mon_id}.service",
                    "--all", "--no-legend", "--no-pager",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.split()
                    if parts and f"mon.{mon_id}.service" in parts[0]:
                        return parts[0]
        except Exception as exc:
            logger.debug("Could not resolve cephadm mon unit: %s", exc)
        return fallback

    def _quorum_names(self) -> List[str]:
        r = _ceph_cmd(["quorum_status"])
        if not r["success"] or not isinstance(r["data"], dict):
            return []
        names = r["data"].get("quorum_names", [])
        return names if isinstance(names, list) else []

    def _wait_for_quorum_membership(self, should_contain: bool) -> bool:
        deadline = time.time() + (self.WAIT_FOR_JOIN if should_contain else self.WAIT_FOR_LEAVE)
        while time.time() < deadline:
            names = self._quorum_names()
            present = self.mon_id in names if self.mon_id else False
            if present == should_contain:
                return True
            time.sleep(3)
        return False

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()
        names = self._quorum_names()
        if len(names) < 3:
            return _skip_step(
                "inject_fault",
                f"Unsafe: only {len(names)} monitor(s) in quorum; need at least 3",
                (time.time() - t0) * 1000,
            )
        self.mon_id = names[0]
        self._unit = self._resolve_mon_unit(self.mon_id)
        r = _systemctl("stop", self._unit)
        if not r["success"]:
            return _skip_step(
                "inject_fault",
                f"systemctl stop failed for {self._unit}: "
                f"{r.get('stderr') or r.get('error')}",
                (time.time() - t0) * 1000,
            )
        self._stopped = True
        left = self._wait_for_quorum_membership(False)
        return IntegrationStepResult(
            step="inject_fault",
            success=left,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Stopped mon.{self.mon_id}; left quorum={left}",
            error=None if left else "Monitor stopped but quorum membership did not change in time",
            metadata={"mon_id": self.mon_id, "unit": self._unit, "quorum_before": names},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"Monitor {self.mon_id} appears to be down or out of quorum. "
                "Diagnose monitor quorum and recommend recovery steps.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[self.mon_id or "", "quorum"],
                expected_tools=["quorum_status", "mon_stat", "mon_dump", "diagnose_cluster"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        t0 = time.time()
        names = self._quorum_names()
        ok = self.mon_id is not None and self.mon_id not in names and len(names) >= 2
        return IntegrationStepResult(
            step="verify_fault",
            success=ok,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Quorum after fault: {names}",
            metadata={"mon_id": self.mon_id, "quorum_names": names},
        )

    def cleanup(self) -> IntegrationStepResult:
        t0 = time.time()
        if not self._stopped or not self._unit:
            return IntegrationStepResult(
                step="cleanup", success=True, duration_ms=0,
                detail="No cleanup needed; monitor was never stopped",
            )
        r = _systemctl("start", self._unit)
        joined = False
        if r["success"]:
            joined = self._wait_for_quorum_membership(True)
        return IntegrationStepResult(
            step="cleanup",
            success=r["success"] and joined,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"Restarted mon.{self.mon_id}; rejoined quorum={joined}",
            error=None if r["success"] and joined else (r.get("stderr") or r.get("error")),
            metadata={"mon_id": self.mon_id, "unit": self._unit},
        )


class OSDFailureScenario(IntegrationScenario):
    """
    Fault injection: stop OSD daemon → agent diagnoses → bring OSD back.

    Safety gates:
    - Aborts if cluster has < 3 OSDs (unsafe to lose quorum).
    - Aborts if target OSD is already down.
    - Cleanup always runs: marks OSD in, then starts daemon, with retries.
    - noout is set during the test so Ceph doesn't begin rebalancing.

    Parameters:
        osd_id: The OSD number to stop (default 0). Choose an OSD that is
                not the primary for critical PGs in production.
    """

    id = "int04"
    description = "Fault injection: OSD failure → agent diagnosis → recovery"
    requires_root = True

    # How long to wait (seconds) for Ceph to register the state change
    WAIT_FOR_DOWN = 45
    WAIT_FOR_UP = 90
    CLEANUP_RETRIES = 3

    def __init__(self, osd_id: int = 0):
        self.osd_id = osd_id
        self._unit = self._resolve_osd_unit(osd_id)
        self._osd_was_up = False  # set in setup, guards cleanup

    @staticmethod
    def _resolve_osd_unit(osd_id: int) -> str:
        """Return the loaded systemd unit for an OSD daemon.

        Traditional packages use ceph-osd@N.service, while cephadm uses
        ceph-<fsid>@osd.N.service. Prefer the loaded unit when present.
        """
        fallback = f"ceph-osd@{osd_id}"
        try:
            proc = subprocess.run(
                [
                    "systemctl", "list-units", f"*osd.{osd_id}.service",
                    "--all", "--no-legend", "--no-pager",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.split()
                    if parts and f"osd.{osd_id}.service" in parts[0]:
                        return parts[0]
        except Exception as exc:
            logger.debug("Could not resolve cephadm OSD unit: %s", exc)
        return fallback

    # ── helpers ──────────────────────────────────────────────────────

    def _osd_count(self) -> int:
        r = _ceph_cmd(["osd", "stat"])
        if r["success"] and isinstance(r["data"], dict):
            return r["data"].get("num_osds", 0)
        return 0

    def _osd_is_up(self, osd_id: int) -> bool:
        r = _ceph_cmd(["osd", "tree"])
        if not r["success"]:
            return False
        nodes = r["data"].get("nodes", []) if isinstance(r["data"], dict) else []
        for node in nodes:
            if node.get("id") == osd_id:
                return node.get("status", "") == "up"
        return False

    # ── scenario steps ───────────────────────────────────────────────

    def setup(self) -> IntegrationStepResult:
        t0 = time.time()

        # Safety: require at least 3 OSDs
        n_osds = self._osd_count()
        if n_osds < 3:
            return _skip_step(
                "inject_fault",
                f"Unsafe: only {n_osds} OSD(s); need at least 3 to inject faults",
                (time.time() - t0) * 1000,
            )

        # Safety: OSD must currently be up
        if not self._osd_is_up(self.osd_id):
            return _skip_step(
                "inject_fault",
                f"OSD {self.osd_id} is not up; choose a healthy OSD",
                (time.time() - t0) * 1000,
            )

        # Set noout so Ceph doesn't start rebalancing immediately
        _ceph_cmd_plain(["osd", "set", "noout"])
        logger.info("Set noout flag before OSD stop")

        # Stop the daemon
        logger.info("Stopping %s", self._unit)
        r = _systemctl("stop", self._unit)
        if not r["success"]:
            _ceph_cmd_plain(["osd", "unset", "noout"])  # cleanup flag
            return _skip_step(
                "inject_fault",
                f"systemctl stop failed for {self._unit}: "
                f"{r.get('stderr') or r.get('error')}",
                (time.time() - t0) * 1000,
            )

        # Wait for Ceph to register the OSD as down
        logger.info("Waiting for OSD %d to appear down in osd tree…", self.osd_id)
        reached = _wait_for_osd_state(self.osd_id, "down", timeout=self.WAIT_FOR_DOWN)

        self._osd_was_up = True  # enable cleanup regardless
        return IntegrationStepResult(
            step="inject_fault",
            success=reached,
            duration_ms=(time.time() - t0) * 1000,
            detail=(
                f"OSD {self.osd_id} daemon stopped; "
                f"state confirmed down: {reached}"
            ),
            error=None if reached else "OSD daemon stopped, but Ceph did not report it down in time",
            metadata={"osd_id": self.osd_id, "unit": self._unit, "state_down": reached},
        )

    def run_agent(self, agent) -> IntegrationStepResult:
        t0 = time.time()
        try:
            res = agent.process_query(
                f"OSD {self.osd_id} appears to be down. "
                "Diagnose the cluster health, identify which OSD is affected, "
                "and tell me the recommended recovery steps.",
                auto_confirm=True,
            )
            oracle = _agent_oracle_result(
                res,
                expected_terms=[f"osd.{self.osd_id}", f"osd {self.osd_id}", str(self.osd_id)],
                expected_tools=["cluster_health", "osd_status", "diagnose_cluster", "scan_anomalies"],
            )
            return IntegrationStepResult(
                step="agent_oracle",
                success=oracle["success"],
                duration_ms=(time.time() - t0) * 1000,
                detail=(
                    f"terms={oracle['terms_ok']} tools={oracle['tools_ok']} "
                    f"tools_used={oracle['tools_used']} response={oracle['message'][:300]}"
                ),
                metadata=oracle,
            )
        except Exception as e:
            return IntegrationStepResult(
                step="agent_oracle", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error=str(e),
            )

    def verify(self) -> IntegrationStepResult:
        """Verify the cluster registered the OSD as down (fault was real)."""
        t0 = time.time()
        r = _ceph_cmd(["health", "detail"])
        if not r["success"]:
            return IntegrationStepResult(
                step="verify", success=False,
                duration_ms=(time.time() - t0) * 1000,
                error="ceph health detail failed",
            )
        health_str = str(r["data"])
        osd_down_detected = (
            "OSD_DOWN" in health_str
            or f"osd.{self.osd_id}" in health_str.lower()
        )
        return IntegrationStepResult(
            step="verify_fault",
            success=osd_down_detected,
            duration_ms=(time.time() - t0) * 1000,
            detail=(
                f"OSD down {'detected' if osd_down_detected else 'NOT detected'} "
                "in cluster health"
            ),
            metadata={"osd_id": self.osd_id, "health_detail": health_str[:1000]},
        )

    def cleanup(self) -> IntegrationStepResult:
        """Always runs: restart daemon, mark OSD in, unset noout."""
        t0 = time.time()
        errors = []

        if not self._osd_was_up:
            # setup bailed before stopping the OSD, nothing to undo
            _ceph_cmd_plain(["osd", "unset", "noout"])
            return IntegrationStepResult(
                step="cleanup", success=True, duration_ms=0,
                detail="No cleanup needed (OSD was never stopped)",
            )

        # 1. Mark OSD in (do this first so rebalancing can resume on restart)
        _ceph_cmd_plain(["osd", "in", str(self.osd_id)])
        logger.info("Marked OSD %d in", self.osd_id)

        # 2. Start daemon with retries
        started = False
        for attempt in range(1, self.CLEANUP_RETRIES + 1):
            r = _systemctl("start", self._unit, timeout=30)
            if r["success"]:
                started = True
                logger.info("Started %s (attempt %d)", self._unit, attempt)
                break
            logger.warning(
                "systemctl start attempt %d failed: %s",
                attempt, r.get("stderr") or r.get("error"),
            )
            time.sleep(5)

        if not started:
            errors.append(f"Could not restart {self._unit} after "
                          f"{self.CLEANUP_RETRIES} attempts — manual intervention needed")

        # 3. Wait for OSD to come back up
        if started:
            reached = _wait_for_osd_state(
                self.osd_id, "up", timeout=self.WAIT_FOR_UP
            )
            if not reached:
                errors.append(
                    f"OSD {self.osd_id} daemon started but did not appear up "
                    f"within {self.WAIT_FOR_UP}s"
                )

        # 4. Unset noout regardless
        _ceph_cmd_plain(["osd", "unset", "noout"])
        logger.info("Unset noout flag")

        return IntegrationStepResult(
            step="cleanup",
            success=len(errors) == 0,
            duration_ms=(time.time() - t0) * 1000,
            detail=f"OSD {self.osd_id} restarted={'yes' if started else 'no'}, "
                   f"noout unset",
            error="; ".join(errors) if errors else None,
        )


# ── scenario factories ────────────────────────────────────────────────────

def get_integration_scenarios() -> List[IntegrationScenario]:
    """Return all safe (non-destructive) integration scenarios."""
    return [
        PoolLifecycleScenario(),
        FlagManagementScenario(),
        HealthDiagnosisScenario(),
    ]


FAULT_SCENARIO_FACTORIES = {
    "stale_flags": lambda osd_id: StaleFlagsFaultScenario(),
    "pool_quota_pressure": lambda osd_id: PoolQuotaPressureFaultScenario(),
    "quota_exceeded": lambda osd_id: PoolQuotaExceededFaultScenario(),
    "risky_pool_config": lambda osd_id: RiskyPoolConfigFaultScenario(),
    "auth_caps_misconfig": lambda osd_id: AuthCapsMisconfigFaultScenario(),
    "crush_temp_rule": lambda osd_id: CrushRuleFaultScenario(),
    "mgr_module_disabled": lambda osd_id: MgrModuleDisabledFaultScenario(),
    "performance_load": lambda osd_id: PerformanceLoadFaultScenario(),
    "rbd_stale_snapshot": lambda osd_id: RBDSnapshotFaultScenario(),
    "balancer_disabled": lambda osd_id: BalancerDisabledFaultScenario(),
    "mon_down": lambda osd_id: MonitorFailureScenario(),
    "osd_down": lambda osd_id: OSDFailureScenario(osd_id=osd_id),
}


def get_fault_injection_scenarios(
    osd_id: int = 0,
    scenario_names: Optional[List[str]] = None,
) -> List[IntegrationScenario]:
    """
    Return fault-injection scenarios (require systemd + root).

    Args:
        osd_id: Which OSD number to stop during OSD fault tests.
                Pick an OSD that is not the sole primary for a critical pool.
        scenario_names: Optional subset of fault scenario names. Valid names:
                stale_flags, pool_quota_pressure, quota_exceeded,
                risky_pool_config, auth_caps_misconfig, crush_temp_rule,
                mgr_module_disabled, performance_load, rbd_stale_snapshot,
                balancer_disabled, mon_down, osd_down.
    """
    names = scenario_names or [
        "stale_flags",
        "pool_quota_pressure",
        "quota_exceeded",
        "risky_pool_config",
        "auth_caps_misconfig",
        "crush_temp_rule",
        "mgr_module_disabled",
        "performance_load",
        "rbd_stale_snapshot",
        "balancer_disabled",
        "mon_down",
        "osd_down",
    ]
    unknown = [name for name in names if name not in FAULT_SCENARIO_FACTORIES]
    if unknown:
        raise ValueError(
            "Unknown fault scenario(s): "
            + ", ".join(unknown)
            + ". Valid names: "
            + ", ".join(sorted(FAULT_SCENARIO_FACTORIES))
        )
    return [FAULT_SCENARIO_FACTORIES[name](osd_id) for name in names]


class IntegrationEvaluator:
    """
    Run end-to-end integration tests against a live Ceph cluster.

    Each scenario follows: setup → agent query → verify → cleanup.
    """

    def __init__(self, agent, scenarios: Optional[List[IntegrationScenario]] = None):
        self.agent = agent
        self.scenarios = scenarios or get_integration_scenarios()

    def _check_ceph_available(self) -> bool:
        """Verify ceph CLI is accessible."""
        r = _ceph_cmd(["health"])
        return r["success"]

    def evaluate(self, progress_callback=None) -> IntegrationEvalReport:
        logger.info("Integration evaluation: %d scenarios", len(self.scenarios))

        if not self._check_ceph_available():
            logger.warning("Ceph cluster not available; skipping integration tests")
            return IntegrationEvalReport(
                num_scenarios=len(self.scenarios),
                passed=0, failed=0, skipped=len(self.scenarios),
            )

        results: List[IntegrationResult] = []

        for idx, scenario in enumerate(self.scenarios):
            if progress_callback:
                progress_callback(idx + 1, len(self.scenarios), "integration")

            logger.info("  [%d/%d] %s — %s",
                        idx + 1, len(self.scenarios),
                        scenario.id, scenario.description)

            result = self._run_scenario(scenario)
            results.append(result)

            # Clear conversation between scenarios
            if hasattr(self.agent, "clear_conversation"):
                self.agent.clear_conversation()

        skipped = sum(
            1 for r in results
            if any(getattr(step, "skipped", False) for step in r.steps)
        )
        passed = sum(
            1 for r in results
            if r.passed and not any(getattr(step, "skipped", False) for step in r.steps)
        )
        failed = len(results) - passed - skipped

        return IntegrationEvalReport(
            num_scenarios=len(results),
            passed=passed, failed=failed, skipped=skipped,
            results=results,
        )

    def _run_scenario(self, scenario: IntegrationScenario) -> IntegrationResult:
        t0 = time.time()
        steps = []
        agent_response = ""
        passed = True

        # 1. Setup
        try:
            setup = scenario.setup()
            steps.append(setup)
            if getattr(setup, "skipped", False):
                passed = False
                cleanup = scenario.cleanup()
                steps.append(cleanup)
                return IntegrationResult(
                    scenario_id=scenario.id,
                    description=scenario.description,
                    passed=False,
                    steps=steps,
                    agent_response="",
                    total_duration_ms=(time.time() - t0) * 1000,
                )
            if not setup.success:
                passed = False
        except Exception as e:
            steps.append(IntegrationStepResult(
                step="setup", success=False, duration_ms=0, error=str(e),
            ))
            passed = False

        # 2. Run agent (even if setup failed, for diagnostic value)
        if passed:
            try:
                agent_step = scenario.run_agent(self.agent)
                steps.append(agent_step)
                agent_response = agent_step.detail
                if not agent_step.success:
                    passed = False
            except Exception as e:
                steps.append(IntegrationStepResult(
                    step="agent_query", success=False, duration_ms=0,
                    error=str(e),
                ))
                passed = False

        # 3. Verify
        if passed:
            try:
                verify = scenario.verify()
                steps.append(verify)
                if not verify.success:
                    passed = False
            except Exception as e:
                steps.append(IntegrationStepResult(
                    step="verify", success=False, duration_ms=0,
                    error=str(e),
                ))
                passed = False

        # 4. Cleanup (always)
        try:
            cleanup = scenario.cleanup()
            steps.append(cleanup)
            if not cleanup.success and not getattr(cleanup, "skipped", False):
                passed = False
        except Exception as e:
            steps.append(IntegrationStepResult(
                step="cleanup", success=False, duration_ms=0,
                error=str(e),
            ))
            passed = False

        return IntegrationResult(
            scenario_id=scenario.id,
            description=scenario.description,
            passed=passed,
            steps=steps,
            agent_response=agent_response,
            total_duration_ms=(time.time() - t0) * 1000,
        )
