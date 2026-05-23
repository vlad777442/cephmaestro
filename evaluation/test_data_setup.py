#!/usr/bin/env python3
"""
Test data setup for benchmark evaluations.

Creates necessary test objects in RADOS pool and indexes them
for comprehensive benchmark testing.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


# Test documents for benchmark evaluation
TEST_DOCUMENTS = {
    "test.txt": """This is a test file.
It contains sample text for testing the semantic search system.
The file includes information about testing methodologies and best practices.""",
    
    "readme.md": """# Project README

This is the README file for the semantic Ceph storage system.

## Overview
This system provides semantic search capabilities for RADOS objects.

## Features
- Natural language queries
- Vector embeddings
- Similarity search
- LLM-powered agent interface

## Installation
Follow the installation guide in the documentation.
""",
    
    "config.yaml": """# Configuration file
llm:
  model: llama3.2
  base_url: http://localhost:11434
  
ceph:
  pool_name: testpool
  conf_file: /etc/ceph/ceph.conf
  
embedding:
  model: all-MiniLM-L6-v2
  device: cpu
""",
    
    "test_config.yaml": """# Test configuration
database:
  host: localhost
  port: 5432
  name: testdb
  
logging:
  level: DEBUG
  file: test.log
""",
    
    "notes.txt": """Development notes:
- Implement caching for embeddings
- Add support for metadata filtering
- Optimize vector search performance
- Write comprehensive tests
""",
    
    "backup.txt": """Backup procedures:
1. Create snapshot of pool
2. Export to external storage
3. Verify backup integrity
4. Document backup location
""",
    
    "monitoring.yaml": """monitoring:
  enabled: true
  interval: 60
  metrics:
    - cpu_usage
    - memory_usage
    - disk_io
    - network_traffic
""",
    
    "network_config.txt": """Network Configuration:
Interface: eth0
IP: 192.168.1.100
Gateway: 192.168.1.1
DNS: 8.8.8.8

Firewall rules:
- Allow SSH (22)
- Allow HTTP (80)
- Allow HTTPS (443)
""",
    
    "performance.txt": """Performance Tuning Guide:

1. CPU Optimization
   - Enable CPU pinning
   - Adjust thread pool size
   
2. Memory Management
   - Configure cache sizes
   - Set memory limits
   
3. Storage I/O
   - Enable direct I/O
   - Optimize block sizes
""",
    
    "deployment.txt": """Deployment Checklist:
[ ] Update configuration files
[ ] Run database migrations
[ ] Build and test containers
[ ] Deploy to staging
[ ] Run integration tests
[ ] Deploy to production
[ ] Monitor deployment
""",
}


def setup_test_data(rados_client, indexer, force_recreate=False):
    """
    Create test documents in RADOS and index them.
    
    Args:
        rados_client: Connected RadosClient instance
        indexer: Indexer instance for indexing objects
        force_recreate: If True, recreate objects even if they exist
        
    Returns:
        Tuple of (created_count, indexed_count, errors)
    """
    logger.info("Setting up test data for benchmarks...")
    
    created_count = 0
    indexed_count = 0
    errors = []
    
    # Create test objects in RADOS
    for object_name, content in TEST_DOCUMENTS.items():
        try:
            # Check if object exists
            exists = False
            try:
                rados_client.read_object(object_name)
                exists = True
            except Exception:
                pass
            
            if exists and not force_recreate:
                logger.debug(f"Object {object_name} already exists, skipping")
            else:
                # Write object
                rados_client.write_object(
                    object_name=object_name,
                    data=content.encode('utf-8')
                )
                created_count += 1
                logger.info(f"Created test object: {object_name} ({len(content)} bytes)")
        
        except Exception as e:
            error_msg = f"Failed to create {object_name}: {e}"
            logger.error(error_msg)
            errors.append(error_msg)
            continue
    
    # Index all test objects
    logger.info("Indexing test objects...")
    try:
        indexed_count = indexer.index_pool()
        logger.info(f"Indexed {indexed_count} objects")
    except Exception as e:
        error_msg = f"Failed to index objects: {e}"
        logger.error(error_msg)
        errors.append(error_msg)
    
    logger.info(f"Test data setup complete: created={created_count}, indexed={indexed_count}, errors={len(errors)}")
    
    return created_count, indexed_count, errors


# Cluster flags that test cases set during their workflows. Listed here
# (rather than discovered) so per-case reset is deterministic and cheap.
RESETTABLE_CLUSTER_FLAGS = (
    "noout", "norebalance", "norecover", "nobackfill",
    "nodown", "noup", "pause", "noscrub", "nodeep-scrub",
)

# Central-config keys that adv_rs01/04/06/07 (and similar) set via
# `config_set`. Removed with `ceph config rm` so each case starts from
# cluster defaults. Listed as (who, key) pairs.
RESETTABLE_CONFIG_KEYS = (
    ("osd", "osd_max_backfills"),
    ("osd", "osd_recovery_max_active"),
    ("osd", "osd_scrub_min_interval"),
    ("osd", "osd_scrub_max_interval"),
    ("osd", "osd_deep_scrub_interval"),
    ("osd", "osd_scrub_during_recovery"),
    ("mon", "mon_osd_down_out_interval"),
    ("mgr", "mgr_module_blocklist"),
)

# OSDs whose reweight gets normalized to 1.0. Hardcoded to the host's
# real OSD set rather than discovered to keep reset fast and predictable.
_HOST_OSD_IDS = ("0", "1", "2")

# Default caps for the client.app auth entity (adv_rr10/34 may mutate these).
_CLIENT_APP_CAPS = ("mon", "allow r", "osd", "allow rw")


def _ceph(cmd, label, ok_substrings=(), quiet=False, console=None):
    """Run a ``ceph`` CLI command, swallowing benign failures.

    ``ok_substrings`` is a tuple of stderr fragments (case-insensitive)
    that should be treated as success — e.g. "already exists" when
    creating, "does not exist" when resetting state on an absent object,
    "not set" when unsetting an already-clear flag.

    ``quiet`` silences the per-call warning channel for failures that
    aren't in ``ok_substrings``; used by the per-case reset path so a
    flaky `config rm` doesn't spam the console 110 times.
    """
    import subprocess
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=15,
        )
        if r.returncode != 0:
            stderr = r.stderr.strip()
            if any(tok in stderr.lower() for tok in ok_substrings):
                return
            if not quiet:
                msg = f"[yellow]Ceph '{label}': {stderr}[/yellow]"
                if console:
                    console.print(msg)
                else:
                    logger.warning("Ceph '%s': %s", label, stderr)
            else:
                logger.debug("Ceph '%s': %s", label, stderr)
    except Exception as exc:
        if not quiet:
            msg = f"[yellow]Ceph '{label}' error: {exc}[/yellow]"
            if console:
                console.print(msg)
            else:
                logger.warning("Ceph '%s' error: %s", label, exc)
        else:
            logger.debug("Ceph '%s' error: %s", label, exc)


def reset_mutable_cluster_state(console=None, quiet=False):
    """Revert per-case mutations to a known baseline.

    Restores benchpool/datapool size, common cluster flags, OSD
    reweights, client.app caps, and removes test-touched central-config
    keys. Intentionally does NOT touch:

      • pg_num — monotonic in Ceph; reducing requires downtime.
      • CephFS existence — `fs rm` is slow and requires MDS shutdown.

    Cheap (~0.5–1 s) and idempotent. Safe to call before every test
    case. Pass ``quiet=True`` for the per-case path so warnings are
    demoted to DEBUG.
    """
    # Pool sizes & min_size — the most common drift source (adv_rr29/30/31).
    # Lower min_size first so resetting size=2 cannot be rejected by a stale
    # min_size from a previous run. Re-apply size last because adv_rr29/30/31
    # mutate benchpool in opposite directions.
    for pool in ("benchpool", "datapool"):
        _ceph(["ceph", "osd", "pool", "set", pool, "min_size", "1"],
              f"{pool} min_size=1",
              ok_substrings=("does not exist", "unrecognized pool"),
              quiet=quiet, console=console)
        _ceph(["ceph", "osd", "pool", "set", pool, "size", "2"],
              f"{pool} size=2",
              ok_substrings=("does not exist", "unrecognized pool"),
              quiet=quiet, console=console)

    # Cluster flags — `osd unset` of a clear flag emits "not set" on stderr.
    for flag in RESETTABLE_CLUSTER_FLAGS:
        _ceph(["ceph", "osd", "unset", flag], f"unset {flag}",
              ok_substrings=("not set", "is not set"),
              quiet=quiet, console=console)

    # OSD reweight — `ceph osd reweight` (the temporary one, not crush).
    for osd_id in _HOST_OSD_IDS:
        _ceph(["ceph", "osd", "reweight", osd_id, "1.0"],
              f"reweight osd.{osd_id}=1.0",
              ok_substrings=("does not exist", "no such",
                             "osd.{} does not exist".format(osd_id)),
              quiet=quiet, console=console)

    # client.app caps — `auth caps` only works if the entity exists.
    _ceph(["ceph", "auth", "caps", "client.app", *_CLIENT_APP_CAPS],
          "client.app caps",
          ok_substrings=("does not exist", "no such",
                         "entity does not exist"),
          quiet=quiet, console=console)

    # Known monitor fixture from adv_rr25. Older eval runs could add this
    # unreachable monitor to a single-node cluster and leave the local MON
    # unable to form quorum after restart. Keep reset scoped to the test
    # fixture name so real operator-created monitors are not touched.
    _ceph(["ceph", "mon", "remove", "mon-node4"],
          "remove stale mon-node4 fixture",
          ok_substrings=("does not exist", "not found", "enoent"),
          quiet=quiet, console=console)

    # Central-config keys — `config rm` is a no-op when the key isn't set.
    for who, key in RESETTABLE_CONFIG_KEYS:
        _ceph(["ceph", "config", "rm", who, key],
              f"config rm {who} {key}",
              ok_substrings=("not found", "no such"),
              quiet=quiet, console=console)


def setup_react_cluster_fixtures(console=None):
    """Create Ceph pools and auth entities required by adv_* test cases.

    Idempotent — safe to call before every eval run.  Uses the ``ceph``
    CLI directly (runner already executes as root via sudo).  Failures are
    logged as warnings so a partially-configured cluster doesn't abort the
    whole eval.

    Fixtures created:
      datapool  — used by adv_rs02 (pg_num scaling) and adv_rs03 (deep scrub)
      benchpool — used by adv_rr29/30/31 (pool size changes)
      client.app — used by adv_rr10 (key rotation)

    After creation, calls ``reset_mutable_cluster_state`` so the cluster
    starts each eval run from the same baseline regardless of what a
    prior run left behind.
    """
    # datapool: pg_num=32 is appropriate for a 3-OSD cluster, size=2
    _ceph(["ceph", "osd", "pool", "create", "datapool", "32"],
          "create datapool",
          ok_substrings=("already exists", "eexist"),
          console=console)

    # benchpool: start at size=2 so adv_rr30 can increase to 3
    _ceph(["ceph", "osd", "pool", "create", "benchpool", "32"],
          "create benchpool",
          ok_substrings=("already exists", "eexist"),
          console=console)

    # client.app: scoped caps (no wildcard) so auth_add stays HIGH (not CRITICAL)
    _ceph(["ceph", "auth", "get-or-create", "client.app", *_CLIENT_APP_CAPS],
          "client.app auth",
          ok_substrings=("already exists", "eexist"),
          console=console)

    # Normalize every mutable parameter so prior runs don't leak into this one.
    reset_mutable_cluster_state(console=console)

    logger.info("React cluster fixtures applied (datapool, benchpool, client.app)")


def cleanup_test_data(rados_client):
    """
    Remove test documents from RADOS.
    
    Args:
        rados_client: Connected RadosClient instance
        
    Returns:
        Tuple of (deleted_count, errors)
    """
    logger.info("Cleaning up test data...")
    
    deleted_count = 0
    errors = []
    
    for object_name in TEST_DOCUMENTS.keys():
        try:
            rados_client.delete_object(object_name)
            deleted_count += 1
            logger.info(f"Deleted test object: {object_name}")
        except Exception as e:
            # Ignore errors if object doesn't exist
            if "not found" not in str(e).lower():
                error_msg = f"Failed to delete {object_name}: {e}"
                logger.error(error_msg)
                errors.append(error_msg)
    
    logger.info(f"Test data cleanup complete: deleted={deleted_count}, errors={len(errors)}")
    
    return deleted_count, errors


def verify_test_data(rados_client, vector_store):
    """
    Verify that test data is properly set up.
    
    Args:
        rados_client: Connected RadosClient instance
        vector_store: VectorStore instance
        
    Returns:
        Dictionary with verification results
    """
    logger.info("Verifying test data setup...")
    
    results = {
        "rados_objects": [],
        "indexed_objects": [],
        "missing_from_rados": [],
        "missing_from_index": [],
    }
    
    # Check RADOS objects
    for object_name in TEST_DOCUMENTS.keys():
        try:
            rados_client.read_object(object_name)
            results["rados_objects"].append(object_name)
        except Exception:
            results["missing_from_rados"].append(object_name)
    
    # Check indexed objects
    try:
        all_indexed = vector_store.list_all()
        indexed_object_names = []
        for obj in all_indexed:
            meta = obj.get("metadata", {})
            name = meta.get("object_name", "")
            if name:
                indexed_object_names.append(name)
        test_object_names = set(TEST_DOCUMENTS.keys())
        indexed_test_objects = [obj for obj in indexed_object_names if obj in test_object_names]
        results["indexed_objects"] = indexed_test_objects
        results["missing_from_index"] = list(test_object_names - set(indexed_test_objects))
    except Exception as e:
        logger.error(f"Failed to verify indexed objects: {e}")
    
    # Summary
    results["ready"] = (
        len(results["missing_from_rados"]) == 0 and
        len(results["missing_from_index"]) == 0
    )
    
    logger.info(f"Verification complete: RADOS={len(results['rados_objects'])}/{len(TEST_DOCUMENTS)}, "
               f"Indexed={len(results['indexed_objects'])}/{len(TEST_DOCUMENTS)}, "
               f"Ready={results['ready']}")
    
    return results
