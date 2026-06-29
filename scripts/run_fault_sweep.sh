#!/usr/bin/env bash
set -uo pipefail
# Note: no -e — eval runs and server kills may return nonzero legitimately.

# Fault-injection eval sweep across multiple models.
# Usage: sudo bash scripts/run_fault_sweep.sh
#
# Each model: start SGLang → wait ready → run eval N times → kill server.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODELS=("qwen35-9b" "qwen35-27b" "llama3-8b")
RUNS=3
OSD_ID=2
PORT=30000
SGLANG_URL="http://localhost:${PORT}/v1/models"

LOG_DIR="${PROJECT_ROOT}/fault_sweep_logs"
mkdir -p "${LOG_DIR}"

SWEEP_LOG="${LOG_DIR}/sweep_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${SWEEP_LOG}") 2>&1

echo "============================================================"
echo "  Fault-Injection Sweep: ${#MODELS[@]} models × ${RUNS} runs"
echo "  Models: ${MODELS[*]}"
echo "  Started: $(date)"
echo "============================================================"

kill_sglang() {
    pkill -f "sglang.launch_server" 2>/dev/null || true
    sleep 5
    # Double-check GPU is free
    local mem
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "0")
    if (( mem > 500 )); then
        echo "  [WARN] GPU still has ${mem} MiB in use, waiting 10s..."
        sleep 10
        pkill -9 -f "sglang.launch_server" 2>/dev/null || true
        sleep 5
    fi
}

wait_for_model() {
    local alias="$1"
    local timeout=300
    local elapsed=0
    while (( elapsed < timeout )); do
        if curl -sf "${SGLANG_URL}" 2>/dev/null | grep -q "${alias}"; then
            echo "  [OK] ${alias} ready after ${elapsed}s"
            return 0
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "  [FAIL] ${alias} did not start within ${timeout}s"
    return 1
}

for model in "${MODELS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  Model: ${model}  (${RUNS} runs)"
    echo "  $(date)"
    echo "============================================================"

    # 1. Update config.yaml — only the llm.model field (line after provider: sglang)
    sed -i '/^  provider: sglang/{ n; s/^  model: .*/  model: '"${model}"'/; }' config.yaml
    echo "  config.yaml → model: ${model}"

    # 2. Kill any prior server
    kill_sglang

    # 3. Launch SGLang
    SGLANG_LOG="${LOG_DIR}/sglang_${model}.log"
    nohup bash scripts/launch_sglang.sh "${model}" > "${SGLANG_LOG}" 2>&1 &
    SGLANG_PID=$!
    echo "  SGLang PID: ${SGLANG_PID}"

    # 4. Wait for model
    if ! wait_for_model "${model}"; then
        echo "  [SKIP] ${model} — server failed to start"
        tail -n 20 "${SGLANG_LOG}"
        kill_sglang
        continue
    fi

    # 5. Run eval N times
    for run in $(seq 1 "${RUNS}"); do
        echo ""
        echo "  --- ${model} run ${run}/${RUNS} ---"
        RUN_LOG="${LOG_DIR}/eval_${model}_run${run}.log"

        # Health-check: restart server if it died between runs
        if ! curl -sf "${SGLANG_URL}" 2>/dev/null | grep -q "${model}"; then
            echo "  [WARN] Server not responding — restarting ${model}..."
            kill_sglang
            SGLANG_LOG="${LOG_DIR}/sglang_${model}_restart${run}.log"
            nohup bash scripts/launch_sglang.sh "${model}" > "${SGLANG_LOG}" 2>&1 &
            SGLANG_PID=$!
            if ! wait_for_model "${model}"; then
                echo "  [SKIP] ${model} run ${run} — server restart failed"
                continue
            fi
        fi

        sudo "${PROJECT_ROOT}/venv/bin/python" -m evaluation.runner \
            --integration-fault-injection \
            --osd-id "${OSD_ID}" \
            --flat-output \
            > "${RUN_LOG}" 2>&1 || true

        # Extract summary line
        RESULT=$(grep 'Passed/Failed' "${RUN_LOG}" 2>/dev/null || echo "  (no summary found)")
        echo "  ${RESULT}"
    done

    # 6. Kill server before next model
    kill_sglang
    echo "  [DONE] ${model}"
done

echo ""
echo "============================================================"
echo "  Sweep complete: $(date)"
echo "  Logs: ${LOG_DIR}/"
echo "============================================================"

# Print summary table
echo ""
echo "  MODEL              | RUN | PASSED | FAILED | SKIPPED"
echo "  -------------------|-----|--------|--------|--------"
for model in "${MODELS[@]}"; do
    for run in $(seq 1 "${RUNS}"); do
        LOG="${LOG_DIR}/eval_${model}_run${run}.log"
        if [[ -f "${LOG}" ]]; then
            LINE=$(grep 'Passed/Failed' "${LOG}" 2>/dev/null || echo "")
            P=$(echo "${LINE}" | grep -oP '\d+(?=/)' | head -1)
            F=$(echo "${LINE}" | grep -oP '(?<=/)\d+(?=/)' | head -1)
            S=$(echo "${LINE}" | grep -oP '\d+$')
            printf "  %-19s | %3d | %6s | %6s | %s\n" "${model}" "${run}" "${P:-?}" "${F:-?}" "${S:-?}"
        fi
    done
done
