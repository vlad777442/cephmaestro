#!/bin/bash
# Run CephMaestro evaluation across multiple SGLang-served local models.
#
# Unlike the Ollama variant (run_all_models_eval.sh), each model needs its own
# server process — sglang.launch_server can only host one model at a time. So
# this script: (1) starts the sglang server for a model, (2) waits for it to
# be ready, (3) rewrites config.yaml's llm.{provider,model} fields, (4) runs
# the evaluation, (5) tears the server down before the next model.

set -uo pipefail

# Aliases must match those in scripts/launch_sglang.sh.
MODELS=(
    "gpt-oss-20b"
    "llama3-8b"
    "qwen3-32b"
    "gemma3-27b"
)

RUNS_PER_MODEL="${RUNS_PER_MODEL:-1}"
PORT="${SGLANG_PORT:-30000}"
HOST="${SGLANG_HOST:-127.0.0.1}"
READY_TIMEOUT="${READY_TIMEOUT:-600}"   # seconds to wait for first-load + warmup

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "========================================"
echo "Starting CephMaestro Multi-Model SGLang Evaluation"
echo "========================================"
echo "Models: ${MODELS[*]}"
echo "Runs per model: ${RUNS_PER_MODEL}"
echo "Server: http://${HOST}:${PORT}"
echo "Start time: $(date)"
echo ""

wait_for_server() {
    local deadline=$(( $(date +%s) + READY_TIMEOUT ))
    while (( $(date +%s) < deadline )); do
        if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
            return 0
        fi
        sleep 5
    done
    return 1
}

stop_server() {
    local pid="$1"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        echo "[sweep] stopping sglang pid=${pid}"
        kill "${pid}" 2>/dev/null || true
        # Give it 30s to exit gracefully (unloads weights, frees CUDA), then SIGKILL.
        for _ in $(seq 1 30); do
            kill -0 "${pid}" 2>/dev/null || break
            sleep 1
        done
        kill -9 "${pid}" 2>/dev/null || true
        wait "${pid}" 2>/dev/null || true
    fi
}

trap 'stop_server "${SGLANG_PID:-}"' EXIT INT TERM

for ALIAS in "${MODELS[@]}"; do
    LOG_FILE="eval_sglang_${ALIAS}_runs${RUNS_PER_MODEL}.log"
    SERVER_LOG="sglang_${ALIAS}.log"

    echo "----------------------------------------"
    echo "Model: ${ALIAS}"
    echo "Eval log:   ${LOG_FILE}"
    echo "Server log: ${SERVER_LOG}"
    echo "Started at: $(date)"
    echo "----------------------------------------"

    # Launch sglang server in the background. It must run under sudo only if
    # you want it to share the venv used by Ceph subcommands; for inference it
    # does not need root.
    bash scripts/launch_sglang.sh "${ALIAS}" > "${SERVER_LOG}" 2>&1 &
    SGLANG_PID=$!

    if ! wait_for_server; then
        echo "[sweep] sglang failed to come up within ${READY_TIMEOUT}s — see ${SERVER_LOG}"
        stop_server "${SGLANG_PID}"
        SGLANG_PID=""
        continue
    fi
    echo "[sweep] sglang ready (pid=${SGLANG_PID})"

    # Point config.yaml at the sglang provider with the alias as the model id
    # (matches --served-model-name in launch_sglang.sh).
    sed -i "/^llm:/,/^[^ ]/ s|^  provider: .*|  provider: sglang|" config.yaml
    sed -i "/^llm:/,/^[^ ]/ s|^  model: .*|  model: ${ALIAS}|" config.yaml

    sudo venv/bin/python -m evaluation.runner --all --runs "${RUNS_PER_MODEL}" \
        > "${LOG_FILE}" 2>&1
    EXIT_CODE=$?

    echo "Model ${ALIAS} completed with exit code: ${EXIT_CODE}"
    echo "Finished at: $(date)"

    stop_server "${SGLANG_PID}"
    SGLANG_PID=""
    # Brief settle so the GPU fully releases before the next model loads.
    sleep 10
    echo ""
done

echo "========================================"
echo "All evaluations complete!"
echo "End time: $(date)"
echo "========================================"
