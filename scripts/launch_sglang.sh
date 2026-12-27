#!/bin/bash
# Launch a SGLang OpenAI-compatible server for the CephMaestro agent.
#
# Usage:   scripts/launch_sglang.sh <alias>
# Example: scripts/launch_sglang.sh qwen35-27b
#
# Hardware target: single NVIDIA A100 40GB.
# All recipes below were sized to fit within ~38 GB VRAM with KV cache for an
# 8k context window. Adjust --mem-fraction-static and --context-length if you
# OOM, or pass extra flags after the alias (they are forwarded verbatim).
#
# Note on model names: Qwen3.5 and Gemma 4 are real, released models.
#   Qwen3.5-27B / Qwen3.5-35B-A3B  → released Feb 2026 by Alibaba (HF: Qwen/)
#   Gemma 4 26B A4B / 31B           → released early 2026 by Google (HF: google/)
# Both families are natively supported by SGLang >= 0.5.10.
# Qwen3.5 requires --reasoning-parser qwen3 to separate <think> from the answer.
# Gemma 4 uses a hybrid MoE/dense layout; all weights must be loaded even for
# the 26B A4B variant (only 4B are *active* per token, but all 26B live in VRAM).

set -euo pipefail

ALIAS="${1:-}"
shift || true

if [[ -z "${ALIAS}" ]]; then
    cat <<EOF
Usage: $0 <alias> [extra sglang args...]

Available aliases (A100 40GB-tuned):
  gpt-oss-20b       openai/gpt-oss-20b                          (MXFP4,  ~16 GB)
  deepseek-r1-qwen14b deepseek-ai/DeepSeek-R1-Distill-Qwen-14B    (BF16,   ~28 GB)
  --- Qwen3.5 (requires sglang >= 0.5.10) ---
  qwen35-9b         Qwen/Qwen3.5-9B                             (BF16,   ~18 GB)
  qwen35-27b        Qwen/Qwen3.5-27B-FP8                        (FP8,    ~27 GB)  ← recommended
  qwen35-35b-moe    Qwen/Qwen3.5-35B-A3B                        (AWQ,    ~18 GB, fast MoE)
  --- Qwen3 (previous gen, still solid) ---
  qwen3-32b         Qwen/Qwen3-32B-AWQ                          (AWQ,    ~20 GB)
  qwen3-30b-moe     Qwen/Qwen3-30B-A3B                          (FP8,    ~30 GB)
  --- Gemma 4 (requires sglang >= 0.5.10) ---
  gemma4-26b        google/gemma-4-26B-A4B-it                   (FP8,    ~26 GB, MoE 4B active)
  gemma4-31b        google/gemma-4-31b-it                       (FP8,    ~31 GB, dense)
  --- Gemma 3 (previous gen) ---
  gemma3-27b        google/gemma-3-27b-it                       (FP8,    ~27 GB)
  gemma3-12b        google/gemma-3-12b-it                       (FP16,   ~24 GB)
  --- Llama ---
  llama33-70b       meta-llama/Llama-3.3-70B-Instruct           (AWQ,    ~37 GB)
  llama3-8b         meta-llama/Llama-3.1-8B-Instruct            (FP16,   ~16 GB)
EOF
    exit 1
fi

PORT="${SGLANG_PORT:-30000}"
HOST="${SGLANG_HOST:-127.0.0.1}"

# Where HuggingFace + sglang should cache weights. Default to /media/volume/llm
# because the boot disk on this machine is small.
LLM_CACHE_DIR="${LLM_CACHE_DIR:-/media/volume/llm}"
mkdir -p "${LLM_CACHE_DIR}"
export HF_HOME="${LLM_CACHE_DIR}"
export TRANSFORMERS_CACHE="${LLM_CACHE_DIR}"
export HF_HUB_CACHE="${LLM_CACHE_DIR}/hub"

# Per-model launch args. Tool-call parser is intentionally omitted because the
# agent's function_call path uses JSON-mode constrained decoding (sglang's
# strength) — uniform behavior across model families.
#
# --reasoning-parser qwen3 is added for Qwen3.5 models only: it splits the
# model's <think>...</think> block from the final answer so the agent receives
# a clean completion while still benefiting from chain-of-thought internally.
case "${ALIAS}" in
    gpt-oss-20b)
        MODEL_HF="openai/gpt-oss-20b"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.85
            --attention-backend triton
            --sampling-backend pytorch
            --reasoning-parser gpt-oss
            --disable-cuda-graph
            --disable-piecewise-cuda-graph
        )
        ;;

    deepseek-r1-qwen14b)
        MODEL_HF="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.82
            --attention-backend triton
            --sampling-backend pytorch
            --reasoning-parser deepseek-r1
            --disable-cuda-graph
            --disable-piecewise-cuda-graph
        )
        ;;

    # ── Qwen3.5 ──────────────────────────────────────────────────────────────
    qwen35-9b)
        # Dense 9B BF16: fits comfortably on a 40 GB A100 with 16k context.
        # Keep --disable-cuda-graph consistent with the Qwen3.5 27B recipe's
        # host-specific FlashInfer/JIT workaround.
        MODEL_HF="Qwen/Qwen3.5-9B"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.80
            --attention-backend triton
            --reasoning-parser qwen3
            --disable-cuda-graph
        )
        ;;
    qwen35-27b)
        # Dense 27B at FP8: ~27 GB weights, ~11 GB headroom for 8k KV cache.
        # Use the pre-quantized FP8 checkpoint — loading the BF16 base and
        # converting on-the-fly with --quantization fp8 OOMs on a 40 GB A100
        # because sglang materializes the full BF16 weights before quantizing.
        # --disable-cuda-graph avoids a FlashInfer JIT compile that fails on
        # this host (cccl/nvcc version mismatch in the pip CUDA-13 wheels).
        # Costs ~10-15% decode throughput; functional inference is unaffected.
        MODEL_HF="Qwen/Qwen3.5-27B-FP8"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.88
            --attention-backend triton
            --sampling-backend pytorch
            --reasoning-parser qwen3
            --disable-cuda-graph
        )
        ;;
    qwen35-35b-moe)
        # MoE 35B-A3B: only 3B params active per token, full 35B loaded in VRAM.
        # AWQ keeps total weight footprint to ~18 GB, leaving plenty for KV cache.
        MODEL_HF="Qwen/Qwen3.5-35B-A3B"
        EXTRA_ARGS=(
            --quantization awq
            --context-length 16384
            --mem-fraction-static 0.88
            --reasoning-parser qwen3
        )
        ;;

    # ── Qwen3 (previous generation) ──────────────────────────────────────────
    qwen3-32b)
        MODEL_HF="Qwen/Qwen3-32B-AWQ"
        EXTRA_ARGS=(
            --quantization awq
            --context-length 16384
            --mem-fraction-static 0.88
        )
        ;;
    # qwen3-30b-moe)
    #     MODEL_HF="Qwen/Qwen3-30B-A3B"
    #     EXTRA_ARGS=(
    #         --quantization fp8
    #         --context-length 8192
    #         --mem-fraction-static 0.88
    #     )
    #     ;;

# ── Gemma 4 ──────────────────────────────────────────────────────────────
    gemma4-26b)
        MODEL_HF="RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.88
        )
        ;;
    # Gemma 4 31B dense — should work, FP8-via-Marlin on standard shapes
    gemma4-31b)
        MODEL_HF="RedHatAI/gemma-4-31B-it-FP8-Dynamic"
        EXTRA_ARGS=(
            --context-length 8192
            --mem-fraction-static 0.95
            --kv-cache-dtype fp8_e5m2
            --attention-backend triton
            --sampling-backend pytorch
            --disable-cuda-graph
        )
        ;;

    # Gemma 3 27B dense — known-good Marlin shapes, your script already had it commented out
    gemma3-27b)
        MODEL_HF="google/gemma-3-27b-it"
        EXTRA_ARGS=(
            --quantization fp8
            --context-length 8192
            --mem-fraction-static 0.88
        )
        ;;

    # # ── Gemma 3 (previous generation) ────────────────────────────────────────
    # gemma3-27b)
    #     MODEL_HF="google/gemma-3-27b-it"
    #     EXTRA_ARGS=(
    #         --quantization fp8
    #         --context-length 8192
    #         --mem-fraction-static 0.88
    #     )
    #     ;;
    gemma3-12b)
        MODEL_HF="google/gemma-3-12b-it"
        EXTRA_ARGS=(
            --context-length 8192
            --mem-fraction-static 0.80
            --attention-backend triton
            --sampling-backend pytorch
            --disable-cuda-graph
            --disable-piecewise-cuda-graph
        )
        ;;

    # ── GLM ───────────────────────────────────────────────────────────────────
    glm47-flash)
        MODEL_HF="QuantTrio/GLM-4.7-Flash-AWQ"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.88
            --attention-backend triton
            --sampling-backend pytorch
            --disable-cuda-graph
            --disable-piecewise-cuda-graph
            --watchdog-timeout 1800
        )
        ;;

    # ── Llama ─────────────────────────────────────────────────────────────────
    llama33-70b)
        # 70B at AWQ 4-bit: ~37 GB weights. Tight but fits with 8k context.
        # Raise --context-length cautiously; every extra 1k tokens adds ~1 GB
        # KV cache for a 70B GQA model at this batch size.
        MODEL_HF="meta-llama/Llama-3.3-70B-Instruct"
        EXTRA_ARGS=(
            --quantization awq
            --context-length 8192
            --mem-fraction-static 0.90
        )
        ;;
    llama3-8b)
        MODEL_HF="unsloth/Meta-Llama-3.1-8B-Instruct"
        EXTRA_ARGS=(
            --context-length 16384
            --mem-fraction-static 0.85
            --attention-backend triton
            --sampling-backend pytorch
            --disable-cuda-graph
            --disable-piecewise-cuda-graph
        )
        ;;

    *)
        echo "Unknown alias: ${ALIAS}" >&2
        exec "$0"  # re-run with no args to print usage
        ;;
esac

echo "[sglang] alias=${ALIAS} model=${MODEL_HF} host=${HOST}:${PORT}"
echo "[sglang] extra args: ${EXTRA_ARGS[*]} $*"
echo "[sglang] cache dir: ${LLM_CACHE_DIR}"

# Resolve a Python interpreter that has sglang installed. Prefer the project
# venv (sglang was pip-installed there); fall back to whatever `python3` finds.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -x "${PROJECT_ROOT}/venv/bin/python" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/venv/bin/python"
    # Put the venv's bin on PATH so JIT-compiled kernels (Marlin / FlashInfer)
    # can find tools like `ninja` that are installed as venv-only binaries.
    export PATH="${PROJECT_ROOT}/venv/bin:${PATH}"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "[sglang] no python interpreter found" >&2
    exit 1
fi

# sglang's CUDA-graph capture insists on CUDA_HOME pointing at a CUDA toolkit
# layout (lib/ + include/). On hosts with no system-wide nvcc, fall back to
# the CUDA libs that ship with torch via the nvidia-cu* pip wheels.
if [[ -z "${CUDA_HOME:-}" ]]; then
    for cand in "${PROJECT_ROOT}/venv/lib/python"*"/site-packages/nvidia/cu13" \
                "${PROJECT_ROOT}/venv/lib/python"*"/site-packages/nvidia/cu12"; do
        if [[ -d "${cand}/lib" && -d "${cand}/include" ]]; then
            export CUDA_HOME="${cand}"
            export CUDA_PATH="${cand}"
            export LD_LIBRARY_PATH="${cand}/lib:${LD_LIBRARY_PATH:-}"
            echo "[sglang] CUDA_HOME=${CUDA_HOME} (from torch wheels)"
            break
        fi
    done
fi
if [[ -z "${CUDA_HOME:-}" ]]; then
    echo "[sglang] WARNING: CUDA_HOME not set and no nvidia/cu* wheel found" >&2
fi

# --served-model-name is set to the alias so config.yaml stays human-readable;
# the agent will send this exact string in the OpenAI `model` field.
exec "${PYTHON_BIN}" -m sglang.launch_server \
    --model-path "${MODEL_HF}" \
    --served-model-name "${ALIAS}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --enable-metrics \
    "${EXTRA_ARGS[@]}" \
    "$@"