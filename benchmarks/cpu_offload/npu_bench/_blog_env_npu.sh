#!/bin/bash
# Shared environment for the NPU scripts behind the blog's tables.
# Override any path with an environment variable; defaults follow the repo layout
# and the active Python environment.
NPU_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$NPU_DIR/.." && pwd)"
# Resolve the toolchain from the active environment instead of a fixed conda
# path. Override ASCEND_PY / ASCEND_DS / ASCEND_PREFIX for a different setup.
MODEL_DIR="${MODEL_DIR:-$(cd "$BENCH_DIR/../.." && pwd)/model}"
RESULTS_DIR="${RESULTS_DIR:-$BENCH_DIR/results_blog/ascend_910b}"
SINGLE_CHIP="${SINGLE_CHIP:-15}"
SINGLE_CORES="${SINGLE_CORES:-0-39}"
MULTI_VISIBLE="${MULTI_VISIBLE:-8,9,10,11,12,13,14,15}"
ASCEND_PY="${ASCEND_PY:-$(command -v python3 || command -v python || true)}"
if [ -z "$ASCEND_PY" ]; then
    echo "No Python found. Activate the Ascend conda env or set ASCEND_PY." >&2
    exit 1
fi
ASCEND_PREFIX="${ASCEND_PREFIX:-$(cd "$(dirname "$(dirname "$ASCEND_PY")")" && pwd)}"
ASCEND_BIN="${ASCEND_BIN:-$ASCEND_PREFIX/bin}"
ASCEND_LIB="${ASCEND_LIB:-$ASCEND_PREFIX/lib}"
export PATH="$ASCEND_BIN:$PATH"
export LD_LIBRARY_PATH="$ASCEND_LIB:${LD_LIBRARY_PATH:-}"
ASCEND_DS="${ASCEND_DS:-$(command -v deepspeed || true)}"
if [ -z "$ASCEND_DS" ]; then
    echo "deepspeed not found. Activate the Ascend env or set ASCEND_DS." >&2
    exit 1
fi
ulimit -l unlimited 2>/dev/null || true

# All Ascend blog rows use DeepSpeed's native pin backend with device registration.
# Set these here so wrappers cannot silently fall back to Torch when the caller's
# environment does not define them.
export DS_PIN_MEMORY_BACKEND=native
export DS_PIN_MEMORY_REGISTER_DEVICE=1

# Local Ascend model directories (config + tokenizer; the benches use random
# weights, matching the published rows).
model_for_family() {
    case "$1" in
        qwen3) echo "${MODEL:-$MODEL_DIR/Qwen3-4B}" ;;
        qwen3.5) echo "${MODEL:-$MODEL_DIR/Qwen3.5-4B}" ;;
        *) echo "unknown FAMILY=$1 (use qwen3 or qwen3.5)" >&2; exit 2 ;;
    esac
}

ascend_single_env() {
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$SINGLE_CHIP}"
    export DS_NPU_COMPAT=1
}

ascend_multi_env() {
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$MULTI_VISIBLE}"
    export DS_NPU_COMPAT=1
    export DS_NPU_RANK_NUMA=1
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
}

# 4K pageable baseline for the copy microbench.
thp_4k() {
    export THP_MODE=4k
}
thp_2m() {
    export THP_MODE=2m
}
