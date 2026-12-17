#!/bin/bash
# Blog row: Model-tensor offload, Ascend 910B.
# Single device, Qwen3-4B (seq 6144) / Qwen3.5-4B (seq 4096), native pin backend,
# DeepSpeed launcher binding (--bind_cores_to_rank --bind_core_list=0-39; OMP_NUM_THREADS=40), 10 steps, 1 warmup.
# Usage:
#   FAMILY=qwen3   npu_bench/model_tensor_offload_npu.sh
#   FAMILY=qwen3.5 npu_bench/model_tensor_offload_npu.sh
#   MODEL=/path/Qwen3-8B SEQ=2048 npu_bench/model_tensor_offload_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

FAMILY="${FAMILY:-qwen3}"
MODEL="${MODEL:-$(model_for_family "$FAMILY")}"
if [ "$FAMILY" = qwen3 ]; then
    SEQ="${SEQ:-6144}"
else
    SEQ="${SEQ:-4096}"
fi
STEPS="${STEPS:-10}"
WARMUP="${WARMUP:-1}"
export DS_PIN_MEMORY_BACKEND="${DS_PIN_MEMORY_BACKEND:-native}"
ascend_single_env

cd "$BENCH_DIR"
# Disable transparent huge pages in the benchmark process itself, then exec
# the benchmark. Keeping this inline avoids a separate wrapper file.
THP_DISABLE_CODE='
import ctypes, os, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
if libc.prctl(41, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "prctl(PR_SET_THP_DISABLE) failed")
os.execv(sys.executable, [sys.executable] + sys.argv[1:])
'
EXTRA=""
if [ "${NO_OFFLOAD:-0}" = "1" ]; then EXTRA="--no-offload"; fi
exec "$ASCEND_DS" --include "localhost:${SINGLE_CHIP}" --bind_cores_to_rank \
    --bind_core_list="$SINGLE_CORES" --no_local_rank --no_python \
    "$ASCEND_PY" -c "$THP_DISABLE_CODE" model_tensor_offload/bench.py --model "$MODEL" --batch 1 --seq "$SEQ" \
    --steps "$STEPS" --warmup "$WARMUP" $EXTRA
