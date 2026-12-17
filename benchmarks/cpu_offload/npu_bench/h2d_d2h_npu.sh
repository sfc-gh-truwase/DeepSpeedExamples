#!/bin/bash
# Blog row: Host-device copy, Ascend 910B.
# 256 MiB copies. MODE selects the host page size: 4k, 2m, or 64k (64k needs a
# reserved hugetlb pool). The helper writes and verifies the actual host
# buffers, records event and wall timing, and emits COPYRESULT JSON. Each
# invocation runs REPEATS fresh processes (default 3) and prints the per-rep
# JSON records for the median.
#
# Usage:
#   MODE=4k SCOPE=single BUFFER_MODE=random SEED=0 npu_bench/h2d_d2h_npu.sh
#   MODE=2m SCOPE=all    BUFFER_MODE=random SEED=0 npu_bench/h2d_d2h_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

# Explicit native MAPPED backend for the published copy rows.
export DS_PIN_MEMORY_BACKEND=native
export DS_PIN_MEMORY_REGISTER_DEVICE=1

MODE="${MODE:-4k}"
SCOPE="${SCOPE:-single}"
SIZE_MIB="${SIZE_MIB:-256}"
REPEATS="${REPEATS:-3}"
export THP_MODE="$MODE"
export SIZE_MIB
cd "$BENCH_DIR"

if [ "$SCOPE" = single ]; then
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$SINGLE_CHIP}"
    export DS_NPU_COMPAT=1
    export LOCAL_RANK=0
    for rep in $(seq 1 "$REPEATS"); do
        export REP="$rep"
        echo "[copy] rep $rep/$REPEATS"
        "$ASCEND_DS" --include "localhost:${SINGLE_CHIP}" --bind_cores_to_rank \
            --bind_core_list="$SINGLE_CORES" --no_local_rank --no_python \
            "$ASCEND_PY" "$NPU_DIR/copy_wall_npu.py"
    done
    exit 0
fi

if [ "$SCOPE" != all ]; then
    echo "SCOPE must be single or all" >&2
    exit 2
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$MULTI_VISIBLE}"
export DS_NPU_COMPAT=1
for rep in $(seq 1 "$REPEATS"); do
    export REP="$rep"
    echo "[copy] rep $rep/$REPEATS"
    "$ASCEND_DS" --include "localhost:$MULTI_VISIBLE" \
        --bind_cores_to_rank --no_local_rank "$NPU_DIR/copy_wall_npu.py"
done
