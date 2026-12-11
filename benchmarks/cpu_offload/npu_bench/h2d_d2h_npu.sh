#!/bin/bash
# Blog row: Host-device copy, Ascend 910B3.
# 256 MiB copies. MODE selects the host page size: 4k, 2m, or 64k (64k needs a
# reserved hugetlb pool). The helper prints pageable, native-registered and
# torch-pin GB/s; the table's ratio is computed from those lines.
#
# Usage:
#   MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh
#   MODE=2m SCOPE=all    npu_bench/h2d_d2h_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

MODE="${MODE:-4k}"
SCOPE="${SCOPE:-single}"
SIZE_MIB="${SIZE_MIB:-256}"
ITERS="${ITERS:-400}"
export THP_MODE="$MODE"
export SIZE_MIB ITERS
cd "$BENCH_DIR"

if [ "$SCOPE" = single ]; then
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$SINGLE_CHIP}"
    export DS_NPU_COMPAT=1
    export LOCAL_RANK=0
    exec numactl -m "$SINGLE_NODE" -C "$SINGLE_CORES" "$ASCEND_PY" "$NPU_DIR/copy_wall_npu.py"
fi

if [ "$SCOPE" != all ]; then
    echo "SCOPE must be single or all" >&2
    exit 2
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$MULTI_VISIBLE}"
export DS_NPU_COMPAT=1
exec "$ASCEND_DS" --include "localhost:$MULTI_VISIBLE" \
    --bind_cores_to_rank --no_local_rank "$NPU_DIR/copy_wall_npu.py"
