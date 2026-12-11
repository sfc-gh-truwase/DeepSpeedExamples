#!/bin/bash
# Blog row: Optimizer offload, 8x Ascend 910B3.
# Qwen3-4B / Qwen3.5-4B, 4K tokens per GPU, ZeRO-2 CPU AdamW, 10 steps / 1 warmup.
# ARM=untuned: unbound, pageable, OMP=1
# ARM=numa:    per-rank numactl, pageable, OMP=1
# ARM=pin:     per-rank numactl, pinned, OMP=1
# ARM=pin_unbound: unbound, pinned, OMP=1
# ARM=threads: unbound, pageable, OMP=40
# ARM=all:     per-rank numactl, pinned, OMP=40
#
# Usage:
#   FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

export DS_PIN_MEMORY_BACKEND="${DS_PIN_MEMORY_BACKEND:-native}"

FAMILY="${FAMILY:-qwen3}"
MODEL="${MODEL:-$(model_for_family "$FAMILY")}"
SEQ="${SEQ:-4096}"
ARM="${ARM:-all}"
case "$ARM" in
    untuned) NUMA_BIND=none; PIN=0; OMP=1 ;;
    numa) NUMA_BIND=node; PIN=0; OMP=1 ;;
    pin) NUMA_BIND=node; PIN=1; OMP=1 ;;
    pin_unbound) NUMA_BIND=none; PIN=1; OMP=1 ;;
    threads) NUMA_BIND=none; PIN=0; OMP=40 ;;
    all) NUMA_BIND=node; PIN=1; OMP=40 ;;
    *) echo "ARM must be untuned, numa, pin, pin_unbound, threads or all" >&2; exit 2 ;;
esac
ascend_multi_env
export OMP_NUM_THREADS="$OMP"
cd "$BENCH_DIR"
cmd=("$ASCEND_PY" activation_offload/bench_8gpu_npu.py --nproc 8
     --numa_bind "$NUMA_BIND" --zero2_offload --cpu_optimizer AdamW
     --fused_ce --tiled_mlp_shards 4 --model_name "$MODEL"
     --mbs 1 --gas 1 --modes gc --seqlens "$SEQ" --warmup 1 --iters 10)
if [ "$PIN" = 1 ]; then
    cmd+=(--opt_pin_memory)
else
    cmd+=(--no-opt_pin_memory)
fi
exec "${cmd[@]}"
