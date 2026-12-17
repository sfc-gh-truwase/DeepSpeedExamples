#!/bin/bash
# Blog row: Optimizer offload, 8x Ascend 910B.
# Qwen3-14B 8K / Qwen3.5-9B 24K tokens per GPU, ZeRO-2 CPU AdamW, 10 steps / 1 warmup.
# ARM=untuned: unbound, pageable, OMP=1
# ARM=numa:    DeepSpeed launcher bound, pageable, OMP=1
# ARM=pin:     DeepSpeed launcher bound, pinned, OMP=1
# ARM=pin_unbound: unbound, pinned, OMP=1
# ARM=threads: unbound, pageable, OMP=40
# ARM=all:     DeepSpeed launcher bound, pinned, OMP=40
#
# Usage:
#   FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

export DS_PIN_MEMORY_BACKEND="${DS_PIN_MEMORY_BACKEND:-native}"

FAMILY="${FAMILY:-qwen3}"
if [ "$FAMILY" = qwen3 ]; then
    MODEL="${MODEL:-$MODEL_DIR/Qwen3-14B}"
    SEQ="${SEQ:-8192}"
else
    MODEL="${MODEL:-$MODEL_DIR/Qwen3.5-9B}"
    SEQ="${SEQ:-24576}"
fi
ARM="${ARM:-all}"
case "$ARM" in
    untuned) NUMA_BIND=ds_unbound; PIN=0; OMP=1; WRAP="" ;;
    numa) NUMA_BIND=ds_bind_cores; PIN=0; OMP=1; WRAP="$NPU_DIR/omp1_launcher_wrap.py" ;;
    pin) NUMA_BIND=ds_bind_cores; PIN=1; OMP=1; WRAP="$NPU_DIR/omp1_launcher_wrap.py" ;;
    pin_unbound) NUMA_BIND=ds_unbound; PIN=1; OMP=1; WRAP="" ;;
    threads) NUMA_BIND=ds_unbound; PIN=0; OMP=40; WRAP="" ;;
    all) NUMA_BIND=ds_bind_cores; PIN=1; OMP=40; WRAP="" ;;
    *) echo "ARM must be untuned, numa, pin, pin_unbound, threads or all" >&2; exit 2 ;;
esac
ascend_multi_env
export OMP_NUM_THREADS="$OMP"
export DS_LAUNCHER_WRAP="$WRAP"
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
