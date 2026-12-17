#!/bin/bash
# Blog rows: Activation checkpoint offload, Ascend 910B.
#
# Single device (SINGLE=1, default), pinned-vs-pageable:
#   Qwen3-4B    128K packed 4K (32x4096), ds_async, native pin, DeepSpeed launcher --bind_cores_to_rank --bind_core_list="$SINGLE_CORES"
#   Qwen3.5-4B  72K dense, hf_offload, native pin, DeepSpeed launcher --bind_cores_to_rank --bind_core_list="$SINGLE_CORES"
# Multi device (MULTI=1), GPU Adam, ARM=untuned|numa|pin_unbound|all (OMP 1 except all=40):
#   Qwen3-4B    76K packed 4K (19x4096), ds_async, native pin
#   Qwen3.5-4B  64K dense, ds_async, native pin
#
# Usage:
#   FAMILY=qwen3   PIN=1 npu_bench/activation_offload_npu.sh            # single pinned arm
#   FAMILY=qwen3   PIN=0 npu_bench/activation_offload_npu.sh            # single pageable arm
#   FAMILY=qwen3.5 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh  # multi All arm
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

FAMILY="${FAMILY:-qwen3}"
MULTI="${MULTI:-0}"
MODEL="${MODEL:-$(model_for_family "$FAMILY")}"
export DS_PIN_MEMORY_BACKEND="${DS_PIN_MEMORY_BACKEND:-native}"

if [ "$MULTI" = 0 ]; then
    PIN="${PIN:-1}"
    ascend_single_env
    cd "$BENCH_DIR"
    LAUNCHER=("$ASCEND_DS" --include "localhost:${SINGLE_CHIP}" --bind_cores_to_rank
              --bind_core_list="$SINGLE_CORES" --no_local_rank --no_python "$ASCEND_PY")
    if [ "$FAMILY" = qwen3 ]; then
        SEQ="${SEQ:-131072}"
        PACK_LENS="$("$ASCEND_PY" -c 'print(",".join(["4096"] * 32))')"
        MODE=ds_async
        PACKED=(--packed_seq --pack_lens "$PACK_LENS" --packed_tiled_remat_budget 0)
    else
        SEQ="${SEQ:-73728}"
        MODE=hf_offload
        PACKED=()
    fi
    cmd=("${LAUNCHER[@]}" activation_offload/bench_8gpu_npu.py
         --nproc 1 --numa_bind none --zero2_offload --cpu_optimizer AdamW
         --fused_ce --tiled_mlp_shards 4 --model_name "$MODEL"
         --mbs 1 --gas 1 --modes "$MODE" --seqlens "$SEQ"
         "${PACKED[@]+"${PACKED[@]}"}" --warmup 1 --iters 10)
    if [ "$PIN" = 1 ]; then
        cmd+=(--act_pin_memory --opt_pin_memory)
    else
        cmd+=(--no-act_pin_memory --no-opt_pin_memory)
    fi
    exec "${cmd[@]}"
fi

# Multi device. Pinning is untuned / pinned-unbound, NUMA is untuned / bound
# pageable, and All is untuned / bound pinned; the same total token count as the
# single row.
ARM="${ARM:-all}"
case "$ARM" in
    untuned) NUMA_BIND=ds_unbound; PIN=0; OMP=1; WRAP="" ;;
    numa) NUMA_BIND=ds_bind_cores; PIN=0; OMP=1; WRAP="$NPU_DIR/omp1_launcher_wrap.py" ;;
    pin_unbound) NUMA_BIND=ds_unbound; PIN=1; OMP=1; WRAP="" ;;
    all) NUMA_BIND=ds_bind_cores; PIN=1; OMP=40; WRAP="" ;;
    *) echo "ARM must be untuned, numa, pin_unbound or all" >&2; exit 2 ;;
esac
if [ "$FAMILY" = qwen3 ]; then
    SEQ="${SEQ:-77824}"
    MODE=ds_async
    PACK_LENS="$("$ASCEND_PY" -c 'print(",".join(["4096"] * 19))')"
    PACKED=(--packed_seq --pack_lens "$PACK_LENS" --packed_tiled_remat_budget 0)
else
    SEQ="${SEQ:-65536}"
    MODE=ds_async
    PACKED=()
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$OMP}"
export DS_LAUNCHER_WRAP="$WRAP"
ascend_multi_env
cd "$BENCH_DIR"
cmd=("$ASCEND_PY" activation_offload/bench_8gpu_npu.py --nproc 8
     --numa_bind "$NUMA_BIND" --zero2 --fused_ce --tiled_mlp_shards 4
     --model_name "$MODEL" --mbs 1 --gas 1 --modes "$MODE" --seqlens "$SEQ"
     "${PACKED[@]+"${PACKED[@]}"}" --warmup 1 --iters 10)
if [ "$PIN" = 1 ]; then
    cmd+=(--act_pin_memory)
else
    cmd+=(--no-act_pin_memory)
fi
exec "${cmd[@]}"
