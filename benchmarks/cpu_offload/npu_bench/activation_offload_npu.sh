#!/bin/bash
# Blog rows: Activation checkpoint offload, Ascend 910B3.
#
# Single device (SINGLE=1, default), 64K tokens, pinned-vs-pageable:
#   Qwen3-4B    64K packed 4K (16x4096), ds_async, native pin, numactl -m "$SINGLE_NODE" -C "$SINGLE_CORES"
#   Qwen3.5-4B  dense 64K, hf_offload, native pin, numactl -m "$SINGLE_NODE" -C "$SINGLE_CORES"
# Multi device (MULTI=1), GPU Adam, ARM=untuned|numa|pin_unbound|all:
#   Qwen3-4B    64K packed 4K (16x4096), ds_async, native pin
#   Qwen3.5-4B  32K dense, hf_offload, native pin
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
    if [ "$FAMILY" = qwen3 ]; then
        SEQ="${SEQ:-65536}"
        PACK_LENS="$("$ASCEND_PY" -c 'print(",".join(["4096"] * 16))')"
        cmd=(numactl -m "$SINGLE_NODE" -C "$SINGLE_CORES" "$ASCEND_PY" activation_offload/bench_8gpu_npu.py
             --nproc 1 --numa_bind none --zero2_offload --cpu_optimizer AdamW
             --fused_ce --tiled_mlp_shards 4 --model_name "$MODEL"
             --mbs 1 --gas 1 --modes ds_async --seqlens "$SEQ"
             --packed_seq --pack_lens "$PACK_LENS" --packed_tiled_remat_budget 0
             --warmup 1 --iters 10)
        if [ "$PIN" = 1 ]; then
            cmd+=(--act_pin_memory --opt_pin_memory)
        else
            cmd+=(--no-act_pin_memory --no-opt_pin_memory)
        fi
    else
        SEQ="${SEQ:-65536}"
        cmd=(numactl -m "$SINGLE_NODE" -C "$SINGLE_CORES" "$ASCEND_PY" activation_offload/bench_npu.py
             --model "$MODEL" --batch 1 --seq "$SEQ" --steps 10 --warmup 1
             --offload-optimizer --act-mem-opt --pin "$PIN")
    fi
    exec "${cmd[@]}"
fi

# Multi device. The table's three columns are untuned, per-rank pageable and
# per-rank pinned; the same total token count as the single row.
ARM="${ARM:-all}"
case "$ARM" in
    untuned) NUMA_BIND=none; PIN=0 ;;
    numa) NUMA_BIND=node; PIN=0 ;;
    pin_unbound) NUMA_BIND=none; PIN=1 ;;
    all) NUMA_BIND=node; PIN=1 ;;
    *) echo "ARM must be untuned, numa, pin_unbound or all" >&2; exit 2 ;;
esac
if [ "$FAMILY" = qwen3 ]; then
    SEQ="${SEQ:-65536}"
    MODE=ds_async
    PACK_LENS="$("$ASCEND_PY" -c 'print(",".join(["4096"] * 16))')"
    PACKED=(--packed_seq --pack_lens "$PACK_LENS" --packed_tiled_remat_budget 0)
else
    SEQ="${SEQ:-32768}"
    MODE=hf_offload
    PACKED=()
fi
ascend_multi_env
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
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
