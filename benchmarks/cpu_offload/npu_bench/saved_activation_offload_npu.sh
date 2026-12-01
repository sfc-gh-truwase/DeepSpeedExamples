#!/bin/bash
# Blog rows: Saved-activation offload, Ascend 910B3.
#
# Single device (SINGLE=1, default), CPU Adam, native pin, 10 steps / 1 warmup:
#   Qwen3-4B    24K, manifest seqprobe_2026-11-25/prep1c_saooff_Qwen3-4B_24576.json
#   Qwen3.5-4B  16K, manifest Qwen354B_16384_manifest_cal.json
# Multi device (MULTI=1), GPU Adam, 5 warmups, ARM=untuned|numa|pin|pin_unbound:
#   Qwen3-4B    8K, manifest Qwen34B_8192_manifest.json
#   Qwen3.5-4B  8K, manifest Qwen354B_8192_manifest_cal.json
#
# Usage:
#   FAMILY=qwen3   PIN=1 npu_bench/saved_activation_offload_npu.sh
#   FAMILY=qwen3.5 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_blog_env_npu.sh"

FAMILY="${FAMILY:-qwen3}"
MULTI="${MULTI:-0}"
MODEL="${MODEL:-$(model_for_family "$FAMILY")}"
export DS_PIN_MEMORY_BACKEND="${DS_PIN_MEMORY_BACKEND:-native}"

if [ "$MULTI" = 0 ]; then
    PIN="${PIN:-1}"
    if [ "$FAMILY" = qwen3 ]; then
        SEQ="${SEQ:-24576}"
        MANIFEST="${MANIFEST:-$BENCH_DIR/results_blog/ascend_910b3/seqprobe_2026-11-25/prep1c_saooff_Qwen3-4B_24576.json}"
    else
        SEQ="${SEQ:-16384}"
        MANIFEST="${MANIFEST:-$RESULTS_DIR/Qwen354B_16384_manifest_cal.json}"
    fi
    ascend_single_env
    cd "$BENCH_DIR"
    exec "$ASCEND_DS" --include "localhost:${SINGLE_CHIP}" --bind_cores_to_rank \
        --bind_core_list="$SINGLE_CORES" --no_local_rank \
        saved_activation_offload/bench_npu.py --model "$MODEL" --batch 1 --seq "$SEQ" \
        --steps 10 --warmup 1 --offload-optimizer --act-mem-opt \
        --offload-tensors -1 --credits 1 --prefetch 2 --mode offload \
        --pin "$PIN" --manifest-out "$MANIFEST"
fi

# Multi device: 8 cards, GPU Adam, 5 warmups. The table's Pinning column is
# per-rank pageable / per-rank pinned; NUMA and All use untuned unbound as the
# denominator.
ARM="${ARM:-pin}"
case "$ARM" in
    untuned) WRAP=(); PIN=0 ;;
    numa) WRAP=("$NPU_DIR/rank_numa_wrap_npu.py"); PIN=0 ;;
    pin) WRAP=("$NPU_DIR/rank_numa_wrap_npu.py"); PIN=1 ;;
    pin_unbound) WRAP=(); PIN=1 ;;
    *) echo "ARM must be untuned, numa, pin or pin_unbound" >&2; exit 2 ;;
esac
if [ "$FAMILY" = qwen3 ]; then
    SEQ="${SEQ:-8192}"
    MANIFEST="${MANIFEST:-$RESULTS_DIR/Qwen34B_8192_manifest.json}"
else
    SEQ="${SEQ:-8192}"
    MANIFEST="${MANIFEST:-$RESULTS_DIR/Qwen354B_8192_manifest_cal.json}"
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$MULTI_VISIBLE}"
export DS_NPU_COMPAT=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
cd "$BENCH_DIR"
cmd=("$ASCEND_PY" -m torch.distributed.run --standalone --nproc_per_node=8
     --master_port "${MASTER_PORT:-$((31000 + $$ % 500))}" "${WRAP[@]+"${WRAP[@]}"}"
     --model "$MODEL" --batch 1 --seq "$SEQ" --steps 10 --warmup 5
     --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2
     --mode offload --pin "$PIN" --credit-timeout-s 180
     --manifest-out "$MANIFEST")
if [ "$ARM" = untuned ] || [ "$ARM" = pin_unbound ]; then
    cmd=("$ASCEND_PY" -m torch.distributed.run --standalone --nproc_per_node=8
         --master_port "${MASTER_PORT:-$((31000 + $$ % 500))}"
         saved_activation_offload/bench_npu.py
         --model "$MODEL" --batch 1 --seq "$SEQ" --steps 10 --warmup 5
         --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2
         --mode offload --pin "$PIN" --credit-timeout-s 180
         --manifest-out "$MANIFEST")
fi
exec "${cmd[@]}"
