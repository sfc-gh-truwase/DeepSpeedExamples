#!/bin/bash
# Blog rows: Saved-activation offload, Ascend 910B.
#
# Single device (SINGLE=1, default), CPU Adam, native pin, 10 steps / 1 warmup:
#   Qwen3-4B    12K, manifest defaults to Qwen34B_12288_manifest.json
#   Qwen3.5-4B  12K, manifest defaults to Qwen354B_12288_manifest_cal.json
# Multi device (MULTI=1), GPU Adam, 5 warmups, ARM=untuned|numa|pin|pin_unbound:
#   Qwen3-4B    8K, manifest defaults to Qwen34B_8192_manifest.json
#   Qwen3.5-4B  8K, manifest defaults to Qwen354B_8192_manifest_cal.json
# Manifests are generated locally by bench_npu.py discovery and are not
# committed; prepare multi-device manifests with --prepare-seqs and set MANIFEST.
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
        SEQ="${SEQ:-12288}"
        MANIFEST="${MANIFEST:-$RESULTS_DIR/Qwen34B_12288_manifest.json}"
    else
        SEQ="${SEQ:-12288}"
        MANIFEST="${MANIFEST:-$RESULTS_DIR/Qwen354B_12288_manifest_cal.json}"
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

# Multi device: 8 NPU dies, GPU Adam, 5 warmups. Pinning is untuned (unbound
# pageable) / pinned-unbound; NUMA is untuned / bound pageable; All is untuned /
# bound pinned.
ARM="${ARM:-pin}"
case "$ARM" in
    untuned) BIND=0; PIN=0; WRAP_WRAPPER=0 ;;
    numa) BIND=1; PIN=0; WRAP_WRAPPER=1 ;;
    pin) BIND=1; PIN=1; WRAP_WRAPPER=1 ;;
    pin_unbound) BIND=0; PIN=1; WRAP_WRAPPER=0 ;;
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
launcher=("$ASCEND_DS" --include "localhost:$MULTI_VISIBLE" --no_local_rank)
if [ "$BIND" = 1 ]; then
    launcher+=(--bind_cores_to_rank)
fi
cmd=("${launcher[@]}")
if [ "$WRAP_WRAPPER" = 1 ]; then
    cmd+=("$NPU_DIR/omp1_launcher_wrap.py")
fi
cmd+=(saved_activation_offload/bench_npu.py --model "$MODEL" --batch 1 --seq "$SEQ"
      --steps 10 --warmup 5 --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1
      --prefetch 2 --mode offload --pin "$PIN" --credit-timeout-s 180
      --manifest-out "$MANIFEST")
exec "${cmd[@]}"
