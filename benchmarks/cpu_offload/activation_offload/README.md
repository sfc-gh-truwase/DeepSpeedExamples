# Activation / checkpoint hidden-state offload

Compares `use_pin_memory` True vs False on `CheckpointHiddenStatesOffload`
with **async / side streams held on**. This is not the async-vs-blocking
table from DeepSpeed #8282.

See the [parent README](../README.md).

Published rows use ``--model`` (config + random weights, bf16, non-reentrant
checkpointing). Synthetic ``--hidden/--layers`` is smoke only. The HF timed
step is causal-LM forward loss, backward, and a full-parameter AdamW update.

H200 (async on, pin vs pageable):

```bash
ulimit -l unlimited
python bench.py --model Qwen/Qwen3-8B --batch 1 --seq 8192
python bench.py --model Qwen/Qwen3.5-9B --batch 1 --seq 8192
```

ZeRO-2 CPU optimizer offload (params stay on GPU; scale sequence length):

```bash
python bench.py --model Qwen/Qwen3-8B --batch 1 --seq 32768 --offload-optimizer
python bench.py --model Qwen/Qwen3.5-9B --batch 1 --seq 32768 --offload-optimizer
```

HF path defaults to Liger (RoPE, RMSNorm, SwiGLU, fused linear CE) plus DeepSpeed
TiledMLP. If Liger fused CE is missing, DeepSpeed ``TiledFusedLogitsLoss`` is used.
Qwen3.5 gets Liger fused linear CE from liger-kernel 0.8.4; it also needs
``flash-linear-attention`` and ``causal-conv1d``, or its linear-attention layers fall
back to a much slower pure-PyTorch path. Disable with ``--no-act-mem-opt``.

The pinned arm uses ``DS_PIN_MEMORY_BACKEND=native`` with device registration unless the
caller sets the backend (``npu_bench/activation_offload_npu.sh`` defaults to ``native``).

## Environment setup (H200, CUDA)

```bash
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ulimit -l unlimited
```

One-click run — `cuda/run.sh` runs the published H200 row (Qwen3-8B,
batch 1 × seq 65536, ZeRO-2 CPU AdamW, Liger fused linear CE + TiledMLP,
10 steps / 1 warmup), bound to the GPU's NUMA node:

```bash
cd cuda && ./run.sh                           # model from the HF hub
cd cuda && MODEL=/path/to/Qwen3-8B ./run.sh   # local checkpoint
cd cuda && MODEL=Qwen/Qwen3.5-9B ./run.sh     # Qwen3.5 row
cd cuda && SEQ=8192 ./run.sh                  # shorter sequence
```

Manual equivalent of the pinned parameters:

```bash
python bench.py --model Qwen/Qwen3-8B --batch 1 \
    --seq 65536 --offload-optimizer --act-mem-opt --steps 10 --warmup 1
```

## Environment setup (Ascend 910B3, CANN 9.1.0 + torch 2.10)

```bash
conda activate <your-env>            # torch_npu env, e.g. torch 2.10.0+cpu + torch_npu 2.10.0.post7 + transformers 5.19.0
source <your-cann-install>/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
ulimit -l unlimited
```

One-click run — `npu_bench/activation_offload_npu.sh` runs the published Ascend 910B3 rows
(Qwen3-4B 64K packed 4K, Qwen3.5-4B 64K dense; 10 steps / 1 warmup, native pin). Run from
`benchmarks/cpu_offload`:

```bash
FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh
FAMILY=qwen3.5 PIN=1 npu_bench/activation_offload_npu.sh
```

See [`npu_bench/BLOG_TABLES_NPU.md`](../npu_bench/BLOG_TABLES_NPU.md) for the exact published values.

Multi-device (8 cards, `ARM=untuned|numa|pin_unbound|all`):

```bash
FAMILY=qwen3 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh
FAMILY=qwen3.5 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh
```
