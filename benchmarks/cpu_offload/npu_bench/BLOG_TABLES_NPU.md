# Blog table scripts — Ascend 910B3 (`*_npu`)

These scripts are the NPU counterparts of the recipes ruwase's benchmark README
uses. The names follow the benchmark workload names with an `_npu` suffix;
shared helpers live in `npu_bench/`.

All scripts are run from `benchmarks/cpu_offload` as `npu_bench/<script>`. They resolve `python` and `deepspeed`
from the active Ascend conda environment (`PATH`); the model/results paths
default to the repo layout. Override `ASCEND_PY`, `ASCEND_DS`,
`ASCEND_PREFIX`, `MODEL_DIR` or `RESULTS_DIR` when needed.

```bash
conda activate tzzcann          # or put its bin on PATH
# or, without activating:
# ASCEND_PY=/path/to/python ASCEND_DS=/path/to/deepspeed npu_bench/model_tensor_offload_npu.sh
```

The single-card CPU/NUMA binding defaults are `SINGLE_NODE=0`,
`SINGLE_CORES=0-39`; the multi-card list is `MULTI_VISIBLE=8..15`. All three are
plain environment overrides. The H200 rows are the same `bench.py` /
`bench_8gpu.py` commands documented in [`README.md`](../README.md); the B60 rows are
still pending.

## Scripts

| Script | Blog row | Scope |
|---|---|---|
| `model_tensor_offload_npu.sh` | Model-tensor offload | single device |
| `optimizer_offload_npu.sh` | Optimizer offload | 8 cards |
| `activation_offload_npu.sh` | Activation checkpoint offload | single / 8 cards |
| `saved_activation_offload_npu.sh` | Saved-activation offload | single / 8 cards |
| `h2d_d2h_npu.sh` | Host-device copy | single / 8 cards |
| `_blog_env_npu.sh` | shared paths/env | helper |
| `rank_numa_wrap_npu.py` | per-rank numactl wrapper | saved multi helper |
| `copy_wall_npu.py` | wall-clock copy + huge-page knob | copy helper |

## Single-device table

| Table row | Ascend value | Command |
|---|---:|---|
| Model-tensor, Qwen3 | 1.29× (2K) | `FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh` |
| Model-tensor, Qwen3.5 | 1.27× (2K) | `FAMILY=qwen3.5 npu_bench/model_tensor_offload_npu.sh` |
| Activation checkpoint, Qwen3 | 1.01× (64K) | `FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh` |
| Activation checkpoint, Qwen3.5 | 1.00× (64K) | `FAMILY=qwen3.5 PIN=1 npu_bench/activation_offload_npu.sh` |
| Saved-activation, Qwen3 | 1.15× (24K) | `FAMILY=qwen3 PIN=1 npu_bench/saved_activation_offload_npu.sh` |
| Saved-activation, Qwen3.5 | 1.11× (16K) | `FAMILY=qwen3.5 PIN=1 npu_bench/saved_activation_offload_npu.sh` |

The pageable arm of each pair is `PIN=0`; the script prints one arm, so run both
and divide. The model-tensor script runs the bench's internal pin/pageable pair
and prints `pinning speedup`.

Exact single-device parameters:

- **Model-tensor**: Qwen3-4B / Qwen3.5-4B, batch 1, seq 2048, 10 steps, 1 warmup,
  native pin backend, DeepSpeed launcher binding (`numactl -m 0 -C 0-39`).
- **Activation, Qwen3**: packed 4K-token samples (16×4096 = 64K), `ds_async`,
  CPU AdamW, native pin backend, `numactl -m 0 -C 0-39`, 10 steps / 1 warmup.
  Measured 19.4863 -> 19.3482 s (1.0071×), 28.70 GB peak, `numerics_valid=true`.
- **Activation, Qwen3.5**: dense 64K, `hf_offload`, CPU AdamW, native pin backend,
  `numactl -m 0 -C 0-39`, 10 steps / 1 warmup. Measured 34.354 -> 34.242 s
  (1.0033×), 50.32 GB peak. Packed 4K was 1.003× with `numerics_valid=false`, so
  it is not used.
- **Saved, Qwen3**: 24K, CPU Adam, native pin, manifest
  `results_blog/ascend_910b3/seqprobe_2026-11-25/prep1c_saooff_Qwen3-4B_24576.json`,
  10 steps / 1 warmup; measured 13.298 -> 11.539 s (1.15×), 36.38 GB peak.
- **Saved, Qwen3.5**: 16K, CPU Adam, native pin, manifest
  `results_blog/ascend_910b3/multi_final_2026-11-25/Qwen354B_16384_manifest_cal.json`,
  10 steps / 1 warmup; measured 10.541 -> 9.516 s (1.11×), 43.58 GB peak.
  20K was 1.09× and 24K OOMs, so 16K remains.

## Multi-device table (8×Ascend 910B3)

| Table row | Ascend value (Pinning / NUMA / CPU threads / All) | Command |
|---|---|---|
| Optimizer, Qwen3 | 1.14 / 1.02 / 1.80 / 2.03 | `FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh` |
| Optimizer, Qwen3.5 | 1.12 / 1.03 / 1.63 / 1.91 | `FAMILY=qwen3.5 ARM=all npu_bench/optimizer_offload_npu.sh` |
| Activation, Qwen3 | 1.02 / 1.01 / — / 1.02 | `FAMILY=qwen3 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh` |
| Activation, Qwen3.5 | 1.01 / 1.00 / — / 1.02 | `FAMILY=qwen3.5 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh` |
| Saved, Qwen3 | 1.27 / 1.52 / — / 1.94 | `FAMILY=qwen3 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh` |
| Saved, Qwen3.5 | 1.26 / 1.26 / — / 1.59 | `FAMILY=qwen3.5 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh` |

The three columns use different denominators; run all arms for the row:

- **Optimizer**: `ARM=untuned` (unbound/pageable/OMP=1), `ARM=numa`
  (per-rank pageable/OMP=1), `ARM=pin` (per-rank pinned/OMP=1), `ARM=threads`
  (unbound/pageable/OMP=40), `ARM=all` (per-rank pinned/OMP=40). Pinning =
  numa/pin, NUMA = untuned/numa, CPU threads = untuned/threads, All =
  untuned/all. Qwen3-4B/Qwen3.5-4B, 4K tokens per GPU, 10 steps / 1 warmup,
  `bench_8gpu.py --zero2_offload --cpu_optimizer AdamW --fused_ce
  --tiled_mlp_shards 4 --modes gc --seqlens 4096`.
- **Activation**: Qwen3-4B 64K packed 4K (16×4096), `ds_async`, GPU Adam
  (`--zero2`), native pin; Qwen3.5-4B 32K dense, `hf_offload`, GPU Adam,
  native pin. `ARM=untuned|numa|all` (Pinning = numa/all, NUMA = untuned/numa,
  All = untuned/all). 64K dense for Qwen3.5 OOMs; 32K remains. 10 steps /
  1 warmup; `OMP_NUM_THREADS=1`.
- **Saved**: Qwen3-4B / Qwen3.5-4B, 8K per GPU, GPU Adam (`--zero2-gpu`),
  5 warmups, `--offload-tensors -1 --credits 1 --prefetch 2
  --credit-timeout-s 180`; manifests `Qwen34B_8192_manifest.json` and
  `Qwen354B_8192_manifest_cal.json`. `ARM=untuned|numa|pin`; Pinning =
  numa/pin, NUMA = untuned/numa, All = untuned/pin.

## Host-device copy

| Table row | Ascend value | Command |
|---|---:|---|
| Host to device, single | 2.24× | `SCOPE=single npu_bench/h2d_d2h_npu.sh` |
| Host to device, 8 cards | 4.37× | `SCOPE=all npu_bench/h2d_d2h_npu.sh` |
| Device to host, single | 2.25× | `SCOPE=single npu_bench/h2d_d2h_npu.sh` |
| Device to host, 8 cards | 3.59× | `SCOPE=all npu_bench/h2d_d2h_npu.sh` |

The helper prints all arms.
The raw numbers (single/8-card) are pageable H2D 19.04/9.17 -> native 42.56/40.04 GB/s
and pageable D2H 18.76/10.85 -> native 42.17/38.94 GB/s.

## H200 rows

The H200 values in the blog tables come from the same `bench.py` /
`bench_8gpu.py` recipes in [`README.md`](../README.md), with the H200 model ids and
sequences:

- single model-tensor: Qwen3-8B / Qwen3.5-9B, `--batch 1 --seq 4096 --steps 10`;
- single activation: `bench_8gpu.py --nproc 1 --zero2_offload --cpu_optimizer
  AdamW --fused_ce --tiled_mlp_shards 4 --modes ds_async --seqlens 262144
  --packed_seq --pack_lens 4096×64 --packed_tiled_remat_budget 0 --warmup 1
  --iters 10`;
- single saved: `saved_activation_offload/bench.py --seq 65536 --steps 10
  --warmup 1 --offload-optimizer --act-mem-opt --offload-tensors -1 --credits 1
  --prefetch 2 --discover-calib-seqs 4096 8192`;
- multi optimizer: `bench_8gpu.py --nproc 8 --zero2_offload --cpu_optimizer
  AdamW --fused_ce --tiled_mlp_shards 4 --modes gc --seqlens 4096 --packed_seq
  --pack_lens 4096 --packed_tiled_remat_budget 0 --warmup 1 --iters 10
  --opt_pin_memory --numa_bind ds_bind_cores`;
- multi activation: `bench_8gpu.py --nproc 8 --zero2 --fused_ce
  --tiled_mlp_shards 4 --modes ds_async --seqlens 262144 --packed_seq
  --pack_lens 4096×64 --packed_tiled_remat_budget 0 --warmup 1 --iters 10
  --act_pin_memory --numa_bind ds_bind_cores`;
- multi saved: `deepspeed --num_gpus=8 --bind_cores_to_rank --no_local_rank
  saved_activation_offload/bench.py --seq 16384 --steps 10 --warmup 1
  --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1 --prefetch 2
  --pin 1`;
- copy: `h2d_d2h/bench.py` native-registered/pageable with `--sizes-mib 256
  --warmup 20 --iters 4000` (pageable 800) on 8 GPUs.
