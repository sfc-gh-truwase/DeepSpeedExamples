# Blog table scripts — Ascend 910B (`*_npu`)

These scripts are the NPU counterparts of the recipes in the benchmark README. The names follow the benchmark workload names with an `_npu` suffix;
shared helpers live in `npu_bench/`.

All scripts are run from `benchmarks/cpu_offload` as `npu_bench/<script>`. They resolve `python` and `deepspeed`
from the active Ascend conda environment (`PATH`); the model/results paths
default to the repo layout. Override `ASCEND_PY`, `ASCEND_DS`,
`ASCEND_PREFIX`, `MODEL_DIR` or `RESULTS_DIR` when needed. All wrappers source
`_blog_env_npu.sh`, which explicitly exports `DS_PIN_MEMORY_BACKEND=native` and
`DS_PIN_MEMORY_REGISTER_DEVICE=1`; the copy helper records these values,
registration status, commit SHAs, device/software versions, and marks mapped
runs invalid if registration was not observed.

```bash
conda activate tzzcann          # or put its bin on PATH
# or, without activating:
# ASCEND_PY=/path/to/python ASCEND_DS=/path/to/deepspeed npu_bench/model_tensor_offload_npu.sh
```

The single-device defaults are `SINGLE_CHIP=15` and `SINGLE_CORES=0-39`; the
multi-device list is `MULTI_VISIBLE=8..15` (the 8 NPU dies of NPU 4-7). All three are
plain environment overrides. The H200 rows are the same `bench.py` /
`bench_8gpu.py` commands documented in [`README.md`](../README.md); the B60 rows are
still pending.

## Scripts

| Script | Blog row | Scope |
|---|---|---|
| `model_tensor_offload_npu.sh` | Model-tensor offload | single device |
| `optimizer_offload_npu.sh` | Optimizer offload | 8 NPU dies |
| `activation_offload_npu.sh` | Activation checkpoint offload | single / 8 NPU dies |
| `saved_activation_offload_npu.sh` | Saved-activation offload | single / 8 NPU dies |
| `h2d_d2h_npu.sh` | Host-device copy | single / 8 NPU dies |
| `_blog_env_npu.sh` | shared paths/env | helper |
| `copy_wall_npu.py` | wall-clock copy + huge-page knob | copy helper |

## Single-device table

| Table row | Ascend value | Command |
|---|---:|---|
| Model-tensor, Qwen3 | 1.31× (6K) | `FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh` |
| Model-tensor, Qwen3.5 | 1.30× (4K) | `FAMILY=qwen3.5 npu_bench/model_tensor_offload_npu.sh` |
| Activation checkpoint, Qwen3 | 1.02× (128K) | `FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh` |
| Activation checkpoint, Qwen3.5 | 1.01× (72K) | `FAMILY=qwen3.5 PIN=1 npu_bench/activation_offload_npu.sh` |
| Saved-activation, Qwen3 | 1.21× (12K) | `FAMILY=qwen3 PIN=1 npu_bench/saved_activation_offload_npu.sh` |
| Saved-activation, Qwen3.5 | 1.19× (12K) | `FAMILY=qwen3.5 PIN=1 npu_bench/saved_activation_offload_npu.sh` |

The pageable arm of each pair is `PIN=0`; the script prints one arm, so run both
and divide. The model-tensor script runs the bench's internal pin/pageable pair
and prints `pinning speedup`.

Exact single-device parameters:

- **Model-tensor**: Qwen3-4B seq 6144 / Qwen3.5-4B seq 4096, batch 1, 10 steps,
  1 warmup, native pin backend, DeepSpeed launcher binding
  (`--bind_cores_to_rank --bind_core_list=0-39`, `OMP_NUM_THREADS=40`). Measured 3.860 -> 2.938 s (1.31×, 47.08 GB peak) and
  3.943 -> 3.039 s (1.30×, 41.56 GB peak).
- **Activation, Qwen3**: 128K packed 4K-token samples (32×4096), `ds_async`,
  CPU AdamW, native pin backend, DeepSpeed launcher (`--bind_cores_to_rank
  --bind_core_list=0-39`, `OMP_NUM_THREADS=40`),
  10 steps / 1 warmup. Measured 36.525 -> 35.770 s (1.02×), 56.63 GB reserved peak.
- **Activation, Qwen3.5**: dense 72K, `hf_offload`, CPU AdamW, native pin backend,
  DeepSpeed launcher (`--bind_cores_to_rank --bind_core_list=0-39`,
  `OMP_NUM_THREADS=40`), `--modes hf_offload` on
  `bench_8gpu_npu.py --nproc 1`, 10 steps / 1 warmup. Measured 38.481 -> 38.021 s
  (1.01×), 60.10 GB reserved peak.
- **Saved, Qwen3**: 12K, CPU Adam, DeepSpeed launcher `--include localhost:15
  --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank` (`OMP_NUM_THREADS=40`),
  native pin, 10 steps / 1 warmup; measured 7.034 -> 5.814 s (1.21×),
  40.90 GB reserved peak.
- **Saved, Qwen3.5**: 12K, CPU Adam, DeepSpeed launcher `--include localhost:15
  --bind_cores_to_rank --bind_core_list=0-39 --no_local_rank` (`OMP_NUM_THREADS=40`),
  native pin, 10 steps / 1 warmup; measured 8.514 -> 7.133 s (1.19×),
  61.32 GB reserved peak.

Saved-activation manifests are generated locally by `saved_activation_offload/bench_npu.py`
discovery and are not committed: single-device runs write their default
`--manifest-out` path on first use, and multi-device runs need a manifest
prepared once with `--discover-calib-seqs` and `--prepare-seqs` (then passed via
`MANIFEST=<path>`).

## Multi-device table (8 Ascend NPU dies)

| Table row | Ascend value (Pinning / NUMA / CPU threads / All) | Command |
|---|---|---|
| Optimizer, Qwen3 | 1.11 / 1.02 / 1.58 / 1.81 | `FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh` |
| Optimizer, Qwen3.5 | 1.05 / 1.02 / 1.22 / 1.28 | `FAMILY=qwen3.5 ARM=all npu_bench/optimizer_offload_npu.sh` |
| Activation, Qwen3 | 1.02 / 1.01 / — / 1.02 | `FAMILY=qwen3 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh` |
| Activation, Qwen3.5 | 1.01 / 1.00 / — / 1.01 | `FAMILY=qwen3.5 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh` |
| Saved, Qwen3 | 1.16 / 1.21 / — / 1.58 | `FAMILY=qwen3 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh` |
| Saved, Qwen3.5 | 1.34 / 1.25 / — / 1.57 | `FAMILY=qwen3.5 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh` |

The three columns use different denominators; run all arms for the row:

- **Optimizer**: `ARM=untuned` (unbound/pageable/OMP=1), `ARM=numa`
  (DeepSpeed launcher bound pageable/OMP=1), `ARM=pin` (DeepSpeed launcher
  bound pinned/OMP=1), `ARM=threads` (unbound/pageable/OMP=40), `ARM=all`
  (DeepSpeed launcher bound pinned/OMP=40). Pinning =
  untuned/pin_unbound, NUMA = untuned/numa, CPU threads = untuned/threads,
  All = untuned/all. Qwen3-14B 8K / Qwen3.5-9B 24K tokens per GPU, 10 steps /
  1 warmup, `bench_8gpu_npu.py --zero2_offload --cpu_optimizer AdamW
  --fused_ce --tiled_mlp_shards 4 --modes gc --seqlens <8192|24576>`.
- **Activation**: Qwen3-4B 76K packed 4K (19×4096), `ds_async`, GPU Adam
  (`--zero2`), native pin; Qwen3.5-4B 64K dense, `ds_async`, GPU Adam,
  native pin. `ARM=untuned|numa|pin_unbound|all` (Pinning = untuned/pin_unbound,
  NUMA = untuned/numa, All = untuned/all). 10 steps / 1 warmup;
  `OMP_NUM_THREADS=1` for untuned, pin_unbound and NUMA arms, 40 for All;
  saved-activation uses `OMP_NUM_THREADS=1` in every arm.
- **Saved**: Qwen3-4B / Qwen3.5-4B, 8K per GPU, GPU Adam (`--zero2-gpu`),
  5 warmups, `--offload-tensors -1 --credits 1 --prefetch 2
  --credit-timeout-s 180`; manifests prepared locally as described above.
  `ARM=untuned|numa|pin|pin_unbound`; Pinning = untuned/pin_unbound,
  NUMA = untuned/numa, All = untuned/pin.

## Host-device copy

| Table row | Ascend value | Command |
|---|---:|---|
| Host to device, single | 4.2× | `BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh` |
| Host to device, 8 NPU dies | 5.2× | `BUFFER_MODE=random SEED=0 MODE=4k SCOPE=all npu_bench/h2d_d2h_npu.sh` |
| Device to host, single | 1.6× | `BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh` |
| Device to host, 8 NPU dies | 3.5× | `BUFFER_MODE=random SEED=0 MODE=4k SCOPE=all npu_bench/h2d_d2h_npu.sh` |

The helper defaults to `ARMS=pageable,native-pin` (`ARMS=all` also runs
native-reg and torch-pin), `ITERS_PAGEABLE=800`, `ITERS_PINNED=4000`,
`WARMUP=20`, and `BUFFER_MODE=random` with CPU seed `SEED=0`
(`h.normal_()`; `BUFFER_MODE=constant` uses `h.fill_(1.0)`). It writes the
actual host buffers after allocation, verifies both H2D and D2H, records
event and wall timing, and emits `COPYRESULT=` JSON. The wrapper runs
`REPEATS=3` fresh processes by default; output rates use
`nbytes * iters / seconds / 1e9` (GB/s). At 4 KiB host pages, single-device
median of 3 is pageable 28.31/27.97 -> native-pin 117.49/44.60 GB/s (H2D/D2H);
eight-die median of 3 is pageable 11.39/11.30 -> native-pin 59.50/39.39 GB/s
per die. The current 2 MiB random-buffer records (median of 3) are
`results_blog/ascend_910b/copy/single_2m_random_seed0_2026-12-15.json` and
`results_blog/ascend_910b/copy/eight_2m_random_seed0_2026-12-15.json`: pageable
59.69/43.16 -> native 117.53/44.60 single and pageable 39.77/37.27 -> native
59.72/39.39 per die for eight. The native-pinned buffer is a 4 KiB allocator,
so those are a page-size sensitivity, not a same-page pin speedup. The earlier
constant-buffer single-rep 2 MiB record is historical and stored under
`results_blog/ascend_910b/copy/historical/single_2m_h2d_2026-12-11.json` with
`buffer_mode: constant`.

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
