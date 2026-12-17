<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ascend 910B benchmark records

Minimal reproduction material for the Ascend 910B rows in the blog and in
[`npu_bench/BLOG_TABLES_NPU.md`](../../npu_bench/BLOG_TABLES_NPU.md). The
benchmark scripts and per-row commands are in [`npu_bench/`](../../npu_bench/)
and [`benchmarks/cpu_offload/README.md`](../README.md); this directory keeps
only the compact JSON records for the host-device copy checks.

## Environment

- Host: 16 NPU dies (8 boards x 2 dies), 64 GB HBM per die, 320 CPUs, 8 NUMA
  nodes. The published rows use the rear eight dies
  (`ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15`, both dies of NPU 4-7) for
  multi-device runs and die 15 for single-device runs.
- Software: CANN 9.1.0, driver 26.1.1, firmware 9.0.0.9.220, torch 2.10.0+cpu,
  torch_npu 2.10.0.post7+git51c843b, transformers 5.19.0.
- DeepSpeed: `0.19.9+68faa67c` (`68faa67c`) plus the Ascend native pin backend
  (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`; its implementation is in a
  separate follow-up DeepSpeed PR). `DS_PIN_MEMORY_BACKEND=native`,
  `DS_PIN_MEMORY_REGISTER_DEVICE=1`, `ulimit -l unlimited`,
  `kernel.numa_balancing=1`.

The pinned, unbound, pageable, and copy rows use the same native pin interface
for all Ascend 910B results. The 910B hardware and topology evidence is in the
blog's `EXPERIMENTS_HANDOFF.md` (hardware identification and methodology).

## Running the published rows

Run from `benchmarks/cpu_offload` after activating the Ascend environment.
Override `MODEL_DIR`, `RESULTS_DIR`, `ASCEND_*` as needed. See
[`npu_bench/BLOG_TABLES_NPU.md`](../../npu_bench/BLOG_TABLES_NPU.md) for the
full table of exact commands per arm; the main entry points are:

```bash
# Saved-activation offload, single device (Qwen3-4B 12K / Qwen3.5-4B 12K)
FAMILY=qwen3   PIN=1 npu_bench/saved_activation_offload_npu.sh
FAMILY=qwen3.5 PIN=1 npu_bench/saved_activation_offload_npu.sh

# Saved-activation offload, 8 NPU dies (Qwen3-4B 8K / Qwen3.5-4B 8K)
FAMILY=qwen3   MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh
FAMILY=qwen3.5 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh

# Model-tensor, activation checkpoint, optimizer offload, and copy wrappers
FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh
FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh
FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh
BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh
BUFFER_MODE=random SEED=0 MODE=4k SCOPE=all    npu_bench/h2d_d2h_npu.sh
```

Saved-activation manifests are generated locally by `bench_npu.py` discovery
and are not committed. Single-device runs write their default `--manifest-out`
under this directory on first use; multi-device runs need a manifest prepared
once with `--discover-calib-seqs` and `--prepare-seqs` (see
[`saved_activation_offload/README.md`](../../saved_activation_offload/README.md))
and passed via `MANIFEST=<path>`.

`_blog_env_npu.sh` explicitly exports `DS_PIN_MEMORY_BACKEND=native` and
`DS_PIN_MEMORY_REGISTER_DEVICE=1` for all `*_npu.sh` wrappers, including
`h2d_d2h_npu.sh`. `copy_wall_npu.py` defaults to `BUFFER_MODE=random`
(`h.normal_()`, CPU seed `SEED=0`), `ARMS=pageable,native-pin`,
`ITERS_PAGEABLE=800`, `ITERS_PINNED=4000`, and `WARMUP=20`. It writes the
allocated host buffers, verifies both H2D and D2H, records event and wall
timing, and emits one `COPYRESULT=` JSON object per process. New records include
`runtime` (full DeepSpeed/DeepSpeedExamples commit SHAs, device/SoC name,
torch/torch_npu/CANN/driver/firmware versions, pin backend env) and per-arm
`pin_backend`, `pin_implementation`, `acl_host_reg_mapped`, and `valid`; mapped
arms are marked invalid if `ACL_HOST_REG_MAPPED` registration was not observed.
The wrapper runs three fresh processes by default (`REPEATS=3`). Rates use
`nbytes * iters / seconds / 1e9` (GB/s).

The committed `copy/*_2026-12-15.json` records predate the explicit wrapper
exports and the provenance fields in `COPYRESULT`; their 117.49/44.60 GB/s
single-die and 59.50/39.39 GB/s per-die values match the native MAPPED path and
the PR #9317 retest (116.45/44.19 GB/s), not Torch's default 60.79/44.18 GB/s.

## Copy records

- `copy/single_4k_random_seed0_2026-12-15.json`,
  `copy/eight_4k_random_seed0_2026-12-15.json`,
  `copy/single_2m_random_seed0_2026-12-15.json`, and
  `copy/eight_2m_random_seed0_2026-12-15.json`: current controlled records
  (random buffers, `SEED=0`, 3 fresh-process reps, 800/4000 iterations,
  event+wall timing, verified H2D/D2H, structured `COPYRESULT` values). The
  published 2 MiB row uses the two `*_2m_random_seed0_2026-12-15.json` records.
- `copy/historical/single_2m_h2d_2026-12-11.json`: earlier constant-buffer
  single-rep 2 MiB record, retained as history with `buffer_mode: constant`.

Frozen saved-activation manifests and raw/diagnostic logs are not committed;
they are produced by the commands above.
