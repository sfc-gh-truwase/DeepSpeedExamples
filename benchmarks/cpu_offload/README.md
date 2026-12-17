# CPU offload experiments

Harnesses for pinned memory, NUMA placement, and CPU threads in CPU offload, and the companion reference for the
DeepSpeed blog "Efficient CPU Offload: Pinned Memory, NUMA Placement, and CPU Threads". The blog
reports what each setting buys; this page says how to set it, describes the setup and method, and
lists the commands behind every published result. Each subdirectory is one experiment. Shared
subprocess/JSON helpers live in `common.py`.

Native backends `mlock` host memory: raise `RLIMIT_MEMLOCK` (`ulimit -l`) or
run as root for multi-GB models.

## Applying the settings

The three host-side settings are pinning, NUMA placement, and CPU threads. Set them together.

### Pinning

**Model-tensor offload** is ZeRO CPU offload, with a pin switch for each offloaded state. Both default to `true`:

```json
"zero_optimization": {
  "stage": 3,
  "offload_param": {"device": "cpu", "pin_memory": true},
  "offload_optimizer": {"device": "cpu", "pin_memory": true}
}
```

**Activation checkpoint offload** has two pinned paths. For Hugging Face models with non-reentrant
gradient checkpointing (`use_reentrant=False`), DeepSpeed's `CheckpointHiddenStatesOffload` hook
offloads the checkpointed hidden-state inputs asynchronously into a pool of pinned host buffers:

```python
from deepspeed.runtime.activation_checkpointing.offload_activations import (
    get_checkpoint_hidden_states_offloading_ctx_manager)

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
offload = get_checkpoint_hidden_states_offloading_ctx_manager(use_pin_memory=True)
with offload:
    loss = model(**batch).loss
    loss.backward()
```

The backward pass must run inside the same context as the forward pass. `use_pin_memory` (default
`True`) is the pin switch for the activation pool. DeepSpeed's own checkpointing API offloads
checkpoint inputs when `activation_checkpointing.cpu_checkpointing` is `true`; without
`partition_activations` it uses the same asynchronous engine and pinned pool, and with it, blocking
copies.

**Saved-activation offload** has no DeepSpeed configuration field; `saved_activation_offload/` is a
benchmark built on the same hooks.

`offload_*.pin_memory` and `use_pin_memory` are independent: they decide *whether* to pin.
`DS_PIN_MEMORY_BACKEND` decides *how*:

- **Torch** (default) uses PyTorch's pinned allocator. It rounds each request up to a power of two
  and keeps freed blocks locked in its cache, so a 5 GiB request locks 8 GiB.
- **Native** (`DS_PIN_MEMORY_BACKEND=native`) locks exactly the requested size, then registers it with
  the device where a hook exists (CUDA, Ascend, SUPA; not yet XPU). `unpin_memory()` releases it at
  once. `DS_PIN_MEMORY_REGISTER_DEVICE=0` leaves memory locked but unregistered, which copies at
  pageable speed. The caller must make sure pending copies finish before unpinning. Native also
  works on CPU-only hosts.

Once registered, the two backends copy at the same rate on CUDA. Choose native for host footprint
when locked memory is tight; on XPU use Torch, because native would be locked but unregistered.
Code that manages its own host buffers can call `get_accelerator().pin_memory()`, `pin_empty()`,
`pin_empty_like()`, `unpin_memory()`, and `is_pinned()`, which route to the active backend.

Pinned pages cannot be swapped out, and the locked total is capped by `ulimit -l`. Turn pinning off
only when the job cannot lock enough host memory for its offloaded buffers, after first trying the
native backend.

### NUMA placement and CPU threads

Placement and threads are set when the job launches:

- **`deepspeed --bind_cores_to_rank`** gives each local rank its own block of cores, binds memory to
  their node (`numactl -m <node>`), and sets `OMP_NUM_THREADS` to the number of cores it gave the
  rank. It hands out cores by local rank order, not by accelerator, so it binds correctly only when
  that order lines up with the accelerators' NUMA nodes (check with `nvidia-smi topo -m`). Memory is
  bound only when a rank's cores sit in one node, and the binding is strict, so a rank cannot spill
  to the other node. With one process on a multi-socket host, pass `--bind_core_list` with the
  accelerator node's physical cores (for example `--num_gpus=1 --bind_cores_to_rank --bind_core_list=0-47`);
  otherwise the process gets every core and no memory binding.
- **`torchrun --numa-binding=node`** sets CPU affinity only. It sets no memory policy, so pageable
  copies stay slow and automatic NUMA balancing stays on. torchrun also sets `OMP_NUM_THREADS=1` for
  every rank unless you override it; with optimizer offload, set it to the cores each rank owns.
- **`numactl --cpunodebind=<node> --preferred=<node>`**, per process or per rank, binds CPU threads
  and prefers that node's memory. Set `OMP_NUM_THREADS` yourself. On the H200, DeepSpeed's launcher
  matched it within 3% of step time on every training workload.

With pinned memory and threads set, binding cores was enough on the H200; with pageable memory,
bind memory too.

### Across the PyTorch ecosystem

| Framework | Pinning | NUMA placement | Per-rank CPU threads |
|-----------|---------|----------------|----------------------|
| DeepSpeed | its own `native` backend, or PyTorch's (`DS_PIN_MEMORY_BACKEND`) | `deepspeed --bind_cores_to_rank`: cores and memory per rank | set from the core binding |
| PyTorch, including FSDP | PyTorch's caching host allocator (`pin_memory()`, `pin_memory=True`; FSDP's `CPUOffloadPolicy(pin_memory=True)`) | `torchrun --numa-binding`: CPU affinity only | `OMP_NUM_THREADS=1` per rank unless you set it |
| Hugging Face Transformers and Accelerate | PyTorch's (`dataloader_pin_memory`); offload is delegated to DeepSpeed or FSDP | `accelerate launch --enable_cpu_affinity`: GPU-aware CPU affinity, no memory policy | `--num_cpu_threads_per_process`, 1 by default for GPU runs |
| Megatron-LM, with Transformer Engine | PyTorch's (optimizer offload pins gradients and parameters by default; Transformer Engine's activation offload always pins) | none; left to the launcher | inherited from the launcher |

`torch.autograd.graph.save_on_cpu()` is PyTorch's own saved-activation offload; its `pin_memory`
argument defaults to `False`.

### What did not help

With placement fixed, 2 MiB host pages changed any H200 step time by at most 4%. Compare page sizes
only under a binding that sets a memory policy (DeepSpeed's launcher or `numactl`), because automatic
NUMA balancing otherwise makes huge pages look faster. The Ascend driver may behave differently; see
the page-size guidance in the measurements below.

## Setup used for the blog

All end-to-end runs use Hugging Face models built from their configs with random weights, batch 1,
bf16: Qwen3 (dense) and Qwen3.5 (linear-attention and full-attention layers interleaved).

| | NVIDIA H200 | Ascend 910B | Intel Arc Pro B60 |
|--|-------------|--------------|-------------------|
| Devices | 1 GPU of 8; all 8 for multi-device | 1 NPU of 16; all 8 for multi-device | pending |
| Device memory | 141 GB HBM3e | 64 GB HBM per die | 24 GB |
| Host CPU | 2× Xeon 8488C, 192 CPUs, 2 NUMA nodes | Kunpeng-920, 320 CPUs, 8 NUMA nodes | pending |
| Host–device link | PCIe Gen5 | Ascend host fabric | PCIe |
| Software | PyTorch 2.14.0+cu130, Transformers 5.16.0.dev0, flash-attn 2.8.3, Liger kernel 0.8.4 | PyTorch 2.10.0+cpu, torch_npu 2.10.0.post7, Transformers 5.19.0, CANN 9.1.0, driver 26.1.1 | PyTorch `xpu` (2.8+) |
| DeepSpeed | upstream `581ac41` | 0.19.9+68faa67c | pending |
| `ulimit -l` | unlimited | unlimited | pending |
| `kernel.numa_balancing` | 1 | 1 | pending |
| Models | Qwen3-8B, Qwen3.5-9B; Qwen3-32B, Qwen3.5-27B for multi-device optimizer offload | Qwen3-4B, Qwen3.5-4B; Qwen3-14B, Qwen3.5-9B for multi-device optimizer offload | pending |

On the Ascend 910B, `ascend-dmi --info --detail` reports CPU Affinity 0-39 for every NPU die (uniform, not per-die), so no per-die NUMA mapping is exposed; the rows bind node 0 (single device) or node = rank (eight NPU dies, devices 8-15 = both dies of NPU 4-7) by convention.

Host RAM, not device memory, is often the limit for model-tensor offload. On the H200, Qwen3-8B with
`zero.Init` kept 137 GB of offloaded state in host memory. Without `zero.Init`, plan on about 27 bytes
of host memory per parameter.

### Ascend NPU benchmark scripts

The `npu_bench/` wrappers run the Ascend 910B rows from `benchmarks/cpu_offload`; they share
`_blog_env_npu.sh` for paths and environment variables, which explicitly exports
`DS_PIN_MEMORY_BACKEND=native` and `DS_PIN_MEMORY_REGISTER_DEVICE=1`, and accept
`FAMILY=qwen3|qwen3.5` (except the copy helper). See
[`npu_bench/BLOG_TABLES_NPU.md`](npu_bench/BLOG_TABLES_NPU.md) for the exact published values and
per-arm commands.

| Experiment | Single device | Multi-device (8 NPU dies) |
|---|---|---|
| Model-tensor offload | `FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh` | — |
| Optimizer offload | — | `FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh` |
| Activation checkpoint offload | `FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh` (`PIN=0` pageable) | `FAMILY=qwen3 MULTI=1 ARM=all npu_bench/activation_offload_npu.sh` |
| Saved-activation offload | `FAMILY=qwen3 PIN=1 npu_bench/saved_activation_offload_npu.sh` | `FAMILY=qwen3 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh` |
| Host-device copy | `SCOPE=single npu_bench/h2d_d2h_npu.sh` | `SCOPE=all npu_bench/h2d_d2h_npu.sh` |

`ARM` selects the launch for the multi-device rows; the per-workload READMEs and
`BLOG_TABLES_NPU.md` list the exact arms (`untuned`, `numa`, `pin`, `pin_unbound`, plus `threads`
and `all` where they apply). The copy helper adds `MODE=4k|2m|64k` for the page-size arms.
Override `ASCEND_PY`, `ASCEND_DS`, `ASCEND_PREFIX`, `MODEL_DIR`, `RESULTS_DIR`, `SINGLE_CHIP`,
`SINGLE_CORES`, or `MULTI_VISIBLE` when needed. The copy helper also takes
`BUFFER_MODE=random|constant`, `SEED` (default `BUFFER_MODE=random`, `SEED=0`;
random uses `h.normal_()`, constant uses `h.fill_(1.0)`), and `ARMS`; the copy
wrapper defaults to `REPEATS=3`, and the helper verifies both copy directions
and records event+wall timing in `COPYRESULT` JSON. Each `COPYRESULT` also records
the actual backend/allocation implementation, `ACL_HOST_REG_MAPPED` registration
status, full DeepSpeed/DeepSpeedExamples commit SHAs, device/SoC name, and
software versions, and marks mapped arms invalid if registration was not observed.
Saved-activation manifests
are generated by the bench's discovery pass and are not committed; the Ascend
environment and the archived copy-benchmark JSON records are under
[`results_blog/ascend_910b/`](results_blog/ascend_910b/README.md).

## Method

The pinned arm uses DeepSpeed's native backend with device registration on CUDA and Ascend; XPU uses
PyTorch's pinned allocator. The pageable arm sets `pin_memory` to `false`. Each arm runs in a fresh
process, for at least 10 steps.

- **Write host buffers before timing.** A never-written buffer maps to the kernel's shared zero page,
  which inflates pageable bandwidth (20.8 GB/s instead of 10.1 GB/s host to device on the H200).
- **Change one setting at a time.** Placement and thread comparisons run every arm in one job, with
  pinning on and off.
- **Measure pinning against a bound baseline.** Published H200 speedups are launched with DeepSpeed's
  launcher binding; unbound launches, including torchrun's core-only binding, inflate the pin
  speedup. Per-process `numactl` matched the launcher within 1% on every single-device ratio. Three
  supporting H200 results predate the launcher reruns and were bound with `numactl`: the copy rate of
  locked but unregistered memory, the 4 KiB versus 2 MiB page comparison, and the tie between the
  Torch and native backends.
- **Bind the way the machine's users must.** On the H200, each GPU reports its NUMA node, so the launcher's binding is used. On the Ascend 910B, `ascend-dmi --info --detail` reports CPU Affinity 0-39 for every NPU die (uniform, not per-die), so the host exposes no per-die NUMA mapping; the single-device rows bind node 0's cores and memory (0-39), and the eight-die rows bind rank i to node i by convention.
- **Compare within one machine, one page size, and one placement.**

## NUMA balancing

On multi-socket hosts with `kernel.numa_balancing=1` (H200 nodes: 2 nodes, 192 CPUs), the
kernel periodically unmaps the pages of large, long-lived host buffers to sample access, and
migrates them. On 4 KiB pages this costs 1.6–6.8M minor faults per step (exactly
`numa_hint_faults` + `numa_pages_migrated`), in **both** arms. They land in backward and the
CPU Adam step, along with 10–70 CPU-s of sys time, and make step times noisy. Host memory **placement** matters too:
on H200, host memory on the node remote from the GPU cost +1.1-1.5 s/step, mostly in the CPU Adam
step. Pinned DMA bandwidth is the same either way; pageable H2D drops 27%. So the cuda `run.sh`
scripts launch under `numactl --cpunodebind=<gpu node> --preferred=<gpu node>`, with the node read from
sysfs for the first visible GPU. The npu scripts need `NUMA_NODE=<n>`. Without a known node, they
fall back to `numactl --membind=all`, which disables balancing but leaves placement unrestricted.
Either explicit policy opts the process out of NUMA balancing. When calling `bench.py` directly:

```bash
N=$(cat /sys/bus/pci/devices/<gpu BDF>/numa_node)
numactl --cpunodebind=$N --preferred=$N python model_tensor_offload/bench.py --model Qwen/Qwen3-8B --zero-stage 3
```

For multi-rank runs, bind each rank to its own device's node, never all ranks to one node.
Arm subprocesses inherit the policy (check: `/proc/<pid>/numa_maps` shows `prefer:<n>` or `bind:`).
`NUMA_BIND=0 ./run.sh` measures with no explicit policy (balancing on, if enabled). Set `PIN_BENCH_STEP_PROBE=<dir>` to log
per-step/per-phase faults, CPU time and NUMA counters (`StepProbe` in `common.py`).

## Layout

| Folder | Blog experiment | Default command |
|--------|-----------------|-----------------|
| [`model_tensor_offload/`](model_tensor_offload/) | ZeRO CPU param/optimizer offload (stage 3 default; `--zero-stage 1\|2` optional) | `python model_tensor_offload/bench.py --hidden 2048 --layers 12 --batch 4 --seq 128` |
| [`activation_offload/`](activation_offload/) | Checkpoint hidden-state offload; `use_pin_memory` on/off, **async on** | `python activation_offload/bench.py --hidden 1024 --layers 8 --batch 1 --seq 2048` |
| [`saved_activation_offload/`](saved_activation_offload/) | Credit-bounded saved-activation offload, whole decoder layer (no remat) | `python saved_activation_offload/bench.py --model Qwen/Qwen3-8B --offload-optimizer` |
| [`h2d_d2h/`](h2d_d2h/) | Supporting H2D/D2H GB/s (pageable, torch, native-unregistered, native-registered) | `python h2d_d2h/bench.py` |

`zero3_offload_bench.py` at this directory root still runs **model-tensor ZeRO-3** (same flags as before).

## Reproducing the blog results

Each command runs the pinned and pageable arms in separate processes, or one arm per command where
noted. Run them from this directory. The single-device commands below bind with per-process
`numactl`, which matched DeepSpeed's launcher binding (used for the published rows) within 1%.
Several bench defaults differ from these settings, so pass the flags explicitly.

```bash
N=$(cat /sys/bus/pci/devices/<gpu BDF>/numa_node)
BIND="numactl --cpunodebind=$N --preferred=$N"

# --- Single accelerator ---

# Model-tensor offload
$BIND python model_tensor_offload/bench.py --model Qwen/Qwen3-8B --batch 1 --seq 4096 --steps 10

# Activation checkpoint offload (one arm per command; --no-act_pin_memory --no-opt_pin_memory for pageable)
DS_PIN_MEMORY_BACKEND=native $BIND python activation_offload/bench_8gpu.py --nproc 1 --zero2_offload --cpu_optimizer AdamW \
  --fused_ce --tiled_mlp_shards 4 --model_name Qwen/Qwen3-8B --mbs 1 --gas 1 --modes ds_async --seqlens 262144 \
  --packed_seq --pack_lens $(python -c "print(','.join(['4096'] * 64))") --packed_tiled_remat_budget 0 \
  --warmup 1 --iters 10 --act_pin_memory --opt_pin_memory

# Saved-activation offload
$BIND python saved_activation_offload/bench.py --model Qwen/Qwen3-8B --offload-optimizer --act-mem-opt \
  --offload-tensors -1 --credits 1 --prefetch 2 --batch 1 --seq 65536 --steps 10 --warmup 1 \
  --discover-calib-seqs 4096 8192

# Copy bandwidth (add --skip-native-register on XPU)
$BIND python h2d_d2h/bench.py

# --- Multiple accelerators (8×H200 shown) ---

# Optimizer offload (Qwen3-32B, Qwen3.5-27B). One arm per command (--no-opt_pin_memory for pageable).
# --numa_bind ds_bind_cores launches with deepspeed --bind_cores_to_rank.
DS_PIN_MEMORY_BACKEND=native python activation_offload/bench_8gpu.py --nproc 8 --zero2_offload --cpu_optimizer AdamW \
  --fused_ce --tiled_mlp_shards 4 --model_name Qwen/Qwen3-32B --mbs 1 --gas 1 --modes gc --seqlens 4096 \
  --packed_seq --pack_lens 4096 --packed_tiled_remat_budget 0 --warmup 1 --iters 10 --opt_pin_memory \
  --numa_bind ds_bind_cores

# Activation checkpoint offload, optimizer on the GPU (capacity and 256K rows).
# One arm per command (use --no-act_pin_memory for pageable).
python activation_offload/bench_8gpu.py --nproc 8 --zero2 --fused_ce --tiled_mlp_shards 4 \
  --model_name Qwen/Qwen3-8B --mbs 1 --gas 1 --modes ds_async --seqlens 262144 --packed_seq \
  --pack_lens $(python -c "print(','.join(['4096'] * 64))") --packed_tiled_remat_budget 0 \
  --warmup 1 --iters 10 --act_pin_memory --numa_bind ds_bind_cores

# Saved-activation offload, optimizer on the GPU (capacity and 16K rows).
# 1) Prepare manifests once, single process (forward-only discovery):
python saved_activation_offload/bench.py --model Qwen/Qwen3-8B --act-mem-opt --offload-tensors -1 --credits 1 \
  --prefetch 2 --batch 1 --offload-optimizer --discover-calib-seqs 4096 8192 \
  --manifest-out man-{seq}.json --prepare-seqs 16384
# 2) One arm per command (--pin 0 for pageable), under DeepSpeed's launcher binding:
deepspeed --num_gpus=8 --bind_cores_to_rank --no_local_rank \
  saved_activation_offload/bench.py --model Qwen/Qwen3-8B --act-mem-opt --offload-tensors -1 --credits 1 \
  --prefetch 2 --batch 1 --zero2-gpu --mode offload --seq 16384 --steps 10 --warmup 1 \
  --manifest-out man-16384.json --pin 1

# Copy bandwidth with all 8 GPUs copying (also run --arm pageable --iters 800)
deepspeed --num_gpus=8 --bind_cores_to_rank --no_local_rank h2d_d2h/bench.py \
  --arm native-registered --sizes-mib 256 --warmup 20 --iters 4000
```

For the placement and thread rows of optimizer offload and activation checkpoint offload, rerun the
multi-device commands with `--numa_bind` set to `none` (unbound, the default), `torchrun_node`
(torchrun's `--numa-binding=node`), `node` (`numactl` per rank, reference only), or `ds_bind_cores`
(`deepspeed --bind_cores_to_rank`), and set `OMP_NUM_THREADS` explicitly except under `ds_bind_cores`.
For saved-activation offload and copies, change the launcher around the same command: `torchrun
--standalone --nproc_per_node=8` for unbound, add `--numa-binding=node` for torchrun's binding.

For Qwen3.5, substitute `--model Qwen/Qwen3.5-9B` (or `--model_name`); it needs a Transformers release
that registers `qwen3_5`, plus the `flash-linear-attention` and `causal-conv1d` packages, without which
the linear-attention layers silently fall back to a much slower path. The `cuda/run.sh` launchers for
the activation checkpoint and saved-activation workloads apply the binding (`MODEL=` and `SEQ=`
override the model and length), and the `npu_bench/*_npu.sh` wrappers run the Ascend 910B rows
(see [`npu_bench/BLOG_TABLES_NPU.md`](npu_bench/BLOG_TABLES_NPU.md) for the exact commands).
Remaining rows are tracked in [`PUBLISH_TRACKER.md`](PUBLISH_TRACKER.md).

`--act-mem-opt` enables Liger fused linear cross-entropy and TiledMLP (Liger kernel 0.8.4 or later for
Qwen3.5). Pass `--prefetch 2`, `--credits 1`, and `--offload-tensors -1` explicitly: the benchmark's
defaults (`1`, `2`, and `3`) differ from the published settings. `--discover-calib-seqs` extrapolates
the offload plan from two short calibration runs, which keeps discovery itself from running out of
memory at 32K and longer. On the H200, the saved-activation settings were chosen by measurement:
offloading only the MLP left attention activations resident and ran out of memory at 16K; capping
tensors per layer raised peak memory; holding one layer instead of two cut peak memory 8–10% at
32K–64K with step time within ±2.3%; prefetching one layer instead of two saved 22% more memory at 64K
but slowed the pinned step by 12%.

## Model-tensor arms

| Arm | `offload_*.pin_memory` | Backend |
|-----|------------------------|---------|
| unpinned | `false` | n/a |
| pinned | `true` | `DS_PIN_MEMORY_BACKEND=native`, `DS_PIN_MEMORY_REGISTER_DEVICE=1` |

`--ablate-register` adds `pinned-unregistered`. CUDA-oriented; skip on XPU if `register_host_memory` is missing (`h2d_d2h/bench.py --skip-native-register`).

```bash
# smoke (synthetic)
python model_tensor_offload/bench.py --hidden 2048 --layers 12 --batch 4 --seq 128

# H200 ZeRO-3 CPU offload (Qwen3 dense + Qwen3.5 hybrid; config + random weights)
# Needs ~256 GiB host RAM for Qwen3-8B without multi-node; raise ulimit -l.
python model_tensor_offload/bench.py --model Qwen/Qwen3-8B --batch 1 --seq 4096 --steps 10
python model_tensor_offload/bench.py --model Qwen/Qwen3.5-9B --batch 1 --seq 4096 --steps 10

python model_tensor_offload/bench.py --zero-stage 2 --hidden 2048 --layers 12 --batch 4 --seq 128
```

Each arm is a subprocess with a fresh rendezvous port. Results: table plus `DRIVERRESULT=` JSON.
