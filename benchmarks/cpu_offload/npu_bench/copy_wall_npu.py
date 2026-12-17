#!/usr/bin/env python3
"""Controlled H2D/D2H copy benchmark for the Ascend copy table.

The stock h2d_d2h/bench.py uses accelerator events on a compute stream. On the
Ascend native-registered path the copy is synchronous / queued differently, so
this helper records both event and wall-clock timing with a full device
synchronize, verifies both copy directions, and exposes the page-size and
buffer-mode knobs:

  THP_MODE=4k  prctl(PR_SET_THP_DISABLE) + MADV_NOHUGEPAGE (4 KiB pages)
  THP_MODE=2m  MADV_HUGEPAGE (2 MiB pages)
  THP_MODE=64k  MAP_HUGETLB buffer with 64 KiB pages (reserve the pool first)
  BUFFER_MODE=random   standard-normal host buffers (default; published rows)
  BUFFER_MODE=constant all-ones host buffers
  SEED=0               CPU RNG seed for BUFFER_MODE=random
  ARMS=pageable,native-pin  arms to measure (default); use ARMS=all for
                             pageable, native-reg, native-pin and torch-pin
  ITERS_PAGEABLE=800   default pageable iterations
  ITERS_PINNED=4000    default non-pageable iterations
  WARMUP=20            warmup iterations per arm and direction

The script prints human-readable lines and one `COPYRESULT=` JSON object per
process, including backend/allocation metadata, ACL_HOST_REG_MAPPED registration
status, DeepSpeed/DeepSpeedExamples commit SHAs, device name and software
versions; mapped arms are marked invalid if registration was not observed.
`npu_bench/h2d_d2h_npu.sh` runs three fresh processes by default (`REPEATS=3`),
so the three-run median is produced by the public command.
"""
import ctypes
import json
import mmap
import os
import platform
import subprocess
import time

import torch
from deepspeed.accelerator import get_accelerator


def _run_text(command):
    try:
        return subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit(path):
    return _run_text(["git", "-C", path, "rev-parse", "HEAD"])


def _read_version_info(path, key="Version"):
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(key + "="):
                    return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def _runtime_metadata():
    import deepspeed
    try:
        import torch_npu
        torch_npu_version = getattr(torch_npu, "__version__", None)
    except Exception:
        torch_npu_version = None
    try:
        from torch_npu.utils import get_cann_version
        cann_version = get_cann_version()
    except Exception:
        cann_version = None
    try:
        device_name = torch.npu.get_device_name(torch.npu.current_device())
    except Exception:
        device_name = None
    try:
        soc_version = torch.npu.get_soc_version()
    except Exception:
        soc_version = None
    ascend_root = os.path.dirname(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0"))
    return {
        "deepspeed_version": getattr(deepspeed, "__version__", None),
        "deepspeed_commit": _git_commit(os.path.dirname(os.path.abspath(deepspeed.__file__))),
        "deepspeedexamples_commit": _git_commit(os.path.dirname(os.path.abspath(__file__))),
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu_version,
        "cann_version": cann_version,
        "driver_version": _read_version_info(os.path.join(ascend_root, "driver", "version.info")),
        "firmware_version": _read_version_info(os.path.join(ascend_root, "firmware", "version.info")),
        "device_name": device_name,
        "soc_version": soc_version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "DS_PIN_MEMORY_BACKEND": os.environ.get("DS_PIN_MEMORY_BACKEND"),
        "DS_PIN_MEMORY_REGISTER_DEVICE": os.environ.get("DS_PIN_MEMORY_REGISTER_DEVICE"),
        "PYTORCH_NPU_ALLOC_CONF": os.environ.get("PYTORCH_NPU_ALLOC_CONF"),
    }

MODE = os.environ.get("THP_MODE", "4k")
BUFFER_MODE = os.environ.get("BUFFER_MODE", "random")
SEED = int(os.environ.get("SEED", "0"))
if BUFFER_MODE not in ("random", "constant"):
    raise ValueError("BUFFER_MODE must be 'random' or 'constant'")
ARMS_ENV = os.environ.get("ARMS", "pageable,native-pin").strip()
if ARMS_ENV.lower() == "all":
    ARMS = ["pageable", "native-reg", "native-pin", "torch-pin"]
else:
    ARMS = [a.strip() for a in ARMS_ENV.split(",") if a.strip()]
valid_arms = {"pageable", "native-reg", "native-pin", "torch-pin"}
if not ARMS or any(a not in valid_arms for a in ARMS):
    raise ValueError("ARMS must be a comma-separated subset of %s or 'all'" % sorted(valid_arms))
SIZE_MIB = int(os.environ.get("SIZE_MIB", "256"))
ITERS_OVERRIDE = os.environ.get("ITERS")
ITERS_PAGEABLE = int(ITERS_OVERRIDE or os.environ.get("ITERS_PAGEABLE", "800"))
ITERS_PINNED = int(ITERS_OVERRIDE or os.environ.get("ITERS_PINNED", "4000"))
WARMUP = int(os.environ.get("WARMUP", "20"))
REP = int(os.environ.get("REP", "1"))
MADV_HUGEPAGE = 14
MADV_NOHUGEPAGE = 15
PR_SET_THP_DISABLE = 41
MAP_HUGETLB = getattr(mmap, "MAP_HUGETLB", 0x40000)
MAP_HUGE_SHIFT = 26
HUGETLB_LOG2 = {"64k": 16}
libc = ctypes.CDLL("libc.so.6", use_errno=True)
if MODE == "4k":
    libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
acc = get_accelerator()
dev = acc.current_device_name()
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
if WORLD_SIZE > 1:
    import torch.distributed as dist
    dist.init_process_group(backend="gloo", init_method="env://")


def barrier():
    if WORLD_SIZE > 1:
        dist.barrier()

n = SIZE_MIB * 1024 * 1024 // 4
nbytes = SIZE_MIB * 1024 * 1024
dev_t = torch.empty(n, dtype=torch.float32, device=dev)
REGISTER_RESULTS = {}


def _pin_metadata(arm, host):
    backend_env = os.environ.get("DS_PIN_MEMORY_BACKEND", "torch").strip().lower()
    register_env = os.environ.get("DS_PIN_MEMORY_REGISTER_DEVICE", "1").strip().lower()
    register_requested = register_env not in ("0", "false", "no", "off")
    if arm == "pageable":
        return {
            "pin_backend": "none",
            "pin_implementation": "torch.empty (pageable)",
            "acl_host_reg_mapped": None,
            "valid": True,
            "invalid_reason": None,
        }
    if arm == "torch-pin":
        return {
            "pin_backend": "torch",
            "pin_implementation": "torch_npu CachingHostAllocator (pin_memory())",
            "acl_host_reg_mapped": None,
            "valid": True,
            "invalid_reason": None,
        }
    if arm == "native-reg":
        registered = bool(REGISTER_RESULTS.get(arm, False))
        return {
            "pin_backend": "native-reg",
            "pin_implementation": "pageable buffer + direct register_host_memory (ACL_HOST_REG_MAPPED)",
            "acl_host_reg_mapped": registered,
            "valid": registered,
            "invalid_reason": None if registered else "register_host_memory returned false",
        }
    # native-pin
    if backend_env not in ("native", "aclrt", "aclrt_mapped"):
        return {
            "pin_backend": backend_env or "torch",
            "pin_implementation": "torch_npu CachingHostAllocator (torch fallback)",
            "acl_host_reg_mapped": None,
            "valid": False,
            "invalid_reason": "native-pin arm ran with non-native backend " + repr(backend_env or "torch"),
        }
    use_aclrt_fn = getattr(acc, "_use_aclrt_mapped_pin", None)
    use_aclrt = bool(use_aclrt_fn()) if callable(use_aclrt_fn) else False
    if use_aclrt:
        implementation = "aclrtMallocHost + ACL_HOST_REG_MAPPED"
    else:
        implementation = "mlock/NativePinnedMemory + register_host_memory"
    base = getattr(host, "ds_pin_base", host.data_ptr())
    manager = getattr(acc, "_aclrt_pins", None)
    if manager is None:
        try:
            from deepspeed.utils.pin_memory import get_active_native_pinned_memory
            manager = get_active_native_pinned_memory()
        except Exception:
            manager = None
    registered = None
    if manager is not None:
        registered = base in getattr(manager, "_device_registered", set())
    if register_requested:
        valid = registered is True
        reason = None if valid else "ACL_HOST_REG_MAPPED registration was not observed"
    else:
        valid = True
        reason = None
    return {
        "pin_backend": "native",
        "pin_implementation": implementation,
        "acl_host_reg_mapped": registered,
        "valid": valid,
        "invalid_reason": reason,
    }


def page_stats(t):
    begin = t.data_ptr()
    end = begin + t.numel() * t.element_size()
    huge = 0
    kpage = mpage = 0
    current = False
    for line in open("/proc/self/smaps"):
        head = line.split()[0]
        if "-" in head and not head.endswith(":"):
            lo, hi = (int(x, 16) for x in head.split("-"))
            current = hi > begin and lo < end
        elif current:
            if line.startswith("AnonHugePages:"):
                huge += int(line.split()[1]) * 1024
            elif line.startswith("KernelPageSize:"):
                kpage = int(line.split()[1])
            elif line.startswith("MMUPageSize:"):
                mpage = int(line.split()[1])
    return {
        "kpage_kb": kpage,
        "mmu_kb": mpage,
        "thp_fraction": round(huge / (end - begin), 4),
    }


_keepalive = []


def emit(line):
    # One atomic write keeps multi-rank JSON lines parseable in shared logs.
    os.write(1, (line + "\n").encode("utf-8"))


def alloc_unpinned(advice):
    if MODE in HUGETLB_LOG2:
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_HUGETLB | (HUGETLB_LOG2[MODE] << MAP_HUGE_SHIFT)
        mm = mmap.mmap(-1, nbytes, flags=flags)
        _keepalive.append(mm)  # closing the map frees the pages
        return torch.frombuffer(mm, dtype=torch.float32)
    h = torch.empty(n, dtype=torch.float32)
    libc.madvise(h.data_ptr(), nbytes, advice)
    return h


def init_buffer(h):
    if BUFFER_MODE == "random":
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        h.normal_(generator=gen)
    else:
        h.fill_(1.0)


def alloc_host(arm, advice):
    if arm in ("pageable", "native-reg"):
        h = alloc_unpinned(advice)
    else:
        # Allocate the final pinned buffer first; initialize it after allocation.
        # pin_memory(make_copy=False) does not copy the temporary tensor.
        template = torch.empty(n, dtype=torch.float32)
        if arm == "native-pin":
            h = acc.pin_memory(template, make_copy=False)
        else:
            h = acc._torch_pin_memory(template)
    init_buffer(h)
    if arm == "native-reg":
        REGISTER_RESULTS[arm] = bool(acc.register_host_memory(h.data_ptr(), nbytes))
    return h


def verify_h2d(host, expected, sink):
    dev_t.copy_(host, non_blocking=True)
    torch.npu.synchronize()
    sink.copy_(dev_t, non_blocking=True)
    torch.npu.synchronize()
    return bool(torch.equal(sink, expected))


def verify_d2h(host, expected):
    dev_t.copy_(expected, non_blocking=True)
    torch.npu.synchronize()
    host.zero_()
    host.copy_(dev_t, non_blocking=True)
    torch.npu.synchronize()
    return bool(torch.equal(host, expected))


def measure(host, fn, iters):
    for _ in range(WARMUP):
        fn(host)
    torch.npu.synchronize()
    stream = torch.npu.current_stream()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record(stream)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(host)
    end.record(stream)
    stream.synchronize()
    wall_total_s = time.perf_counter() - t0
    event_total_s = start.elapsed_time(end) / 1000.0
    return {
        "event_total_s": event_total_s,
        "wall_total_s": wall_total_s,
        "event_gbps": round(nbytes * iters / event_total_s / 1e9, 2),
        "wall_gbps": round(nbytes * iters / wall_total_s / 1e9, 2),
    }


advice = MADV_NOHUGEPAGE if MODE == "4k" else MADV_HUGEPAGE
expected = torch.empty(n, dtype=torch.float32)
init_buffer(expected)
sink = torch.empty(n, dtype=torch.float32)
hosts = {}
stats = {}
for arm in ARMS:
    host = alloc_host(arm, advice)
    hosts[arm] = host
    stats[arm] = page_stats(host)
    stats[arm].update(_pin_metadata(arm, host))
    stats[arm]["init_ok"] = bool(torch.equal(host, expected))
    stats[arm]["h2d_verify_ok"] = verify_h2d(host, expected, sink)
    stats[arm]["d2h_verify_ok"] = verify_d2h(host, expected)

emit("BUFFER %s seed=%s" % (BUFFER_MODE, SEED if BUFFER_MODE == "random" else "n/a"))
for name, host in hosts.items():
    s = stats[name]
    emit("MODE %s %s kpage=%dkB mmu=%dkB anon_huge=%.4f" % (
        MODE, name, s["kpage_kb"], s["mmu_kb"], s["thp_fraction"]))
barrier()

runtime_metadata = _runtime_metadata()
base_payload = {
    "page_mode": MODE,
    "buffer_mode": BUFFER_MODE,
    "seed": SEED if BUFFER_MODE == "random" else None,
    "size_mib": SIZE_MIB,
    "nbytes": nbytes,
    "warmup": WARMUP,
    "rep": REP,
    "device": dev,
    "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    "rank": int(os.environ.get("RANK", "0")),
    "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
    "runtime": runtime_metadata,
}
invalid = {arm: stats[arm].get("invalid_reason") for arm in ARMS if not stats[arm].get("valid", True)}
if invalid:
    payload = dict(base_payload)
    payload.update({
        "valid": False,
        "invalid_reason": "; ".join(f"{arm}: {reason}" for arm, reason in invalid.items()),
        "arms": {arm: stats[arm] for arm in ARMS},
    })
    emit("COPYRESULT=" + json.dumps(payload, sort_keys=True))
    raise RuntimeError("copy experiment invalid: " + payload["invalid_reason"])

results = {}
for arm in ARMS:
    host = hosts[arm]
    iters = ITERS_PAGEABLE if arm == "pageable" else ITERS_PINNED
    barrier()
    h2d = measure(host, lambda x: dev_t.copy_(x, non_blocking=True), iters)
    barrier()
    d2h = measure(host, lambda x: x.copy_(dev_t, non_blocking=True), iters)
    barrier()
    results[arm] = {
        "iters": iters,
        "h2d": h2d,
        "d2h": d2h,
        **stats[arm],
    }
    emit("h2d %s %.2f GB/s wall %.2f GB/s event" % (
        arm, h2d["wall_gbps"], h2d["event_gbps"]))
    emit("d2h %s %.2f GB/s wall %.2f GB/s event" % (
        arm, d2h["wall_gbps"], d2h["event_gbps"]))

payload = dict(base_payload)
payload.update({
    "valid": all(results[arm].get("valid", True) for arm in ARMS),
    "arms": results,
})
emit("COPYRESULT=" + json.dumps(payload, sort_keys=True))
