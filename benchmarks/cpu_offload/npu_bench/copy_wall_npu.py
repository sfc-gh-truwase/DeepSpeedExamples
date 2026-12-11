#!/usr/bin/env python3
"""Wall-clock H2D/D2H copy bandwidth for the Ascend copy table.

The stock h2d_d2h/bench.py uses accelerator events on a compute stream. On the
Ascend native-registered path the copy is synchronous / queued differently, so
the event time under-reports it. This helper times the full loop with
torch.npu.synchronize() and exposes the page-size knob:

  THP_MODE=4k  prctl(PR_SET_THP_DISABLE) + MADV_NOHUGEPAGE (4 KiB pages)
  THP_MODE=2m  MADV_HUGEPAGE (2 MiB pages)
  THP_MODE=64k  MAP_HUGETLB buffer with 64 KiB pages (reserve the pool first)

It prints pageable, native-registered and torch-pin H2D/D2H in GB/s. Use
SIZE_MIB/ITERS to override the 256 MiB / 400-iteration defaults.
"""
import ctypes
import mmap
import os
import time

import torch
from deepspeed.accelerator import get_accelerator

MODE = os.environ.get("THP_MODE", "4k")
SIZE_MIB = int(os.environ.get("SIZE_MIB", "256"))
ITERS = int(os.environ.get("ITERS", "400"))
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
n = SIZE_MIB * 1024 * 1024 // 4
nbytes = SIZE_MIB * 1024 * 1024
dev_t = torch.empty(n, dtype=torch.float32, device=dev)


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
    return kpage, mpage, round(huge / (end - begin), 4)


_keepalive = []


def host_tensor(advice):
    if MODE in HUGETLB_LOG2:
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_HUGETLB | (HUGETLB_LOG2[MODE] << MAP_HUGE_SHIFT)
        mm = mmap.mmap(-1, nbytes, flags=flags)
        _keepalive.append(mm)  # closing the map frees the pages
        h = torch.frombuffer(mm, dtype=torch.float32)
    else:
        h = torch.empty(n, dtype=torch.float32)
        libc.madvise(h.data_ptr(), nbytes, advice)
    h.fill_(1.0)
    return h


advice = MADV_NOHUGEPAGE if MODE == "4k" else MADV_HUGEPAGE
hosts = {
    "pageable": host_tensor(advice),
    "native-reg": host_tensor(advice),
}
acc.register_host_memory(hosts["native-reg"].data_ptr(), nbytes)
# The published native pin is aclrtMallocHost + ACL_HOST_REG_MAPPED, which is
# what accelerator.pin_memory() selects with the native backend.  "native-reg"
# above is only a PINNED registration of a pageable buffer, so keep both.
os.environ.setdefault("DS_PIN_MEMORY_BACKEND", "native")
os.environ.setdefault("DS_PIN_MEMORY_REGISTER_DEVICE", "1")
hosts["native-pin"] = acc.pin_memory(host_tensor(advice), make_copy=False)
hosts["torch-pin"] = acc._torch_pin_memory(host_tensor(advice))
for name, host in hosts.items():
    kpage, mpage, huge = page_stats(host)
    print("MODE %s %s kpage=%dkB mmu=%dkB anon_huge=%.4f" % (MODE, name, kpage, mpage, huge), flush=True)


def bench(name, host, fn):
    for _ in range(5):
        fn(host)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(host)
    torch.npu.synchronize()
    dt = time.perf_counter() - start
    print("%s %.2f GB/s wall" % (name, ITERS * SIZE_MIB / 1024 / dt), flush=True)


for name, host in hosts.items():
    bench("h2d " + name, host, lambda x: dev_t.copy_(x, non_blocking=True))
for name, host in hosts.items():
    bench("d2h " + name, host, lambda x: x.copy_(dev_t, non_blocking=True))
