# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Map the CUDA-only memory/profile helpers used by bench_8gpu.py onto the
active accelerator. Enabled with DS_NPU_COMPAT=1 so the same harness can run
on Ascend NPU without editing every call site.
"""
import types

import torch


def patch():
    from deepspeed.accelerator import get_accelerator

    acc = get_accelerator()

    torch.cuda.synchronize = lambda *a, **k: acc.synchronize(*a, **k)
    torch.cuda.memory_allocated = lambda *a, **k: acc.memory_allocated(*a, **k)
    torch.cuda.max_memory_allocated = lambda *a, **k: acc.max_memory_allocated(*a, **k)
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: acc.reset_peak_memory_stats(*a, **k)

    def _memory_stats(*a, **k):
        stats = acc.memory_stats(*a, **k)
        return stats or {}

    torch.cuda.memory_stats = _memory_stats
    torch.cuda.get_device_name = lambda i=None: acc.device_name(acc.current_device() if i is None else i)

    def _device_properties(i=None):
        total = acc.total_memory(acc.current_device() if i is None else i)
        return types.SimpleNamespace(total_memory=total)

    torch.cuda.get_device_properties = _device_properties
    torch.cuda.OutOfMemoryError = getattr(torch, "OutOfMemoryError", RuntimeError)

    memory_module = getattr(torch.cuda, "memory", None)
    if memory_module is not None:
        for name in ("_record_memory_history", "_dump_snapshot"):
            if hasattr(memory_module, name):
                setattr(memory_module, name, lambda *a, **k: None)
