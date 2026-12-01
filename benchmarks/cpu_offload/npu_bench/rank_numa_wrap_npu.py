#!/usr/bin/env python3
"""Per-rank NUMA wrapper for the 8-card saved-activation rows.

torchrun runs this file with the bench arguments; it re-execs the saved-activation
bench under numactl on the rank's NUMA node (the NPUs report numa_node=-1, so the
rank index is used as the node).
"""
import os
import sys

node = int(os.environ.get("LOCAL_RANK", "0")) % 8
bench = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "saved_activation_offload", "bench.py")
os.execvp("numactl", [
    "numactl",
    "--cpunodebind=%d" % node,
    "--preferred=%d" % node,
    sys.executable,
    bench,
] + sys.argv[1:])
