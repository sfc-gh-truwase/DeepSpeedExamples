#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Force OMP_NUM_THREADS=1 under DeepSpeed's launcher.

DeepSpeed's launcher sets OMP_NUM_THREADS to the cores per rank when
--bind_cores_to_rank is active.  Reset it before importing the benchmark so
the OMP=1 rows keep the launcher's core/memory placement with one OMP thread.
"""
import os
import runpy
import sys

os.environ["OMP_NUM_THREADS"] = "1"
script = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
