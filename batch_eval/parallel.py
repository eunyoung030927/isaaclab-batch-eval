"""Order-preserving process pool for per-env pre/post-processing (IK, retargeting, normalization) on the policy side.

    pool = ParallelMap(8, my_module.init, (cfg,))      # functions must be importable (spawn start method)
    states = pool.map(my_module.states, list_of_rows)  # same order as the input

Each worker runs with ONE BLAS/OpenMP thread. Small per-env linear algebra (4x4 matrices, a few-joint IK) is fast on one
thread; with the default thread count, 8+ workers x N BLAS threads oversubscribe the CPU and a 1.5 ms conversion turned
into 0.27 s per step for 50 envs (measured). The env vars are set only while the pool starts, so the caller (and e.g.
a model server it starts later) keeps its own settings.
"""
from __future__ import annotations

import multiprocessing as mp
import os

BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class ParallelMap:
    def __init__(self, procs: int, initializer=None, initargs=()):
        self.procs = max(1, int(procs))
        saved = {k: os.environ.get(k) for k in BLAS_VARS}
        os.environ.update({k: "1" for k in BLAS_VARS})
        try:
            self.pool = mp.get_context("spawn").Pool(self.procs, initializer=initializer, initargs=initargs)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def map(self, fn, items: list) -> list:
        """fn takes a LIST of items and returns a list (one worker call per chunk, not per item)."""
        items = list(items)
        if not items:
            return []
        k = min(self.procs, len(items))
        parts = [items[j::k] for j in range(k)]
        out = [None] * len(items)
        for j, part in enumerate(self.pool.map(fn, parts)):
            out[j::k] = part
        return out

    def close(self):
        self.pool.terminate()
