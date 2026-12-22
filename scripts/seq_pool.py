"""Run one tuning trial's sequences in parallel, with serial-identical results.

A tuner trial runs the tracker on every train sequence and sums the metrics.
The sequences are independent, so a fork-based process pool runs them at the
same time. ``SeqPool.map()`` returns the per-sequence results in input order,
so the aggregate that the caller computes from them is bit-identical to the
serial loop. Optuna itself stays sequential (one trial at a time), so the TPE
sampler sees the same history and the study stays reproducible with its seed.

The pool uses ``fork`` and binds the per-sequence function before the workers
start. The workers inherit the large read-only state (sequences, the ReID
embedding cache) through copy-on-write, and each task sends only the index and
the parameter dict. Create the pool AFTER that state is loaded.

    pool = SeqPool(lambda i, p: _eval_seq(seqs[i], p, emb), len(seqs),
                   workers=4, cost=[s.seq_info["seq_length"] for s in seqs])
    per_seq = pool.map(params)     # list of per-sequence results, input order

``workers <= 1`` runs the plain serial loop in the calling process.
"""
from __future__ import annotations

import atexit
import multiprocessing as mp
from typing import Any, Callable, Sequence

_FN: Callable[[int, Any], Any] | None = None


def _call(task: tuple[int, Any]) -> tuple[int, Any]:
    i, payload = task
    return i, _FN(i, payload)


class SeqPool:
    """Process pool bound to one ``fn(index, payload)`` over ``n`` items."""

    def __init__(self, fn: Callable[[int, Any], Any], n: int, workers: int = 1,
                 cost: Sequence[float] | None = None):
        global _FN
        if _FN is not None:
            raise RuntimeError("only one SeqPool per process")
        _FN = fn
        self.n = n
        self.workers = max(1, min(int(workers), n))
        # Longest items first, so the slowest sequence does not start last.
        self.order = (sorted(range(n), key=lambda i: -cost[i]) if cost is not None
                      else list(range(n)))
        self._pool = (mp.get_context("fork").Pool(self.workers)
                      if self.workers > 1 else None)
        atexit.register(self.close)

    def map(self, payload: Any) -> list[Any]:
        if self._pool is None:
            return [_FN(i, payload) for i in range(self.n)]
        out: list[Any] = [None] * self.n
        for i, res in self._pool.imap_unordered(_call, [(i, payload) for i in self.order]):
            out[i] = res
        return out

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
