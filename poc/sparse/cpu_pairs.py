"""The ``"pairs"`` matvec in ``mlx_fixed.row_layout``'s row layout as a native CPU ``jax.ffi`` call, for ``mlx_solve.py``.

The library's ``"pairs"`` matvec scatters every pair into both endpoints, which XLA's CPU runs far below memory
speed. In the row layout each row gathers its own entries, both directions of every pair and its diagonal, so
rows are independent: ``cpu_ffi/cpu_pairs.cc`` runs them in blocks on a thread pool, in native float64, with
no copy of XLA's buffers. A float64 vector reads only the factors' real parts. :class:`Operator` copies the
operator into the handler once per solve. ``poc/sparse/mlx-pairs.md`` §20.

:class:`LeanOperator` stores 5 B per entry instead of 20, a source index and an X-group id, and the row
pointers. Each factor is recomputed per matvec from the row's packed state and the group's Z terms, and the
diagonal and the states are the solve's own arrays, passed to :func:`apply_lean`. §21. With ``codes``, each
entry's group is replaced by a 1 B index into the operator's distinct factors (2 B past 256), so the matvec
reads neither states nor Z terms; ``prefetch`` prefetches ``x`` that many entries ahead. §22.
"""

import ctypes
import os

import jax
import jax.numpy as jnp
import mlx_fixed
import numpy as np
from ffi_build import build

from rqutils.sqd._sparse import _chunk, _nonzero_pairs

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_ffi", "cpu_pairs.cc")
#: No FMA contraction, so the real variant equals the complex one's real part bit for bit.
FLAGS = ("-O3", "-ffp-contract=off", "-pthread")
LIB = ctypes.cdll.LoadLibrary(build(SOURCE, FLAGS))
STATS = ["calls", "columns", "handler", "calls1", "seconds1", "calls2", "seconds2", "threads"]
_I32, _F64 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)
LIB.CpuPairsLoad.restype = ctypes.c_int64
LIB.CpuPairsLoad.argtypes = [
    ctypes.c_int64,
    ctypes.c_int64,
    _I32,
    _I32,
    _I32,
    _F64,
    _F64,
    ctypes.c_int64,
]
LIB.CpuPairsStats.argtypes = [_F64]
_U8, _U16 = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16)
LIB.CpuPairsLeanLoad.restype = ctypes.c_int64
LIB.CpuPairsLeanLoad.argtypes = [ctypes.c_int64] * 4 + [
    _I32,
    _I32,
    _U16,
    _I32,
    _U8,
    _F64,
    _F64,
    ctypes.c_int64,
]
LIB.CpuPairsLeanStats.argtypes = [_F64]
LIB.CpuPairsLeanCode.restype = ctypes.c_int64
LIB.CpuPairsLeanCode.argtypes = [_U8, ctypes.c_int64]
LIB.CpuPairsLeanPrefetch.argtypes = [ctypes.c_int64]
jax.ffi.register_ffi_target("cpu_pairs", jax.ffi.pycapsule(LIB.CpuPairs), platform="cpu")
jax.ffi.register_ffi_target("cpu_pairs_lean", jax.ffi.pycapsule(LIB.CpuPairsLean), platform="cpu")


def apply(vec):
    """``H @ vec`` over the last axis, for the operator last loaded; traceable."""
    if vec.dtype not in (jnp.float64, jnp.complex128):
        raise TypeError(f"cpu_pairs needs float64 or complex128, not {vec.dtype}")
    return jax.ffi.ffi_call("cpu_pairs", jax.ShapeDtypeStruct(vec.shape, vec.dtype))(vec)


class Operator:
    """``op = (d0, i, j, d)``, the library's ``"pairs"`` entries, loaded as the handler's operator.

    ``threads <= 0`` uses every hardware thread. :attr:`seconds`, :attr:`columns` and :attr:`widths` read the
    handler's stats since this load, as the MLX arms report; a width's seconds are the whole handler call.
    """

    def __init__(self, op, threads=0):
        self.n = len(op[0])
        start, degree, src, f = mlx_fixed.row_layout(*op)
        self.arrays: list[np.ndarray] = [
            np.ascontiguousarray(a, np.int32) for a in (start, degree, src)
        ]
        self.arrays += [
            np.ascontiguousarray(f.real, np.float64),
            np.ascontiguousarray(f.imag, np.float64),
        ]
        ptrs = [a.ctypes.data_as(_I32 if a.dtype == np.int32 else _F64) for a in self.arrays]
        status = LIB.CpuPairsLoad(self.n, len(src), *ptrs, threads)
        if status != 0:
            raise RuntimeError(f"CpuPairsLoad returned {status}")
        self.bytes = sum(a.nbytes for a in self.arrays)  # the handler's copy; this one is kept too

    def stats(self):
        """The handler's cumulative counters and seconds, by :data:`STATS` name."""
        out = (ctypes.c_double * len(STATS))()
        LIB.CpuPairsStats(out)
        return dict(zip(STATS, out, strict=True))

    @property
    def seconds(self):
        return {"matvec": self.stats()["handler"]}

    @property
    def columns(self):
        return self.stats()["columns"]

    @property
    def widths(self):
        s = self.stats()
        return {1: [s["calls1"], s["seconds1"]], 2: [s["calls2"], s["seconds2"]]}


def apply_lean(vec, d0, states):
    """``H @ vec`` from the lean operator last loaded, the diagonal ``d0`` and the packed ``states``; traceable."""
    if vec.dtype not in (jnp.float64, jnp.complex128):
        raise TypeError(f"cpu_pairs needs float64 or complex128, not {vec.dtype}")
    return jax.ffi.ffi_call("cpu_pairs_lean", jax.ShapeDtypeStruct(vec.shape, vec.dtype))(
        vec, d0, states
    )


class LeanOperator(Operator):
    """The lean operator for ``hamiltonian`` on ``states_u``, from ``pairs`` (``_group_pairs``' output).

    Entries are each nonzero transition in both directions, ``(source, group)`` per row; their order within
    a row differs from :class:`Operator`'s. :attr:`bytes` counts what the handler holds; the diagonal and the
    states are read from the call's arguments. :attr:`codes` is the distinct factor count when coded, else 0.
    """

    def __init__(  # noqa: PLW0231 -- a different load
        self, hamiltonian, states_u, pairs, threads=0, codes=False, prefetch=0
    ):
        states = np.asarray(states_u)
        self.n, nbytes = states.shape
        z, c = np.asarray(hamiltonian.z), np.asarray(hamiltonian.c)
        first = int(hamiltonian.identity_first)
        groups = range(first, z.shape[0])
        kmax = max((int(np.count_nonzero(c[g])) for g in groups), default=1)
        nonzero = _nonzero_pairs(pairs, jnp.asarray(z), jnp.asarray(c), states_u, kmax, _chunk())
        i = np.concatenate([np.asarray(t) for t, _ in nonzero.values()] + [np.empty(0, np.int64)])
        j = np.concatenate([np.asarray(s) for _, s in nonzero.values()] + [np.empty(0, np.int64)])
        g = np.concatenate(
            [np.full(len(t), key) for key, (t, _) in nonzero.items()] + [np.empty(0, np.int64)]
        )
        rows, srcs, grp = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([g, g])
        order = np.argsort(rows, kind="stable")
        start = np.zeros(self.n + 1, np.int64)
        np.cumsum(np.bincount(rows, minlength=self.n), out=start[1:])
        terms = [np.flatnonzero(c[k]) for k in range(z.shape[0])]
        koff = np.zeros(z.shape[0] + 1, np.int64)
        np.cumsum([len(t) for t in terms], out=koff[1:])
        zt = np.concatenate([z[k][t] for k, t in enumerate(terms)]).reshape(-1, nbytes)
        ct = np.concatenate([c[k][t] for k, t in enumerate(terms)])
        self.arrays = [
            start.astype(np.int32),
            srcs[order].astype(np.int32),
            grp[order].astype(np.uint16),
            koff.astype(np.int32),
            np.ascontiguousarray(zt, np.uint8),
            np.ascontiguousarray(ct.real, np.float64),
            np.ascontiguousarray(ct.imag, np.float64),
        ]
        a = self.arrays
        ptrs = [
            x.ctypes.data_as(t)
            for x, t in zip(a, (_I32, _I32, _U16, _I32, _U8, _F64, _F64), strict=True)
        ]
        status = LIB.CpuPairsLeanLoad(self.n, len(a[1]), z.shape[0], nbytes, *ptrs, threads)
        if status != 0:
            raise RuntimeError(f"CpuPairsLeanLoad returned {status}")
        group_bytes = 1 if z.shape[0] <= 256 else 2
        self.bytes = (
            a[0].nbytes + a[1].nbytes + len(a[1]) * group_bytes + sum(x.nbytes for x in a[3:])
        )
        self.codes = 0
        if codes:
            packed = np.ascontiguousarray(states, np.uint8)
            count = LIB.CpuPairsLeanCode(packed.ctypes.data_as(_U8), 65536)
            if count > 0:  # else too many distinct factors: the groups stay
                self.codes = int(count)
                code_bytes = 1 if count <= 256 else 2
                self.bytes += len(a[1]) * (code_bytes - group_bytes) + 16 * count
        LIB.CpuPairsLeanPrefetch(prefetch)
        self.arrays = []  # the handler holds its own copy

    def stats(self):
        out = (ctypes.c_double * len(STATS))()
        LIB.CpuPairsLeanStats(out)
        return dict(zip(STATS, out, strict=True))
