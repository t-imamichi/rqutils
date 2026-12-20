"""The ``"pairs"`` matvec in ``mlx_fixed.row_layout``'s row layout as a native CPU ``jax.ffi`` call, for ``mlx_solve.py``.

The library's ``"pairs"`` matvec scatters every pair into both endpoints, which XLA's CPU runs far below memory
speed. In the row layout each row gathers its own entries, both directions of every pair and its diagonal, so
rows are independent: ``cpu_ffi/cpu_pairs.cc`` runs them in blocks on a thread pool, in native float64, with
no copy of XLA's buffers. A float64 vector reads only the factors' real parts. :class:`Operator` copies the
operator into the handler once per solve. ``poc/sparse/mlx-pairs.md`` §20.

:class:`LeanOperator` stores 5 B per entry instead of 20, a source index and an X-group id, and the row
pointers. The handler lays the pairs out by row itself. Each factor is recomputed per matvec from the row's packed
state and the group's Z terms, and the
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

from rqutils.sqd._sparse import _chunk, _flat_pairs, _nonzero_pairs

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_ffi", "cpu_pairs.cc")
#: No FMA contraction, so the real variant equals the complex one's real part bit for bit.
FLAGS = ("-O3", "-ffp-contract=off", "-pthread")
LIB = ctypes.cdll.LoadLibrary(build(SOURCE, FLAGS))
STATS = ["calls", "columns", "handler", "calls1", "seconds1", "calls2", "seconds2", "threads"]
_I32, _F64 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)
_U8, _I64 = ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64
LIB.CpuPairsLoad.restype = _I64
LIB.CpuPairsLoad.argtypes = [_I64, _I64, _I32, _I32, _F64, _F64, _I64]
LIB.CpuPairsLeanLoad.restype = _I64
LIB.CpuPairsLeanLoad.argtypes = [_I64] * 4 + [
    _I32,
    _I32,
    ctypes.c_void_p,
    _I64,
    _I32,
    _U8,
    _F64,
    _F64,
    _I64,
]
LIB.CpuPairsLeanCode.restype = _I64
LIB.CpuPairsLeanCode.argtypes = [_U8, _I64]
LIB.CpuPairsLeanPrefetch.argtypes = [_I64]
for name in ("CpuPairsStats", "CpuPairsLeanStats"):
    getattr(LIB, name).argtypes = [_F64]
jax.ffi.register_ffi_target("cpu_pairs", jax.ffi.pycapsule(LIB.CpuPairs), platform="cpu")
jax.ffi.register_ffi_target("cpu_pairs_lean", jax.ffi.pycapsule(LIB.CpuPairsLean), platform="cpu")


def _ptr(a, kind):
    return a.ctypes.data_as(kind)


def apply(vec):
    """``H @ vec`` over the last axis, for the operator last loaded; traceable."""
    if vec.dtype not in (jnp.float64, jnp.complex128):
        raise TypeError(f"cpu_pairs needs float64 or complex128, not {vec.dtype}")
    return jax.ffi.ffi_call("cpu_pairs", jax.ShapeDtypeStruct(vec.shape, vec.dtype))(vec)


class Operator:
    """``op = (d0, i, j, d)``, the library's ``"pairs"`` entries, loaded as the handler's operator.

    ``threads <= 0`` uses every hardware thread. :attr:`bytes` counts the handler's copy, the only one kept.
    :attr:`seconds`, :attr:`columns` and :attr:`widths` read the handler's stats since this load, as the MLX
    arms report; a width's seconds are the whole handler call. :attr:`codes` is 0: no factor codes.
    """

    _stats = LIB.CpuPairsStats
    codes = 0

    def __init__(self, op, threads=0):
        self.n = len(op[0])
        start, degree, src, f = mlx_fixed.row_layout(*op)
        start = np.append(start, start[-1] + degree[-1]).astype(np.int32)
        fr, fi = np.ascontiguousarray(f.real), np.ascontiguousarray(f.imag)
        status = LIB.CpuPairsLoad(
            self.n,
            len(src),
            _ptr(start, _I32),
            _ptr(src, _I32),
            _ptr(fr, _F64),
            _ptr(fi, _F64),
            threads,
        )
        if status != 0:
            raise RuntimeError(f"CpuPairsLoad returned {status}")
        self.bytes = start.nbytes + src.nbytes + fr.nbytes + fi.nbytes

    def stats(self):
        """The handler's cumulative counters and seconds, by :data:`STATS` name."""
        out = (ctypes.c_double * len(STATS))()
        type(self)._stats(out)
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


def _int32s(count):
    return np.empty(count, np.int32), np.empty(count, np.int32), np.empty(count, np.int32)


class LeanOperator(Operator):
    """The lean operator for ``hamiltonian`` on ``states_u``, from ``pairs`` (``_group_pairs``' output).

    Entries are each nonzero transition in both directions, ``(source, group)`` per row; their order within
    a row differs from :class:`Operator`'s. :attr:`bytes` counts what the handler holds; the diagonal and the
    states are read from the call's arguments. :attr:`codes` is the distinct factor count when coded, else 0.
    """

    _stats = LIB.CpuPairsLeanStats

    def __init__(  # noqa: PLW0231 -- a different load
        self, hamiltonian, states_u, pairs, threads=0, codes=False, prefetch=0
    ):
        states = np.ascontiguousarray(states_u, np.uint8)
        self.n, nbytes = states.shape
        z, c = np.asarray(hamiltonian.z), np.asarray(hamiltonian.c)
        groups = z.shape[0]
        first = int(hamiltonian.identity_first)
        kmax = max((int(np.count_nonzero(c[g])) for g in range(first, groups)), default=1)
        nonzero = _nonzero_pairs(pairs, jnp.asarray(z), jnp.asarray(c), states_u, kmax, _chunk())
        i, j, g, _ = _flat_pairs(nonzero, nonzero.keys(), _int32s)
        wide = 1 if groups <= 256 else 2
        g = g.astype(np.uint8 if wide == 1 else np.uint16)
        terms = [np.flatnonzero(c[k]) for k in range(groups)]
        koff = np.zeros(groups + 1, np.int32)
        np.cumsum([len(t) for t in terms], out=koff[1:])
        zt = np.ascontiguousarray(np.concatenate([z[k][t] for k, t in enumerate(terms)]), np.uint8)
        ct = np.concatenate([c[k][t] for k, t in enumerate(terms)])
        cr, ci = (
            np.ascontiguousarray(ct.real, np.float64),
            np.ascontiguousarray(ct.imag, np.float64),
        )
        status = LIB.CpuPairsLeanLoad(
            self.n, len(i), groups, nbytes, _ptr(i, _I32), _ptr(j, _I32), g.ctypes.data, wide,
            _ptr(koff, _I32), _ptr(zt, _U8), _ptr(cr, _F64), _ptr(ci, _F64), threads,
        )  # fmt: skip
        if status != 0:
            raise RuntimeError(f"CpuPairsLeanLoad returned {status}")
        entries = 2 * len(i)
        index_bytes = wide
        self.codes = 0
        if codes:
            count = LIB.CpuPairsLeanCode(_ptr(states, _U8), 65536)
            if count > 0:  # else too many distinct factors: the groups stay
                self.codes = int(count)
                index_bytes = 1 if count <= 256 else 2
        LIB.CpuPairsLeanPrefetch(prefetch)
        self.bytes = 4 * (self.n + 1) + entries * (4 + index_bytes) + koff.nbytes + zt.nbytes
        self.bytes += cr.nbytes + ci.nbytes + 16 * self.codes
