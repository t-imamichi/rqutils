"""The fixed-point ``"pairs"`` matvec as a ``jax.ffi`` call on XLA's own CPU buffers, for ``mlx_solve.py``.

The handler (``metal_ffi/metal_ffi.mm``'s ``MetalPairs``) wraps the vector and the output in place through
the cache §18 measured, widened to whole pages, and runs ``mlx_fixed.DEVICE_SOURCE``'s row kernel on them:
no copy and no ``pure_callback`` round trip. A float64 vector runs a real variant reading half the words and
only the factors' real parts, which is the real part of the complex product. :class:`Operator` copies the
operator once into Metal buffers, which every call reads: one operator per process, loaded per solve.
``poc/sparse/mlx-pairs.md`` §19.
"""

import ctypes

import jax
import jax.numpy as jnp
import mlx_fixed
import numpy as np
from metal_build import LIB

SIGNATURE = """
kernel void pairs_rows(device const uint* vbits [[buffer(0)]], device const int* start [[buffer(1)]],
                       device const int* degree [[buffer(2)]], device const int* src [[buffer(3)]],
                       device const int* fr_hi [[buffer(4)]], device const int* fr_lo [[buffer(5)]],
                       device const int* fr_e [[buffer(6)]], device const int* fi_hi [[buffer(7)]],
                       device const int* fi_lo [[buffer(8)]], device const int* fi_e [[buffer(9)]],
                       device uint* out [[buffer(10)]], constant int& N [[buffer(11)]],
                       uint3 thread_position_in_grid [[thread_position_in_grid]]) {
"""
REAL_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= (uint)N) return;
    int e0 = start[t];
    int stop = e0 + degree[t];
    int emax[2] = {-1000000, -1000000};  // each column's largest product exponent in this row
    for (int e = e0; e < stop; ++e) {
        for (int b = 0; b < B; ++b) {
            emax[b] = max(emax[b], fr_e[e] + exponent_of(vbits[2u * (uint)(b * N + src[e]) + 1]));
        }
    }
    long acc[2][3] = {};  // [column][limb weight 2^52, 2^26, 1], all times 2^emax[column]
    for (int e = e0; e < stop; ++e) {
        long frh = fr_hi[e], frl = fr_lo[e];
        int efr = fr_e[e];
        for (int b = 0; b < B; ++b) {
            uint w = 2u * (uint)(b * N + src[e]);
            long vrh, vrl;
            int evr;
            unpack(vbits[w], vbits[w + 1], vrh, vrl, evr);
            add_product(acc[b], frh, frl, vrh, vrl, emax[b] - efr - evr, 1);
        }
    }
    for (int b = 0; b < B; ++b) {
        uint2 re = assemble(acc[b][0], acc[b][1], acc[b][2], emax[b]);
        uint w = 2u * (uint)(b * N + t);
        out[w] = re.x;
        out[w + 1] = re.y;
    }
"""
#: Compiled by the handler with ``B`` (1, 2) and ``COMPLEX`` (0, 1) defined: four pipelines.
SOURCE = (
    "#include <metal_stdlib>\nusing namespace metal;\n"
    + mlx_fixed.DEVICE_HEADER
    + SIGNATURE
    + "#if COMPLEX\n"
    + mlx_fixed.DEVICE_SOURCE
    + "#else\n"
    + REAL_SOURCE
    + "#endif\n}\n"
)
STATS = [
    "calls", "columns", "handler", "wrap", "submit", "gpu", "calls1", "gpu1", "calls2", "gpu2",
    "calls_wider", "hits_in", "hits_out", "misses_in", "misses_out", "rounded", "copied",
    "out_new", "out_other_object", "out_other_offset", "out_other_size", "out_unknown",
    "in_addresses", "out_addresses",
]  # fmt: skip
LIB.MetalPairsInit.restype = LIB.MetalPairsLoad.restype = ctypes.c_int64
LIB.MetalPairsInit.argtypes = [ctypes.c_char_p]
LIB.MetalPairsLoad.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)]
LIB.MetalPairsError.restype = ctypes.c_char_p
LIB.MetalPairsStats.argtypes = [ctypes.POINTER(ctypes.c_double)]
jax.ffi.register_ffi_target("metal_pairs", jax.ffi.pycapsule(LIB.MetalPairs), platform="cpu")
_READY = []


def init():
    """Compiles the kernel's four pipelines, once per process; raises without a Metal device."""
    if not _READY:
        if LIB.MetalPairsInit(SOURCE.encode()) != 0:
            raise RuntimeError(f"MetalPairsInit: {LIB.MetalPairsError().decode()}")
        _READY.append(True)


def apply(vec):
    """``H @ vec`` over the last axis on the GPU, for the operator last loaded; traceable."""
    if vec.dtype not in (jnp.float64, jnp.complex128):
        raise TypeError(f"metal_pairs needs float64 or complex128, not {vec.dtype}")
    return jax.ffi.ffi_call("metal_pairs", jax.ShapeDtypeStruct(vec.shape, vec.dtype))(vec)


class Operator:
    """``op = (d0, i, j, d)``, the library's ``"pairs"`` entries, loaded as the handler's operator.

    Laid out as :class:`mlx_fixed.DeviceMatvec`'s, so the two are bit-identical. :attr:`seconds`,
    :attr:`columns` and :attr:`widths` read the handler's stats since this load, as the MLX arms report.
    """

    def __init__(self, op):
        init()
        self.n = len(op[0])
        start, degree, src, f = mlx_fixed.row_layout(*op)
        self.arrays = [start, degree, src, *mlx_fixed.floating(f.real), *mlx_fixed.floating(f.imag)]
        self.arrays = [np.ascontiguousarray(a, np.int32) for a in self.arrays]
        pointers = (ctypes.c_void_p * 9)(*[a.ctypes.data for a in self.arrays])
        status = LIB.MetalPairsLoad(self.n, len(src), pointers)
        if status != 0:
            raise RuntimeError(f"MetalPairsLoad returned {status}")

    def stats(self):
        """The handler's cumulative counters and seconds, by :data:`STATS` name."""
        out = (ctypes.c_double * len(STATS))()
        LIB.MetalPairsStats(out)
        return dict(zip(STATS, out, strict=True))

    @property
    def seconds(self):
        s = self.stats()
        return {
            "wrap": s["wrap"],
            "submit": s["submit"],
            "other": s["handler"] - s["wrap"] - s["submit"],
        }

    @property
    def columns(self):
        return self.stats()["columns"]

    @property
    def widths(self):
        """Width -> ``[calls, GPU seconds]``: the GPU's own time, unlike the MLX arms' host-timed launch."""
        s = self.stats()
        return {1: [s["calls1"], s["gpu1"]], 2: [s["calls2"], s["gpu2"]]}
