"""The ``"pairs"`` matvec as a Metal kernel in a ``jax.ffi`` call on XLA's own CPU buffers, for ``rows_solve.py``.

Apple silicon's unified memory makes an XLA CPU buffer and a Metal shared buffer the same memory, so the handler
(``metal_ffi/metal_ffi.mm``'s ``MetalPairs``) wraps the vector and the output in place through a cache of
wrapped buffers, keyed by address and size, and runs a row kernel on them: no copy and no ``pure_callback``
round trip. The GPU has no float64, so the kernel emulates it in integers: each value is a 53-bit mantissa in
two ``int32`` limbs and an exponent (:func:`floating`), each row's products are aligned to its largest and summed
exactly in ``long``, and the f64 conversions run on the device. A float64 vector runs a real variant reading
half the words and only the factors' real parts. ``poc/sparse/apple-gpu.md``.
"""

import ctypes
import os

import jax
import jax.numpy as jnp
import numpy as np
from ffi_build import build

SOURCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_ffi", "metal_ffi.mm")
FLAGS = ("-O2", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation")
LIB = ctypes.cdll.LoadLibrary(build(SOURCE_FILE, FLAGS))
LOW_BITS = 26
ZERO_EXPONENT = -30000


def floating(a):
    """``a`` as ``M * 2^E`` per value: the 53-bit integer ``M`` as ``int32`` limbs ``(hi, lo)``, and ``E``."""
    m, e = np.frexp(np.ascontiguousarray(a, np.float64))
    q = np.ldexp(m, 53).astype(np.int64)  # exact: m carries float64's 53 bits
    exponent = np.where(q == 0, ZERO_EXPONENT, e - 53).astype(np.int32)
    return (q >> LOW_BITS).astype(np.int32), (q & ((1 << LOW_BITS) - 1)).astype(np.int32), exponent


ALIGNED_HEADER = """
// p = f * v for 27+26-bit limbs, shifted right by sh with rounding, added with sign into a[0..2].
// Each limb rounds at its own weight: exact only while the bits shifted out are zero (apple-gpu.md, section 2).
inline void add_product(thread long* a, long fh, long fl, long vh, long vl, int sh, long sign) {
    if (sh > 110) return;  // below 2^-110 of the row's largest term
    long p[3] = {fh * vh, fh * vl + fl * vh, fl * vl};
    for (int k = 0; k < 3; ++k) {
        long x = p[k];
        if (sh > 0) x = sh > 62 ? 0 : (x + (1L << (sh - 1))) >> sh;
        a[k] += sign * x;
    }
}
"""

DEVICE_HEADER = (
    ALIGNED_HEADER
    + """
#define ZERO_EXP -30000
inline int clz64(ulong x) {
    uint high = (uint)(x >> 32);
    return high != 0 ? (int)clz(high) : 32 + (int)clz((uint)x);
}
// f64 bits (lo, hi words) as floating()'s 27/26-bit limbs and exponent; subnormals read as zero.
inline void unpack(uint lo, uint hi, thread long& mh, thread long& ml, thread int& ex) {
    uint biased = (hi >> 20) & 0x7ffu;
    if (biased == 0) {
        mh = 0;
        ml = 0;
        ex = ZERO_EXP;
        return;
    }
    long q = (long)((((ulong)(hi & 0xfffffu) | 0x100000ul) << 32) | (ulong)lo);
    if (hi >> 31) q = -q;
    mh = q >> 26;
    ml = q & (long)0x3ffffff;
    ex = (int)biased - 1075;
}
inline int exponent_of(uint hi) {
    uint biased = (hi >> 20) & 0x7ffu;
    return biased == 0 ? ZERO_EXP : (int)biased - 1075;
}
// (a0 * 2^52 + a1 * 2^26 + a2) * 2^emax to the nearest f64, ties to even, as its (lo, hi) words.
inline uint2 assemble(long a0, long a1, long a2, int emax) {
    ulong l = (ulong)a2;
    long h = a2 >> 63;
    ulong x = (ulong)a1 << 26;
    ulong s = l + x;
    h += (a1 >> 38) + (s < l ? 1 : 0);
    l = s;
    x = (ulong)a0 << 52;
    s = l + x;
    h += (a0 >> 12) + (s < l ? 1 : 0);
    l = s;
    uint sign = 0;
    if (h < 0) {
        sign = 1;
        l = ~l + 1;
        h = ~h + (l == 0 ? 1 : 0);
    }
    ulong uh = (ulong)h;
    if (uh == 0 && l == 0) return uint2(0, 0);
    int p = uh != 0 ? 127 - clz64(uh) : 63 - clz64(l);
    int k = p - 52;
    ulong m;
    if (k <= 0) {
        m = l << (-k);
    } else {
        m = k >= 64 ? uh >> (k - 64) : (l >> k) | (uh << (64 - k));
        int r = k - 1;
        ulong round_bit = r >= 64 ? (uh >> (r - 64)) & 1 : (l >> r) & 1;
        bool sticky = r >= 64 ? (l != 0 || (r > 64 && (uh << (128 - r)) != 0))
                              : (r > 0 && (l << (64 - r)) != 0);
        if (round_bit != 0 && (sticky || (m & 1) != 0)) {
            m += 1;
            if ((m >> 53) != 0) {
                m >>= 1;
                p += 1;
            }
        }
    }
    int biased = p + emax + 1023;
    if (biased <= 0) return uint2(0, sign << 31);  // underflow: signed zero
    if (biased >= 2047) return uint2(0, (sign << 31) | 0x7ff00000u);
    uint high = (sign << 31) | ((uint)biased << 20) | (uint)((m >> 32) & 0xfffffu);
    return uint2((uint)(m & 0xffffffffu), high);
}
"""
)

DEVICE_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    int e0 = start[t];
    int stop = e0 + degree[t];
    int emax[2] = {-1000000, -1000000};  // each column's largest product exponent in this row
    for (int e = e0; e < stop; ++e) {
        int efr = fr_e[e], efi = fi_e[e];
        for (int b = 0; b < B; ++b) {
            uint w = 4u * (uint)(b * N + src[e]);
            int evr = exponent_of(vbits[w + 1]), evi = exponent_of(vbits[w + 3]);
            emax[b] = max(emax[b], max(max(efr + evr, efi + evi), max(efr + evi, efi + evr)));
        }
    }
    long acc[2][2][3] = {};  // [column][re, im][limb weight 2^52, 2^26, 1], all times 2^emax[column]
    for (int e = e0; e < stop; ++e) {
        long frh = fr_hi[e], frl = fr_lo[e], fih = fi_hi[e], fil = fi_lo[e];
        int efr = fr_e[e], efi = fi_e[e];
        for (int b = 0; b < B; ++b) {
            uint w = 4u * (uint)(b * N + src[e]);
            long vrh, vrl, vih, vil;
            int evr, evi;
            unpack(vbits[w], vbits[w + 1], vrh, vrl, evr);
            unpack(vbits[w + 2], vbits[w + 3], vih, vil, evi);
            add_product(acc[b][0], frh, frl, vrh, vrl, emax[b] - efr - evr, 1);
            add_product(acc[b][0], fih, fil, vih, vil, emax[b] - efi - evi, -1);
            add_product(acc[b][1], frh, frl, vih, vil, emax[b] - efr - evi, 1);
            add_product(acc[b][1], fih, fil, vrh, vrl, emax[b] - efi - evr, 1);
        }
    }
    for (int b = 0; b < B; ++b) {
        uint2 re = assemble(acc[b][0][0], acc[b][0][1], acc[b][0][2], emax[b]);
        uint2 im = assemble(acc[b][1][0], acc[b][1][1], acc[b][1][2], emax[b]);
        uint w = 4u * (uint)(b * N + t);
        out[w] = re.x;
        out[w + 1] = re.y;
        out[w + 2] = im.x;
        out[w + 3] = im.y;
    }
"""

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
    + DEVICE_HEADER
    + SIGNATURE
    + "#if COMPLEX\n"
    + DEVICE_SOURCE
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
    """``layout = (d0, indptr, src, f)`` (:func:`rows.layout`), loaded as the handler's operator.

    :attr:`seconds`, :attr:`columns` and :attr:`widths` read the handler's stats since this load.
    """

    def __init__(self, layout):
        init()
        _, indptr, src, f = layout
        self.n = len(indptr) - 1
        self.arrays = [indptr[:-1], np.diff(indptr), src, *floating(f.real), *floating(f.imag)]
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
        """Width -> ``[calls, GPU seconds]``: the GPU's own time."""
        s = self.stats()
        return {1: [s["calls1"], s["gpu1"]], 2: [s["calls2"], s["gpu2"]]}
