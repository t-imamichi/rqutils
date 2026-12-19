"""The fixed-point ``"pairs"`` matvec on an Apple GPU through MLX, shared by ``mlx_pairs.py`` and ``mlx_solve.py``.

One Metal thread per row pulls that row's entries, both directions of each pair and the diagonal as one more
entry, so no output is written twice and no atomics are needed. Every value of ``vec`` and of the factors
is scaled by a power of two into ``(-1, 1)``, rounded to ``FIXED_BITS`` fraction bits and split into a signed
27-bit high limb and a 26-bit low limb (``int32``); limb products and their sums run in ``long``, exactly,
so no compiler setting can change the result. ``poc/sparse/mlx-pairs.md`` §5 and §7.

That global scale makes the error absolute, and a solve with it did not converge (§8); use
:class:`AlignedMatvec`, which gives each value its own exponent, for anything but the matvec benchmark.

The kernels need ``mlx.core``, which raises without a Metal device; without it ``mx`` is ``None`` and only the
sources and host-side layout (:func:`row_layout`, :func:`floating`) work, which is all ``metal_pairs.py`` reads.
"""

import importlib
import time
from typing import Any

import numpy as np

mx: Any
try:  # dynamic, so ty is clean without mlx installed
    mx = importlib.import_module("mlx.core")
except ImportError:  # also raised without a Metal device
    mx = None

SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    long acc[2][2][3] = {};  // [column][re, im][limb weight 2^52, 2^26, 1]
    int e = start[t];
    int stop = e + degree[t];
    for (; e < stop; ++e) {
        long frh = fr_hi[e], frl = fr_lo[e], fih = fi_hi[e], fil = fi_lo[e];
        for (int b = 0; b < 2; ++b) {
            int q = 2 * src[e] + b;
            long vrh = vr_hi[q], vrl = vr_lo[q], vih = vi_hi[q], vil = vi_lo[q];
            // re += fr * vr - fi * vi; im += fr * vi + fi * vr, each product as three limb products
            acc[b][0][0] += frh * vrh - fih * vih;
            acc[b][0][1] += frh * vrl + frl * vrh - fih * vil - fil * vih;
            acc[b][0][2] += frl * vrl - fil * vil;
            acc[b][1][0] += frh * vih + fih * vrh;
            acc[b][1][1] += frh * vil + frl * vih + fih * vrl + fil * vrh;
            acc[b][1][2] += frl * vil + fil * vrl;
        }
    }
    for (int b = 0; b < 2; ++b) {
        for (int k = 0; k < 3; ++k) {
            out_re[(2 * t + b) * 3 + k] = acc[b][0][k];
            out_im[(2 * t + b) * 3 + k] = acc[b][1][k];
        }
    }
"""
#: Fixed-point fraction bits and the low limb's width: 53 = 27 + 26, every limb product within ``long``.
FIXED_BITS, LOW_BITS = 52, 26
#: Limb ``k`` of a product of two ``2^-52``-scaled values weighs ``2^(52 - 26k)`` of ``2^-104``.
WEIGHTS = 2.0 ** -np.array([FIXED_BITS, FIXED_BITS + LOW_BITS, FIXED_BITS + 2 * LOW_BITS])
VEC_NAMES = ["vr_hi", "vr_lo", "vi_hi", "vi_lo"]
OP_NAMES = ["start", "degree", "src", "fr_hi", "fr_lo", "fi_hi", "fi_lo"]
_KERNEL = []


def kernel():
    """The compiled-on-first-call Metal kernel, made once per process."""
    if not _KERNEL:
        _KERNEL.append(
            mx.fast.metal_kernel(
                name="pairs_rows_fixed",
                input_names=VEC_NAMES + OP_NAMES,
                output_names=["out_re", "out_im"],
                source=SOURCE,
            )
        )
    return _KERNEL[0]


def fixed(a, scale):
    """``a / scale`` as ``FIXED_BITS``-bit fixed point split into ``int32`` limbs ``(hi, lo)``, ``lo >= 0``."""
    q = np.rint(np.ascontiguousarray(a, np.float64) / scale * 2.0**FIXED_BITS).astype(np.int64)
    return (q >> LOW_BITS).astype(np.int32), (q & ((1 << LOW_BITS) - 1)).astype(np.int32)


def pow2_above(*arrays):
    """The smallest power of two above every ``|a|``, so each scaled value lies in ``(-1, 1)``; 1 for zeros."""
    peak = max(float(np.max(np.abs(a))) for a in arrays)
    return 1.0 if peak == 0 else 2.0 ** (np.floor(np.log2(peak)) + 1)


def row_layout(d0, i, j, d):
    """``(start, degree, src, f)``: each row's entries, both directions of every pair then its diagonal.

    A counting placement with one unstable sort, of ``j`` (and of ``i`` only if unsorted). Order within a row
    differs from a stable sort's, which no kernel here can see: each rounds every product on its own, then
    sums integers.
    """
    n = len(d0)
    m = len(i)
    if np.any(i[1:] < i[:-1]):
        order = np.argsort(i)
        i, j, d = i[order], j[order], d[order]
    di, dj = np.bincount(i, minlength=n), np.bincount(j, minlength=n)
    degree = di + dj + 1
    start = np.cumsum(degree) - degree
    order = np.argsort(j)
    js = j[order]
    pos_i = start[i] + np.arange(m) - (np.cumsum(di) - di)[i]
    pos_j = start[js] + di[js] + np.arange(m) - (np.cumsum(dj) - dj)[js]
    src = np.empty(2 * m + n, np.int32)
    f = np.empty(2 * m + n, np.complex128)
    src[pos_i], f[pos_i] = j, d
    src[pos_j], f[pos_j] = i[order], np.conj(d[order])
    src[start + degree - 1], f[start + degree - 1] = np.arange(n), d0
    return start.astype(np.int32), degree.astype(np.int32), src, f


class FixedMatvec:
    """``op = (d0, i, j, d)``, the library's ``"pairs"`` entries, as the fixed-point row kernel.

    The operator is uploaded once. :meth:`__call__` takes any ``(..., N)`` vector, as ``ground_locg`` passes,
    and accumulates host seconds per stage in :attr:`seconds` and applied columns in :attr:`columns`.
    """

    def __init__(self, op):
        self.n = len(op[0])
        start, degree, src, f = row_layout(*op)
        self.op = [mx.array(a) for a in (start, degree, src, *self.factors(f))]
        self.seconds = {"encode": 0.0, "kernel": 0.0, "decode": 0.0}
        self.columns = 0

    def factors(self, f):
        """The per-entry factors as the kernel's limb arrays."""
        self.sf = pow2_above(f.real, f.imag)
        return [*fixed(f.real, self.sf), *fixed(f.imag, self.sf)]

    def encode(self, vec2):
        """``(limbs, scale)`` for a complex ``(2, N)`` pair of columns, on the device."""
        v = np.ascontiguousarray(vec2.T)  # (N, 2): the kernel reads column b of row q at 2q + b
        sv = pow2_above(v.real, v.imag)
        return [mx.array(a) for a in (*fixed(v.real, sv), *fixed(v.imag, sv))], sv

    def launch(self, limbs):
        """The kernel's ``int64`` limb outputs, evaluated."""
        out = kernel()(
            inputs=limbs + self.op,
            template=[("N", self.n)],
            grid=(self.n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(self.n, 2, 3), (self.n, 2, 3)],
            output_dtypes=[mx.int64, mx.int64],
        )
        mx.eval(out)
        return out

    def decode(self, out, sv):
        """The kernel's limbs as a complex128 ``(2, N)`` array."""
        re, im = ((np.asarray(o).astype(np.float64) * WEIGHTS).sum(-1) for o in out)
        return (self.sf * sv * (re + 1j * im)).T

    def __call__(self, vec):
        vec = np.asarray(vec)
        flat = vec.reshape(-1, self.n)
        odd = flat.shape[0] % 2
        if odd:  # the kernel applies columns in pairs
            flat = np.concatenate([flat, np.zeros((1, self.n), flat.dtype)])
        out = np.empty(flat.shape, np.complex128)
        for k in range(0, flat.shape[0], 2):
            t0 = time.perf_counter()
            limbs, sv = self.encode(flat[k : k + 2])
            t1 = time.perf_counter()
            raw = self.launch(limbs)
            t2 = time.perf_counter()
            out[k : k + 2] = self.decode(raw, sv)
            t3 = time.perf_counter()
            for stage, dt in zip(self.seconds, (t1 - t0, t2 - t1, t3 - t2), strict=True):
                self.seconds[stage] += dt
        self.columns += flat.shape[0] - odd
        out = out[: flat.shape[0] - odd].reshape(vec.shape)
        return out if np.iscomplexobj(vec) else out.real.astype(vec.dtype)


ALIGNED_HEADER = """
// p = f * v for 27+26-bit limbs, shifted right by sh with rounding, added with sign into a[0..2].
// Each limb rounds at its own weight: exact only while the bits shifted out are zero (mlx-pairs.md, section 15).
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

ALIGNED_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    int e0 = start[t];
    int stop = e0 + degree[t];
    int emax = -1000000;  // the row's largest product exponent, over both columns
    for (int e = e0; e < stop; ++e) {
        int efr = fr_e[e], efi = fi_e[e];
        for (int b = 0; b < 2; ++b) {
            int q = 2 * src[e] + b;
            int evr = vr_e[q], evi = vi_e[q];
            emax = max(emax, max(max(efr + evr, efi + evi), max(efr + evi, efi + evr)));
        }
    }
    long acc[2][2][3] = {};  // [column][re, im][limb weight 2^52, 2^26, 1], all times 2^emax
    for (int e = e0; e < stop; ++e) {
        long frh = fr_hi[e], frl = fr_lo[e], fih = fi_hi[e], fil = fi_lo[e];
        int efr = fr_e[e], efi = fi_e[e];
        for (int b = 0; b < 2; ++b) {
            int q = 2 * src[e] + b;
            long vrh = vr_hi[q], vrl = vr_lo[q], vih = vi_hi[q], vil = vi_lo[q];
            int evr = vr_e[q], evi = vi_e[q];
            add_product(acc[b][0], frh, frl, vrh, vrl, emax - efr - evr, 1);
            add_product(acc[b][0], fih, fil, vih, vil, emax - efi - evi, -1);
            add_product(acc[b][1], frh, frl, vih, vil, emax - efr - evi, 1);
            add_product(acc[b][1], fih, fil, vrh, vrl, emax - efi - evr, 1);
        }
    }
    for (int b = 0; b < 2; ++b) {
        for (int k = 0; k < 3; ++k) {
            out_re[(2 * t + b) * 3 + k] = acc[b][0][k];
            out_im[(2 * t + b) * 3 + k] = acc[b][1][k];
        }
    }
    out_e[t] = emax;
"""
#: The exponent of an exact zero: far enough below any product that its terms are skipped.
ZERO_EXPONENT = -30000
_ALIGNED = []


def aligned_kernel():
    """The exponent-aligned kernel, made once per process."""
    if not _ALIGNED:
        _ALIGNED.append(
            mx.fast.metal_kernel(
                name="pairs_rows_aligned",
                input_names=["vr_hi", "vr_lo", "vr_e", "vi_hi", "vi_lo", "vi_e"]
                + ["start", "degree", "src", "fr_hi", "fr_lo", "fr_e", "fi_hi", "fi_lo", "fi_e"],
                output_names=["out_re", "out_im", "out_e"],
                source=ALIGNED_SOURCE,
                header=ALIGNED_HEADER,
            )
        )
    return _ALIGNED[0]


def floating(a):
    """``a`` as ``M * 2^E`` per value: the 53-bit integer ``M`` as ``int32`` limbs ``(hi, lo)``, and ``E``."""
    m, e = np.frexp(np.ascontiguousarray(a, np.float64))
    q = np.ldexp(m, 53).astype(np.int64)  # exact: m carries float64's 53 bits
    exponent = np.where(q == 0, ZERO_EXPONENT, e - 53).astype(np.int32)
    return (q >> LOW_BITS).astype(np.int32), (q & ((1 << LOW_BITS) - 1)).astype(np.int32), exponent


class AlignedMatvec(FixedMatvec):
    """:class:`FixedMatvec` with an exponent per value and per-row alignment, instead of one scale per array.

    One scale per array makes the error absolute, ``2^-53 * max|v|`` per component, so it grows as
    ``sqrt(N) * max|v| / ||v||``: 3.8-6.3 eps on a ground state against 0.8-1.0 on a spread vector at
    ``2^12`` (``poc/sparse/mlx-pairs.md`` §8). Here each product is exact and is shifted to its row's
    largest product exponent before an integer sum, so each component keeps float64's relative precision.
    """

    def factors(self, f):
        return [*floating(f.real), *floating(f.imag)]

    def encode(self, vec2):
        v = np.ascontiguousarray(vec2.T)
        return [mx.array(a) for a in (*floating(v.real), *floating(v.imag))], None

    def launch(self, limbs):
        out = aligned_kernel()(
            inputs=limbs + self.op,
            template=[("N", self.n)],
            grid=(self.n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(self.n, 2, 3), (self.n, 2, 3), (self.n,)],
            output_dtypes=[mx.int64, mx.int64, mx.int32],
        )
        mx.eval(out)
        return out

    def decode(self, out, sv):
        del sv
        weights = 2.0 ** np.array([2 * LOW_BITS, LOW_BITS, 0])
        emax = np.maximum(np.asarray(out[2]), -2000)[:, None]  # an empty row's sentinel: still zero
        re, im = (
            np.ldexp((np.asarray(o).astype(np.float64) * weights).sum(-1), emax) for o in out[:2]
        )
        return (re + 1j * im).T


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
_DEVICE = []


def device_kernel():
    """The kernel reading and writing raw f64 bits, made once per process."""
    if not _DEVICE:
        _DEVICE.append(
            mx.fast.metal_kernel(
                name="pairs_rows_device",
                input_names=["vbits", "start", "degree", "src"]
                + ["fr_hi", "fr_lo", "fr_e", "fi_hi", "fi_lo", "fi_e"],
                output_names=["out"],
                source=DEVICE_SOURCE,
                header=DEVICE_HEADER,
            )
        )
    return _DEVICE[0]


def host_view(out, n_values):
    """``out``'s ``uint32`` words as ``complex128``, zero-copy where MLX offers its buffer."""
    try:
        words = np.frombuffer(memoryview(out), dtype=np.uint32)
    except TypeError:
        words = np.asarray(out)
    return words.view(np.complex128)[:n_values]


class DeviceMatvec(AlignedMatvec):
    """:class:`AlignedMatvec` with the f64 conversions on the device (``poc/sparse/mlx-pairs.md`` §10).

    The kernel reads ``vec``'s ``(B, N)`` complex128 values as raw ``uint32`` words, extracting each value's
    sign, exponent and mantissa with integer operations, and writes f64 bits it assembles from each
    row's integer sum, rounded to nearest, ties to even, each column aligned to its own largest product (a
    shared one rounded a small column at a large one's scale, §19). The host only views bytes. Subnormals are read and
    written as zero. ``B`` is a template parameter, so a single column runs at width 1. ``reuse=True`` writes
    uploads into one persistent buffer per width and returns a lone launch's output uncopied (§12).
    """

    def __init__(self, op, reuse=False):
        super().__init__(op)
        self.reuse = reuse
        self.staging = {}  # width -> (device array, writable host view or None)
        self.widths = {1: [0, 0.0], 2: [0, 0.0]}  # width -> [calls, kernel seconds]

    def upload(self, block):
        """A contiguous complex128 ``(B, N)`` block as the kernel's ``uint32`` words, on the device."""
        words = np.ascontiguousarray(block, np.complex128).view(np.uint32).ravel()
        if not self.reuse:
            return mx.array(words)
        if block.shape[0] not in self.staging:
            arr = mx.zeros(words.shape, dtype=mx.uint32)
            mx.eval(arr)
            try:
                view = np.frombuffer(memoryview(arr), dtype=np.uint32)
            except TypeError:
                view = None
            self.staging[block.shape[0]] = (
                arr,
                view if view is not None and view.flags.writeable else None,
            )
        arr, view = self.staging[block.shape[0]]
        if view is None:  # MLX exposed no writable buffer: a fresh copy, as without reuse
            return mx.array(words)
        np.copyto(view, words)  # the previous launch was evaluated, so nothing still reads it
        return arr

    def launch_bits(self, bits, width):
        out = device_kernel()(
            inputs=[bits, *self.op],
            template=[("N", self.n), ("B", width)],
            grid=(self.n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(4 * width * self.n,)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(out)
        return out

    def apply_block(self, block):
        """One launch on a ``(B <= 2, N)`` block, as a view of the kernel's output buffer."""
        t0 = time.perf_counter()
        bits = self.upload(block)
        t1 = time.perf_counter()
        raw = self.launch_bits(bits, block.shape[0])
        t2 = time.perf_counter()
        view = host_view(raw, block.size).reshape(block.shape)  # holds ``raw`` alive
        t3 = time.perf_counter()
        for stage, dt in zip(self.seconds, (t1 - t0, t2 - t1, t3 - t2), strict=True):
            self.seconds[stage] += dt
        self.widths[block.shape[0]][0] += 1
        self.widths[block.shape[0]][1] += t2 - t1
        return view

    def __call__(self, vec):
        vec = np.asarray(vec)
        flat = vec.reshape(-1, self.n)
        if self.reuse and flat.shape[0] <= 2:  # one launch: its buffer is returned uncopied
            out = self.apply_block(flat)
        else:
            out = np.empty(flat.shape, np.complex128)
            for k in range(0, flat.shape[0], 2):
                view = self.apply_block(flat[k : k + 2])
                t0 = time.perf_counter()
                out[k : k + 2] = view
                self.seconds["decode"] += time.perf_counter() - t0
        self.columns += flat.shape[0]
        out = out.reshape(vec.shape)
        return out if np.iscomplexobj(vec) else out.real.astype(vec.dtype)
