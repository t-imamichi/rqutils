"""The fixed-point ``"pairs"`` matvec on an Apple GPU through MLX, shared by ``mlx_pairs.py`` and ``mlx_solve.py``.

One Metal thread per row pulls that row's entries, both directions of each pair and the diagonal as one more
entry, so no output is written twice and no atomics are needed. Every value of ``vec`` and of the factors
is scaled by a power of two into ``(-1, 1)``, rounded to ``FIXED_BITS`` fraction bits and split into a signed
27-bit high limb and a 26-bit low limb (``int32``); limb products and their sums run in ``long``, exactly,
so no compiler setting can change the result. ``poc/sparse/mlx-pairs.md`` §5 and §7.

That global scale makes the error absolute, and a solve with it did not converge (§8); use
:class:`AlignedMatvec`, which gives each value its own exponent, for anything but the matvec benchmark.

Importing this module imports ``mlx.core``, which raises without a Metal device.
"""

import importlib
import time

import numpy as np

mx = importlib.import_module("mlx.core")  # dynamic, so ty is clean without mlx installed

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


class FixedMatvec:
    """``op = (d0, i, j, d)``, the library's ``"pairs"`` entries, as the fixed-point row kernel.

    The operator is uploaded once. :meth:`__call__` takes any ``(..., N)`` vector, as ``ground_locg`` passes,
    and accumulates host seconds per stage in :attr:`seconds` and applied columns in :attr:`columns`.
    """

    def __init__(self, op):
        d0, i, j, d = op
        n = self.n = len(d0)
        rows = np.arange(n, dtype=np.int32)
        target = np.concatenate([i, j, rows])
        perm = np.argsort(target, kind="stable")
        src = np.concatenate([j, i, rows])[perm].astype(np.int32)
        f = np.concatenate([d, np.conj(d), d0])[perm]
        degree = np.bincount(target, minlength=n).astype(np.int32)
        start = (np.cumsum(degree) - degree).astype(np.int32)
        self.sf = pow2_above(f.real, f.imag)
        limbs = [*fixed(f.real, self.sf), *fixed(f.imag, self.sf)]
        self.op = [mx.array(a) for a in (start, degree, src, *limbs)]
        self.seconds = {"encode": 0.0, "kernel": 0.0, "decode": 0.0}
        self.columns = 0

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

    def __init__(self, op):
        super().__init__(op)
        start, degree, src = self.op[:3]
        d0, i, j, d = op
        n = self.n
        rows = np.arange(n, dtype=np.int32)
        target = np.concatenate([i, j, rows])
        perm = np.argsort(target, kind="stable")
        f = np.concatenate([d, np.conj(d), d0])[perm]
        self.op = [
            start,
            degree,
            src,
            *(mx.array(a) for a in (*floating(f.real), *floating(f.imag))),
        ]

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
