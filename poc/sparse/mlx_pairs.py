"""The ``"pairs"`` and ``"ell"`` matvecs in MLX on an Apple GPU, timed against JAX's on the CPU.

Matvec only, no solver: the gate before porting anything (``poc/sparse/mlx-pairs.md``). Every arm applies
the entries the library's own build stores (``rqutils.sqd._sparse._sparse_operator``, padding dropped) to
one ``(2, N)`` batch, as ``run_sqd``'s batched pair does. Fixture: spinchain's open-XXZ ``xxz`` with
Hamming-shell subspaces, as ``poc/sparse/gpu.py``.

Arms (``--arms``):

* ``jax64``  -- the shipped ``_apply_pairs``, ``complex128``, on the CPU: the baseline and the reference;
* ``jax32``  -- the same at ``complex64``, so a precision win is not credited to MLX;
* ``mlx``    -- ``out.at[:, i].add(...)`` twice on ``complex64``, through ``mx.compile``;
* ``mlxs``   -- ``mlx`` on split ``float32`` real/imaginary parts, in case complex scatter is slow;
* ``mlxr``   -- ``mlxs`` with real-factor entries apart, a real multiply each (``P2R`` in ``pairs.md``);
* ``jell64`` -- ``poc/sparse/legacy.py``'s ``"ell"`` (both directions, rows bucketed by degree, no scatter
  conflicts), built from the same zero-filtered pairs, ``complex128``/``float64``;
* ``jell32`` -- ``jell64`` at ``complex64``/``float32``;
* ``mlxell`` -- the same buckets in MLX ops, split ``float32``, a real multiply for the real-group set;
* ``mlxk``   -- a Metal kernel, one thread per row pulling its row's entries (CSR order, no atomics,
  one write per row), split ``float32``;
* ``mlxkd``  -- ``mlxk`` with rows ordered by degree, so a SIMD group's threads share a trip count;
* ``mlxk64`` / ``mlxkd64`` -- ``mlxk`` / ``mlxkd`` in double-float (df64): each value an unevaluated sum
  of two ``float32`` words, TwoSum/TwoProd arithmetic with ``fma``, about 48 bits. Compiled with
  ``#pragma METAL fp math_mode(safe)`` and ``fp contract(off)``, dropping them one at a time if they fail
  to compile; fast math may reassociate TwoSum away, which reads as an ``err=`` near 1e-7, not 1e-14;
* ``mlxkfx`` -- ``mlxk`` in 53-bit fixed point on integer limbs: ``vec`` and the factors (diagonal folded
  in as one more entry per row) scaled by a power of two and split into ``int32`` limbs, products and sums
  in ``long``. Integer arithmetic is exact and associative, so no compiler setting can change the result,
  and it is bit-reproducible. Accuracy is normwise; the output limbs are combined on the host, untimed.

MLX arms run on ``--mlx-device`` (``gpu`` by default, unchunked: one scatter over every entry). Arms are
interleaved in a shuffled order per round, each sample ``--inner`` back-to-back calls after an untimed one,
and each reports min/median ns/state and its max error relative to ``jax64``;
``jax64`` itself is checked against ``hproj`` up to ``--oracle-log2``.

MLX is not a dependency and needs a Metal device. Without one the MLX arms are skipped with a warning.

Run: uv run --with mlx python poc/sparse/mlx_pairs.py [--patterns type1 type2] [--log2-sizes 17 21]
     [--arms jax64 jax32 mlx mlxs mlxr jell64 jell32 mlxell mlxk mlxkd mlxk64 mlxkd64 mlxkfx] [--inner 5]
"""

import argparse
import functools
import importlib
import os
import platform
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz
from legacy import apply_ell
from legacy import operator as legacy_operator

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _sqd_inputs
from rqutils.sqd._sparse import _apply_pairs, _chunk, _group_pairs, _nonzero_pairs, _sparse_operator
from rqutils.sqd._states import _is_filler

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 21])
ARMS = ["jax64", "jax32", "mlx", "mlxs", "mlxr", "jell64", "jell32", "mlxell"]
ARMS += ["mlxk", "mlxkd", "mlxk64", "mlxkd64", "mlxkfx"]
parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
parser.add_argument("--rounds", type=int, default=25, help="interleaved timed rounds per arm")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument(
    "--inner",
    type=int,
    default=5,
    help="back-to-back calls per timed sample, after one untimed call",
)
parser.add_argument("--mlx-device", choices=["gpu", "cpu"], default="gpu")
parser.add_argument(
    "--oracle-log2", type=int, default=15, help="largest size checked against hproj"
)
options = parser.parse_args()

try:  # dynamic, so ty is clean without mlx installed (as poc/'s mpi4py)
    mx = importlib.import_module("mlx.core")
except ImportError as exc:  # also raised when no Metal device is visible
    HAS_MLX = False
    print(f"WARNING: MLX unavailable, its arms are skipped: {exc}", flush=True)
else:
    HAS_MLX = True
    mx.set_default_device(getattr(mx, options.mlx_device))
arms = [a for a in options.arms if HAS_MLX or not a.startswith("mlx")]


def fixture(pattern, log2):
    """``(ham, states, states_u, (d0, i, j, d), ell)``: ``"pairs"`` with padding dropped, and ``"ell"``."""
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    d0, i, j, d = (np.asarray(a).ravel() for a in _sparse_operator(ham, states_u))
    keep = d != 0
    ell = None
    if any("ell" in a for a in arms):  # the library's zero filter first, as _sparse_operator
        z, c, first = jnp.asarray(ham.z), jnp.asarray(ham.c), int(ham.identity_first)
        kmax = max(
            int(np.count_nonzero(np.asarray(ham.c)[g])) for g in range(first, ham.x.shape[0])
        )
        pairs = _nonzero_pairs(_group_pairs(ham, states_u), z, c, states_u, kmax, _chunk())
        ell = legacy_operator(ham, states_u, "ell", pairs)
    return ham, states, states_u, (d0, i[keep], j[keep], d[keep]), ell


@functools.partial(jax.jit, static_argnames=["chunk"])
def jax_matvec(vec, d0, i, j, d, chunk):
    """The shipped kernel, entries re-chunked as ``_sparse_operator`` lays them out."""
    return _apply_pairs(vec, d0, *(a.reshape(-1, chunk) for a in (i, j, d)))


def jax_arm(op, vec, dtype):
    """A thunk applying ``op`` to ``vec`` at ``dtype``; arrays are arguments, not closed over."""
    d0, i, j, d = op
    chunk = 1 << 15
    pad = -len(i) % chunk  # zero-factor entries on distinct rows, as the library pads
    i, j = (np.concatenate([a, np.arange(pad, dtype=np.int32) % len(d0)]) for a in (i, j))
    d = np.concatenate([d, np.zeros(pad, d.dtype)])
    args = [jnp.asarray(a) for a in (vec.astype(dtype), d0.astype(dtype), i, j, d.astype(dtype))]
    return lambda: jax.block_until_ready(jax_matvec(*args, chunk=chunk))


def mlx_complex(vec, d0, i, j, d):
    """``vec`` is ``(N, 2)``: the scatter indexes the leading axis, the form MLX's ``.at`` documents."""
    out = d0 * vec
    out = out.at[i].add(d * vec[j])
    return out.at[j].add(mx.conj(d) * vec[i])


def mlx_split(vr, vi, d0r, d0i, i, j, dr, di):
    """``mlx_complex`` on real and imaginary parts: ``(a + ib)(c + id)``, the conjugate flipping ``di``."""
    out_r, out_i = d0r * vr - d0i * vi, d0r * vi + d0i * vr
    vjr, vji, vir, vii = vr[j], vi[j], vr[i], vi[i]
    out_r = out_r.at[i].add(dr * vjr - di * vji).at[j].add(dr * vir + di * vii)
    out_i = out_i.at[i].add(dr * vji + di * vjr).at[j].add(dr * vii - di * vir)
    return out_r, out_i


def mlx_real(vr, vi, d0r, d0i, i, j, dr, ic, jc, dcr, dci):
    """``mlx_split`` with real-factor entries ``(i, j, dr)`` apart, their conjugate the identity."""
    out_r, out_i = mlx_split(vr, vi, d0r, d0i, ic, jc, dcr, dci)
    out_r = out_r.at[i].add(dr * vr[j]).at[j].add(dr * vr[i])
    out_i = out_i.at[i].add(dr * vi[j]).at[j].add(dr * vi[i])
    return out_r, out_i


@jax.jit
def jax_ell(vec, d0, *buckets):
    return apply_ell(vec, d0, *buckets)


def jax_ell_arm(ell, vec, wide):
    """A thunk for ``"ell"`` at complex128 (``wide``) or complex64, factors keeping real or complex."""
    narrow = {np.dtype(np.float64): np.float32, np.dtype(np.complex128): np.complex64}
    cast = lambda a: a if wide or a.dtype not in narrow else a.astype(narrow[a.dtype])
    args = [jnp.asarray(cast(np.asarray(a))) for a in (vec, *ell)]
    return lambda: jax.block_until_ready(jax_ell(*args))


def mlx_ell(kinds):
    """``"ell"``'s buckets in MLX ops; ``kinds`` says which buckets carry an imaginary factor."""

    def apply(vr, vi, d0r, d0i, *flat):
        out_r, out_i = d0r * vr - d0i * vi, d0r * vi + d0i * vr
        k = 0
        for complex_ in kinds:
            rows, src, fr = flat[k : k + 3]
            sr, si = vr[src], vi[src]  # (rows, w, 2)
            fr = fr[..., None]
            if complex_:
                fi = flat[k + 3][..., None]
                ar, ai = (fr * sr - fi * si).sum(axis=1), (fr * si + fi * sr).sum(axis=1)
            else:
                ar, ai = (fr * sr).sum(axis=1), (fr * si).sum(axis=1)
            out_r, out_i = out_r.at[rows].add(ar), out_i.at[rows].add(ai)
            k += 4 if complex_ else 3
        return out_r, out_i

    return apply


ROW_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    int r = order[t];
    float dr = d0r[r], di = d0i[r];
    float xr0 = vr[2 * r], xr1 = vr[2 * r + 1], xi0 = vi[2 * r], xi1 = vi[2 * r + 1];
    float ar0 = dr * xr0 - di * xi0, ai0 = dr * xi0 + di * xr0;
    float ar1 = dr * xr1 - di * xi1, ai1 = dr * xi1 + di * xr1;
    int e = start[t];
    int stop = e + degree[t];
    for (; e < stop; ++e) {
        int s = src[e];
        float pr = fr[e], pi = fi[e];
        float yr0 = vr[2 * s], yr1 = vr[2 * s + 1], yi0 = vi[2 * s], yi1 = vi[2 * s + 1];
        ar0 += pr * yr0 - pi * yi0;
        ai0 += pr * yi0 + pi * yr0;
        ar1 += pr * yr1 - pi * yi1;
        ai1 += pr * yi1 + pi * yr1;
    }
    out_r[2 * r] = ar0;
    out_r[2 * r + 1] = ar1;
    out_i[2 * r] = ai0;
    out_i[2 * r + 1] = ai1;
"""


DF64_HEADER = """
struct df { float hi; float lo; };
inline df two_sum(float a, float b) {
    float s = a + b, bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}
inline df quick_two_sum(float a, float b) {
    float s = a + b;
    return {s, b - (s - a)};
}
inline df df_add(df a, df b) {
    df s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    s = quick_two_sum(s.hi, s.lo + t.hi);
    return quick_two_sum(s.hi, s.lo + t.lo);
}
inline df df_mul(df a, df b) {
    float p = a.hi * b.hi;
    return quick_two_sum(p, fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi));
}
inline df df_neg(df a) { return {-a.hi, -a.lo}; }
"""

DF64_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    int r = order[t];
    df dr = {d0rh[r], d0rl[r]}, di = {d0ih[r], d0il[r]};
    df ar[2], ai[2];
    for (int b = 0; b < 2; ++b) {
        int q = 2 * r + b;
        df xr = {vrh[q], vrl[q]}, xi = {vih[q], vil[q]};
        ar[b] = df_add(df_mul(dr, xr), df_neg(df_mul(di, xi)));
        ai[b] = df_add(df_mul(dr, xi), df_mul(di, xr));
    }
    int e = start[t];
    int stop = e + degree[t];
    for (; e < stop; ++e) {
        df pr = {frh[e], frl[e]}, pm = {fih[e], fil[e]};
        for (int b = 0; b < 2; ++b) {
            int q = 2 * src[e] + b;
            df yr = {vrh[q], vrl[q]}, yi = {vih[q], vil[q]};
            ar[b] = df_add(ar[b], df_add(df_mul(pr, yr), df_neg(df_mul(pm, yi))));
            ai[b] = df_add(ai[b], df_add(df_mul(pr, yi), df_mul(pm, yr)));
        }
    }
    for (int b = 0; b < 2; ++b) {
        int q = 2 * r + b;
        orh[q] = ar[b].hi;
        orl[q] = ar[b].lo;
        oih[q] = ai[b].hi;
        oil[q] = ai[b].lo;
    }
"""


FIXED_SOURCE = """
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


def fixed(a, scale):
    """``a / scale`` as ``FIXED_BITS``-bit fixed point split into ``int32`` limbs ``(hi, lo)``, ``lo >= 0``."""
    q = np.rint(np.ascontiguousarray(a, np.float64) / scale * 2.0**FIXED_BITS).astype(np.int64)
    return (q >> LOW_BITS).astype(np.int32), (q & ((1 << LOW_BITS) - 1)).astype(np.int32)


def pow2_above(*arrays):
    """The smallest power of two above every ``|a|``, so each scaled value lies in ``(-1, 1)``."""
    peak = max(float(np.max(np.abs(a))) for a in arrays)
    return 2.0 ** (np.floor(np.log2(peak)) + 1)


def df64(a):
    """``a`` as two ``float32`` words, ``hi + lo``: about 48 of float64's 53 bits."""
    a = np.ascontiguousarray(a, np.float64)
    hi = a.astype(np.float32)
    return hi, (a - hi).astype(np.float32)


def row_layout(op, by_degree):
    """``(order, start, degree, src, f)``: both directions of ``op``'s pairs as CSR, rows in ``order``."""
    d0, i, j, d = op
    target, src, f = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([d, np.conj(d)])
    perm = np.argsort(target, kind="stable")
    src, f = src[perm], f[perm]
    degree = np.bincount(target, minlength=len(d0)).astype(np.int32)
    rowptr = (np.cumsum(degree) - degree).astype(np.int32)
    order = (np.argsort(degree, kind="stable") if by_degree else np.arange(len(d0))).astype(
        np.int32
    )
    return order, rowptr[order], degree[order], src.astype(np.int32), f


KERNELS = {}


def split_wrap(out):
    return (np.asarray(out[0]) + 1j * np.asarray(out[1])).T


def thunk(fn, args):
    def run():
        out = fn(*args)
        mx.eval(out)
        return out

    return run


def mlx_ell_arm(ell, vec, f32):
    d0, *buckets = ell
    d0, vec = np.asarray(d0)[:, None], vec.T
    args, kinds = [f32(vec.real), f32(vec.imag), f32(d0.real), f32(d0.imag)], []
    for k in range(0, len(buckets), 3):
        rows, src, fac = (np.asarray(a) for a in buckets[k : k + 3])
        w = src.shape[-1]
        # Size-class padding rows are all-zero: MLX need not pay for them.
        live = np.any(fac != 0, axis=-1)
        rows, src, fac = rows[live], src[live], fac[live]
        args += [mx.array(rows.ravel()), mx.array(src.reshape(-1, w)), f32(fac.real.reshape(-1, w))]
        kinds.append(np.iscomplexobj(fac))
        if kinds[-1]:
            args.append(f32(fac.imag.reshape(-1, w)))
    return thunk(mx.compile(mlx_ell(tuple(kinds))), args), split_wrap


def mlx_row_arm(op, vec, by_degree, f32):
    order, start, degree, src, f = row_layout(op, by_degree)
    d0, n = op[0], len(op[0])
    kernel = KERNELS.setdefault(
        "row",
        mx.fast.metal_kernel(
            name="pairs_rows",
            input_names=["vr", "vi", "d0r", "d0i", "order", "start", "degree", "src", "fr", "fi"],
            output_names=["out_r", "out_i"],
            source=ROW_SOURCE,
        ),
    )
    arrays = [f32(vec.T.real), f32(vec.T.imag), f32(d0.real), f32(d0.imag)]
    arrays += [mx.array(a) for a in (order, start, degree, src)] + [f32(f.real), f32(f.imag)]

    def fn(*inputs):
        return kernel(
            inputs=list(inputs),
            template=[("N", n)],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, 2), (n, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )

    return thunk(fn, arrays), split_wrap


def df64_kernel():
    """The df64 row kernel's forms, strictest first: safe math allows contraction, hence ``contract(off)``."""
    names = ["vrh", "vrl", "vih", "vil", "d0rh", "d0rl", "d0ih", "d0il"]
    names += ["order", "start", "degree", "src", "frh", "frl", "fih", "fil"]
    safe, nofma = "#pragma METAL fp math_mode(safe)\n", "#pragma METAL fp contract(off)\n"
    for pragma in (safe + nofma, safe, ""):
        kernel = mx.fast.metal_kernel(
            name="pairs_rows_df64",
            input_names=names,
            output_names=["orh", "orl", "oih", "oil"],
            source=DF64_SOURCE,
            header=pragma + DF64_HEADER,
        )
        yield pragma.count("pragma"), kernel


def mlx_row64_arm(op, vec, by_degree):
    order, start, degree, src, f = row_layout(op, by_degree)
    d0, n = op[0], len(op[0])
    words = lambda a: [mx.array(w) for w in df64(a)]
    arrays = words(vec.T.real) + words(vec.T.imag) + words(d0.real) + words(d0.imag)
    arrays += [mx.array(a) for a in (order, start, degree, src)] + words(f.real) + words(f.imag)

    def call(kernel):
        return kernel(
            inputs=arrays,
            template=[("N", n)],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, 2)] * 4,
            output_dtypes=[mx.float32] * 4,
        )

    def wrap(out):
        rh, rl, ih, il = (np.asarray(o).astype(np.float64) for o in out)
        return ((rh + rl) + 1j * (ih + il)).T

    if "df64" not in KERNELS:  # MSL compiles at the first call: try each form there
        for safe, kernel in df64_kernel():
            try:
                mx.eval(call(kernel))
            except (RuntimeError, ValueError) as exc:
                print(f"  df64 kernel, {safe} pragmas: FAILED to compile: {exc}", flush=True)
                continue
            print(
                f"  df64 kernel compiled with {safe} of 2 pragmas (safe math, contract off)",
                flush=True,
            )
            KERNELS["df64"] = kernel
            break
        else:
            raise RuntimeError("no df64 kernel form compiled")
    kernel = KERNELS["df64"]
    return thunk(lambda: call(kernel), []), wrap


def mlx_fixed_arm(op, vec):
    """The fixed-point row kernel: the diagonal as each row's first entry, ``vec`` and factors in limbs."""
    d0, i, j, d = op
    n = len(d0)
    rows = np.arange(n, dtype=np.int32)
    target = np.concatenate([i, j, rows])
    src = np.concatenate([j, i, rows])
    f = np.concatenate([d, np.conj(d), d0])
    perm = np.argsort(target, kind="stable")
    src, f = src[perm].astype(np.int32), f[perm]
    degree = np.bincount(target, minlength=n).astype(np.int32)
    start = (np.cumsum(degree) - degree).astype(np.int32)
    sf, sv = pow2_above(f.real, f.imag), pow2_above(vec.real, vec.imag)
    v = vec.T  # (N, 2), as the other row kernels
    limbs = [*fixed(v.real, sv), *fixed(v.imag, sv), *fixed(f.real, sf), *fixed(f.imag, sf)]
    vr_hi, vr_lo, vi_hi, vi_lo, fr_hi, fr_lo, fi_hi, fi_lo = (mx.array(a) for a in limbs)
    arrays = [vr_hi, vr_lo, vi_hi, vi_lo, mx.array(start), mx.array(degree), mx.array(src)]
    arrays += [fr_hi, fr_lo, fi_hi, fi_lo]
    names = ["vr_hi", "vr_lo", "vi_hi", "vi_lo", "start", "degree", "src"]
    names += ["fr_hi", "fr_lo", "fi_hi", "fi_lo"]
    kernel = KERNELS.setdefault(
        "fixed",
        mx.fast.metal_kernel(
            name="pairs_rows_fixed",
            input_names=names,
            output_names=["out_re", "out_im"],
            source=FIXED_SOURCE,
        ),
    )

    def fn():
        return kernel(
            inputs=arrays,
            template=[("N", n)],
            grid=(n, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, 2, 3), (n, 2, 3)],
            output_dtypes=[mx.int64, mx.int64],
        )

    # Limb k of a product of two 2^-52-scaled values weighs 2^(52 - 26k) of 2^-104.
    weights = 2.0 ** -np.array([FIXED_BITS, FIXED_BITS + LOW_BITS, FIXED_BITS + 2 * LOW_BITS])

    def wrap(out):
        re, im = ((np.asarray(o).astype(np.float64) * weights).sum(-1) for o in out)
        return (sf * sv * (re + 1j * im)).T

    return thunk(fn, []), wrap


def mlx_arm(op, ell, vec, arm):
    """``(run, wrap)`` for an MLX arm: the thunk, and its output as a complex ``(2, N)`` array."""
    f32 = lambda a: mx.array(np.ascontiguousarray(a, np.float32))
    if arm in ("mlxk", "mlxkd"):
        return mlx_row_arm(op, vec, arm == "mlxkd", f32)
    if arm in ("mlxk64", "mlxkd64"):
        return mlx_row64_arm(op, vec, arm == "mlxkd64")
    if arm == "mlxkfx":
        return mlx_fixed_arm(op, vec)
    if arm == "mlxell":
        return mlx_ell_arm(ell, vec, f32)
    d0, i, j, d = op
    vec, d0, d = vec.T, d0[:, None], d[:, None]  # (N, 2) and broadcasting columns
    i, j = mx.array(i), mx.array(j)
    if arm == "mlx":
        args = [mx.array(np.ascontiguousarray(a, np.complex64)) for a in (vec, d0)] + [i, j]
        args.append(mx.array(np.ascontiguousarray(d, np.complex64)))
        fn = KERNELS.setdefault(arm, mx.compile(mlx_complex))
        wrap = lambda out: np.asarray(out).T
    else:
        args = [f32(vec.real), f32(vec.imag), f32(d0.real), f32(d0.imag)]
        if arm == "mlxs":
            args += [i, j, f32(d.real), f32(d.imag)]
        else:
            real = d[:, 0].imag == 0
            ii, jj = (np.asarray(a) for a in (i, j))
            args += [mx.array(ii[real]), mx.array(jj[real]), f32(d[real].real)]
            args += [
                mx.array(ii[~real]),
                mx.array(jj[~real]),
                f32(d[~real].real),
                f32(d[~real].imag),
            ]
        fn = KERNELS.setdefault(arm, mx.compile(mlx_split if arm == "mlxs" else mlx_real))
        wrap = split_wrap
    return thunk(fn, args), wrap


def relerr(y, ref):
    return float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))


def measure(pattern, log2):
    ham, states, states_u, op, ell = fixture(pattern, log2)
    d0, i, _, d = op
    size = len(d0)
    real = np.count_nonzero(d.imag == 0)
    print(
        f"\nN=2^{log2} ({size}), n={options.num_qubits}, {pattern}, J={ham.x.shape[0]},"
        f" entries={len(i)} ({len(i) / size:.2f}/state, {real / len(i):.1%} real factors)",
        flush=True,
    )
    live = ~np.asarray(_is_filler(states_u)).astype(bool)
    rng = np.random.default_rng(1)
    vec = (rng.standard_normal((2, size)) + 1j * rng.standard_normal((2, size))) * live
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)

    if ell is not None:
        slots = sum(np.asarray(b).size for b in ell[2::3])
        print(
            f"  ell: {len(ell) // 3} buckets, {slots} slots ({slots / (2 * len(i)):.2f}x both directions)"
        )
    thunks = {}
    for arm in arms:
        try:
            if arm in ("jax64", "jax32"):
                run = jax_arm(op, vec, np.complex128 if arm == "jax64" else np.complex64)
                thunks[arm] = (run, np.asarray)
            elif arm in ("jell64", "jell32"):
                thunks[arm] = (jax_ell_arm(ell, vec, arm == "jell64"), np.asarray)
            else:
                thunks[arm] = mlx_arm(op, ell, vec, arm)
            thunks[arm][0]()  # a build or compile failure drops the arm, not the run
        except (RuntimeError, ValueError, TypeError) as exc:  # MSL compiles only on a device
            thunks.pop(arm, None)
            print(f"  {arm:6s} FAILED: {type(exc).__name__}: {exc}", flush=True)

    ref = np.asarray(jax_arm(op, vec, np.complex128)())
    if log2 <= options.oracle_log2:  # the library kernel against an independent sparse matrix
        h = hproj(ham, states)
        oracle = (h @ vec[:, live].T).T
        print(f"  jax64 vs hproj: {relerr(ref[:, live], oracle):.2e}", flush=True)

    for run, _ in thunks.values():  # compile and warm every arm before timing any
        for _ in range(options.warmup):
            run()
    # Shuffled per round, each sample re-warmed by an untimed call: a GPU arm run straight after a long
    # CPU arm otherwise pays the GPU's clock ramp, 2-4x on an M5 Max (poc/sparse/mlx-pairs.md §6).
    times, order = {arm: [] for arm in thunks}, np.random.default_rng(2)
    for _ in range(options.rounds):
        for arm in order.permutation(list(thunks)):
            run = thunks[arm][0]
            run()
            t0 = time.perf_counter()
            for _ in range(options.inner):
                run()
            times[arm].append((time.perf_counter() - t0) / options.inner)

    base = np.median(times["jax64"]) if "jax64" in times else None
    for arm, (run, wrap) in thunks.items():
        err = relerr(wrap(run()), ref)
        t = np.asarray(times[arm])
        ns = 1e9 / size
        wins = (
            ""
            if base is None or arm == "jax64"
            else f"  vs jax64 {base / np.median(t):5.2f}x"
            f" (paired {int(np.sum(t < np.asarray(times['jax64'])))}/{len(t)})"
        )
        print(
            f"  {arm:6s} min={ns * t.min():7.2f}  median={ns * np.median(t):7.2f} ns/state"
            f"  ({1e3 * np.median(t):8.3f} ms){wins}  err={err:.2e}",
            flush=True,
        )


print(
    f"{platform.machine()} {platform.processor() or ''}, jax {jax.__version__}"
    f" ({jax.default_backend()}, {len(jax.devices())} device)"
    + ("" if not HAS_MLX else f", mlx {mx.__version__} on {mx.default_device()}"),
    flush=True,
)
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        measure(pattern, log2)
