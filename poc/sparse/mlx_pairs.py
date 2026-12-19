"""The ``"pairs"`` matvec in MLX on an Apple GPU, timed against JAX's on the CPU.

Matvec only, no solver: the gate before porting anything (``poc/sparse/mlx-pairs.md``). Every arm applies
the entries the library's own build stores (``rqutils.sqd._sparse._sparse_operator``, padding dropped) to
one ``(2, N)`` batch, as ``run_sqd``'s batched pair does. Fixture: spinchain's open-XXZ ``xxz`` with
Hamming-shell subspaces, as ``poc/sparse/gpu.py``.

Arms (``--arms``):

* ``jax64``  -- the shipped ``_apply_pairs``, ``complex128``, on the CPU: the baseline and the reference;
* ``jax32``  -- the same at ``complex64``, so a precision win is not credited to MLX;
* ``mlx``    -- ``out.at[:, i].add(...)`` twice on ``complex64``, through ``mx.compile``;
* ``mlxs``   -- ``mlx`` on split ``float32`` real/imaginary parts, in case complex scatter is slow;
* ``mlxr``   -- ``mlxs`` with real-factor entries apart, a real multiply each (``P2R`` in ``pairs.md``).

MLX arms run on ``--mlx-device`` (``gpu`` by default, unchunked: one scatter over every entry). Arms are
interleaved per round, and each reports min/median ns/state and its max error relative to ``jax64``;
``jax64`` itself is checked against ``hproj`` up to ``--oracle-log2``.

MLX is not a dependency and needs a Metal device. Without one the MLX arms are skipped with a warning.

Run: uv run --with mlx python poc/sparse/mlx_pairs.py [--patterns type1 type2] [--log2-sizes 17 21]
     [--arms jax64 jax32 mlx mlxs mlxr] [--rounds 25] [--mlx-device gpu]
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

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _sqd_inputs
from rqutils.sqd._sparse import _apply_pairs, _sparse_operator
from rqutils.sqd._states import _is_filler

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 21])
parser.add_argument(
    "--arms",
    nargs="+",
    default=["jax64", "jax32", "mlx", "mlxs", "mlxr"],
    choices=["jax64", "jax32", "mlx", "mlxs", "mlxr"],
)
parser.add_argument("--rounds", type=int, default=25, help="interleaved timed rounds per arm")
parser.add_argument("--warmup", type=int, default=3)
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
    """``(ham, states_u, count, (d0, i, j, d))``: the library's ``"pairs"`` operator, padding dropped."""
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    d0, i, j, d = (np.asarray(a).ravel() for a in _sparse_operator(ham, states_u))
    keep = d != 0
    return ham, states, states_u, (d0, i[keep], j[keep], d[keep])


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


KERNELS = {}


def mlx_arm(op, vec, arm):
    """``(run, wrap)`` for an MLX arm: the thunk, and its output as a complex ``(2, N)`` array."""
    d0, i, j, d = op
    vec, d0, d = vec.T, d0[:, None], d[:, None]  # (N, 2) and broadcasting columns
    f32 = lambda a: mx.array(np.ascontiguousarray(a, np.float32))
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
        wrap = lambda out: (np.asarray(out[0]) + 1j * np.asarray(out[1])).T

    def run():
        out = fn(*args)
        mx.eval(out)
        return out

    return run, wrap


def relerr(y, ref):
    return float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))


def measure(pattern, log2):
    ham, states, states_u, op = fixture(pattern, log2)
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

    thunks = {}
    for arm in arms:
        if arm.startswith("jax"):
            run = jax_arm(op, vec, np.complex128 if arm == "jax64" else np.complex64)
            thunks[arm] = (run, np.asarray)
        else:
            thunks[arm] = mlx_arm(op, vec, arm)

    ref = np.asarray(jax_arm(op, vec, np.complex128)())
    if log2 <= options.oracle_log2:  # the library kernel against an independent sparse matrix
        h = hproj(ham, states)
        oracle = (h @ vec[:, live].T).T
        print(f"  jax64 vs hproj: {relerr(ref[:, live], oracle):.2e}", flush=True)

    for run, _ in thunks.values():  # compile and warm every arm before timing any
        for _ in range(options.warmup):
            run()
    times = {arm: [] for arm in thunks}
    for _ in range(options.rounds):
        for arm, (run, _) in thunks.items():
            t0 = time.perf_counter()
            run()
            times[arm].append(time.perf_counter() - t0)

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
