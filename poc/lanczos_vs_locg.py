"""``ground_locg`` against SciPy's ARPACK Lanczos (``eigsh``) on one operator: the solver alone.

``poc/fulqrum_compare.py`` found Fulqrum's ARPACK solve reaching ``sqd``'s eigenvalue in 61-71 matvecs
against ``sqd``'s ~424. This isolates that from every kernel difference: every arm applies the same
``"bcsr"`` operator, built as ``sqd`` builds it, from the same uniform start vector (Fulqrum's
``v0``). Fixture as ``poc/sparse/gpu_bcsr.py``: n=60 open XXZ, Hamming shells, ``--patterns``.

Arms: ``locg`` (``ground_locg`` as ``sqd`` runs it: ``batch_matvec``, ``rtol`` 4 eps) with the default
``prefilter=(32, 2)`` and without it, and ``eigsh(k=1, which="SA", tol=0)`` at each ``--ncv``
(``ncv=8`` is LOBPCG's 7-vector working set, 20 SciPy's default and what Fulqrum ran), and
``poc/jax_lanczos.py`` on the device at each ``--jl m:keep``, its default ``verify``, and
``poc/locg_reuse.py`` at each ``--reuse`` (``r1``: one fresh image per iteration, verified;
``-nopf`` without the prefilter). Reported:

* ``matvecs``: applications counted in one extra run per arm, a batched pair as two.
* ``resid``: ``||Av - theta v|| / ||v||``, recomputed from the returned pair.
* ``min`` / ``med``: wall time over ``--rounds`` interleaved warm rounds, the arms alternating.
* ``vectors``: the ``O(N)`` buffers each holds -- XLA's ``memory_analysis`` of the jitted solve for
  ``locg``, ``jl`` and ``r`` (temp plus arguments less the operator, per vector's bytes), ARPACK's ``ncv + 4`` from its documented
  workspace (``v``, three work vectors, ``resid``). The second is a formula, not a measurement.

ARPACK runs on the host: each matvec moves the vector to and from the JAX device, which on CPU is a
copy each way, and its own vector work uses the host BLAS. Off a CPU that transfer is not free.

Run: uv run python poc/lanczos_vs_locg.py [--patterns type1 type2] [--log2-sizes 19 21]
     [--ncv 8 20 40] [--jl 6:2 8:3 12:4]
     [--reuse 1 2 1-nopf] [--rounds 5]
"""

import argparse
import os
import statistics
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # poc/, for its fixtures
from eigenpair_check_scale import hamming_shells, patterns, xxz
from jax_lanczos import lanczos_ground
from locg_reuse import locg_reuse

import rqutils.sqd._sparse as sm
from rqutils.ground_locg import ground_locg
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, uniquify_states
from rqutils.sqd._core import _sqd_inputs

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[19, 21])
parser.add_argument("--ncv", type=int, nargs="+", default=[8, 20, 40])
parser.add_argument(
    "--jl", nargs="+", default=["6:2", "8:3", "12:4"], help="m:keep per JAX Lanczos arm"
)
parser.add_argument(
    "--reuse", nargs="+", default=["1", "2", "1-nopf"], help="poc/locg_reuse.py arms: fresh[-nopf]"
)
parser.add_argument("--rounds", type=int, default=5)
options = parser.parse_args()
n = options.num_qubits


def operator(pattern, log2):
    """``(apply, args, size, hi)``: ``sqd``'s ``"bcsr"`` operator and its prefilter bound."""
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.BCSR, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    pairs = sm._group_pairs(ham, states_u)
    args = tuple(sm._bcsr_operator(ham, states_u, pairs, jax.sharding.get_mesh()))
    return sm._apply_bcsr, jax.block_until_ready(args), size, float(np.abs(np.asarray(ham.c)).sum())


def locg_arm(apply, args, hi, prefilter):
    """``(solve, counted)``: jitted ``ground_locg`` as ``sqd`` calls it, and a matvec-counting twin."""

    def run(x0, args, mat):
        return ground_locg(
            mat, x0, args, maxiter=2000, prefilter=prefilter, prefilter_hi=hi, batch_matvec=True
        )

    count = []

    def counted(vec, *a):
        jax.debug.callback(lambda k=vec.shape[0] if vec.ndim == 2 else 1: count.append(k))
        return apply(vec, *a)

    solve = jax.jit(lambda x0, args: run(x0, args, apply))
    twin = jax.jit(lambda x0, args: run(x0, args, counted))

    def matvecs(x0):
        count.clear()
        jax.block_until_ready(twin(x0, args))
        jax.effects_barrier()
        return sum(count)

    def call(x0):
        eigval, eigvec, _, converged = jax.block_until_ready(solve(x0, args))
        assert bool(converged)
        return float(eigval), np.asarray(eigvec)

    stats = solve.lower(jnp.zeros_like(x0_of(args)), args).compile().memory_analysis()
    held = stats.temp_size_in_bytes + stats.argument_size_in_bytes  # ty: ignore[missing-union-attribute]
    held -= sum(a.nbytes for a in args)  # the operator, which ARPACK's count excludes too
    return call, matvecs, held


def x0_of(args):
    size = args[3].shape[0] - 1  # indptr: (d0, data, indices, indptr)
    dtype = args[1].dtype
    return jnp.ones(size, dtype) / np.sqrt(size)


class Counted(LinearOperator):
    """``fn`` as a SciPy ``LinearOperator``, counting its applications in ``calls``."""

    def __init__(self, fn, shape, dtype):
        super().__init__(dtype, shape)
        self.fn, self.calls = fn, 0

    def _matvec(self, x):
        self.calls += 1
        return self.fn(x)


def arpack_arm(apply, args, ncv):
    """``(call, matvecs)``: ``eigsh`` on the same operator, its vectors crossing to the host."""
    mv = jax.jit(apply)
    size, dtype = args[3].shape[0] - 1, args[1].dtype
    lin = Counted(lambda x: np.asarray(mv(jnp.asarray(x.ravel()), *args)), (size, size), dtype)
    v0 = np.ones(size, dtype) / np.sqrt(size)

    def call(_):
        vals, vecs = eigsh(lin, k=1, which="SA", v0=v0, ncv=ncv, tol=0)
        return float(vals[0]), vecs[:, 0]

    def matvecs(_):
        lin.calls = 0
        call(None)
        return lin.calls

    return call, matvecs


def jl_arm(apply, args, m, keep):
    """``(call, matvecs, held bytes)``: ``poc/jax_lanczos.py`` on the device, ``m`` vectors, ``keep`` kept."""
    solve = jax.jit(lambda x0, args: lanczos_ground(apply, x0, args, m=m, keep=keep))

    def call(x0):
        theta, x, _, converged, _ = jax.block_until_ready(solve(x0, args))
        assert bool(converged)
        return float(theta), np.asarray(x)

    def matvecs(x0):
        return int(solve(x0, args)[2])

    stats = solve.lower(x0_of(args), args).compile().memory_analysis()
    held = stats.temp_size_in_bytes + stats.argument_size_in_bytes  # ty: ignore[missing-union-attribute]
    return call, matvecs, held - sum(a.nbytes for a in args)


def reuse_arm(apply, args, hi, fresh, prefilter):
    """``(call, matvecs, held bytes)``: ``poc/locg_reuse.py``, verified, ``fresh`` images per iteration."""
    solve = jax.jit(
        lambda x0, args: locg_reuse(apply, x0, args, hi, fresh=fresh, prefilter=prefilter)
    )

    def call(x0):
        theta, x, _, converged, _ = jax.block_until_ready(solve(x0, args))
        assert bool(converged)
        return float(theta), np.asarray(x)

    def matvecs(x0):
        return int(solve(x0, args)[4])

    stats = solve.lower(x0_of(args), args).compile().memory_analysis()
    held = stats.temp_size_in_bytes + stats.argument_size_in_bytes  # ty: ignore[missing-union-attribute]
    return call, matvecs, held - sum(a.nbytes for a in args)


def residual(apply, args, eigval, eigvec):
    av = np.asarray(jax.jit(apply)(jnp.asarray(eigvec), *args))
    return float(np.linalg.norm(av - eigval * eigvec) / np.linalg.norm(eigvec))


print(f"jax {jax.__version__}, n={n}, delta={options.delta}, {jax.devices()[0]}", flush=True)
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        apply, args, size, hi = operator(pattern, log2)
        x0 = x0_of(args)
        vec_bytes = size * x0.dtype.itemsize
        print(f"\n{pattern}, N=2^{log2}, nnz={args[1].shape[0]}, {x0.dtype}", flush=True)
        arms, held = {}, {}
        for name, pf in (("locg+pf", (32, 2)), ("locg", None)):
            call, matvecs, b = locg_arm(apply, args, hi, pf)
            arms[name], held[name] = (call, matvecs), b / vec_bytes
        for spec in options.jl:
            m, keep = map(int, spec.split(":"))
            call, matvecs, b = jl_arm(apply, args, m, keep)
            arms[f"jl{m}:{keep}"], held[f"jl{m}:{keep}"] = (call, matvecs), b / vec_bytes
        for spec in options.reuse:
            fresh, _, nopf = spec.partition("-")
            call, matvecs, b = reuse_arm(apply, args, hi, int(fresh), None if nopf else (32, 2))
            arms[f"r{spec}"], held[f"r{spec}"] = (call, matvecs), b / vec_bytes
        for ncv in options.ncv:
            arms[f"eigsh{ncv}"], held[f"eigsh{ncv}"] = arpack_arm(apply, args, ncv), ncv + 4
        results = {name: call(x0) for name, (call, _) in arms.items()}  # warm-up: compiles
        counts = {name: matvecs(x0) for name, (_, matvecs) in arms.items()}
        times = {name: [] for name in arms}
        for _ in range(options.rounds):
            for name, (call, _) in arms.items():
                t0 = time.perf_counter()
                call(x0)
                times[name].append(time.perf_counter() - t0)
        ref = results["locg+pf"][0]
        base = statistics.median(times["locg+pf"])
        for name, (eigval, eigvec) in results.items():
            t = times[name]
            print(
                f"  {name:8s} E={eigval:.12f}  d={eigval - ref:+.1e}"
                f"  resid={residual(apply, args, eigval, eigvec):.1e}  matvecs={counts[name]:4d}"
                f"  min={min(t):7.3f} med={statistics.median(t):7.3f} s"
                f"  vs locg+pf {base / statistics.median(t):5.2f}x  vectors={held[name]:5.1f}",
                flush=True,
            )
