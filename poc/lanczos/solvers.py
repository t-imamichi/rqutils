"""``ground_locg`` against ``solver.py``, ``locg_reuse.py`` and SciPy's ARPACK (``eigsh``) on one operator.

``poc/fulqrum_compare.py`` found Fulqrum's ARPACK solve reaching ``sqd``'s eigenvalue in 61-71 matvecs
against ``sqd``'s ~424. This isolates that from every kernel difference: every arm applies the same
``"bcsr"`` operator, built as ``sqd`` builds it, from the same uniform start vector (Fulqrum's
``v0``). Fixture: ``common.py``.

Arms: ``locg`` (``ground_locg`` as ``sqd`` runs it: ``batch_matvec``, ``rtol`` 4 eps) with the default
``prefilter=(32, 2)`` and without it, and ``eigsh(k=1, which="SA", tol=0)`` at each ``--ncv``
(``ncv=8`` is LOBPCG's 7-vector working set, 20 SciPy's default and what Fulqrum ran), and
``solver.py`` on the device at each ``--jl m:keep``, its default ``verify``, and
``locg_reuse.py`` at each ``--reuse`` (``r1``: one fresh image per iteration, verified;
``-nopf`` without the prefilter; ``r3`` is the rebuild check, whose matvecs must equal ``locg+pf``'s). Reported:

* ``matvecs``: a batched pair as two; ``ground_locg``'s from its iteration count (``3 n + 3`` plus
  the prefilter's 64), the others' counted by the solver or by ``eigsh``'s operator.
* ``resid``: ``||Av - theta v|| / ||v||``, recomputed from the returned pair.
* ``min`` / ``med``: wall time over ``--rounds`` interleaved warm rounds, the arms alternating.
* ``vectors``: the ``O(N)`` buffers each holds -- XLA's ``memory_analysis`` of the jitted solve for
  ``locg``, ``jl`` and ``r`` (temp plus arguments less the operator, per vector's bytes), ARPACK's ``ncv + 4`` from its documented
  workspace (``v``, three work vectors, ``resid``). The second is a formula, not a measurement.

ARPACK runs on the host: each matvec moves the vector to and from the JAX device, which on CPU is a
copy each way, and its own vector work uses the host BLAS. Off a CPU that transfer is not free.

Run: uv run python poc/lanczos/solvers.py [--patterns type1 type2] [--log2-sizes 19 21]
     [--ncv 8 20 40] [--jl 6:2 8:3 12:4]
     [--reuse 3 1 2 1-nopf] [--rounds 5]
"""

import argparse
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from common import add_fixture_args, apply, held_vectors, operator, residual, uniform
from locg_reuse import locg_reuse
from scipy.sparse.linalg import LinearOperator, eigsh
from solver import lanczos_ground

from rqutils.ground_locg import ground_locg

parser = argparse.ArgumentParser()
add_fixture_args(parser, [19, 21])
parser.add_argument("--ncv", type=int, nargs="*", default=[8, 20, 40])
parser.add_argument(
    "--jl", nargs="*", default=["6:2", "8:3", "12:4"], help="m:keep per Lanczos arm"
)
parser.add_argument(
    "--reuse", nargs="*", default=["3", "1", "2", "1-nopf"], help="locg_reuse arms: fresh[-nopf]"
)
parser.add_argument("--rounds", type=int, default=5)
options = parser.parse_args()


def locg(x0, args, hi, prefilter):
    """``ground_locg`` as ``sqd`` runs it; matvecs ``3`` per iteration, the seed steps' 3, the prefilter's."""
    eigval, eigvec, iters, converged = ground_locg(
        apply, x0, args, maxiter=2000, prefilter=prefilter, prefilter_hi=hi, batch_matvec=True
    )
    return (
        eigval,
        eigvec,
        converged,
        3 * iters + 3 + (0 if prefilter is None else prefilter[0] * prefilter[1]),
    )


def lanczos(m, keep):
    def run(x0, args, hi):
        theta, x, count, converged, _ = lanczos_ground(apply, x0, args, m=m, keep=keep)
        return theta, x, converged, count

    return run


def reuse(fresh, prefilter):
    def run(x0, args, hi):
        theta, x, _, converged, count = locg_reuse(
            apply, x0, args, hi, fresh=fresh, prefilter=prefilter
        )
        return theta, x, converged, count

    return run


def device_arm(solve, x0, args, hi):
    """``(call, matvecs, vectors)`` for ``solve(x0, args, hi) -> (theta, x, converged, matvecs)``, jitted."""
    fn = jax.jit(lambda x0, args: solve(x0, args, hi))

    def call(x0):
        theta, x, converged, count = jax.block_until_ready(fn(x0, args))
        assert bool(converged)
        return float(theta), np.asarray(x), int(count)

    return call, held_vectors(fn, x0, args)


class Counted(LinearOperator):
    """``fn`` as a SciPy ``LinearOperator``, counting its applications in ``calls``."""

    def __init__(self, fn, shape, dtype):
        super().__init__(dtype, shape)
        self.fn, self.calls = fn, 0

    def _matvec(self, x):
        self.calls += 1
        return self.fn(x)


def arpack_arm(args, x0, ncv):
    """``eigsh`` on the same operator, its vectors crossing to the host; ``ncv + 4`` vectors by formula."""
    mv = jax.jit(apply)
    size = x0.shape[0]
    lin = Counted(lambda x: np.asarray(mv(jnp.asarray(x.ravel()), *args)), (size, size), x0.dtype)
    v0 = np.asarray(x0)

    def call(_):
        lin.calls = 0
        vals, vecs = eigsh(lin, k=1, which="SA", v0=v0, ncv=ncv, tol=0)
        return float(vals[0]), vecs[:, 0], lin.calls

    return call, ncv + 4


arms = {
    "locg+pf": lambda x0, a, hi: locg(x0, a, hi, (32, 2)),
    "locg": lambda x0, a, hi: locg(x0, a, hi, None),
}
arms |= {f"jl{s}": lanczos(*map(int, s.split(":"))) for s in options.jl}
for spec in options.reuse:
    fresh, _, nopf = spec.partition("-")
    arms[f"r{spec}"] = reuse(int(fresh), None if nopf else (32, 2))
print(
    f"jax {jax.__version__}, n={options.num_qubits}, delta={options.delta}, {jax.devices()[0]}",
    flush=True,
)
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        args, hi = operator(options.num_qubits, options.delta, pattern, log2)
        x0 = uniform(args)
        print(f"\n{pattern}, N=2^{log2}, nnz={args[1].shape[0]}, {x0.dtype}", flush=True)
        calls = {name: device_arm(solve, x0, args, hi) for name, solve in arms.items()}
        calls |= {f"eigsh{ncv}": arpack_arm(args, x0, ncv) for ncv in options.ncv}
        results = {name: call(x0) for name, (call, _) in calls.items()}  # warm-up: compiles
        times = {name: [] for name in calls}
        for _ in range(options.rounds):
            for name, (call, _) in calls.items():
                t0 = time.perf_counter()
                call(x0)
                times[name].append(time.perf_counter() - t0)
        ref = results["locg+pf"][0]
        base = statistics.median(times["locg+pf"])
        for name, (eigval, eigvec, count) in results.items():
            t = times[name]
            print(
                f"  {name:8s} E={eigval:.12f}  d={eigval - ref:+.1e}"
                f"  resid={residual(args, eigval, eigvec)[0]:.1e}  matvecs={count:4d}"
                f"  min={min(t):7.3f} med={statistics.median(t):7.3f} s"
                f"  vs locg+pf {base / statistics.median(t):5.2f}x  vectors={calls[name][1]:5.1f}",
                flush=True,
            )
