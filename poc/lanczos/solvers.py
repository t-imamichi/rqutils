"""``ground_locg`` against ``solver.py``, ``locg_reuse.py`` and SciPy's ARPACK (``eigsh``) on one operator.

``poc/fulqrum_compare.py`` found Fulqrum's ARPACK solve reaching ``sqd``'s eigenvalue in 61-71 matvecs
against ``sqd``'s ~424. This isolates that from every kernel difference: every arm applies the same
``"bcsr"`` operator, built as ``sqd`` builds it, from the same uniform start vector (Fulqrum's
``v0``). Fixture: ``common.py``.

Arms, each ``common.py``'s:

* ``locg+pf`` / ``locg``: ``ground_locg`` as ``sqd`` runs it (``batch_matvec``, ``rtol`` 4 eps), with
  the default ``prefilter=(32, 2)`` and without it.
* ``jlM:K``: ``solver.py`` on the device at each ``--jl``, its default ``verify``.
* ``rF``: ``locg_reuse.py`` at each ``--reuse``, ``F`` fresh images per iteration, verified; ``-nopf``
  without the prefilter. ``r3`` is the rebuild check: its matvecs must equal ``locg+pf``'s.
* ``eigshK``: ``eigsh(k=1, which="SA", tol=0)`` at each ``--ncv`` (8 is LOBPCG's 7-vector working set,
  20 SciPy's default and what Fulqrum ran).

Reported:

* ``matvecs``: a batched pair as two; ``ground_locg``'s from its iteration count (``3 n + 3`` plus
  the prefilter's 64), the others' counted by the solver or by ``eigsh``'s operator.
* ``resid``: ``||Av - theta v|| / ||v||``, recomputed from the returned pair.
* ``min`` / ``med``: wall time over ``--rounds`` interleaved warm rounds, the arms alternating.
* ``vectors``: the ``O(N)`` buffers each holds. For the device arms, XLA's ``memory_analysis`` of the
  jitted solve (``common.held_vectors``); for ARPACK, ``ncv + 4`` from its documented workspace -- a
  formula, not a measurement.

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
from common import (
    add_fixture_args,
    apply_jit,
    held_vectors,
    lanczos,
    locg,
    operator,
    residual,
    reuse,
    uniform,
)  # fmt: skip
from scipy.sparse.linalg import LinearOperator, eigsh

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


def device_arm(solve, x0, args, hi):
    """``(call, vectors)``: ``solve`` (a ``common.py`` arm) jitted; ``call(x0) -> (theta, x, matvecs)``."""
    fn = jax.jit(lambda x0, args: solve(x0, args, hi)[:4])

    def call(x0):
        theta, x, count, converged = jax.block_until_ready(fn(x0, args))
        assert bool(converged)
        return float(theta), x, int(count)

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
    size = x0.shape[0]
    lin = Counted(
        lambda x: np.asarray(apply_jit(jnp.asarray(x.ravel()), *args)), (size, size), x0.dtype
    )
    v0 = np.asarray(x0)

    def call(_):
        lin.calls = 0
        vals, vecs = eigsh(lin, k=1, which="SA", v0=v0, ncv=ncv, tol=0)
        return float(vals[0]), vecs[:, 0], lin.calls

    return call, ncv + 4


arms = {
    "locg+pf": locg,
    "locg": lambda x0, a, hi: locg(x0, a, hi, prefilter=None),
}
arms |= {f"jl{s}": lanczos(*map(int, s.split(":"))) for s in options.jl}
for spec in options.reuse:
    fresh, _, nopf = spec.partition("-")
    arms[f"r{spec}"] = reuse(int(fresh), prefilter=None if nopf else (32, 2))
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
