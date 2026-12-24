"""Float32 honesty of ``solver.py`` and ``locg_reuse.py``: does ``converged`` hold?

``ground_locg`` tests a residual recomputed from a fresh ``Ax`` every iteration; the Lanczos tests
``|beta y_{m-1}|``, read from its recurrence -- the shape that, for reused ``Ax``, reported a residual 59x
below the true one in float32 (``NOTES.md``, "Reusing ``Ax``"), as do ``locg_reuse.py``'s carried
images (``r1``/``r2``: one or two fresh images per iteration, ``+v`` verified). Every arm solves ``sqd``'s
``"bcsr"`` operator (``common.py``) with data and vector cast to complex64, from
``--starts`` start vectors (the uniform one, then random ones). Reported, per arm and case:

* ``conv``: the solver's flag; ``mv``: matvecs (``ground_locg``'s from its iteration count, with the
  seed steps and the prefilter's 64).
* ``est``: the residual the Lanczos tested -- its Ritz estimate, or with ``+v`` (``verify=True``) the
  recomputed one once the estimate nominates (``ground_locg`` returns none).
* ``r32`` / ``r64``: ``||Ax - theta x|| / ||x||`` recomputed with the complex64 and the complex128
  operator, from the returned pair.
* ``tol``: the bound ``converged`` claims, ``rtol (|theta| + ||Ax||)``, ``rtol`` each ``--rtol-eps``
  multiple of float32's eps (4, ``sqd``'s default, then towards the floor).
* ``honesty``: ``r32 / tol`` (``ground_locg``'s own arithmetic); above 1 the flag is false.
* ``dE``: ``|theta - E64| / |E64|`` against the float64 ``ground_locg`` eigenvalue.

Run: uv run python poc/lanczos/honesty.py [--patterns type1 type2] [--log2-sizes 16 19] [--starts 4]
     [--jl 6:2 8:3 12:4] [--rtol-eps 4 1 0.5]
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from common import add_fixture_args, apply, operator, residual, uniform
from locg_reuse import locg_reuse
from solver import lanczos_ground

from rqutils.ground_locg import ground_locg

parser = argparse.ArgumentParser()
add_fixture_args(parser, [16, 19])
parser.add_argument("--starts", type=int, default=4)
parser.add_argument("--rtol-eps", type=float, nargs="+", default=[4.0, 1.0, 0.5])
parser.add_argument(
    "--jl", nargs="+", default=["6:2", "8:3", "12:4"], help="m:keep per Lanczos arm"
)
options = parser.parse_args()
EPS = float(np.finfo(np.float32).eps)


def narrow(a):
    """``a`` in single precision, integer index arrays untouched."""
    if jnp.issubdtype(a.dtype, jnp.complexfloating):
        return a.astype(jnp.complex64)
    return a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a


def starts(args):
    """The uniform start vector, then ``--starts - 1`` random complex ones."""
    yield uniform(args)
    rng = np.random.default_rng(1)
    for _ in range(options.starts - 1):
        size = args[3].shape[0] - 1
        v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        yield jnp.asarray(v / np.linalg.norm(v), args[1].dtype)


def locg(x0, args, hi, rtol):
    eigval, eigvec, iters, converged = ground_locg(
        apply,
        x0,
        args,
        maxiter=2000,
        rtol=rtol,
        prefilter=(32, 2),
        prefilter_hi=hi,
        batch_matvec=True,
    )
    return eigval, eigvec, converged, 3 * iters + 3 + 64, jnp.nan


def lanczos(m, keep, verify):
    def run(x0, args, hi, rtol):
        theta, x, count, converged, estimate = lanczos_ground(
            apply, x0, args, m=m, keep=keep, rtol=rtol, verify=verify
        )
        return theta, x, converged, count, estimate

    return run


def reuse(fresh, verify):
    def run(x0, args, hi, rtol):
        theta, x, _, converged, count = locg_reuse(
            apply, x0, args, hi, fresh=fresh, verify=verify, rtol=rtol
        )
        return theta, x, converged, count, jnp.nan

    return run


arms = (
    {"locg+pf": locg}
    | {f"r{f}{t}": reuse(f, v) for f in (1, 2) for t, v in (("", False), ("+v", True))}
    | {
        f"jl{s}{tag}": lanczos(*map(int, s.split(":")), verify)
        for s in options.jl
        for tag, verify in (("", False), ("+v", True))
    }
)
print(
    f"jax {jax.__version__}, n={options.num_qubits}, delta={options.delta}, f32 eps={EPS:.2e}, {jax.devices()[0]}"
)
worst = {(name, r): 0.0 for name in arms for r in options.rtol_eps}
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        args64, hi = operator(options.num_qubits, options.delta, pattern, log2)
        args32 = tuple(narrow(a) for a in args64)
        ref = float(jax.jit(lambda x0, a, hi=hi: locg(x0, a, hi, None))(uniform(args64), args64)[0])
        print(f"\n{pattern}, N=2^{log2}, E64={ref:.12f}", flush=True)
        for k, x0 in enumerate(starts(args32)):
            for mult, (name, arm) in ((r, a) for r in options.rtol_eps for a in arms.items()):
                out = jax.jit(lambda x0, a, arm=arm, hi=hi, rtol=mult * EPS: arm(x0, a, hi, rtol))(
                    x0, args32
                )
                theta, x, converged, count, est = (
                    float(out[0]),
                    out[1],
                    bool(out[2]),
                    int(out[3]),
                    float(out[4]),
                )
                r32, ax32 = residual(args32, theta, x)
                r64, _ = residual(args64, theta, x.astype(args64[1].dtype))
                tol = mult * EPS * (abs(theta) + ax32)
                if converged:
                    worst[name, mult] = max(worst[name, mult], r32 / tol)
                print(
                    f"  start {k}  rtol {mult:3.1f}eps  {name:8s} conv={converged!s:5s} mv={count:5d}  est={est:.1e}"
                    f"  r32={r32:.1e}  r64={r64:.1e}  tol={tol:.1e}  honesty={r32 / tol:5.2f}"
                    f"  r32/est={r32 / est:6.1f}  dE={abs(theta - ref) / abs(ref):.1e}",
                    flush=True,
                )
print("\nworst honesty (r32 / tol) of a converged=True result:")
for (name, mult), v in worst.items():
    print(f"  rtol {mult:3.1f} eps  {name:8s} {v:6.2f}")
