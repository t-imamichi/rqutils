"""Float32 honesty of ``poc/jax_lanczos.py`` and ``poc/locg_reuse.py``: does ``converged`` hold?

``ground_locg`` tests a residual recomputed from a fresh ``Ax`` every iteration; the Lanczos tests
``|beta y_{m-1}|``, read from its recurrence -- the shape that, for reused ``Ax``, reported a residual 59x
below the true one in float32 (``NOTES.md``, "Reusing ``Ax``"), as do ``poc/locg_reuse.py``'s carried
images (``r1``/``r2``: one or two fresh images per iteration, ``+v`` verified). Every arm solves ``sqd``'s
``"bcsr"`` operator (``poc/lanczos_vs_locg.py``'s) with data and vector cast to complex64, from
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

Run: uv run python poc/lanczos_f32.py [--patterns type1 type2] [--log2-sizes 16 19] [--starts 4]
     [--jl 6:2 8:3 12:4] [--rtol-eps 4 1 0.5]
"""

import argparse
import os
import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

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
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[16, 19])
parser.add_argument("--starts", type=int, default=4)
parser.add_argument("--rtol-eps", type=float, nargs="+", default=[4.0, 1.0, 0.5])
parser.add_argument(
    "--jl", nargs="+", default=["6:2", "8:3", "12:4"], help="m:keep per Lanczos arm"
)
options = parser.parse_args()
n = options.num_qubits
apply = jax.jit(sm._apply_bcsr)
EPS = float(np.finfo(np.float32).eps)


def operator(pattern, log2):
    """``(args, hi)``: ``sqd``'s ``"bcsr"`` operator and its prefilter bound."""
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.BCSR, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    pairs = sm._group_pairs(ham, states_u)
    args = tuple(sm._bcsr_operator(ham, states_u, pairs, jax.sharding.get_mesh()))
    return jax.block_until_ready(args), float(np.abs(np.asarray(ham.c)).sum())


def narrow(a):
    """``a`` in single precision, integer index arrays untouched."""
    if jnp.issubdtype(a.dtype, jnp.complexfloating):
        return a.astype(jnp.complex64)
    return a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a


def starts(size, dtype):
    """The uniform start vector, then ``--starts - 1`` random complex ones."""
    yield (jnp.ones(size) / np.sqrt(size)).astype(dtype)  # a numpy-scalar divide widens it
    rng = np.random.default_rng(1)
    for _ in range(options.starts - 1):
        v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        yield jnp.asarray(v / np.linalg.norm(v), dtype)


def locg(x0, args, hi, rtol=None):
    solve = jax.jit(
        lambda x0, args: ground_locg(
            apply, x0, args, maxiter=2000, rtol=rtol, prefilter=(32, 2), prefilter_hi=hi,
            batch_matvec=True,
        )
    )  # fmt: skip
    eigval, eigvec, iters, converged = solve(x0, args)
    return float(eigval), eigvec, bool(converged), 3 * int(iters) + 3 + 64, float("nan")


def lanczos(m, keep, verify):
    def run(x0, args, _, rtol):
        solve = jax.jit(
            lambda x0, args: lanczos_ground(
                apply, x0, args, m=m, keep=keep, rtol=rtol, verify=verify
            )
        )
        theta, x, count, converged, estimate = solve(x0, args)
        return float(theta), x, bool(converged), int(count), float(estimate)

    return run


def reuse(fresh, verify):
    def run(x0, args, hi, rtol):
        solve = jax.jit(
            lambda x0, args: locg_reuse(apply, x0, args, hi, fresh=fresh, verify=verify, rtol=rtol)
        )
        theta, x, _, converged, count = solve(x0, args)
        return float(theta), x, bool(converged), int(count), float("nan")

    return run


def residual(args, theta, x):
    """``(||Ax - theta x|| / ||x||, ||Ax|| / ||x||)`` in ``x``'s and ``args``' precision."""
    ax = apply(x, *args)
    norm = jnp.linalg.norm(x)
    return float(jnp.linalg.norm(ax - theta * x) / norm), float(jnp.linalg.norm(ax) / norm)


arms = (
    {"locg+pf": locg}
    | {f"r{f}{t}": reuse(f, v) for f in (1, 2) for t, v in (("", False), ("+v", True))}
    | {
        f"jl{s}{tag}": lanczos(*map(int, s.split(":")), verify)
        for s in options.jl
        for tag, verify in (("", False), ("+v", True))
    }
)
print(f"jax {jax.__version__}, n={n}, delta={options.delta}, f32 eps={EPS:.2e}, {jax.devices()[0]}")
worst = {(name, r): 0.0 for name in arms for r in options.rtol_eps}
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        args64, hi = operator(pattern, log2)
        args32 = tuple(narrow(a) for a in args64)
        size = args64[3].shape[0] - 1
        ref = locg(jnp.ones(size, args64[1].dtype) / np.sqrt(size), args64, hi)[0]
        print(f"\n{pattern}, N=2^{log2}, E64={ref:.12f}", flush=True)
        for k, x0 in enumerate(starts(size, args32[1].dtype)):
            for mult, (name, arm) in ((r, a) for r in options.rtol_eps for a in arms.items()):
                theta, x, converged, count, est = arm(x0, args32, hi, mult * EPS)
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
