"""Whole ``sqd`` solves with the fixed-point Metal matvec, against the library's ``"pairs"`` on the CPU.

The gate after ``poc/sparse/mlx_pairs.py``'s matvec-only one (``poc/sparse/mlx-pairs.md`` §8). A hybrid,
deliberately: the solver is the library's own ``_solve`` -- ``ground_locg`` with every guard, the default
prefilter, float64 vectors, all in JAX on the CPU -- and only the matvec moves, through
``jax.pure_callback`` to ``poc/sparse/mlx_fixed.py``'s kernel. So the answer is whether the matvec win
survives the solver's vector work and the per-matvec host conversions, which are timed apart.

Arms (``--arms``), one solve each per repeat, alternating:

* ``pairs`` -- ``sqd``'s sparse branch replayed with a sync between stages, as ``poc/sparse/gpu.py``;
* ``fixed``   -- the same branch with ``_apply_pairs`` replaced by the callback to the global-scale kernel;
* ``aligned`` -- the same with the exponent-aligned kernel (``mlx_fixed.AlignedMatvec``);
* ``device``  -- ``aligned`` converting f64 on the device (``mlx_fixed.DeviceMatvec``): ``encode`` is then the
  upload of the raw words and ``decode`` a byte view of the download;
* ``reuse``   -- ``device`` uploading into a persistent buffer per width, a lone launch's output returned
  uncopied (``DeviceMatvec(reuse=True)``). Device arms also split ``kernel`` by launch width.

Both build the same operator (``_sparse_operator``) and run the same check (``_sparse_residual``, the
host recomputation ``sqd`` runs, which reads none of the operator, then ``_checked_eigval``), so an arm
that converged to a wrong eigenpair raises. Each reports the eigenvalue against ``pairs``' and, up to
``--oracle-log2``, against ``hproj`` + ``eigsh``; LOBPCG's iteration count; and median seconds for
``build`` / ``solve`` / ``check``. ``fixed``'s solve splits into the callback's ``encode`` (float64 to limbs
and upload), ``kernel`` and ``decode`` (download and limbs to complex128), and ``rest``: the solver's
own work plus the callback's dispatch.

Run: uv run --with mlx python poc/sparse/mlx_solve.py [--patterns type1 type2] [--log2-sizes 17 21]
     [--repeats 3] [--arms pairs fixed aligned device reuse] [--oracle-log2 14]
"""

import argparse
import importlib
import logging
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.sqd._solve as solve_mod
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _checked_eigval, _sqd_inputs
from rqutils.sqd._solve import _solve
from rqutils.sqd._sparse import _group_pairs, _run_sparse, _sparse_operator, _sparse_residual

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 21])
ARMS = ["pairs", "fixed", "aligned", "device", "reuse"]
parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
parser.add_argument(
    "--repeats", type=int, default=3, help="timed solves per arm, after one warm-up"
)
parser.add_argument(
    "--oracle-log2", type=int, default=14, help="largest size checked against hproj"
)
options = parser.parse_args()

if set(options.arms) - {"pairs"}:
    mlx_fixed = importlib.import_module("mlx_fixed")  # poc/sparse/, the script's directory
    mlx_fixed.mx.set_default_device(mlx_fixed.mx.gpu)

#: ``sqd``'s defaults, which both arms use and ``_checked_eigval`` checks against.
TOLS = {"maxiter": 1000, "atol": 0.0, "rtol": None, "prefilter": (32, 2)}
ITERATIONS = []
_ground_locg = solve_mod.ground_locg


def counted_ground_locg(*args, **kwargs):
    """``ground_locg``, recording each solve's iteration count on the host."""
    out = _ground_locg(*args, **kwargs)
    jax.debug.callback(lambda niter: ITERATIONS.append(int(niter)), out[2])
    return out


solve_mod.ground_locg = counted_ground_locg  # ty: ignore[invalid-assignment]
#: The operator the callback applies; set per fixture, read at call time, so one trace serves all.
HOST = []


def host_apply(vec):
    return HOST[0](vec)


def apply_callback(vec, d0):
    """``_solve``'s ``apply``: the matvec on the GPU, every other solver step left in JAX."""
    del d0  # rides in args only so diag0 can read it
    return jax.pure_callback(host_apply, jax.ShapeDtypeStruct(vec.shape, vec.dtype), vec)


@jax.jit(static_argnames=["maxiter", "prefilter"])
def run_fixed(hamiltonian, states_u, d0, maxiter, atol, rtol, prefilter):
    """``_run_sparse`` single-device, with :func:`apply_callback` as the operator."""
    return _solve(
        hamiltonian,
        states_u,
        apply_callback,
        (d0,),
        lambda: d0,
        None,
        None,
        return_eigvec=True,
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
        prefilter=prefilter,
        log_level=logging.INFO,
        check_residual=False,
    )


def fixture(pattern, log2):
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    return ham, hamming_shells(n, 1 << log2, np.random.default_rng(0))


def staged(ham, states, arm):
    """``(eigval, iterations, {stage: seconds})`` for one solve, synced per stage."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    t0 = time.perf_counter()
    states_u = jax.block_until_ready(uniquify_states(states_p, size))
    pairs = _group_pairs(ham, states_u)  # one search for the build and the check, as sqd
    operator = jax.block_until_ready(_sparse_operator(ham, states_u, pairs))
    if arm != "pairs":
        d0, i, j, d = (np.asarray(a).ravel() for a in operator)
        keep = d != 0  # the library's padding: equal endpoints, zero factor
        kind = {"fixed": "FixedMatvec", "aligned": "AlignedMatvec"}.get(arm, "DeviceMatvec")
        kwargs = {"reuse": True} if arm == "reuse" else {}
        HOST[:] = [getattr(mlx_fixed, kind)((d0, i[keep], j[keep], d[keep]), **kwargs)]
        operator = (jnp.asarray(d0),)
    t1 = time.perf_counter()
    if arm != "pairs":
        result = run_fixed(ham, states_u, operator[0], **TOLS)
    else:
        result = _run_sparse(ham, states_u, operator, size, True, **TOLS)
    result = jax.block_until_ready(result)
    t2 = time.perf_counter()
    jax.effects_barrier()  # the iteration count's callback is asynchronous
    residual, ax_norm = _sparse_residual(ham, states_u, result.eigval, result.eigvec, pairs)
    result = result._replace(residual=residual, ax_norm=ax_norm)
    try:
        eigval = _checked_eigval(result, ham, **{k: TOLS[k] for k in ("maxiter", "atol", "rtol")})
    except (
        RuntimeError
    ) as exc:  # unconverged or a failed residual check: the arm's result, not a crash
        eigval = f"{type(exc).__name__}: {str(exc).split('.')[0]}"
    t3 = time.perf_counter()
    stages = {"build": t1 - t0, "solve": t2 - t1, "check": t3 - t2}
    if arm != "pairs":
        stages |= HOST[0].seconds
        stages["rest"] = stages["solve"] - sum(HOST[0].seconds.values())
        stages["columns"] = HOST[0].columns
        for width, (calls, seconds) in getattr(HOST[0], "widths", {}).items():
            stages[f"calls{width}"], stages[f"kernel{width}"] = calls, seconds
    return eigval, ITERATIONS[-1], stages


def measure(pattern, log2):
    ham, states = fixture(pattern, log2)
    print(f"\nN=2^{log2} ({len(states)}), n={options.num_qubits}, {pattern}, J={ham.x.shape[0]}")
    oracle = None
    if log2 <= options.oracle_log2:
        oracle = float(eigsh(hproj(ham, states), k=1, which="SA", return_eigenvectors=False)[0])
        print(f"  oracle (hproj + eigsh) {oracle:.12f}", flush=True)
    runs = {arm: [] for arm in options.arms}
    for arm in options.arms:  # warm-up: compile, and the first Metal kernel build
        staged(ham, states, arm)
    for _ in range(options.repeats):
        for arm in options.arms:
            runs[arm].append(staged(ham, states, arm))
    ref = (
        runs["pairs"][0][0] if "pairs" in runs and isinstance(runs["pairs"][0][0], float) else None
    )
    base = np.median([r[2]["solve"] for r in runs["pairs"]]) if "pairs" in runs else None
    for arm, rs in runs.items():
        eigval, iters = rs[0][0], sorted({r[1] for r in rs})
        med = {k: float(np.median([r[2][k] for r in rs])) for k in rs[0][2]}
        if not isinstance(eigval, float):
            print(f"  {arm:7s} FAILED after {iters} iterations: {eigval}", flush=True)
            continue
        line = f"  {arm:7s} E={eigval:.12f}"
        if ref is not None and arm != "pairs":
            line += f"  d_pairs={eigval - ref:+.2e}"
        if oracle is not None:
            line += f"  d_oracle={eigval - oracle:+.2e}"
        line += f"  iters={iters[0] if len(iters) == 1 else iters}"
        line += "".join(f"  {k}={med[k]:.3f}s" for k in ("build", "solve", "check"))
        if base is not None and arm != "pairs":
            line += f"  solve vs pairs {base / med['solve']:.2f}x"
        print(line, flush=True)
        if arm != "pairs":
            per = med["columns"] / max(iters)
            print(
                "        solve = "
                + " + ".join(f"{k} {med[k]:.3f}s" for k in ("encode", "kernel", "decode", "rest"))
                + f"; {med['columns']:.0f} columns applied, {per:.2f} per iteration",
                flush=True,
            )
            for width in (1, 2):
                if med.get(f"calls{width}"):
                    calls, sec = med[f"calls{width}"], med[f"kernel{width}"]
                    print(
                        f"        width {width}: {calls:.0f} launches, {sec:.3f}s, {1e3 * sec / calls:.3f} ms each",
                        flush=True,
                    )


for pattern in options.patterns:
    for log2 in options.log2_sizes:
        measure(pattern, log2)
