"""Whole ``sqd`` solves with the operator by row (``rows.py``), against the library's ``"pairs"``, interleaved.

The solver is the library's own ``_solve`` -- ``ground_locg`` with every guard, the default prefilter, float64
vectors, all in JAX on the CPU -- and only the matvec changes. Every arm runs ``sqd``'s own independent residual
check (``_sparse_residual``, which reads none of the operator, then ``_checked_eigval``), so a wrong eigenpair
raises. ``poc/sparse/cpu-kernels.md`` and ``poc/sparse/apple-gpu.md``.

Arms (``--arms``), one solve each per repeat, alternating:

* ``pairs`` -- ``sqd``'s sparse branch replayed with a sync between stages;
* ``bcsr``  -- the layout as a ``jax.experimental.sparse.BCSR`` matrix: native JAX, jaxlib's CSR kernel;
* ``cpu``   -- the layout as a native float64 CPU ``jax.ffi`` call on a thread pool (``cpu_pairs.py``);
* ``lean``  -- ``cpu`` storing a source and an X group per entry, its factor recomputed from the state bits;
* ``coded`` -- ``lean`` with each entry's group replaced by a 1 B index into the distinct factors;
* ``metal`` -- the layout as a Metal kernel in a ``jax.ffi`` call on XLA's own buffers (``metal_pairs.py``),
  float64 emulated in integers; needs a Metal device.

Before timing, each arm but ``pairs`` is checked on the fixture against a scipy matvec, in ulps of each row's
``sum |term|``, over real and complex vectors of widths 1-3, and a width-2 call on columns ``2^30`` apart against
each column alone, bit for bit. The check times the arm's matvec against ``_apply_pairs`` at widths 1 and 2 and
reports the operator's bytes per state. Each solve reports the eigenvalue against ``pairs``' and, up to
``--oracle-log2``, against ``hproj`` + ``eigsh``; the iteration count; and median ``build`` / ``solve`` /
``check`` seconds. The FFI arms split ``solve`` into the handler's own time and ``rest``.

Run: uv run python poc/sparse/rows_solve.py [--arms pairs bcsr cpu lean coded] [--log2-sizes 17 21]
"""

import argparse
import functools
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import rows
import scipy.sparse
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _checked_eigval, _sqd_inputs
from rqutils.sqd._sparse import (
    _apply_pairs,
    _group_pairs,
    _run_sparse,
    _sparse_operator,
    _sparse_residual,
)

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 21])
ARMS = ["pairs", "bcsr", "cpu", "lean", "coded", "metal"]
parser.add_argument("--arms", nargs="+", default=ARMS[:5], choices=ARMS)
parser.add_argument(
    "--repeats", type=int, default=3, help="timed solves per arm, after one warm-up"
)
parser.add_argument(
    "--oracle-log2", type=int, default=14, help="largest size checked against hproj"
)
parser.add_argument("--cpu-threads", type=int, default=0, help="the CPU arms' threads; 0 uses all")
parser.add_argument(
    "--cpu-prefetch", type=int, default=0, help="lean/coded: prefetch x this many entries ahead"
)
options = parser.parse_args()

LEAN = {"lean", "coded"}
#: The FFI arms' modules, imported only when selected: the import builds the handler.
FFI = {
    arm: __import__("metal_pairs" if arm == "metal" else "cpu_pairs")
    for arm in options.arms
    if arm in {"cpu", "metal"} | LEAN
}
TOLS, ITERATIONS = rows.TOLS, rows.ITERATIONS
rows.count_iterations()


@functools.cache
def apply_for(arm):
    """``_solve``'s ``apply`` for ``arm``, its operator after ``d0`` in ``args``."""
    if arm == "bcsr":
        return rows.solve_bcsr
    if arm in LEAN:
        return FFI[arm].apply_lean  # (vec, d0, states)
    return lambda vec, d0: FFI[arm].apply(vec)  # the handler holds the operator


def fixture(pattern, log2):
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    return ham, hamming_shells(n, 1 << log2, np.random.default_rng(0))


def build(arm, ham, states_u, pairs):
    """``(args after states_u, the loaded handler or None)``: what the solve takes, built from ``pairs``."""
    if arm == "pairs":
        return jax.block_until_ready(_sparse_operator(ham, states_u, pairs)), None
    if arm in LEAN:
        operator = FFI[arm].LeanOperator(
            ham, states_u, pairs, options.cpu_threads, arm == "coded", options.cpu_prefetch
        )
        return (jnp.asarray(rows.diagonal(ham, states_u)), states_u), operator
    layout = rows.layout(ham, states_u, pairs)
    if arm == "bcsr":
        return jax.block_until_ready((jnp.asarray(layout[0]), *rows.bcsr_arrays(layout))), None
    handler = (
        FFI[arm].Operator(layout, options.cpu_threads)
        if arm == "cpu"
        else FFI[arm].Operator(layout)
    )
    return (jnp.asarray(layout[0]),), handler


def best_ms(fn, *args, trials=7):
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)


def ulps(got, ref, scale):
    """The largest ``|got - ref|`` in ulps of ``scale``, each row's ``sum |term|``."""
    return float(np.max(np.abs(got - ref) / np.spacing(np.maximum(scale, 1e-300))))


def check(ham, states, arm):
    """``arm``'s matvec on this fixture against scipy and against itself across widths, and its time."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    pairs = _group_pairs(ham, states_u)
    _, indptr, src, f = rows.layout(ham, states_u, pairs)
    n = len(indptr) - 1
    a = scipy.sparse.csr_array((f, src, indptr), shape=(n, n))
    absa = abs(a)
    library = _sparse_operator(ham, states_u, pairs)
    args, handler = build(arm, ham, states_u, pairs)
    apply = jax.jit(apply_for(arm))

    def matvec(v):  # the operator as arguments, never closed over
        return apply(v, *args)

    rng = np.random.default_rng(5)
    worst, same_width = 0.0, True
    for width in (1, 2, 3):
        vc = rng.standard_normal((width, n)) + 1j * rng.standard_normal((width, n))
        for v in (vc, vc.real):
            y = np.asarray(matvec(jnp.asarray(v)))
            ref, scale = (a @ v.T).T, (absa @ np.abs(v).T).T
            worst = max(worst, ulps(y.real, ref.real, scale))
            if np.iscomplexobj(y):  # an FFI arm on a real vector returns the real part only
                worst = max(worst, ulps(y.imag, ref.imag, scale))
        uneven = vc[:2] * np.array([[1.0], [2.0**-30]])  # each column must round on its own
        alone = np.stack([np.asarray(matvec(jnp.asarray(c[None])))[0] for c in uneven])
        same_width &= np.array_equal(
            np.asarray(matvec(jnp.asarray(uneven))).view(np.uint64), alone.view(np.uint64)
        )
    times = []
    for width in (1, 2):
        shape = (width, n) if width > 1 else (n,)
        v = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        times.append((best_ms(jax.jit(_apply_pairs), v, *library), best_ms(matvec, v)))
    if handler is not None:  # the handler's copy; LEAN arms read the solve's d0 besides
        held = getattr(handler, "bytes", sum(x.nbytes for x in getattr(handler, "arrays", [])))
    else:
        held = sum(np.asarray(x).nbytes for x in args[1:])
    pairs_bytes = sum(np.asarray(x).nbytes for x in library[1:])
    codes = getattr(handler, "codes", 0)
    print(
        f"  {arm} matvec, best ms: "
        + ", ".join(
            f"width {w} pairs {p:.2f} / {arm} {t:.2f} ({p / t:.2f}x)"
            for w, (p, t) in zip((1, 2), times, strict=True)
        )
        + f"; worst {worst:.2f} ulp against scipy, widths 1-3, real and complex;"
        f" width-2 columns 2^30 apart {'each bit-identical to width 1' if same_width else 'DIFFER'};"
        f" operator {held / n:.1f} B/state against pairs' {pairs_bytes / n:.1f}, beside the solve's"
        f" 16 B/state d0" + (f"; {codes} distinct factors" if codes else ""),
        flush=True,
    )


def staged(ham, states, arm):
    """``(eigval, iterations, {stage: seconds})`` for one solve, synced per stage."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    t0 = time.perf_counter()
    states_u = jax.block_until_ready(uniquify_states(states_p, size))
    pairs = _group_pairs(ham, states_u)  # one search for the build and the check, as sqd
    args, handler = build(arm, ham, states_u, pairs)
    t1 = time.perf_counter()
    if arm == "pairs":
        result = _run_sparse(ham, states_u, args, size, True, **TOLS)
    else:
        result = rows.runner(apply_for(arm))(ham, states_u, *args, **TOLS)
    result = jax.block_until_ready(result)
    t2 = time.perf_counter()
    jax.effects_barrier()  # the iteration count's callback is asynchronous
    residual, ax_norm = _sparse_residual(ham, states_u, result.eigval, result.eigvec, pairs)
    result = result._replace(residual=residual, ax_norm=ax_norm)
    try:
        eigval = _checked_eigval(result, ham, **{k: TOLS[k] for k in ("maxiter", "atol", "rtol")})
    except RuntimeError as exc:  # unconverged or a failed residual check: the arm's result
        eigval = f"{type(exc).__name__}: {str(exc).split('.')[0]}"
    stages = {"build": t1 - t0, "solve": t2 - t1, "check": time.perf_counter() - t2}
    if handler is not None:
        stages["handler"] = handler.stats()["handler"]
    return eigval, ITERATIONS[-1], stages


def measure(pattern, log2):
    ham, states = fixture(pattern, log2)
    print(f"\nN=2^{log2} ({len(states)}), n={options.num_qubits}, {pattern}, J={ham.x.shape[0]}")
    oracle = None
    if log2 <= options.oracle_log2:
        oracle = float(eigsh(hproj(ham, states), k=1, which="SA", return_eigenvectors=False)[0])
        print(f"  oracle (hproj + eigsh) {oracle:.12f}", flush=True)
    arms = list(options.arms)
    for arm in options.arms:
        if arm != "pairs":
            try:
                check(ham, states, arm)
            except RuntimeError as exc:  # metal without a Metal device
                print(f"  {arm} skipped: {exc}", flush=True)
                arms.remove(arm)
    runs = {arm: [] for arm in arms}
    for arm in arms:  # warm-up: compile
        staged(ham, states, arm)
    for _ in range(options.repeats):
        for arm in arms:
            runs[arm].append(staged(ham, states, arm))
    first = runs.get("pairs", [[None]])[0][0]
    ref = first if isinstance(first, float) else None
    base = (
        {k: np.median([r[2][k] for r in runs["pairs"]]) for k in ("build", "solve", "check")}
        if "pairs" in runs
        else None
    )
    for arm, rs in runs.items():
        eigval, iters = rs[0][0], sorted({r[1] for r in rs})
        med = {k: float(np.median([r[2][k] for r in rs])) for k in rs[0][2]}
        if not isinstance(eigval, float):
            print(f"  {arm:6s} FAILED after {iters} iterations: {eigval}", flush=True)
            continue
        line = f"  {arm:6s} E={eigval:.12f}"
        if ref is not None and arm != "pairs":
            line += f"  d_pairs={eigval - ref:+.2e}"
        if oracle is not None:
            line += f"  d_oracle={eigval - oracle:+.2e}"
        line += f"  iters={iters[0] if len(iters) == 1 else iters}"
        line += "".join(f"  {k}={med[k]:.3f}s" for k in ("build", "solve", "check"))
        if base is not None and arm != "pairs":
            total = sum(med[k] for k in base)
            line += f"  vs pairs: solve {base['solve'] / med['solve']:.2f}x, end to end {sum(base.values()) / total:.2f}x"
        if "handler" in med:
            line += f"  (solve = handler {med['handler']:.3f}s + rest {med['solve'] - med['handler']:.3f}s)"
        print(line, flush=True)


for pattern in options.patterns:
    for log2 in options.log2_sizes:
        measure(pattern, log2)
