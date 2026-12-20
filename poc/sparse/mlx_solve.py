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
  uncopied (``DeviceMatvec(reuse=True)``). Device arms also split ``kernel`` by launch width;
* ``ffi``     -- ``device``'s kernel as a ``jax.ffi`` call on XLA's own buffers (``metal_pairs.py``), no
  ``pure_callback``. Its solve splits into the handler's ``wrap`` (the cache lookups), ``submit`` (submit to
  complete) and ``other``, and its width lines give the GPU's own time. Needs no mlx;
* ``cpu``     -- the same row layout as a native float64 CPU ``jax.ffi`` call on a thread pool
  (``cpu_pairs.py``, ``--cpu-threads``): no GPU, no emulation. Its width lines time the whole handler call;
* ``lean``    -- ``cpu`` storing a source and an X group per entry, its factor recomputed from the state bits,
  and reading the diagonal and the states from the solve (``cpu_pairs.LeanOperator``). Built without
  ``_sparse_operator``: the search, the zero filter and the layout;
* ``coded``   -- ``lean`` with each entry's group replaced by a 1 B index into the distinct factors, so its
  matvec reads no states (``LeanOperator(codes=True)``). ``--cpu-prefetch`` applies to both;
* ``bcsr``    -- the row layout as a ``jax.experimental.sparse.BCSR`` matrix: native JAX, no FFI, jaxlib's
  CSR kernel on the CPU.

Before timing, each FFI arm is checked on the fixture's operator against a scipy matvec, in ulps of each row's
``sum |term|``, for real and complex vectors of widths 1-3; its real variant against its complex one's real
part, a width-2 call on columns ``2^30`` apart against each column alone, and, when mlx is present,
``DeviceMatvec`` (``ffi`` only), all bit for bit. The check also times the arm's matvec against the
library's ``_apply_pairs``, jitted, at widths 1 and 2 on vectors of the solve's dtype, and reports each
operator's bytes per state.

Both build the same operator (``_sparse_operator``) and run the same check (``_sparse_residual``, the
host recomputation ``sqd`` runs, which reads none of the operator, then ``_checked_eigval``), so an arm
that converged to a wrong eigenpair raises. Each reports the eigenvalue against ``pairs``' and, up to
``--oracle-log2``, against ``hproj`` + ``eigsh``; LOBPCG's iteration count; and median seconds for
``build`` / ``solve`` / ``check``. ``fixed``'s solve splits into the callback's ``encode`` (float64 to limbs
and upload), ``kernel`` and ``decode`` (download and limbs to complex128), and ``rest``: the solver's
own work plus the callback's dispatch.

Run: uv run --with mlx python poc/sparse/mlx_solve.py [--patterns type1 type2] [--log2-sizes 17 21]
     [--repeats 3] [--arms pairs fixed aligned device reuse ffi] [--oracle-log2 14]
     [--cpu-threads 0] (``ffi`` and ``cpu`` need no mlx: uv run python poc/sparse/mlx_solve.py --arms pairs cpu)
"""

import argparse
import importlib
import logging
import os
import sys
import time
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.sparse
from jax.experimental import sparse as jsparse
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.sqd._solve as solve_mod
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _checked_eigval, _sqd_inputs
from rqutils.sqd._diagonal import get_diagonal
from rqutils.sqd._solve import _solve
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
ARMS = ["pairs", "fixed", "aligned", "device", "reuse", "ffi", "cpu", "lean", "coded", "bcsr"]
parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
parser.add_argument(
    "--repeats", type=int, default=3, help="timed solves per arm, after one warm-up"
)
parser.add_argument(
    "--oracle-log2", type=int, default=14, help="largest size checked against hproj"
)
parser.add_argument(
    "--cpu-threads", type=int, default=0, help="the cpu arm's threads; 0 uses every hardware thread"
)
parser.add_argument(
    "--cpu-prefetch",
    type=int,
    default=0,
    help="lean/coded: prefetch x this many entries ahead; 0 off",
)
options = parser.parse_args()

LEAN = {"lean", "coded"}
MLX_ARMS = set(options.arms) - {"pairs", "ffi", "cpu", "bcsr"} - LEAN
mlx_fixed = importlib.import_module("mlx_fixed")  # poc/sparse/, the script's directory
if mlx_fixed.mx is not None:
    mlx_fixed.mx.set_default_device(mlx_fixed.mx.gpu)
elif MLX_ARMS:
    raise SystemExit(f"arms {sorted(MLX_ARMS)} need mlx: uv run --with mlx python ...")
#: The FFI arms' modules, each with ``Operator``, ``apply`` and ``STATS``; imported only when selected.
FFI = {
    arm: importlib.import_module(name)
    for arm, name in (
        ("ffi", "metal_pairs"),
        ("cpu", "cpu_pairs"),
        ("lean", "cpu_pairs"),
        ("coded", "cpu_pairs"),
    )
    if arm in options.arms
}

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


def apply_for(arm):
    """``_solve``'s ``apply`` for an FFI arm, the handler's operator last loaded; ``lean``/``coded`` also take
    the states, riding in ``args`` beside ``d0``."""
    module = FFI[arm]
    if arm in LEAN:
        return module.apply_lean
    return lambda vec, d0: module.apply(vec)


def make_run(apply, with_states=False):
    """``_run_sparse`` single-device, jitted, with ``apply`` as the operator."""

    @jax.jit(static_argnames=["maxiter", "prefilter"])
    def run(hamiltonian, states_u, d0, *more, maxiter, atol, rtol, prefilter):
        return _solve(
            hamiltonian,
            states_u,
            apply,
            (d0, states_u) if with_states else (d0, *more),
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

    return run


def apply_bcsr(vec, d0, data, indices, indptr):
    """``_solve``'s ``apply`` for the ``bcsr`` arm: the row layout's arrays ride in ``args``."""
    del d0
    n = indptr.shape[0] - 1
    mat = jsparse.BCSR((data, indices, indptr), shape=(n, n))
    return (mat @ vec.T).T  # BCSR multiplies (N,) or (N, k)


def bcsr_arrays(op):
    """``(data, indices, indptr)`` of ``mlx_fixed.row_layout``, entries and diagonal, for ``BCSR``."""
    start, degree, src, f = mlx_fixed.row_layout(*op)
    indptr = np.append(start, start[-1] + degree[-1]).astype(np.int32)
    return jnp.asarray(f), jnp.asarray(src), jnp.asarray(indptr)


RUN = {"callback": make_run(apply_callback), "bcsr": make_run(apply_bcsr)}
RUN.update({arm: make_run(apply_for(arm), with_states=arm in LEAN) for arm in FFI})


def fixture(pattern, log2):
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    return ham, hamming_shells(n, 1 << log2, np.random.default_rng(0))


def entries(operator):
    """``(d0, i, j, d)`` on the host, flat, without the library's padding (equal endpoints, zero factor)."""
    d0, i, j, d = (np.asarray(a).ravel() for a in operator)
    keep = d != 0
    return d0, i[keep], j[keep], d[keep]


def ulps(got, ref, scale):
    """The largest ``|got - ref|`` in ulps of ``scale``, each row's ``sum |term|``."""
    return float(np.max(np.abs(got - ref) / (np.spacing(np.maximum(scale, 1e-300)))))


def load(arm, op, ham=None, states_u=None, pairs=None):
    """The FFI arm's operator, loaded into its handler; ``lean`` builds from ``pairs`` instead of ``op``."""
    if arm in LEAN:
        return FFI[arm].LeanOperator(
            ham,
            states_u,
            pairs,
            threads=options.cpu_threads,
            codes=arm == "coded",
            prefetch=options.cpu_prefetch,
        )
    if arm == "cpu":
        return FFI[arm].Operator(op, threads=options.cpu_threads)
    return FFI[arm].Operator(op)


def diagonal(ham, states_u):
    """``d0`` as ``_sparse_operator`` builds it, for the ``lean`` arm, which builds no entry arrays."""
    if int(ham.identity_first):
        return get_diagonal(jnp.asarray(ham.z)[0], jnp.asarray(ham.c)[0], states_u)
    return jnp.zeros(states_u.shape[0], jnp.asarray(ham.c).dtype)


def best_ms(fn, *args, trials=7):
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)


def check_inputs(ham, states):
    """What every FFI arm's check shares, built once per fixture: the operator, its scipy twin, and
    ``_apply_pairs``' best ms at widths 1 and 2 on vectors of the solve's dtype."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    pairs = _group_pairs(ham, states_u)
    library = _sparse_operator(ham, states_u, pairs)
    op = entries(library)
    d0, i, j, d = op
    n = len(d0)
    a = scipy.sparse.coo_array(
        (
            np.concatenate([d, np.conj(d), d0]),
            (np.concatenate([i, j, np.arange(n)]), np.concatenate([j, i, np.arange(n)])),
        ),
        shape=(n, n),
    ).tocsr()
    complex_op = np.iscomplexobj(d) or np.iscomplexobj(d0)  # a real vector runs the real variant
    rng = np.random.default_rng(7)
    vecs = []
    for width in (1, 2):
        shape = (width, n) if width > 1 else (n,)
        v = rng.standard_normal(shape)
        vecs.append(jnp.asarray(v + 1j * rng.standard_normal(shape) if complex_op else v))
    pairs_mv = jax.jit(_apply_pairs)
    base = [best_ms(pairs_mv, v, *library) for v in vecs]
    return {
        "ham": ham,
        "states_u": states_u,
        "pairs": pairs,
        "library": library,
        "op": op,
        "a": a,
        "absa": abs(a),
        "vecs": vecs,
        "base": base,
    }


def ffi_check(inputs, arm):
    """An FFI arm's matvec on this fixture's operator against scipy, its own variants and ``DeviceMatvec``."""
    ham, states_u, pairs, library, op = (
        inputs[k] for k in ("ham", "states_u", "pairs", "library", "op")
    )
    a, absa = inputs["a"], inputs["absa"]
    d0, _, _, d = op
    n = len(d0)
    loaded = load(arm, op, ham, states_u, pairs)
    device = mlx_fixed.DeviceMatvec(op) if arm == "ffi" and mlx_fixed.mx is not None else None
    rng = np.random.default_rng(5)
    real_factors = not np.any(d.imag) and not np.any(d0.imag)  # else no complex twin to compare
    worst, same_real, same_width, same_device = 0.0, True, True, device is not None
    if arm in LEAN:
        lean_mv, d0j = jax.jit(FFI[arm].apply_lean), library[0]

        def matvec(v):  # the arrays as arguments, never closed over by the jitted function
            return lean_mv(v, d0j, states_u)
    else:
        matvec = jax.jit(FFI[arm].apply)
    for width in (1, 2, 3):
        vc = rng.standard_normal((width, n)) + 1j * rng.standard_normal((width, n))
        yc = np.asarray(matvec(jnp.asarray(vc)))
        yr = np.asarray(matvec(jnp.asarray(vc.real)))
        scale = (absa @ np.abs(vc).T).T
        worst = max(
            worst, ulps(yc.real, (a @ vc.T).T.real, scale), ulps(yc.imag, (a @ vc.T).T.imag, scale)
        )
        worst = max(worst, ulps(yr, (a @ vc.real.T).T.real, (absa @ np.abs(vc.real).T).T))
        if real_factors:
            ycr = np.asarray(matvec(jnp.asarray(vc.real.astype(np.complex128))))
            same_real &= np.array_equal(
                yr.view(np.uint64), np.ascontiguousarray(ycr.real).view(np.uint64)
            )
        uneven = vc[:2] * np.array(
            [[1.0], [2.0**-30]]
        )  # columns 2^30 apart: each must round on its own
        for part in (uneven, uneven.real):
            alone = np.stack([np.asarray(matvec(jnp.asarray(c[None])))[0] for c in part])
            same_width &= np.array_equal(
                np.asarray(matvec(jnp.asarray(part))).view(np.uint64), alone.view(np.uint64)
            )
        if device is not None:
            same_device &= np.array_equal(
                yc.view(np.uint64), np.asarray(device(vc)).view(np.uint64)
            )
    stats = loaded.stats()
    times = [
        (base, best_ms(matvec, v)) for base, v in zip(inputs["base"], inputs["vecs"], strict=True)
    ]
    extra = (
        f"wraps widened to whole pages {stats['rounded']:.0f}, copied {stats['copied']:.0f}"
        if arm == "ffi"
        else f"{stats['threads']:.0f} threads"
    )
    if getattr(loaded, "codes", 0):
        extra += f"; {loaded.codes} distinct factors"
    lib_bytes = sum(np.asarray(a).nbytes for a in library[1:]) / n
    extra += (
        f"; operator {getattr(loaded, 'bytes', float('nan')) / n:.1f} B/state against pairs'"
        f" {lib_bytes:.1f} (both read a diagonal of {np.asarray(library[0]).itemsize} B/state)"
    )
    print(
        f"  {arm} matvec, best ms: width 1 pairs {times[0][0]:.2f} / {arm} {times[0][1]:.2f}"
        f" ({times[0][0] / times[0][1]:.2f}x), width 2 pairs {times[1][0]:.2f} / {arm} {times[1][1]:.2f}"
        f" ({times[1][0] / times[1][1]:.2f}x)",
        flush=True,
    )
    print(
        f"  {arm} check: worst {worst:.2f} ulp of the row's sum |term| against scipy over widths 1-3;"
        f" real variant {'not compared (complex factors)' if not real_factors else 'bit-identical to the complex one' if same_real else 'DIFFERS from the complex one'};"
        f" width-2 columns 2^30 apart {'each bit-identical to width 1' if same_width else 'DIFFER from width 1'};"
        f" DeviceMatvec {'not run' if device is None else 'bit-identical' if same_device else 'DIFFERS'};"
        f" {extra}",
        flush=True,
    )


def staged(ham, states, arm):
    """``(eigval, iterations, {stage: seconds})`` for one solve, synced per stage."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    t0 = time.perf_counter()
    states_u = jax.block_until_ready(uniquify_states(states_p, size))
    pairs = _group_pairs(ham, states_u)  # one search for the build and the check, as sqd
    HOST.clear()  # the last solve's operator, before this one is built
    if arm in LEAN:  # no entry arrays: the diagonal, then the handler's own layout
        operator = (jax.block_until_ready(diagonal(ham, states_u)),)
        HOST[:] = [load(arm, None, ham, states_u, pairs)]
    elif arm == "pairs":
        operator = jax.block_until_ready(_sparse_operator(ham, states_u, pairs))
    elif arm == "bcsr":
        op = entries(jax.block_until_ready(_sparse_operator(ham, states_u, pairs)))
        operator = jax.block_until_ready((jnp.asarray(op[0]), *bcsr_arrays(op)))
    elif arm in FFI:
        op = entries(jax.block_until_ready(_sparse_operator(ham, states_u, pairs)))
        HOST[:] = [load(arm, op)]
        operator = (jnp.asarray(op[0]),)
    else:
        op = entries(jax.block_until_ready(_sparse_operator(ham, states_u, pairs)))
        kind = {"fixed": "FixedMatvec", "aligned": "AlignedMatvec"}.get(arm, "DeviceMatvec")
        kwargs = {"reuse": True} if arm == "reuse" else {}
        HOST[:] = [getattr(mlx_fixed, kind)(op, **kwargs)]
        operator = (jnp.asarray(op[0]),)
    t1 = time.perf_counter()
    if arm == "bcsr":
        result = RUN[arm](ham, states_u, *operator, **TOLS)
    elif arm != "pairs":
        result = RUN[arm if arm in FFI else "callback"](ham, states_u, operator[0], **TOLS)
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
    stages: dict[str, Any] = {"build": t1 - t0, "solve": t2 - t1, "check": t3 - t2}
    if HOST:
        seconds = HOST[0].seconds
        stages |= seconds
        stages["rest"] = stages["solve"] - sum(seconds.values())
        stages["columns"] = HOST[0].columns
        stages["parts"] = list(seconds)
        if arm == "ffi":
            s = HOST[0].stats()
            stages |= {k: s[k] for k in FFI["ffi"].STATS[11:]}  # the cache's counts onwards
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
    if FFI:
        inputs = check_inputs(ham, states)
        for arm in FFI:
            ffi_check(inputs, arm)
        del inputs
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
        parts = rs[0][2].get("parts", [])
        med = {k: float(np.median([r[2][k] for r in rs])) for k in rs[0][2] if k != "parts"}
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
        if "columns" in med:
            per = med["columns"] / max(iters)
            print(
                "        solve = "
                + " + ".join(f"{k} {med[k]:.3f}s" for k in [*parts, "rest"])
                + f"; {med['columns']:.0f} columns applied, {per:.2f} per iteration",
                flush=True,
            )
            if arm == "ffi":
                print(
                    f"        cache: input hit {med['hits_in']:.0f} / miss {med['misses_in']:.0f}, output hit"
                    f" {med['hits_out']:.0f} / miss {med['misses_out']:.0f} (new {med['out_new']:.0f}, other object"
                    f" {med['out_other_object']:.0f}, offset {med['out_other_offset']:.0f}, size"
                    f" {med['out_other_size']:.0f}, unknown {med['out_unknown']:.0f}); {med['in_addresses']:.0f} input"
                    f" / {med['out_addresses']:.0f} output addresses; widened to whole pages {med['rounded']:.0f},"
                    f" copied {med['copied']:.0f}",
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
