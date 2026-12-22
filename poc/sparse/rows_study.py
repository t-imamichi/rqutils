"""The ``BCSR`` operator's costs, study by study, each arm in a fresh process: ``poc/sparse/cpu-kernels.md`` §4–§8.

Studies (``--study``):

* ``memory`` -- one solve per arm (``pairs``, ``tables``, ``bcsr``, ``coded``): build and solve seconds (warm,
  median of ``--repeats``), XLA's ``memory_analysis()`` of the compiled solve, the operator's bytes, and the
  process's peak RSS. ``tables`` builds inside ``run_sqd``'s jitted solve, so its build is in its solve.
* ``build`` -- the ``bcsr`` layout's build, ``rows.layout`` with group-by-group placement against a device sort,
  stage by stage, beside the library's ``_sparse_operator`` stage by stage; the two layouts' rows are checked
  to hold the same entries.
* ``matvec`` -- ``BCSR``'s matvec as it is, with the diagonal kept outside the matrix, split into row blocks,
  and split by rows over ``--devices`` virtual CPU devices (with and without its all-gather); best ms.
* ``mesh`` -- ``sqd(matvec=Matvec.PAIRS)`` end to end on ``--devices`` virtual CPU devices, median of 3.

Run: uv run python poc/sparse/rows_study.py --study memory [--log2-sizes 21] [--patterns type1 type2]
"""

import argparse
import contextlib
import os
import resource
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--study", choices=["memory", "build", "matvec", "mesh"], required=True)
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[21])
parser.add_argument("--arms", nargs="+", default=["pairs", "tables", "bcsr", "coded"])
parser.add_argument(
    "--devices",
    type=int,
    nargs="+",
    help="virtual CPU devices; default 1 4 8 16 (matvec), 1 6 12 (mesh)",
)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument(
    "--child", nargs=3, metavar=("PATTERN", "LOG2", "ARM_OR_DEVICES"), help=argparse.SUPPRESS
)
options = parser.parse_args()

if options.devices is None:
    options.devices = [1, 4, 8, 16] if options.study == "matvec" else [1, 6, 12]
if options.child is None:  # the parent: one fresh process per measurement
    for pattern in options.patterns:
        for log2 in options.log2_sizes:
            each = {"memory": options.arms, "build": [0]}.get(options.study, options.devices)
            for item in each:
                cmd = [
                    sys.executable,
                    __file__,
                    *sys.argv[1:],
                    "--child",
                    pattern,
                    str(log2),
                    str(item),
                ]
                cmd[2:2] = ["--devices", *map(str, options.devices)]
                subprocess.run(cmd, check=True)
    sys.exit()

PATTERN, LOG2, ITEM = options.child[0], int(options.child[1]), options.child[2]
if options.study in ("matvec", "mesh") and int(ITEM) > 1:
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={ITEM}"

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import rows
from jax.experimental import sparse as jsparse
from jax.sharding import AxisType, NamedSharding
from jax.sharding import PartitionSpec as P

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
import itertools

from eigenpair_check_scale import hamming_shells, patterns, xxz

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, sqd, uniquify_states
from rqutils.sqd._core import _sqd_inputs
from rqutils.sqd._solve import run_sqd
from rqutils.sqd._sparse import (
    _CHUNK,
    _drop_zeros,
    _entry_factors,
    _group_pairs,
    _nonzero_pairs,
    _padded,
    _pairs_sorted_on_device,
    _run_sparse,
    _sparse_operator,
)

MIB = 2**20
n_qubits = options.num_qubits
HAM = PauliSumXZ.from_paulisum(xxz(n_qubits, options.delta, *patterns(n_qubits)[PATTERN]))
STATES = hamming_shells(n_qubits, 1 << LOG2, np.random.default_rng(0))
TAG = f"{PATTERN} 2^{LOG2}"


def prepared():
    """``(ham, states_u, pairs, states_p, size)``: the sparse branch's inputs, as ``sqd`` builds them."""
    ham, states_p, size = _sqd_inputs(HAM, STATES, None, False, Matvec.PAIRS, 0.0, None, (32, 2))
    states_u = jax.block_until_ready(uniquify_states(states_p, size))
    return ham, states_u, _group_pairs(ham, states_u), states_p, size


def best_ms(fn, *args, trials=15):
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)


def memory(arm):
    """One arm's build, solve and memory, printed as one line."""
    rows.count_iterations()

    def once():
        t0 = time.perf_counter()
        ham, states_u, pairs, states_p, size = prepared()
        held = 0
        if arm == "tables":  # the tables are built inside the jitted solve
            fn, args, t1 = run_sqd, (ham, states_p, size, True, Matvec.TABLES), t0
        elif arm == "pairs":
            operator = jax.block_until_ready(_sparse_operator(ham, states_u, pairs))
            fn, args = _run_sparse, (ham, states_u, operator, size, True)
            held = sum(a.nbytes for a in operator[1:])
        elif arm == "bcsr":
            layout = rows.layout(ham, states_u, pairs)
            arrays = jax.block_until_ready(rows.bcsr_arrays(layout))
            fn = rows.runner(rows.solve_bcsr)
            args, held = (
                (ham, states_u, jnp.asarray(layout[0]), *arrays),
                sum(a.nbytes for a in arrays),
            )
        else:  # coded
            import cpu_pairs

            handler = cpu_pairs.LeanOperator(ham, states_u, pairs, codes=True)
            fn = rows.runner(cpu_pairs.apply_lean)
            args, held = (
                (ham, states_u, jnp.asarray(rows.diagonal(ham, states_u)), states_u),
                handler.bytes,
            )
        t1 = time.perf_counter()
        result = jax.block_until_ready(fn(*args, **rows.TOLS))
        return t1 - t0, time.perf_counter() - t1, result, fn, args, held

    *_, fn, args, held = once()  # warm-up: compile
    analysis = fn.lower(*args, **rows.TOLS).compile().memory_analysis()
    n = int(args[1].shape[0])
    del args
    runs = [once()[:3] for _ in range(options.repeats)]
    build, solve = (float(np.median([r[k] for r in runs])) for k in (0, 1))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MIB  # bytes on macOS
    arg, temp = analysis.argument_size_in_bytes / MIB, analysis.temp_size_in_bytes / MIB
    print(
        f"{TAG} {arm:6s} E={float(runs[0][2].eigval):.12f} iters={rows.ITERATIONS[-1]}"
        f"  build {build:.2f} s solve {solve:.2f} s  operator {held / n:.1f} B/state beside d0;"
        f" XLA args {arg:.0f} + temp {temp:.0f} = {arg + temp:.0f} MiB; peak RSS {rss:.0f} MiB",
        flush=True,
    )


def library_stages(ham, states_u, pairs):
    """``_sparse_operator``'s body, stage by stage, in seconds."""
    t = {}
    n, z, c = states_u.shape[0], jnp.asarray(ham.z), jnp.asarray(ham.c)
    coeffs = np.asarray(ham.c)
    kmax = max(int(np.count_nonzero(coeffs[g])) for g in pairs)
    clock = time.perf_counter()

    def stage(name):
        nonlocal clock
        t[name] = time.perf_counter() - clock
        clock = time.perf_counter()

    rows.diagonal(ham, states_u)
    stage("diagonal")
    nonzero = _nonzero_pairs(pairs, z, c, states_u, kmax, _CHUNK)
    stage("zero filter (factors #1)")
    alloc = lambda count: [_padded(count, f, _CHUNK) for f in (n - 1, n - 1, 0)]
    i, j, g = (a.reshape(-1, _CHUNK) for a in _pairs_sorted_on_device(nonzero, pairs, alloc))
    jax.block_until_ready(i)
    stage("flatten + device sort")
    factors = jax.block_until_ready(_entry_factors(i, j, g, z, c, states_u, kmax))
    stage("factors #2")
    jax.block_until_ready(_drop_zeros(i, j, factors, _CHUNK, n))
    stage("compaction")
    t["total"] = sum(t.values())
    return t


def by_row(layout):
    """Entries keyed by ``(row, src)``, order within a row being free."""
    _, indptr, src, f = layout
    rows_of = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    order = np.lexsort((src, rows_of))
    return rows_of[order], src[order], f[order]


def build():
    """The layout's build, both placements, against the library's ``_sparse_operator``."""
    ham, states_u, pairs, *_ = prepared()
    same = all(
        np.array_equal(x, y)
        for x, y in zip(
            by_row(rows.layout(ham, states_u, pairs)),
            by_row(rows.layout(ham, states_u, pairs, "sort")),
        )
    )
    print(f"{TAG}: the two placements hold the same entries per row: {same}", flush=True)
    for arm in ("library", "groups", "sort"):
        times = []
        for _ in range(options.repeats + 1):  # the first warms up
            t0 = time.perf_counter()
            ham, states_u, pairs, *_ = prepared()
            stages = {"uniquify + search": time.perf_counter() - t0}
            if arm == "library":
                stages |= library_stages(ham, states_u, pairs)
            else:
                rows.layout(ham, states_u, pairs, arm, stages)
            stages["total"] = time.perf_counter() - t0
            times.append(stages)
        med = {k: float(np.median([t[k] for t in times[1:]])) for k in times[1]}
        print(f"  {arm}: " + ", ".join(f"{k} {v:.3f}" for k, v in med.items()) + " s", flush=True)


def matvec(devices):
    """``BCSR``'s matvec variants, best ms, max |difference| from the base call."""
    ham, states_u, pairs, *_ = prepared()
    d0, indptr, src, f = rows.layout(ham, states_u, pairs)
    n = len(d0)
    off = np.ones(len(src), bool)
    off[indptr[1:] - 1] = False  # each row's diagonal is its last entry
    src_o, f_o, ptr_o = src[off], f[off], indptr - np.arange(n + 1)
    rng = np.random.default_rng(1)
    vecs = {
        w: jnp.asarray(rng.standard_normal((w, n)) + 1j * rng.standard_normal((w, n))).squeeze()
        for w in (1, 2)
    }
    base_args = rows.bcsr_arrays((d0, indptr, src, f))
    base = jax.jit(rows.apply_bcsr)
    dj = jnp.asarray(d0)
    lines = {}

    def record(name, w, fn, *args):
        diff = float(jnp.max(jnp.abs(fn(vecs[w], *args) - base(vecs[w], *base_args))))
        lines[(name, w)] = (best_ms(fn, vecs[w], *args), diff)

    if devices == 1:
        nodiag = (dj, *rows.bcsr_arrays((d0, ptr_o, src_o, f_o)))
        outside = jax.jit(lambda v, dd, *a: rows.apply_bcsr(v, *a) + dd * v)
        for w in vecs:
            record("base", w, base, *base_args)
            record("diagonal outside", w, outside, *nodiag)
        for k in (12, 18):
            cuts = np.searchsorted(ptr_o, np.linspace(0, ptr_o[-1], k + 1)[1:-1])
            edges = np.concatenate([[0], cuts, [n]])
            blocks = [
                (f_o[ptr_o[a] : ptr_o[b]], src_o[ptr_o[a] : ptr_o[b]], ptr_o[a : b + 1] - ptr_o[a])
                for a, b in itertools.pairwise(edges)
            ]
            flat = [
                jnp.asarray(x.astype(np.int32) if x.dtype == np.int64 else x)
                for b in blocks
                for x in b
            ]
            heights = tuple(len(b[2]) - 1 for b in blocks)

            def split(v, dd, *flat, heights=heights):
                outs = [
                    (jsparse.BCSR(tuple(flat[3 * q : 3 * q + 3]), shape=(h, n)) @ v.T).T
                    for q, h in enumerate(heights)
                ]
                return jnp.concatenate(outs, axis=-1) + dd * v

            for w in vecs:
                record(f"{k} row blocks", w, jax.jit(split), dj, *flat)
    else:  # rows split evenly over the devices, each multiplying its rows by the gathered vector
        r = n // devices
        assert r * devices == n
        parts = [(ptr_o[q * r], ptr_o[(q + 1) * r]) for q in range(devices)]
        m = max(b - a for a, b in parts)
        data = np.zeros((devices, m), complex)
        idx = np.zeros((devices, m), np.int32)
        ptr = np.zeros((devices, r + 1), np.int32)
        for q, (a, b) in enumerate(parts):
            data[q, : b - a], idx[q, : b - a] = f_o[a:b], src_o[a:b]
            ptr[q] = ptr_o[q * r : (q + 1) * r + 1] - a
        mesh = jax.make_mesh((devices,), ("x",), axis_types=(AxisType.Explicit,))
        with jax.set_mesh(mesh):
            data, idx, ptr, dd = (
                jax.device_put(a, NamedSharding(mesh, P("x"))) for a in (data, idx, ptr, dj)
            )

            def _rows(full, data, idx, ptr):
                return (jsparse.BCSR((data[0], idx[0], ptr[0]), shape=(r, n)) @ full.T).T

            def gathered(v, dd, data, idx, ptr):
                full = jax.lax.all_gather(v, "x", axis=v.ndim - 1, tiled=True)
                return _rows(full, data, idx, ptr) + dd * v

            def replicated(
                v, data, idx, ptr
            ):  # the vector already whole on every device: the work alone
                return _rows(v, data, idx, ptr)

            for w, vec in vecs.items():
                spec = P("x") if w == 1 else P(None, "x")
                vs = jax.device_put(vec, NamedSharding(mesh, spec))
                fn = jax.jit(
                    jax.shard_map(gathered, in_specs=(spec, *[P("x")] * 4), out_specs=spec)
                )
                ref = base(vec, *base_args)
                lines[(f"mesh {devices}", w)] = (
                    best_ms(fn, vs, dd, data, idx, ptr),
                    float(np.max(np.abs(np.asarray(fn(vs, dd, data, idx, ptr)) - np.asarray(ref)))),
                )
                vr = jax.device_put(vec, NamedSharding(mesh, P()))
                g = jax.jit(
                    jax.shard_map(replicated, in_specs=(P(), *[P("x")] * 3), out_specs=spec)
                )
                lines[(f"mesh {devices}, replicated", w)] = (best_ms(g, vr, data, idx, ptr), 0.0)
    for (name, w), (ms, diff) in lines.items():
        print(f"{TAG} {name:24s} width {w}: {ms:8.2f} ms  max|diff| {diff:.1e}", flush=True)


def mesh(devices):
    """``sqd(matvec=PAIRS)`` end to end, median of ``--repeats`` after a warm-up."""
    scope = contextlib.nullcontext()
    if devices > 1:
        scope = jax.set_mesh(jax.make_mesh((devices,), ("x",), axis_types=(AxisType.Explicit,)))
    with scope:
        sqd(HAM, STATES, matvec=Matvec.PAIRS, return_eigvec=False)
        secs = []
        for _ in range(options.repeats):
            t0 = time.perf_counter()
            energy = sqd(HAM, STATES, matvec=Matvec.PAIRS, return_eigvec=False)
            secs.append(time.perf_counter() - t0)
    print(
        f"{TAG} devices {devices:2d}: E={energy:.12f}  sqd median {np.median(secs):.2f} s",
        flush=True,
    )


if options.study == "memory":
    memory(ITEM)
elif options.study == "build":
    build()
elif options.study == "matvec":
    matvec(int(ITEM))
else:
    mesh(int(ITEM))
