"""``Matvec.BCSR`` against ``Matvec.PAIRS`` through ``sqd``'s sparse path on one GPU.

``poc/sparse/cpu-kernels.md`` measured ``"bcsr"`` on a CPU only; this is its GPU question. Fixture as
``poc/sparse/gpu.py``: spinchain's open-XXZ ``xxz`` with Hamming-shell subspaces, over every
``--patterns`` and ``--log2-sizes``. Two measurements per cell:

* ``solve``: each arm in its own subprocess (``peak_bytes_in_use`` has no reset), replaying
  ``sqd._core._solve_sqd``'s sparse branch synced per stage -- ``build`` (``uniquify_states``, the
  search, the operator), ``solve`` (the jitted LOBPCG) and ``check`` (``_sparse_residual`` +
  ``_checked_eigval``), each the median of ``--repeats`` after one warm-up solve. Eigenvalues are
  checked against each other, and against ``hproj`` + ``eigsh`` up to ``--oracle-log2``. Memory:
  ``peak`` is the whole child's (build and check included; GPU only), ``operator`` the stored arrays,
  and ``solve temp``/``args`` XLA's ``memory_analysis`` of the compiled solve alone.
* ``matvec``: both operators in one process, applied warm and interleaved for ``--rounds``, to one
  vector and to the ``(2, N)`` pair ``ground_locg`` batches; min, median and a paired win count.
  ``kernel`` names the custom calls ``"bcsr"`` lowers to -- jaxlib skips cuSPARSE silently (as its
  CPU call, when ``data``'s dtype differs from the vector's), so an unnamed one is the fallback.

The parent is pinned to CPU, so it holds no GPU memory while a child runs. Off a GPU it still runs,
with a warning, which is how it is smoke-tested.

Run: uv run python poc/sparse/gpu_bcsr.py [--patterns type1 type2] [--log2-sizes 19 21 23]
     [--repeats 3] [--rounds 30] [--device 0]
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2", "type3", "type4"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 19, 21])
parser.add_argument("--repeats", type=int, default=3, help="timed solves per arm")
parser.add_argument("--rounds", type=int, default=30, help="interleaved matvec rounds")
parser.add_argument(
    "--oracle-log2", type=int, default=16, help="largest size checked against hproj"
)
parser.add_argument("--device", help="CUDA_VISIBLE_DEVICES, e.g. 0")
parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)  # mode pattern log2
options = parser.parse_args()
if options.device is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = options.device  # before jax initializes
child_env = dict(os.environ)
if options.child is None:
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.sqd._solve as solve_mod
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, uniquify_states
from rqutils.sqd._core import _checked_eigval, _sqd_inputs
from rqutils.sqd._sparse import _SPARSE_KERNELS, _group_pairs, _run_sparse, _sparse_residual

ARMS = (Matvec.PAIRS, Matvec.BCSR)
n = options.num_qubits
ITERATIONS = []
_ground_locg = solve_mod.ground_locg


def counted_ground_locg(*args, **kwargs):
    """``ground_locg``, recording each solve's iteration count on the host."""
    out = _ground_locg(*args, **kwargs)
    jax.debug.callback(lambda niter: ITERATIONS.append(int(niter)), out[2])
    return out


solve_mod.ground_locg = counted_ground_locg  # ty: ignore[invalid-assignment]


def fixture(pattern, log2):
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    return ham, hamming_shells(n, 1 << log2, np.random.default_rng(0))


def built(ham, states, arm):
    """``(ham, states_u, size, pairs, operator)`` as ``sqd`` builds them for ``arm``."""
    ham, states_p, size = _sqd_inputs(ham, states, None, False, arm, 0.0, None, (32, 2))
    states_u = jax.block_until_ready(uniquify_states(states_p, size))
    pairs = _group_pairs(ham, states_u)  # one search for the build and the check, as sqd
    operator = _SPARSE_KERNELS[arm][0](ham, states_u, pairs, jax.sharding.get_mesh())
    return ham, states_u, size, pairs, jax.block_until_ready(operator)


def staged(ham, states, arm):
    """``(eigval, {stage: seconds}, operator bytes)``: ``sqd``'s sparse path, synced per stage."""
    t0 = time.perf_counter()
    ham, states_u, size, pairs, operator = built(ham, states, arm)
    nbytes = sum(a.nbytes for a in operator)
    t1 = time.perf_counter()
    result = jax.block_until_ready(_run_sparse(ham, states_u, operator, size, True, arm))
    del operator
    t2 = time.perf_counter()
    residual, ax_norm = _sparse_residual(ham, states_u, result.eigval, result.eigvec, pairs)
    eigval = _checked_eigval(
        result._replace(residual=residual, ax_norm=ax_norm), ham, 1000, 0.0, None
    )
    t3 = time.perf_counter()
    return eigval, {"build": t1 - t0, "solve": t2 - t1, "check": t3 - t2}, nbytes


def solve_memory(ham, states, arm):
    """``(temp, arguments)`` bytes XLA plans for the jitted solve alone; compiled, never run."""
    ham, states_u, size, _, operator = built(ham, states, arm)
    stats = _run_sparse.lower(ham, states_u, operator, size, True, arm).compile().memory_analysis()
    return stats.temp_size_in_bytes, stats.argument_size_in_bytes  # ty: ignore[missing-union-attribute]


def solve_child(pattern, log2, arm):
    ham, states = fixture(pattern, log2)
    temp, arguments = solve_memory(ham, states, arm)  # before the solves: its operator is freed
    eigval, _, nbytes = staged(ham, states, arm)  # warm-up: compiles the solve
    stages = [staged(ham, states, arm)[1] for _ in range(options.repeats)]
    jax.effects_barrier()
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "backend": jax.default_backend(),
        "eigval": eigval,
        "stages": {k: statistics.median(s[k] for s in stages) for k in stages[0]},
        "total": min(sum(s.values()) for s in stages),
        "peak": stats.get("peak_bytes_in_use"),
        "operator": nbytes,
        "temp": temp,
        "arguments": arguments,
        "iters": sorted(set(ITERATIONS)),
    }


def custom_calls(text):
    return sorted(set(re.findall(r'custom_call_target="([^"]+)"', text)))


def matvec_child(pattern, log2):
    """Both kernels applied warm and interleaved, to one vector and to the batched pair."""
    ham, states = fixture(pattern, log2)
    rng = np.random.default_rng(1)
    calls, kernels, vec = {}, {}, None
    for arm in ARMS:
        _, _, size, _, operator = built(ham, states, arm)
        if vec is None:  # one vector for both arms
            # In .c's dtype, as the solve's: a mismatch is the silent fallback this measures around.
            vec = rng.normal(size=size).astype(ham.c.dtype)
            if np.iscomplexobj(vec):
                vec = vec + 1j * rng.normal(size=size)
            vec = jax.device_put(vec)
            pair = jax.numpy.stack([vec, 2.0 * vec])
        apply = jax.jit(_SPARSE_KERNELS[arm][1])  # a distinct function per arm, so its own trace
        for shape, v in (("one", vec), ("pair", pair)):
            calls[f"{arm}/{shape}"] = (apply, v, operator)
        kernels[str(arm)] = custom_calls(apply.lower(vec, *operator).compile().as_text())
        jax.block_until_ready([apply(vec, *operator), apply(pair, *operator)])
    one = np.asarray(calls["pairs/one"][0](calls["pairs/one"][1], *calls["pairs/one"][2]))
    other = np.asarray(calls["bcsr/one"][0](calls["bcsr/one"][1], *calls["bcsr/one"][2]))
    agree = float(np.max(np.abs(one - other)) / np.max(np.abs(one)))
    times = {k: [] for k in calls}
    for _ in range(options.rounds):
        for key, (apply, v, operator) in calls.items():
            t0 = time.perf_counter()
            jax.block_until_ready(apply(v, *operator))
            times[key].append(time.perf_counter() - t0)
    return {"kernel": kernels, "agree": agree, "times": times}


if options.child is not None:
    mode, pattern, log2 = options.child
    if mode == "matvec":
        result = matvec_child(pattern, int(log2))
    else:
        result = solve_child(pattern, int(log2), Matvec(mode))
    print(json.dumps(result), flush=True)
    sys.exit()


def child(mode, pattern, log2):
    cmd = [sys.executable, __file__, *sys.argv[1:], "--child", mode, pattern, str(log2)]
    out = subprocess.run(cmd, env=child_env, stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def mib(b):
    return f"{b / 2**20:.1f} MiB" if b else "n/a"


warned = False
print(f"jax {jax.__version__}, n={n}, delta={options.delta}", flush=True)
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        ham, states = fixture(pattern, log2)
        print(f"\n{pattern}, N=2^{log2} ({len(states)}), J={ham.x.shape[0]}", flush=True)
        oracle = None
        if log2 <= options.oracle_log2:
            oracle = float(eigsh(hproj(ham, states), k=1, which="SA", return_eigenvectors=False)[0])
            print(f"  oracle (hproj + eigsh) {oracle:.12f}", flush=True)
        solves = {arm: child(str(arm), pattern, log2) for arm in ARMS}
        if any(r["backend"] != "gpu" for r in solves.values()) and not warned:
            print("  WARNING: not a GPU backend; numbers below are not GPU numbers", flush=True)
            warned = True
        ref = solves[Matvec.PAIRS]["eigval"]
        for arm, r in solves.items():
            iters = r["iters"][0] if len(r["iters"]) == 1 else r["iters"]
            check = "" if oracle is None else f"  d_oracle={r['eigval'] - oracle:+.2e}"
            print(
                f"  solve  {arm!s:5s} E={r['eigval']:.12f}  d_pairs={r['eigval'] - ref:+.2e}{check}"
                f"  iters={iters}  total(min)={r['total']:7.3f} s"
                + "".join(f"  {k}={v:.3f} s" for k, v in r["stages"].items())
                + f"  per_iter={1e3 * r['stages']['solve'] / r['iters'][-1]:.2f} ms"
                f"  peak={mib(r['peak'])}  operator={mib(r['operator'])}"
                f"  solve temp={mib(r['temp'])} args={mib(r['arguments'])}",
                flush=True,
            )
        s = {arm: solves[arm]["stages"]["solve"] for arm in ARMS}
        print(f"  solve  pairs/bcsr = {s[Matvec.PAIRS] / s[Matvec.BCSR]:.2f}x", flush=True)

        m = child("matvec", pattern, log2)
        print(f"  matvec kernels {m['kernel']}  rel. diff {m['agree']:.1e}", flush=True)
        t = m["times"]
        for shape in ("one", "pair"):
            p, b = t[f"pairs/{shape}"], t[f"bcsr/{shape}"]
            wins = sum(bb < pp for pp, bb in zip(p, b, strict=True))
            print(
                f"  matvec {shape:4s} pairs min {1e3 * min(p):7.3f} med {1e3 * statistics.median(p):7.3f} ms"
                f"  bcsr min {1e3 * min(b):7.3f} med {1e3 * statistics.median(b):7.3f} ms"
                f"  pairs/bcsr {statistics.median(p) / statistics.median(b):.2f}x"
                f"  bcsr wins {wins}/{len(p)}",
                flush=True,
            )
