"""``sqd`` end to end with ``solver.py`` in place of ``ground_locg``, against ``sqd`` as shipped.

Each solve runs in its own subprocess. A Lanczos child rebinds ``rqutils.sqd._solve.ground_locg``, the
name ``_solve`` reads when it traces, to an adapter with ``ground_locg``'s signature before anything is
traced, so everything else is ``sqd`` as shipped: argument validation, the ``"indices"`` / ``"tables"``
/ ``"onthefly"`` kernels through ``run_sqd`` or the sparse build through ``_run_sparse``, the seed vector
(``vinit_from_min_diag``), the residual check recomputed after the solve, and ``EigenpairCheckError``.

The adapter ignores ``prefilter`` (Lanczos needs none) and ``atol`` (``sqd``'s default is 0), and maps
``maxiter`` to ``3 * maxiter`` matvecs, ``ground_locg``'s budget. It counts its own traces, and a child
reports them, so a patch that did not take shows as ``traces=0`` rather than as a speedup.

Fixture as ``common.py``'s: n=60 open XXZ on Hamming shells. ``total`` is the whole ``sqd()``
call, build and check included, median and min of ``--repeats`` warm calls after one compiling call;
``resid`` / ``thresh`` are ``sqd``'s own check line.

Run: uv run python poc/lanczos/end_to_end.py [--patterns type1 type2] [--kernels bcsr pairs indices]
     [--log2-sizes 19 21] [--onthefly-log2 12 14] [--arms locg jl6:2] [--repeats 3]
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--kernels", nargs="+", default=["bcsr", "pairs", "indices"])
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[19, 21])
parser.add_argument("--onthefly-log2", type=int, nargs="*", default=[12, 14])
parser.add_argument("--arms", nargs="+", default=["locg", "jl6:2"])
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--child", nargs=4, metavar=("ARM", "KERNEL", "PATTERN", "LOG2"))
options = parser.parse_args()


def child(arm, kernel, pattern, log2):
    import logging
    import time

    import jax

    jax.config.update("jax_enable_x64", True)
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
    from eigenpair_check_scale import CheckLine, hamming_shells, patterns, xxz

    import rqutils.sqd._solve as solve_module
    from rqutils.paulis.symplectic import PauliSumXZ
    from rqutils.sqd import Matvec, sqd

    traces = []
    if arm.startswith("jl"):
        from solver import lanczos_ground

        m, keep = map(int, arm[2:].split(":"))

        def adapter(apply, vinit, args, maxiter, rtol, **_):
            traces.append(1)
            theta, x, count, converged, _ = lanczos_ground(
                apply, vinit, args, m=m, keep=keep, max_matvecs=3 * maxiter, rtol=rtol
            )
            return theta, x, count, converged

        # The adapter's signature differs from ground_locg's overloads by design.
        solve_module.ground_locg = adapter  # ty: ignore[invalid-assignment]

    check = CheckLine()
    logging.getLogger("rqutils").addHandler(check)
    logging.getLogger("rqutils").setLevel(logging.INFO)
    n = options.num_qubits
    ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << int(log2), np.random.default_rng(0))

    def run():
        return sqd(ham, states, matvec=Matvec(kernel), return_eigvec=False)

    eigval = run()  # compiles
    times = []
    for _ in range(options.repeats):
        t0 = time.perf_counter()
        eigval = run()
        times.append(time.perf_counter() - t0)
    assert check.last is not None, "sqd logged no residual check"
    resid, thresh = check.last
    print(
        json.dumps(
            {"E": eigval, "times": times, "resid": resid, "thresh": thresh, "traces": len(traces)}
        )
    )


if options.child:
    child(*options.child)
    sys.exit()

print(f"n={options.num_qubits}, delta={options.delta}, arms {options.arms}", flush=True)
grid = [(k, s) for k in options.kernels for s in options.log2_sizes]
grid += [("onthefly", s) for s in options.onthefly_log2]
for pattern in options.patterns:
    for kernel, log2 in grid:
        print(f"\n{pattern}, {kernel}, N=2^{log2}", flush=True)
        base = ref = None
        for arm in options.arms:
            argv = [
                sys.executable,
                __file__,
                *sys.argv[1:],
                "--child",
                arm,
                kernel,
                pattern,
                str(log2),
            ]
            proc = subprocess.run(argv, capture_output=True, text=True, check=False)
            if proc.returncode:
                lines = proc.stderr.strip().splitlines()  # empty when the child was killed
                print(f"  {arm:8s} FAILED: {lines[-1] if lines else proc.returncode}", flush=True)
                continue
            got = json.loads(proc.stdout.strip().splitlines()[-1])
            med = statistics.median(got["times"])
            base = med if base is None else base
            ref = got["E"] if ref is None else ref
            print(
                f"  {arm:8s} E={got['E']:.12f}  d={got['E'] - ref:+.1e}  resid={got['resid']:.1e}"
                f"  thresh={got['thresh']:.1e}  total min={min(got['times']):7.3f}"
                f" med={med:7.3f} s  vs {options.arms[0]} {base / med:5.2f}x  traces={got['traces']}",
                flush=True,
            )
