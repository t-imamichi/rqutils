"""``sqd`` against Fulqrum (arXiv:2603.18731, ``qiskit-fulqrum``) on one CPU node, same fixture.

Fixture: spinchain's open-XXZ ``xxz`` with Hamming-shell subspaces, as ``poc/sparse/gpu.py``. Arms:

* ``sqd-bcsr`` / ``sqd-pairs``: ``sqd(..., matvec=...)`` whole, from unpacked states to a checked
  eigenvalue, at its defaults (``ground_locg`` with ``prefilter=(32, 2)``).
* ``fq-csr`` / ``fq-free``: ``Subspace`` from bitstrings, ``SubspaceHamiltonian``, then SciPy's
  ``eigsh(k=1, which="SA")`` (ARPACK, as the paper's XXZ section) on ``to_csr_linearoperator_fast()``
  or matrix-free; ``v0`` uniform, as the paper. ``build`` and ``solve`` are split; ``matvecs`` counts
  ARPACK's calls.

Fulqrum is not a dependency: it runs in its own interpreter (``--fulqrum-python``), fed the Pauli terms
and states through files, so neither environment imports the other's stack. Bit order: column ``q`` of
the unpacked states is character ``q`` of the bitstring -- checked against ``sqd``'s energy on an
asymmetric random-field fixture, where the reversed order gave a different eigenvalue.

Each arm runs ``--repeats`` timed calls after one warm-up (``sqd`` compiles on it) in its own
subprocess, so ``rss`` is that arm's high-water mark (Python and its stack included: JAX's baseline is
~0.4 GiB). ``--threads`` sets ``OMP_NUM_THREADS`` for Fulqrum; ``sqd``'s CPU kernels are jaxlib's.

Run: uv run python poc/fulqrum_compare.py --fulqrum-python /tmp/fq/.venv/bin/python
     [--patterns type1 type2] [--log2-sizes 17 19 21] [--threads 10]
"""

import argparse
import importlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--fulqrum-python", required=True, help="an interpreter with fulqrum installed")
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2", "type3", "type4"])
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 19, 21])
parser.add_argument("--arms", nargs="+", default=["sqd-bcsr", "sqd-pairs", "fq-csr", "fq-free"])
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--threads", type=int, help="OMP_NUM_THREADS for fulqrum (default: its own)")
parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)  # arm, fixture directory
options = parser.parse_args()


def rss():
    """This process's resident high-water mark in bytes (``ru_maxrss`` is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def timed(run):
    """``(first result, [per-repeat dicts])`` after one warm-up call."""
    first = run()
    return first, [run() for _ in range(options.repeats)]


if options.child is not None and options.child[0].startswith("fq-"):  # fulqrum's interpreter
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, eigsh

    fq = importlib.import_module("fulqrum")

    class Counted(LinearOperator):
        """``fn`` as a SciPy ``LinearOperator``, counting its applications in ``calls``."""

        def __init__(self, fn, shape, dtype):
            super().__init__(dtype, shape)
            self.fn, self.calls = fn, 0

        def _matvec(self, x):
            self.calls += 1
            return self.fn(x)

    arm, where = options.child
    spec = json.loads(Path(where, "terms.json").read_text())
    bits = Path(where, "states.txt").read_text().split()
    op = fq.QubitOperator(spec["n"], [(p, q, complex(*c)) for p, q, c in spec["terms"]])

    def run():
        t0 = time.perf_counter()
        ham = fq.SubspaceHamiltonian(op, fq.Subspace((bits,)))
        mat = ham.to_csr_linearoperator_fast() if arm == "fq-csr" else ham
        t1 = time.perf_counter()
        lin = Counted(mat.matvec, mat.shape, mat.dtype)
        v0 = np.ones(mat.shape[0], dtype=mat.dtype) / np.sqrt(mat.shape[0])
        eigval = float(eigsh(lin, k=1, which="SA", v0=v0, return_eigenvectors=False)[0])
        t2 = time.perf_counter()
        return {"eigval": eigval, "build": t1 - t0, "solve": t2 - t1, "matvecs": lin.calls}

    first, runs = timed(run)
    print(json.dumps({"eigval": first["eigval"], "runs": runs, "rss": rss()}), flush=True)
    sys.exit()

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # poc/, for its fixtures
from eigenpair_check_scale import hamming_shells, patterns, xxz

from rqutils.sqd import Matvec, sqd

n = options.num_qubits


def fixture(pattern, log2):
    op = xxz(n, options.delta, *patterns(n)[pattern])
    return op, hamming_shells(n, 1 << log2, np.random.default_rng(0))


if options.child is not None:  # an sqd arm, in this project's interpreter
    arm, where = options.child
    pattern, log2 = json.loads(Path(where, "fixture.json").read_text())
    op = xxz(n, options.delta, *patterns(n)[pattern])
    states = np.load(os.path.join(where, "states.npy"))  # as fulqrum's: rss excludes the generator
    matvec = Matvec(arm.removeprefix("sqd-"))

    def run():
        t0 = time.perf_counter()
        eigval = float(sqd(op, states, return_eigvec=False, matvec=matvec))
        return {"eigval": eigval, "total": time.perf_counter() - t0}

    first, runs = timed(run)
    print(json.dumps({"eigval": first["eigval"], "runs": runs, "rss": rss()}), flush=True)
    sys.exit()


def child(arm, where):
    python = options.fulqrum_python if arm.startswith("fq-") else sys.executable
    env = dict(os.environ)
    if options.threads is not None and arm.startswith("fq-"):
        env["OMP_NUM_THREADS"] = str(options.threads)
    cmd = [python, *(["-I"] if arm.startswith("fq-") else []), __file__, *sys.argv[1:]]
    out = subprocess.run(
        [*cmd, "--child", arm, where], env=env, stdout=subprocess.PIPE, text=True, check=True
    )
    return json.loads(out.stdout.splitlines()[-1])


def med(runs, key):
    return statistics.median(r[key] for r in runs)


print(f"jax {jax.__version__}, n={n}, delta={options.delta}, threads={options.threads}", flush=True)
for pattern in options.patterns:
    for log2 in options.log2_sizes:
        op, states = fixture(pattern, log2)
        print(f"\n{pattern}, N=2^{log2} ({len(states)}), {len(op)} Pauli terms", flush=True)
        with tempfile.TemporaryDirectory() as where:
            Path(where, "fixture.json").write_text(json.dumps([pattern, log2]))
            np.save(os.path.join(where, "states.npy"), states)
            terms = [
                (p, [int(q) for q in qs], [c.real, c.imag]) for p, qs, c in op.to_sparse_list()
            ]
            Path(where, "terms.json").write_text(json.dumps({"n": n, "terms": terms}))
            # Column q is character q (checked against sqd; see the module docstring).
            text = "\n".join("".join(row) for row in states.astype(str))
            Path(where, "states.txt").write_text(text)
            results = {arm: child(arm, where) for arm in options.arms}
        ref = next(iter(results.values()))["eigval"]
        base = None
        for arm, r in results.items():
            runs = r["runs"]
            if arm.startswith("fq-"):
                total = med([{"t": x["build"] + x["solve"]} for x in runs], "t")
                detail = (
                    f"  build={med(runs, 'build'):.3f} s  solve={med(runs, 'solve'):.3f} s"
                    f"  matvecs={runs[0]['matvecs']}"
                )
            else:
                total, detail = med(runs, "total"), ""
            base = total if base is None else base
            print(
                f"  {arm:9s} E={r['eigval']:.12f}  d={r['eigval'] - ref:+.1e}"
                f"  total={total:7.3f} s  vs {options.arms[0]} {base / total:5.2f}x"
                f"  rss={r['rss'] / 2**30:.2f} GiB{detail}",
                flush=True,
            )
