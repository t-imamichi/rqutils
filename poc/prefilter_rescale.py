"""A/B of the Chebyshev prefilter's per-step rescale: divided each step against deferred into the next.

The overflow fix (``NOTES.md``, "the recurrence overflows") rescaled each step's pair by ``||nxt||``,
writing ``current / scale`` and ``nxt / scale``: two O(N) passes XLA cannot fuse across ``scan``
iterations. The library now carries ``(previous, current, sp, sc)`` with the pair ``(sp * previous,
sc * current)`` and folds the scales into the next step's fused pass; the norm count is unchanged.

Arms: ``divided`` (defined here, the overflow fix as first committed) and ``library``
(``rqutils.ground_locg._chebyshev_prefilter``, the deferred form). Two levels: the filter alone, and a
whole ``ground_locg`` solve that filters explicitly and runs with ``prefilter=None`` -- what
``ground_locg`` does internally on its normalized, promoted ``xinit``. Patching the module attribute
instead reaches neither arm: ``ground_locg``'s inner ``jit`` reuses its first trace. Each arm is its own
function with arrays as arguments, their lowered texts must differ, and arms are warm and interleaved,
reporting min, median and a paired win count. Operator: ``"bcsr"`` at n=60 ``xxz``, ``δ = 0.5``,
Hamming-shell states (``poc/eigenpair_check_scale.py``).

Run: uv run python poc/prefilter_rescale.py [--log2 21] [--degrees 32 128] [--cycles 2]
     [--patterns type1 type2] [--rounds 7]
"""

import argparse
import os
import statistics
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.ground_locg as gl
import rqutils.sqd._sparse as sm
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import uniquify_states
from rqutils.sqd._states import _pad_states

parser = argparse.ArgumentParser()
parser.add_argument("--log2", type=int, default=21)
parser.add_argument("--degrees", type=int, nargs="+", default=[32, 128])
parser.add_argument("--cycles", type=int, default=2)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--rounds", type=int, default=7)
parser.add_argument("--num-qubits", type=int, default=60)


def divided(matvec, args, vector, degree, cycles, hi):
    """The overflow fix as first committed: each step divides the carried pair by ``||nxt||``."""

    def cycle(vec, _):
        avec = matvec(vec, *args)
        theta = jnp.sum(vec.conjugate() * avec).real
        centre = (hi + theta) / 2
        half = jnp.where(hi - theta == 0.0, 1.0, (hi - theta) / 2)

        def term(carry, _):
            previous, current = carry
            nxt = 2.0 * (matvec(current, *args) - centre * current) / half - previous
            scale = jnp.linalg.norm(nxt)
            return (gl.normalize(current, scale), gl.normalize(nxt, scale)), None

        first = (avec - centre * vec) / half
        return gl.normalize(jax.lax.scan(term, (vec, first), None, length=degree - 1)[0][1]), None

    return jax.lax.scan(cycle, gl.normalize(vector), None, length=cycles)[0]


def bcsr(v, *op):
    return sm._apply_bcsr(v, *op)


def timed(f, *a):
    start = time.perf_counter()
    out = jax.block_until_ready(f(*a))
    return time.perf_counter() - start, out


def interleave(label, fa, fb, a, rounds):
    ta, tb, wins = [], [], 0
    for _ in range(rounds):
        x, _ = timed(fa, *a)
        y, _ = timed(fb, *a)
        ta.append(x)
        tb.append(y)
        wins += y < x
    print(
        f"{label}: divided min {min(ta) * 1e3:8.1f} med {statistics.median(ta) * 1e3:8.1f} ms | "
        f"library min {min(tb) * 1e3:8.1f} med {statistics.median(tb) * 1e3:8.1f} ms | "
        f"{min(ta) / min(tb):.3f}x min, {statistics.median(ta) / statistics.median(tb):.3f}x med, "
        f"library faster {wins}/{rounds}",
        flush=True,
    )


def main():
    opts = parser.parse_args()
    n, size = opts.num_qubits, 1 << opts.log2
    states = hamming_shells(n, size, np.random.default_rng(0))
    su = uniquify_states(_pad_states(PauliSumXZ.pack_states(states), size), size)
    rng = np.random.default_rng(1)
    x0 = jnp.asarray(rng.normal(size=size) + 1j * rng.normal(size=size))
    print(f"2^{opts.log2}, {opts.rounds} interleaved rounds, jax {jax.__version__}", flush=True)
    arms = (("divided", divided), ("library", gl._chebyshev_prefilter))

    for pat in opts.patterns:
        ham = PauliSumXZ.from_paulisum(xxz(n, 0.5, *patterns(n)[pat]))
        op = tuple(sm._bcsr_operator(ham, su))
        hi = float(np.sum(np.abs(np.asarray(ham.c))))
        for degree in opts.degrees:
            filters = [
                jax.jit(lambda x, *o, f=f, d=degree, hi=hi: f(bcsr, o, x, d, opts.cycles, hi))
                for _, f in arms
            ]
            solves = [
                jax.jit(
                    lambda x, *o, f=f, d=degree, hi=hi: gl.ground_locg(
                        bcsr, f(bcsr, o, x, d, opts.cycles, hi), o, maxiter=2000, batch_matvec=True
                    )
                )
                for _, f in arms
            ]
            for pair in (filters, solves):
                texts = [g.lower(x0, *op).as_text() for g in pair]
                assert texts[0] != texts[1], "the arms lowered identically"
            cell = f"{pat} ({degree}, {opts.cycles})"
            va, vb = (timed(g, x0, *op)[1] for g in filters)
            print(f"{cell} filter: ||divided - library|| = {float(jnp.linalg.norm(va - vb)):.2e}")
            interleave(f"{cell} filter", *filters, (x0, *op), opts.rounds)
            oa, ob = (timed(g, x0, *op)[1] for g in solves)
            assert bool(oa[3]) and bool(ob[3]), "a solve did not converge"
            print(
                f"{cell} solve: eigval {float(oa[0]):.15f} / {float(ob[0]):.15f} "
                f"(diff {abs(float(oa[0]) - float(ob[0])):.1e}); niter {int(oa[2])} / {int(ob[2])}"
            )
            interleave(f"{cell} solve ", *solves, (x0, *op), opts.rounds)


if __name__ == "__main__":
    main()
