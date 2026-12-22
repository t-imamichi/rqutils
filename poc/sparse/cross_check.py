"""One matvec of ``"pairs"`` and ``"bcsr"`` against ``"onthefly"`` at a width and size the tests cannot reach.

Idea 14 of ``tmp/literature-2026-12-23.md`` (2612.10528 SI D). ``sqd``'s residual check rebuilds its
sources from the build's own searched pairs (``_sparse_residual``), so a search defect that appears only
at scale -- the ``_SEARCH_ROWS`` blocks, the multi-word rank fold -- passes it. ``"onthefly"`` searches on
the device every matvec and shares nothing with the host search, factors or storage. Write-up:
``poc/sparse/triangle.md`` §3.

States are the Hamming shells around both Neel states, as ``eigenpair_check_scale.hamming_shells``, but
unpacked ``uint8`` rows so ``n`` may pass 63; ``--fillers`` slots are left as uniquify's fillers.

Run: uv run python poc/sparse/cross_check.py [--num-qubits 100] [--log2-sizes 20 23] [--patterns type1 type2]
"""

import argparse
import itertools
import math
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # poc/, for its fixtures
from eigenpair_check_scale import patterns, xxz

import rqutils.sqd._sparse as sm
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import apply_h, uniquify_states
from rqutils.sqd._states import _pad_states


def wide_shells(n, size, rng):
    """``size`` unique unpacked states: whole Hamming shells around both Neel states, then part of the next.

    The partial shell is drawn at random rather than enumerated: ``n = 100``'s fifth shell is 1.5e8 rows.
    """
    neel = np.stack([(np.arange(n) % 2 == start).astype(np.uint8) for start in (0, 1)])
    chosen, total = [], 0
    for d in range(n + 1):
        need = size - total
        if 2 * math.comb(n, d) < need:
            combos = np.array(list(itertools.combinations(range(n), d)), dtype=np.int64)
            combos = np.tile(combos.reshape(len(combos), d), (2, 1))  # d = 0: one empty combination
            centre = np.repeat([0, 1], len(combos) // 2)
        else:
            draws = 2 * need
            combos = np.argpartition(rng.random((draws, n)), d, axis=1)[:, :d]
            centre = rng.integers(0, 2, draws)
        shell = neel[centre]
        shell[np.arange(len(shell))[:, None], combos] ^= 1
        # Shells about the two Neel states are disjoint while 2d < n.
        shell = np.unique(shell, axis=0)
        if len(shell) >= need:
            chosen.append(shell[np.sort(rng.choice(len(shell), need, replace=False))])
            break
        chosen.append(shell)
        total += len(shell)
    states = np.unique(np.concatenate(chosen), axis=0)
    assert len(states) == size, (len(states), size)
    return states


if __name__ == "__main__":  # triangle.py imports wide_shells
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-qubits", type=int, default=100)
    parser.add_argument("--log2-sizes", type=int, nargs="+", default=[20, 23])
    parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
    parser.add_argument("--fillers", type=int, default=64)
    args = parser.parse_args()

    n = args.num_qubits
    for log2 in args.log2_sizes:
        size = 1 << log2
        unpacked = wide_shells(n, size - args.fillers, np.random.default_rng(0))
        packed = PauliSumXZ.pack_states(unpacked)
        del unpacked
        states_u = jax.block_until_ready(uniquify_states(_pad_states(packed, size), size))
        real = len(packed)
        for pat in args.patterns:
            ham = PauliSumXZ.from_paulisum(xxz(n, 0.5, *patterns(n)[pat]))
            rng = np.random.default_rng(1)
            vec = rng.normal(size=size).astype(np.asarray(ham.c).dtype)
            vec[real:] = 0  # zero on fillers, as every solver vector is
            vec = jnp.asarray(vec)

            start = time.perf_counter()
            want = jax.block_until_ready(
                apply_h(vec, states=states_u, xsignatures=ham.x, zsignatures=ham.z, coeffs=ham.c)
            )
            t_ref = time.perf_counter() - start
            scale = float(jnp.max(jnp.abs(want)))
            line = f"n={n} ({states_u.shape[1]} B) {pat} 2^{log2} ({real} states, {ham.x.shape[0]} groups):"
            line += f" onthefly {t_ref:.1f} s"
            pairs = sm._group_pairs(ham, states_u)
            connected = sum(len(i) > 0 for i, _ in pairs.values())
            line += f", {sum(len(i) for i, _ in pairs.values())} pairs in {connected}/{len(pairs)} groups"
            for name, build, apply in [
                ("pairs", sm._sparse_operator, sm._apply_pairs),
                ("bcsr", sm._bcsr_operator, sm._apply_bcsr),
            ]:
                operator = build(ham, states_u, pairs)
                got = jax.block_until_ready(jax.jit(apply)(vec, *operator))
                line += (
                    f"; {name} max|diff|/max|Hv| {float(jnp.max(jnp.abs(got - want))) / scale:.1e}"
                )
                del operator, got
            print(line, flush=True)
