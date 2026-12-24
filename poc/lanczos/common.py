"""The fixture ``solvers.py`` and ``honesty.py`` share: ``sqd``'s ``"bcsr"`` operator, its start vector and residual.

n-qubit open XXZ on Hamming shells (``poc/eigenpair_check_scale.py``), built as ``sqd`` builds its
``"bcsr"`` operator, so every solver applies the same matrix. Enables x64 on import.
"""

import os
import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.sqd._sparse as sm
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, uniquify_states
from rqutils.sqd._core import _sqd_inputs

apply = sm._apply_bcsr


def add_fixture_args(parser, log2_sizes):
    parser.add_argument("--num-qubits", type=int, default=60)
    parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--log2-sizes", type=int, nargs="+", default=log2_sizes)


def operator(n, delta, pattern, log2):
    """``(args, hi)``: the ``"bcsr"`` operator ``(d0, data, indices, indptr)`` and the bound ``sum |c_k|``."""
    ham = PauliSumXZ.from_paulisum(xxz(n, delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, size = _sqd_inputs(ham, states, None, False, Matvec.BCSR, 0.0, None, (32, 2))
    states_u = uniquify_states(states_p, size)
    args = tuple(
        sm._bcsr_operator(ham, states_u, sm._group_pairs(ham, states_u), jax.sharding.get_mesh())
    )
    return jax.block_until_ready(args), float(np.abs(np.asarray(ham.c)).sum())


def uniform(args):
    """The normalized all-ones start vector (Fulqrum's ``v0``) in the operator's dtype."""
    size = args[3].shape[0] - 1
    return (jnp.ones(size) / np.sqrt(size)).astype(args[1].dtype)  # a numpy-scalar divide widens it


def residual(args, theta, x):
    """``(||Ax - theta x|| / ||x||, ||Ax|| / ||x||)`` in ``x``'s and ``args``' precision."""
    ax = jax.jit(apply)(jnp.asarray(x), *args)
    norm = jnp.linalg.norm(x)
    return float(jnp.linalg.norm(ax - theta * x) / norm), float(jnp.linalg.norm(ax) / norm)


def held_vectors(solve, x0, args):
    """``O(N)`` buffers a jitted ``solve(x0, args)`` holds: XLA's temp plus arguments, less the operator."""
    stats = solve.lower(x0, args).compile().memory_analysis()
    held = stats.temp_size_in_bytes + stats.argument_size_in_bytes
    return (held - sum(a.nbytes for a in args)) / x0.nbytes
