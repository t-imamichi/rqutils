"""What ``solvers.py`` and ``honesty.py`` share: ``sqd``'s ``"bcsr"`` operator and the three solvers' arms.

n-qubit open XXZ on Hamming shells (``poc/eigenpair_check_scale.py``), built as ``sqd`` builds its
``"bcsr"`` operator, so every solver applies the same matrix. Every arm is ``arm(x0, args, hi, rtol)``
returning ``(theta, x, matvecs, converged, estimate)``. Enables x64 on import.
"""

import math
import os
import sys

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # poc/
from eigenpair_check_scale import hamming_shells, patterns, xxz
from locg_reuse import locg_reuse
from solver import lanczos_ground

import rqutils.sqd._sparse as sm
from rqutils.ground_locg import ground_locg
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, uniquify_states
from rqutils.sqd._core import _sqd_inputs

apply = sm._apply_bcsr
apply_jit = jax.jit(apply)


def add_fixture_args(parser, log2_sizes):
    parser.add_argument("--num-qubits", type=int, default=60)
    parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--log2-sizes", type=int, nargs="+", default=log2_sizes)


def operator(n, delta, pattern, log2):
    """``(args, hi)``: the ``"bcsr"`` operator ``(d0, data, indices, indptr)`` and the bound ``sum |c_k|``."""
    ham = PauliSumXZ.from_paulisum(xxz(n, delta, *patterns(n)[pattern]))
    states = hamming_shells(n, 1 << log2, np.random.default_rng(0))
    ham, states_p, states_size = _sqd_inputs(
        ham, states, states_size=None, packed=False, matvec=Matvec.BCSR, atol=0.0, rtol=None,
        prefilter=(32, 2),
    )  # fmt: skip
    states_u = uniquify_states(states_p, states_size)
    pairs = sm._group_pairs(ham, states_u)
    args = tuple(sm._bcsr_operator(ham, states_u, pairs, jax.sharding.get_mesh()))
    return jax.block_until_ready(args), float(np.abs(np.asarray(ham.c)).sum())


def size(args):
    return args[3].shape[0] - 1  # indptr's length


def uniform(args):
    """The normalized all-ones start vector (Fulqrum's ``v0``) in the operator's dtype."""
    return jnp.full(size(args), 1 / math.sqrt(size(args)), args[1].dtype)


def residual(args, theta, x):
    """``(||Ax - theta x|| / ||x||, ||Ax|| / ||x||)`` in ``x``'s and ``args``' precision."""
    x = jnp.asarray(x)
    ax = apply_jit(x, *args)
    norm = jnp.linalg.norm(x)
    return float(jnp.linalg.norm(ax - theta * x) / norm), float(jnp.linalg.norm(ax) / norm)


def held_vectors(solve, x0, args):
    """``O(N)`` buffers a jitted ``solve(x0, args)`` holds: XLA's temp plus arguments, less the operator."""
    stats = solve.lower(x0, args).compile().memory_analysis()
    held = stats.temp_size_in_bytes + stats.argument_size_in_bytes
    return (held - sum(a.nbytes for a in args)) / x0.nbytes


def locg(x0, args, hi, rtol=None, prefilter=(32, 2)):
    """``ground_locg`` as ``sqd`` runs it; matvecs 3 per iteration, the seed steps' 3 and the prefilter's."""
    eigval, eigvec, iters, converged = ground_locg(
        apply, x0, args, maxiter=2000, rtol=rtol, prefilter=prefilter, prefilter_hi=hi,
        batch_matvec=True,
    )  # fmt: skip
    degree, cycles = prefilter or (0, 0)
    matvecs = 3 * iters + 3 + (degree * cycles if degree > 1 and cycles > 0 else 0)  # its gate
    return eigval, eigvec, matvecs, converged, jnp.nan


def lanczos(m, keep, verify=True):
    def run(x0, args, hi, rtol=None):
        return lanczos_ground(apply, x0, args, m=m, keep=keep, rtol=rtol, verify=verify)

    return run


def reuse(fresh, verify=True, prefilter=(32, 2)):
    def run(x0, args, hi, rtol=None):
        out = locg_reuse(
            apply, x0, args, hi, fresh=fresh, verify=verify, rtol=rtol, prefilter=prefilter
        )
        return *out, jnp.nan

    return run
