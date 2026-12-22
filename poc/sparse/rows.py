"""The ``"pairs"`` operator by row, for ``rows_solve.py`` and ``rows_study.py``: every arm but ``pairs`` reads it.

Row ``r`` holds both directions of every nonzero pair touching it, then its diagonal: ``src[k]`` and
``f[k] = H[r, src[k]]`` for ``k`` in ``indptr[r]:indptr[r + 1]``, which is CSR. Rows are independent, so a matvec
gathers and needs no scatter. ``poc/sparse/cpu-kernels.md`` §1 and §4.
"""

import functools
import itertools
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

import rqutils.sqd._solve as solve_mod
from rqutils.sqd._diagonal import get_diagonal
from rqutils.sqd._sparse import _CHUNK, _entry_factors

#: ``sqd``'s defaults, which every arm uses and ``_checked_eigval`` checks against.
TOLS = {"maxiter": 1000, "atol": 0.0, "rtol": None, "prefilter": (32, 2)}
#: Each solve's LOBPCG iteration count, appended on the host once :func:`count_iterations` has run.
ITERATIONS = []


def count_iterations():
    """Wraps the library's ``ground_locg`` so every solve appends its iteration count to :data:`ITERATIONS`."""
    inner = solve_mod.ground_locg

    def counted(*args, **kwargs):
        out = inner(*args, **kwargs)
        jax.debug.callback(lambda niter: ITERATIONS.append(int(niter)), out[2])
        return out

    solve_mod.ground_locg = counted  # ty: ignore[invalid-assignment]


@functools.cache
def runner(apply):
    """``_run_sparse`` single-device, jitted, with ``apply(vec, d0, *more)`` as the matvec."""

    @jax.jit(static_argnames=["maxiter", "prefilter"])
    def run(hamiltonian, states_u, d0, *more, maxiter, atol, rtol, prefilter):
        return solve_mod._solve(
            hamiltonian, states_u, apply, (d0, *more), lambda: d0, None, None,
            return_eigvec=True, maxiter=maxiter, atol=atol, rtol=rtol, prefilter=prefilter,
            log_level=logging.WARNING, check_residual=False,
        )  # fmt: skip

    return run


@jax.jit
def _by_row(rows, cols, vals):
    order = jnp.argsort(rows, stable=True)
    return cols[order], vals[order]


def diagonal(hamiltonian, states_u):
    """``d0``, the identity group's diagonal, as ``_sparse_operator`` builds it, on the host."""
    if int(hamiltonian.identity_first):
        z, c = jnp.asarray(hamiltonian.z), jnp.asarray(hamiltonian.c)
        return np.asarray(get_diagonal(z[0], c[0], states_u))
    return np.zeros(states_u.shape[0], np.asarray(hamiltonian.c).dtype)


def layout(hamiltonian, states_u, pairs, place="groups", times=None):
    """``(d0, indptr, src, f)`` from ``pairs`` (``_group_pairs``' output), each factor computed once.

    ``place="groups"`` fills the rows group by group with a running counter per row: no sort, since a state is
    in at most one pair per X group. ``"sort"`` sorts every directed entry by row on the device instead, which
    measured slower (§4). Order within a row differs between the two; the entries do not. A ``times`` dict
    receives each stage's seconds.
    """
    clock = [time.perf_counter()]

    def stage(name):
        if times is not None:
            times[name] = times.get(name, 0.0) + time.perf_counter() - clock[0]
        clock[0] = time.perf_counter()

    n = states_u.shape[0]
    z, c = jnp.asarray(hamiltonian.z), jnp.asarray(hamiltonian.c)
    d0 = diagonal(hamiltonian, states_u)
    stage("diagonal")
    coeffs = np.asarray(hamiltonian.c)
    kmax = max((int(np.count_nonzero(coeffs[g])) for g in pairs), default=1)
    groups = list(pairs)
    sizes = np.array([len(pairs[g][0]) for g in groups], np.int64)
    m = int(sizes.sum())
    length = max(-(-m // _CHUNK), 1) * _CHUNK  # padding: i = j = n - 1, a zero factor
    i, j, g = (np.full(length, fill, np.int32) for fill in (n - 1, n - 1, 0))
    if m:
        np.concatenate([pairs[q][0] for q in groups], out=i[:m])
        np.concatenate([pairs[q][1] for q in groups], out=j[:m])
        g[:m] = np.repeat(np.asarray(groups, np.int32), sizes)
    chunks = (jnp.asarray(a.reshape(-1, _CHUNK)) for a in (i, j, g))
    fac = np.asarray(_entry_factors(*chunks, z, c, states_u, kmax)).ravel()[:m]
    stage("factors")
    keep = fac != 0
    degree = np.bincount(i[:m][keep], minlength=n) + np.bincount(j[:m][keep], minlength=n) + 1
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(degree, out=indptr[1:])
    stage("counts")
    if place == "sort":
        gi, gj, gf = i[:m][keep], j[:m][keep], fac[keep]
        diag = np.arange(n, dtype=np.int32)
        rows, cols = np.concatenate([gi, gj, diag]), np.concatenate([gj, gi, diag])
        src, f = _by_row(*map(jnp.asarray, (rows, cols, np.concatenate([gf, gf.conj(), d0]))))
        src, f = np.asarray(src), np.asarray(f)
        stage("placement")
        return d0, indptr, src, f
    src = np.empty(int(indptr[-1]), np.int32)
    f = np.empty(int(indptr[-1]), fac.dtype)
    nxt = indptr[:-1].copy()  # each row's next free slot
    edges = np.concatenate([[0], np.cumsum(sizes)])
    for a, b in itertools.pairwise(edges):
        k = keep[a:b]
        gi, gj, gf = i[a:b][k], j[a:b][k], fac[a:b][k]
        rows = np.concatenate([gi, gj])  # distinct within a group
        pos = nxt[rows]
        nxt[rows] += 1
        src[pos], f[pos] = np.concatenate([gj, gi]), np.concatenate([gf, gf.conj()])
    src[nxt], f[nxt] = np.arange(n), d0  # the diagonal last
    stage("placement")
    return d0, indptr, src, f


def bcsr_arrays(rows):
    """``layout``'s ``(data, indices, indptr)`` on the device, int32 indices, for :func:`apply_bcsr`."""
    _, indptr, src, f = rows
    return jnp.asarray(f), jnp.asarray(src), jnp.asarray(indptr.astype(np.int32))


def apply_bcsr(vec, data, indices, indptr):
    """``H @ vec`` over the last axis as a ``BCSR`` product, which lowers to jaxlib's CSR kernel on CPU."""
    n = indptr.shape[0] - 1
    return (jsparse.BCSR((data, indices, indptr), shape=(n, n)) @ vec.T).T


def solve_bcsr(vec, d0, *bcsr):
    """:func:`apply_bcsr` as :func:`runner`'s ``apply``: ``d0`` rides in ``args`` for the initial vector."""
    del d0  # the matrix holds the diagonal
    return apply_bcsr(vec, *bcsr)
