r"""Thick-restart Lanczos for the lowest eigenpair, in JAX: a Krylov--Schur prototype for ``lanczos.md``.

One matvec per step, against ``ground_locg``'s three per iteration. The basis is one ``(m + 1, N)``
array: rows ``0..m-1`` span the Krylov space and row ``m`` holds the next direction ``f``. Rows past the
current step are stale and masked out of each projection, so a restart writes only its ``keep + 1`` head
rows and the solve holds ``m + 3`` vectors (XLA).

Each step orthogonalizes by classical Gram--Schmidt twice, as ``ground_locg``'s two passes, and fills
one column and row of the Hermitian projection ``H`` from the coefficients. After ``m`` vectors, ``eigh`` on the small ``H`` gives Ritz pairs; the ``keep``
lowest become the basis head and ``f`` follows them, with the arrowhead coupling

.. math::

    A x_i = \theta_i x_i + \beta\, y_{m-1,i}\, f, \qquad H_{\mathrm{keep},i} = \beta\, y_{m-1,i},

and the expansion resumes at row ``keep``. Convergence is ``ground_locg``'s test,
:math:`\|r\| < \mathrm{rtol}\cdot(|\theta| + \|Ax\|)`. The Ritz estimate :math:`|\beta\, y_{m-1,0}|` only
nominates: with ``verify`` (the default) one matvec recomputes :math:`r` and decides, and a failed check
restarts from the Ritz vector alone. The estimate alone overclaims 2--4x near the float32 floor, and
without the restart the verified solve stalls above it (``lanczos.md`` §4).

Under a mesh the basis is partitioned along ``x0``'s axis and the projection coefficients replicated
(``lanczos.md`` §5). Not in the library: no batch, no zero-``\beta`` restart beyond a guard.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np


def _extend(matvec, args, basis, proj, start, m, coeffs=None):
    """Steps ``start..m-1``: each one matvec, two Gram-Schmidt passes, a column and row of ``proj``."""
    rows = jnp.arange(basis.shape[0])

    def step(j, carry):
        basis, proj = carry
        w = matvec(basis[j], *args)
        live = rows <= j  # rows past j are stale, masked rather than zeroed

        def project(w):
            # conj(V @ conj(w)), not conj(V) @ w: the latter materializes a conjugated copy of the basis.
            return jnp.where(live, jnp.conj(jnp.matmul(basis, w.conj(), out_sharding=coeffs)), 0.0)

        h = project(w)
        w = w - h @ basis
        again = project(w)
        w = w - again @ basis
        h = (h + again)[:m]
        proj = proj.at[:m, j].set(h).at[j, :m].set(h.conj()).at[j, j].set(h[j].real)
        beta = jnp.linalg.norm(w)
        proj = proj.at[j + 1, j].set(beta).at[j, j + 1].set(beta)
        basis = basis.at[j + 1].set(
            jnp.where(beta > 0.0, w / jnp.where(beta > 0.0, beta, 1.0), 0.0)
        )
        return basis, proj

    return jax.lax.fori_loop(start, m, step, (basis, proj))


def _restart(basis, proj, m, keep):
    """``(basis, proj, theta, estimate)``: the ``keep`` lowest Ritz vectors, then ``f``; later rows stale."""
    theta, y = jnp.linalg.eigh(proj[:m, :m])
    beta = proj[m, m - 1].real
    coupling = beta * y[m - 1, :keep]
    # Only the keep new rows are a temporary: a whole-basis product held the old and new basis at once.
    ritz = (
        jnp.zeros((keep, m + 1), basis.dtype).at[:, :m].set(y[:, :keep].T) @ basis
    )  # not basis[:m]
    basis = jax.lax.dynamic_update_slice_in_dim(basis, jnp.concatenate([ritz, basis[m:]]), 0, 0)
    restarted = jnp.zeros_like(proj).at[jnp.arange(keep), jnp.arange(keep)].set(theta[:keep])
    restarted = restarted.at[keep, :keep].set(coupling).at[:keep, keep].set(coupling.conj())
    return basis, restarted, theta[0], jnp.abs(coupling[0])


@functools.partial(jax.jit, static_argnames=("matvec", "m", "keep", "max_matvecs", "verify"))
def lanczos_ground(matvec, x0, args=(), m=8, keep=3, max_matvecs=4000, rtol=None, verify=True):
    """``(theta, x, matvecs, converged, residual)`` for the lowest eigenpair of Hermitian ``matvec``."""
    if not 1 <= keep < m:
        raise ValueError(f"need 1 <= keep < m, got keep={keep}, m={m}")
    real = x0.real.dtype
    rtol = 4 * np.finfo(real).eps if rtol is None else rtol
    # The basis rows partition like x0 on a mesh; a bare zeros() is replicated and the update raises.
    sharding = coeffs = None
    if not jax.sharding.get_abstract_mesh().empty:
        sharding = jax.sharding.PartitionSpec(None, *jax.typeof(x0).sharding.spec)
        coeffs = jax.sharding.PartitionSpec()  # the m + 1 projections: one all-reduce, replicated
    basis = jnp.zeros((m + 1, x0.shape[-1]), x0.dtype, out_sharding=sharding)
    basis = basis.at[0].set(x0 / jnp.linalg.norm(x0))
    proj = jnp.zeros((m + 1, m + 1), x0.dtype)

    def done(theta, resid, ax_norm):
        return resid < rtol * (jnp.abs(theta) + ax_norm)

    def recompute(basis, theta):
        x = basis[0]
        ax = matvec(x, *args)
        norm = jnp.linalg.norm(x)
        return jnp.linalg.norm(ax - theta * x) / norm, jnp.linalg.norm(ax) / norm, 1

    # One loop owns the basis: a first cycle outside it left three copies of the basis live (XLA).
    inf = jnp.asarray(jnp.inf, real)
    state = (basis, proj, inf, inf, inf, 0, False)

    def cond(s):
        first = s[5] == 0
        return first | (~done(*s[2:5]) & (s[5] + m + 1 <= max_matvecs))

    def body(s):
        basis, proj, *_, count, fresh = s
        # A failed verification restarts from the Ritz vector alone, dropping the recurrence's history.
        basis = basis.at[0].multiply(jnp.where(fresh, 1.0 / jnp.linalg.norm(basis[0]), 1.0))
        start = jnp.where((count == 0) | fresh, 0, keep)
        basis, proj = _extend(matvec, args, basis, proj, start, m, coeffs)
        basis, proj, theta, estimate = _restart(basis, proj, m, keep)
        resid, ax_norm, extra = estimate, jnp.sqrt(theta**2 + estimate**2), 0
        if verify:  # the estimate only nominates; a recomputed residual decides
            resid, ax_norm, extra = jax.lax.cond(
                done(theta, resid, ax_norm),
                recompute,
                lambda *_: (resid, ax_norm, 0),
                basis,
                theta,
            )
        fresh = (extra == 1) & ~done(theta, resid, ax_norm)
        return basis, proj, theta, resid, ax_norm, count + (m - start) + extra, fresh

    basis, _, theta, resid, ax_norm, count, _ = jax.lax.while_loop(cond, body, state)
    return theta, basis[0], count, done(theta, resid, ax_norm), resid
