r"""Thick-restart Lanczos for the lowest eigenpair, in JAX: a Krylov--Schur prototype for ``poc/fulqrum.md``.

One matvec per step, against ``ground_locg``'s three per iteration. The basis is one ``(m + 1, N)``
array: rows ``0..m-1`` span the Krylov space, row ``m`` holds the next direction ``f``, and rows not yet
reached are zero, so projecting against the whole array is projecting against the filled part. Each step
orthogonalizes by classical Gram--Schmidt twice, as ``ground_locg``'s two passes, and fills one column and
row of the Hermitian projection ``H`` directly from the coefficients, so ``H`` is Hermitian by construction.
After ``m`` vectors, ``eigh`` on the small ``H`` gives Ritz pairs; the ``keep`` lowest are kept as the new
basis head and ``f`` follows them, with the arrowhead coupling

.. math::

    A x_i = \theta_i x_i + \beta\, y_{m-1,i}\, f, \qquad H_{\mathrm{keep},i} = \beta\, y_{m-1,i},

and the expansion resumes at row ``keep``. Convergence is the Ritz estimate
:math:`|\beta\, y_{m-1,0}| < \mathrm{rtol}\cdot(|\theta| + \|Ax\|)`, :math:`\|Ax\| \approx
\sqrt{\theta^2 + r^2}` -- ``ground_locg``'s test, read from the recurrence rather than a recomputed
residual, so a caller must recompute it (``poc/lanczos_vs_locg.py`` does; ``sqd`` always would).

Not in the library: no mesh, no batch, no float32 study, no zero-``\beta`` restart beyond a guard.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np


def _extend(matvec, args, basis, proj, start, m):
    """Steps ``start..m-1``: each one matvec, two Gram-Schmidt passes, a column and row of ``proj``."""

    def step(j, carry):
        basis, proj = carry
        w = matvec(basis[j], *args)
        # conj(V @ conj(w)), not conj(V) @ w: the latter materializes a conjugated copy of the basis.
        h = jnp.conj(basis @ w.conj())  # rows past j are zero, so this is the filled part only
        w = w - h @ basis
        again = jnp.conj(basis @ w.conj())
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
    """``(basis, proj, theta, estimate)``: the ``keep`` lowest Ritz vectors, then ``f``, then zeros."""
    theta, y = jnp.linalg.eigh(proj[:m, :m])
    beta = proj[m, m - 1].real
    coupling = beta * y[m - 1, :keep]
    # One product, rows: the kept Ritz vectors, then f, then zeros; an in-place form copied the basis.
    mix = (
        jnp.zeros((m + 1, m + 1), basis.dtype).at[:keep, :m].set(y[:, :keep].T).at[keep, m].set(1.0)
    )
    new = mix @ basis
    restarted = jnp.zeros_like(proj).at[jnp.arange(keep), jnp.arange(keep)].set(theta[:keep])
    restarted = restarted.at[keep, :keep].set(coupling).at[:keep, keep].set(coupling.conj())
    return new, restarted, theta[0], jnp.abs(coupling[0])


@functools.partial(jax.jit, static_argnames=("matvec", "m", "keep", "max_matvecs"))
def lanczos_ground(matvec, x0, args=(), m=8, keep=3, max_matvecs=4000, rtol=None):
    """``(theta, x, matvecs, converged, estimate)`` for the lowest eigenpair of Hermitian ``matvec``."""
    if not 1 <= keep < m:
        raise ValueError(f"need 1 <= keep < m, got keep={keep}, m={m}")
    rtol = 4 * np.finfo(x0.real.dtype).eps if rtol is None else rtol
    basis = jnp.zeros((m + 1, x0.shape[-1]), x0.dtype).at[0].set(x0 / jnp.linalg.norm(x0))
    proj = jnp.zeros((m + 1, m + 1), x0.dtype)

    def done(theta, estimate):
        return estimate < rtol * (jnp.abs(theta) + jnp.sqrt(theta**2 + estimate**2))

    # One loop owns the basis: a first cycle outside it left three copies of the basis live (XLA).
    state = (
        basis,
        proj,
        jnp.asarray(jnp.inf, x0.real.dtype),
        jnp.asarray(jnp.inf, x0.real.dtype),
        0,
    )

    def cond(s):
        first = s[4] == 0
        return first | (~done(s[2], s[3]) & (s[4] + (m - keep) <= max_matvecs))

    def body(s):
        basis, proj, _, _, count = s
        start = jnp.where(count == 0, 0, keep)
        basis, proj = _extend(matvec, args, basis, proj, start, m)
        basis, proj, theta, estimate = _restart(basis, proj, m, keep)
        return basis, proj, theta, estimate, count + (m - start)

    basis, _, theta, estimate, count = jax.lax.while_loop(cond, body, state)
    return theta, basis[0], count, done(theta, estimate), estimate
