r"""``ground_locg`` with carried images and a verified decision: the reopened ``Ax``-reuse shape.

``NOTES.md``, "Reusing ``Ax``", closed cutting ``body()``'s three matvecs because the residual formed from
carried images overclaims (59x in float32), and named one shape unmeasured: *full* replacement on a rare
trigger. ``solver.py`` met the same defect and was fixed by exactly that shape -- the carried
residual only nominates, a fresh matvec decides, and a failed check rebuilds every image -- so this is
that fix applied to ``ground_locg``. ``fresh`` is how many images each iteration computes:

* ``3``: ``A y``, ``A p``, ``A x_next`` -- ``ground_locg`` itself, rebuilt from its own steps, as the
  check that the rebuild is faithful (its iteration count must match the library's).
* ``2``: ``A y`` and ``A p`` batched; ``A x_next`` carried as :math:`(\kappa_0 Ax + \kappa_1 Ay +
  \kappa_2 Ap)/\|u\|`` -- the closed 3->2.
* ``1``: ``A p`` only; ``A x_next`` and ``A y_next`` both carried, every linear step that forms
  ``x_next`` and ``y_next`` (the two re-orthogonalization passes included) applied to the images too.

With ``verify``, a nominated convergence costs one fresh ``A x``; a failure costs a fresh ``A y`` as well
and replaces all three carried quantities (``Ax``, ``Ay``, ``r``) before the next step. The seed steps and
the Chebyshev prefilter are the library's (``_body_iter0``, ``_body_iter1``, ``_chebyshev_prefilter``).

Not ``ground_locg``'s contract: no ``atol``, no ``debug``, no mesh check, no zero-``xinit`` handling.
"""

import functools
import logging
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import rqutils.ground_locg as gl


class _State(NamedTuple):
    niter: jax.Array
    converged: jax.Array
    theta: jax.Array
    x: jax.Array
    y: jax.Array
    r: jax.Array
    ax: jax.Array
    ay: jax.Array
    count: jax.Array


def _step(matvec, args, rtol, fresh, verify, s):
    """One iteration of ``ground_locg``'s ``_body``, carrying ``fresh``-dependent images."""
    x, y, r, ax = s.x, s.y, s.r, s.ax
    tmp_p, norm_p = gl._project_out((x, y), r)
    p_is_zero = norm_p == 0.0
    tmp_p = gl.normalize(tmp_p, norm_p)
    if fresh == 1:
        ay, ap = s.ay, matvec(tmp_p, *args)
    else:
        ay, ap = matvec(jnp.stack((y, tmp_p)), *args)
    count = s.count + (1 if fresh == 1 else 2)
    sas = gl._compute_sas((x, y, tmp_p), (ax, ay, ap))
    diag_xy = jnp.diagonal(sas).real[:2]
    excluded = jnp.max(diag_xy) + jnp.sum(jnp.abs(diag_xy)) + 1.0
    sas = jnp.where(p_is_zero, sas.at[2, 2].set(excluded.astype(sas.dtype)), sas)
    theta, kappa = gl.eigenpair_3x3(sas)
    tmp_s, as_ = y * kappa[1] + tmp_p * kappa[2], ay * kappa[1] + ap * kappa[2]
    tmp_u, au = x * kappa[0] + tmp_s, ax * kappa[0] + as_
    su = jnp.stack((tmp_s, tmp_u))
    norm_s, norm_u = jnp.sqrt(jnp.sum(jnp.real(su * jnp.conj(su)), axis=-1))
    c = kappa[0] / jnp.where(norm_s == 0.0, 1.0, norm_s)
    tmp_t, at = tmp_s * c - x * norm_s, as_ * c - ax * norm_s
    xnext = gl.normalize(tmp_u, norm_u)
    if fresh == 3:
        axnext = matvec(xnext, *args)
        count = count + 1
    else:
        axnext = gl.normalize(au, norm_u)
    for _ in range(2):  # gl._reorthogonalize, its coefficients applied to the images too
        ip = jnp.sum(xnext.conjugate() * tmp_t)
        tmp_t, at = tmp_t - xnext * ip, at - axnext * ip
    norm_t = jnp.linalg.norm(tmp_t)
    ynext, aynext = gl.normalize(tmp_t, norm_t), gl.normalize(at, norm_t)
    rnext = axnext - xnext * theta

    def passes(r, axv):
        return (jnp.linalg.norm(r) < rtol * (jnp.linalg.norm(axv) + jnp.abs(theta))) | p_is_zero

    met = passes(rnext, axnext)
    if verify and fresh < 3:

        def check(_):
            ax_f = matvec(xnext, *args)
            r_f = ax_f - xnext * theta
            ok = passes(r_f, ax_f)
            ay_f = jax.lax.cond(ok, lambda: aynext, lambda: matvec(ynext, *args))
            return ok, ax_f, ay_f, r_f, jnp.where(ok, 1, 2)

        met, axnext, aynext, rnext, extra = jax.lax.cond(
            met & jnp.isfinite(theta),
            check,
            lambda _: (jnp.zeros_like(met), axnext, aynext, rnext, 0),
            None,
        )
        count = count + extra
    return _State(
        s.niter + 1, met & jnp.isfinite(theta), theta, xnext, ynext, rnext, axnext, aynext, count
    )


@functools.partial(jax.jit, static_argnames=("matvec", "fresh", "verify", "maxiter", "prefilter"))
def locg_reuse(
    matvec, x0, args, hi=None, fresh=1, verify=True, maxiter=2000, rtol=None, prefilter=(32, 2)
):
    """``(theta, x, matvecs, converged)``; ``hi`` is ``prefilter``'s bound on ``lambda_max``."""
    rtol = 4 * np.finfo(x0.real.dtype).eps if rtol is None else rtol
    x0 = gl.normalize(x0)
    count = 0
    degree, cycles = prefilter or (0, 0)
    if degree > 1 and cycles > 0:  # ground_locg's gate
        if hi is None:
            raise ValueError("prefilter needs hi, a true upper bound on lambda_max")
        x0 = gl._chebyshev_prefilter(matvec, args, x0, degree, cycles, hi)
        count = degree * cycles
    ctx = gl._LocgContext(
        matvec, args, atol=0.0, rtol=rtol, batch_matvec=True, debug=False, log_level=logging.WARNING
    )
    seed, _ = gl._body_iter0(ctx, x0)
    first, _ = gl._body_iter1(ctx, seed.x, seed.r, seed.ax, seed.rho)
    ay = matvec(first.y, *args) if fresh == 1 else jnp.zeros_like(first.y)
    count += 3 + (fresh == 1)
    state = _State(*first, ay=ay, count=jnp.asarray(count))
    state = jax.lax.while_loop(
        lambda s: (s.niter < maxiter) & ~s.converged & jnp.isfinite(s.theta),
        lambda s: _step(matvec, args, rtol, fresh, verify, s),
        state,
    )
    return state.theta, state.x, state.count, state.converged
