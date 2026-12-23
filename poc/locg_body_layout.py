"""A/B of ``ground_locg``'s loop body over a stacked basis, and where its full-length writes go.

The idea was to carry ``[x, y, p]`` as one ``(3, N)`` buffer, so the Gram matrix and the update read
it in fewer passes. Arms keep ``body()``'s arithmetic and every guard, and change only the grouping:

- ``shipped``: ``rqutils.ground_locg._body``, unchanged.
- ``stacked``: a ``(3, N)`` carry ``W`` updated in place; the batched matvec reads ``W[1:]``; every
  inner product is a ``jnp.sum`` over the last axis, never a ``dot`` (``NOTES.md``,
  "``_subtract_projections``: why not a matmul").
- ``dot``: ``stacked`` with ``dot_general`` inner products, the banned summation order, as a bound.
- ``pair``: a ``(2, N)`` ``[x, y]`` carry rebuilt each iteration, never updated in place.

All arms share one fixed-iteration driver after the library's seed steps, so only the loop body
differs. Time per iteration is ``(T(150) - T(50)) / 100`` at ``atol = rtol = 0``, warm and interleaved,
with a paired win count against ``shipped``. Each arm is its own function with arrays as arguments,
and the lowered texts must be pairwise distinct. Validation per arm: θ, the honesty ratio
``TRUE||r|| / reported||r||``, ``|<x|y>|`` and ``temp_size_in_bytes``. ``--hlo`` adds the loop
body's full-length writes per iteration, weighted by element count, and the shipped body's fusions
by root op. ``--operator diag`` (``d * v``) isolates the vector work; ``bcsr`` is the n=60 ``xxz``
``type1`` fixture of ``poc/eigenpair_check_scale.py``. Record: ``NOTES.md``, "a stacked ``(3, N)``
basis does not cut the vector work".

Run: uv run python poc/locg_body_layout.py [--log2 21] [--rounds 5] [--operator diag|bcsr]
     [--arms shipped stacked dot pair] [--hlo]
"""

import argparse
import collections
import logging
import os
import re
import statistics
import sys
import time
from typing import NamedTuple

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

ARMS = ("shipped", "stacked", "dot", "pair")
parser = argparse.ArgumentParser()
parser.add_argument("--log2", type=int, default=21)
parser.add_argument("--rounds", type=int, default=5)
parser.add_argument("--operator", choices=("diag", "bcsr"), default="diag")
parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
parser.add_argument("--hlo", action="store_true", help="count the loop body's full-length writes")


class Carry(NamedTuple):
    """The regrouped arms' loop carry: ``basis`` is ``W`` (3, N) or ``[x, y]`` (2, N)."""

    niter: jax.Array
    converged: jax.Array
    theta: jax.Array
    basis: jax.Array
    r: jax.Array
    ax: jax.Array


def inner(a, b, use_dot):
    """``<a_i | b>`` for each row of ``a`` (k, N); ``b`` is (N,) or (m, N)."""
    if use_dot:
        return jnp.conj(a) @ (b if b.ndim == 1 else b.T)
    if b.ndim == 1:
        return jnp.sum(jnp.conj(a) * b, axis=-1)
    return jnp.sum(jnp.conj(a)[:, None, :] * b[None, :, :], axis=-1)


def project_out(basis, vector, use_dot):
    """``gl._project_out`` with ``basis`` a (2, N) slice: the same 2 + 2 passes, mask and postcondition."""

    def subtract(v):
        ips = inner(basis, v, use_dot)
        return v - basis[0] * ips[0] - basis[1] * ips[1]

    for _ in range(2):
        vector = gl.normalize(subtract(vector))
    for _ in range(2):
        vector = subtract(vector)
    norm = jnp.linalg.norm(vector)
    return vector * (norm >= 0.99).astype(vector.dtype), jnp.where(norm >= 0.99, norm, 0.0)


def finish(ctx, x, y, p, sas, p_is_zero):
    """``body()`` from the exclusion bound on: Rayleigh-Ritz, the new basis, residual and test."""
    diag_xy = jnp.diagonal(sas).real[:2]
    excluded = jnp.max(diag_xy) + jnp.sum(jnp.abs(diag_xy)) + 1.0
    sas = jnp.where(p_is_zero, sas.at[2, 2].set(excluded.astype(sas.dtype)), sas)
    theta, kappa = gl.eigenpair_3x3(sas)
    tmp_s = y * kappa[1] + p * kappa[2]
    tmp_u = x * kappa[0] + tmp_s
    su = jnp.stack((tmp_s, tmp_u))
    norm_s, norm_u = jnp.sqrt(jnp.sum(jnp.real(su * jnp.conj(su)), axis=-1))
    tmp_t = tmp_s * (kappa[0] / jnp.where(norm_s == 0.0, 1.0, norm_s)) - x * norm_s
    xnext = gl.normalize(tmp_u, norm_u)
    ynext = gl.normalize(gl._reorthogonalize(tmp_t, xnext))
    axnext = ctx.matvec(xnext, *ctx.args)
    rnext = axnext - xnext * theta
    scale = jnp.linalg.norm(axnext) + jnp.abs(theta)
    met = jnp.logical_or(
        jnp.linalg.norm(rnext) < jnp.maximum(ctx.atol, ctx.rtol * scale), p_is_zero
    )
    return theta, xnext, ynext, rnext, axnext, met & jnp.isfinite(theta)


def stacked_body(ctx, state, use_dot):
    w = state.basis
    tmp_p, norm_p = project_out(w[:2], state.r, use_dot)
    w = w.at[2].set(gl.normalize(tmp_p, norm_p))
    ayp = ctx.matvec(w[1:], *ctx.args)
    # _compute_sas's entries: the lower triangle and diagonal of <v_i | A v_j>.
    full = jnp.concatenate((inner(w, state.ax, use_dot)[:, None], inner(w, ayp, use_dot)), axis=1)
    low = jnp.tril(full, -1)
    sas = low + jnp.conj(low).T + jnp.diag(jnp.diagonal(full))
    theta, x, y, r, ax, converged = finish(ctx, w[0], w[1], w[2], sas, norm_p == 0.0)
    return Carry(state.niter + 1, converged, theta, w.at[0].set(x).at[1].set(y), r, ax)


def pair_body(ctx, state):
    x, y = state.basis[0], state.basis[1]
    tmp_p, norm_p = project_out(state.basis, state.r, False)
    p = gl.normalize(tmp_p, norm_p)
    ayp = ctx.matvec(jnp.stack((y, p)), *ctx.args)
    sas = gl._compute_sas((x, y, p), (state.ax, ayp[0], ayp[1]))
    theta, xn, yn, r, ax, converged = finish(ctx, x, y, p, sas, norm_p == 0.0)
    return Carry(state.niter + 1, converged, theta, jnp.stack((xn, yn)), r, ax)


def solve(arm, matvec, x0, args, iters):
    """``(theta, x, y, r)`` after the library's seed steps and ``iters`` iterations of ``arm``'s body."""
    ctx = gl._LocgContext(matvec, args, 0.0, 0.0, True, False, logging.WARNING)
    seed, _ = gl._body_iter0(ctx, gl.normalize(x0))
    s, _ = gl._body_iter1(ctx, seed.x, seed.r, seed.ax, seed.rho)
    if arm == "shipped":
        s = jax.lax.fori_loop(0, iters, lambda _, st: gl._body(ctx, st), s)
        return s.theta, s.x, s.y, s.r
    if arm == "pair":
        basis, body = jnp.stack((s.x, s.y)), pair_body
    else:
        basis = jnp.stack((s.x, s.y, jnp.zeros_like(s.x)))
        body = lambda c, st: stacked_body(c, st, arm == "dot")
    st = Carry(s.niter, s.converged, s.theta, basis, s.r, s.ax)
    st = jax.lax.fori_loop(0, iters, lambda _, t: body(ctx, t), st)
    return st.theta, st.basis[0], st.basis[1], st.r


def loop_body(text):
    """The HLO of the largest ``while`` body: one iteration of the arm's loop."""
    bodies = []
    for name in set(re.findall(r"while\(.*?body=(%?[\w.\-]+)", text)):
        start = re.search(rf"^{re.escape(name)} .*\{{$", text, re.MULTILINE)
        assert start is not None
        bodies.append(text[start.start() : text.index("\n}", start.start())])
    return max(bodies, key=len)


def writes(body, size):
    """Full-length vectors written per iteration, by op kind, each output weighted by its elements."""
    kinds = collections.Counter()
    for line in body.splitlines()[1:]:
        m = re.match(r"\s*(?:ROOT )?%\S+ = (\S+?)\s*(\S+)\(", line)
        if not m:
            continue
        shape, op = m.groups()
        dims = [[int(d) for d in g.split(",")] for g in re.findall(r"\[([\d,]+)\]", shape)]
        elems = sum(int(np.prod(d)) for d in dims if size in d)
        if elems:
            kind = re.search(r"kind=(\w+)", line) if op == "fusion" else None
            kinds[f"fusion:{kind.group(1)}" if kind else op] += elems // size
    return kinds


def fusion_roots(text, body, size):
    """The full-length fusions in ``body`` by root op, flagging those that contain a divide."""
    roots = collections.Counter()
    for line in body.splitlines():
        m = re.match(r"\s*(?:ROOT )?%\S+ = (\S+?)\s*fusion\(.*calls=(%[\w.\-]+)", line)
        if not m or str(size) not in m.group(1):
            continue
        start = text.index(f"{m.group(2)} ")
        fused = text[start : text.index("\n}", start)]
        root = re.search(r"ROOT %\S+ = \S+ (\w[\w-]*)\(", fused)
        roots[(root.group(1) if root else "?", " divide(" in fused)] += 1
    return roots


def operator(name, size, rng):
    """``(matvec, args)`` for ``--operator``."""
    if name == "diag":
        return (lambda v, d: d * v), (jnp.asarray(rng.normal(size=size)),)
    states = hamming_shells(60, size, np.random.default_rng(0))
    su = uniquify_states(_pad_states(PauliSumXZ.pack_states(states), size), size)
    ham = PauliSumXZ.from_paulisum(xxz(60, 0.5, *patterns(60)["type1"]))
    return sm._apply_bcsr, tuple(sm._bcsr_operator(ham, su))


def timed(f, *a):
    start = time.perf_counter()
    jax.block_until_ready(f(*a))
    return time.perf_counter() - start


def main():
    opts = parser.parse_args()
    size = 1 << opts.log2
    rng = np.random.default_rng(1)
    x0 = jnp.asarray(rng.normal(size=size) + 1j * rng.normal(size=size))
    matvec, args = operator(opts.operator, size, rng)
    arms = ["shipped", *(a for a in opts.arms if a != "shipped")]
    print(f"2^{opts.log2} {opts.operator}, {opts.rounds} interleaved rounds, jax {jax.__version__}")

    fns = {
        (arm, it): jax.jit(lambda x, *a, arm=arm, it=it: solve(arm, matvec, x, a, it))
        for arm in arms
        for it in (50, 150)
    }
    lowered = {arm: fns[arm, 150].lower(x0, *args) for arm in arms}
    assert len({lw.as_text() for lw in lowered.values()}) == len(arms), (
        "two arms lowered identically"
    )
    for arm in arms:
        compiled = lowered[arm].compile()
        theta, x, y, r = fns[arm, 150](x0, *args)
        reported = float(jnp.linalg.norm(r))
        true = float(jnp.linalg.norm(matvec(x, *args) - theta * x))
        temp = compiled.memory_analysis().temp_size_in_bytes / 2**20  # ty: ignore[missing-union-attribute]
        print(
            f"{arm:8s} theta {float(theta):.15f}  ||r|| {reported:.3e}  honesty {true / reported:.4f}  "
            f"|<x|y>| {float(jnp.abs(jnp.vdot(x, y))):.1e}  temp {temp:.0f} MiB",
            flush=True,
        )
        if opts.hlo:
            text = compiled.as_text()
            body = loop_body(text)
            kinds = writes(body, size)
            print(f"         writes/iter {sum(kinds.values())}: {dict(kinds)}")
            if arm == "shipped":
                for (root, div), n in sorted(
                    fusion_roots(text, body, size).items(), key=lambda kv: -kv[1]
                ):
                    print(
                        f"         {n:3d} fusions rooted at {root}{' (contains a divide)' if div else ''}"
                    )

    per = {arm: [] for arm in arms}
    for _ in range(opts.rounds):
        for arm in arms:
            per[arm].append(
                (timed(fns[arm, 150], x0, *args) - timed(fns[arm, 50], x0, *args)) / 100
            )
    base = per["shipped"]
    for arm in arms:
        ts = per[arm]
        wins = sum(t < b for t, b in zip(ts, base))
        print(
            f"{arm:8s} {min(ts) * 1e3:6.2f} ms/iter min, {statistics.median(ts) * 1e3:6.2f} median; "
            f"{min(base) / min(ts):.3f}x min vs shipped, faster {wins}/{opts.rounds}"
        )


if __name__ == "__main__":
    main()
