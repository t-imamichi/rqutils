# A JAX Lanczos in place of `ground_locg`

`poc/lanczos/` on branch `fulqrum`, one Apple M5 Max (6 performance + 12 efficiency cores, 64 GiB), CPU,
jax 0.12.1, 2026-12-24. The fixture is the same throughout: n=60 open XXZ (`xxz`, δ = 0.5) on Hamming-shell
subspaces, `type1` (1.9 stored entries per row) and `type2` (11.0), built by `common.py` as `sqd` builds
its `"bcsr"` operator. §11 says which script produced each number. Two tables in §3 and one remark in §4
have no committed script.

## The question

`poc/fulqrum.md` §4 found ARPACK reaching `ground_locg`'s eigenvalue in 3.9–8.0× fewer matvecs on the
same operator. Does a Lanczos written in JAX keep that lead? The questions behind that:

- Does it keep it on the device, at `ground_locg`'s memory?
- Is it honest in float32, and does it shard?
- Does the lead survive a whole `sqd()` call?

## 1. The solver

`solver.py`'s `lanczos_ground` is a Krylov–Schur thick-restart Lanczos in one jitted `while_loop`:

- **One basis array.** The basis is a single `(M + 1, N)` array. Each step makes one matvec and
  orthogonalizes by classical Gram–Schmidt twice, as `ground_locg` re-orthogonalizes twice.
- **Restart.** After `M` vectors, `eigh` on the `M × M` projection gives Ritz pairs. The `K` lowest become
  the basis head, joined by an arrowhead coupling to the next direction, and the expansion resumes at row
  `K`. `jlM:K` names an arm.
- **Convergence** is `ground_locg`'s test, `‖r‖ < rtol·(|θ| + ‖Ax‖)`, at 4 eps by default. The Ritz
  estimate `|β y_{M−1,0}|` only nominates convergence. One fresh matvec recomputes `r` and decides
  (`verify`), and a failed check restarts from the Ritz vector alone (§4 has why).

## 2. Matvecs and time on one operator

`solvers.py --ncv 8 20`. Every arm applies the same `"bcsr"` operator from the same uniform start vector.
`locg` is `ground_locg` as `sqd` runs it (`batch_matvec`, `rtol` 4 eps). Times are the medians of 5
interleaved warm rounds, and there is no host copy per matvec, unlike ARPACK's in `poc/fulqrum.md` §4.

| case | `locg` + prefilter | `jl6:2` | `jl8:3` | `jl12:4` | `eigsh20` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^19` | 238 mv, 0.528 s | 63 mv, 1.65× | 59 mv, 1.50× | 53 mv, 1.22× | 61 mv, 0.93× |
| `type1` `2^21` | 331 mv, 2.201 s | 63 mv, 2.02× | 59 mv, 1.75× | 61 mv, 1.19× | 61 mv, 1.06× |
| `type2` `2^19` | 460 mv, 1.195 s | 75 mv, 2.80× | 88 mv, 2.16× | 69 mv, 1.96× | 61 mv, 2.08× |
| `type2` `2^21` | 565 mv, 5.465 s | 95 mv, 2.77× | 84 mv, 2.66× | 77 mv, 2.14× | 71 mv, 2.22× |
| `O(N)` vectors | 9.0 | **9.0** | 12.0 | 17.0 | 24 (formula) |

The table gives each arm's matvecs and its speed against `locg` + prefilter. Energies agree with `locg` to
2.8e-14, and every recomputed residual (5e-15–2.9e-14) is under its own tolerance.

- **`jl6:2` is 1.65–2.80× faster than `locg` + prefilter at the same 9 vectors**, on both fixtures. So the
  matched-memory comparison `CLAUDE.md` asks for goes to Lanczos here, a regime the Davidson measurement
  (`NOTES.md`, "Davidson vs `ground_locg`") did not cover.
- **A larger `M` saves a few matvecs and loses more** to projecting against the whole basis.

## 3. Memory: `M + 3` vectors

The solve holds `M + 3` vectors by XLA's `memory_analysis` (temp plus arguments, less the operator): the
basis's `M + 1` rows and two working vectors. The compiled loop holds no basis-sized copy. Rows past the
current step are stale. They are masked out of each projection rather than zeroed, so a restart writes
only its `K + 1` head rows, in one `dynamic_update_slice`.

Four earlier forms held more vectors, each found in the optimized HLO. These were measured with a probe
script that is not committed:

| form | `jl6:2` vectors |
| --- | --- |
| first cycle outside the loop, `conj(V) @ w` | 27 at `M = 8` |
| `conj(V @ conj(w))` (no conjugated copy of the basis) | 26 at `M = 8` |
| one loop, restart as one `(M+1, M+1) @ basis` product | 14, `2(M + 1)`: old and new basis live together |
| restart writing rows in place, `basis[:M]` contracted | 20: the slice materialized, and two updates forced a copy |
| **one update of the `K + 1` head rows, the dot over the whole basis, stale rows masked** | **9** |

## 4. Float32: the Ritz estimate overclaims, and a verified solve needs a fresh restart

`honesty.py` runs the same operator and vector in complex64: 4 start vectors (uniform, 3 random complex)
on each of the 2 fixtures, at `rtol` 4, 1 and 0.5 float32 eps.

- **Honesty** is the true residual over the tolerance `converged` claims. The true residual is recomputed
  in float32 from the returned pair. Above 1, the flag is false.
- **The float64 residual** of the same pair is 0.59–1.61× the float32 one, so the verdicts below are
  about float32 arithmetic.

The table gives the worst honesty of a `converged=True` result, 8 cases per cell, at `2^16` / `2^19`:

| `rtol` | `locg` + prefilter | Lanczos, estimate only | Lanczos, `verify` + fresh restart |
| --- | --- | --- | --- |
| 4 eps | 0.94 / 0.89 | 1.03 / 0.95 | 0.85 / 0.95 |
| 1 eps | 0.93 / 0.98 | 2.69 / 3.26 | 0.99 / 1.01 |
| 0.5 eps | 1.07 / 1.06 | 3.97 / 6.52 | 1.05 / 1.00 |

No arm refused a case. Matvecs at 0.5 eps, at `2^16` / `2^19`:

- `locg`: 142–526 / 127–205.
- The verified Lanczos: 46–583 / 42–184 (`jl6:2` alone: 46–89 / 42–80).
- **The estimate alone is the `Ax`-reuse defect in another solver** (`NOTES.md`, "Reusing `Ax`"). It
  understates the true residual by up to 85× and never refuses. Near the floor it reports convergence
  2–6.5× above the tolerance, and once at 4 eps too (1.03, `jl6:2`). In float64 it overclaimed at `sqd`'s
  default: `jl8:3` on `type2` `2^19` reported converged with a residual 1.28× its tolerance.
- **Verification without the fresh restart is honest but stalls.**
  - In float32, a first `verify` refused 3–7 of 8 cases per arm at 1 eps and 7–8 of 8 at 0.5 eps. The
    residual drifted *up* to 1–2e-5 over 4000 matvecs.
  - In float64 it burned the whole budget at 3.2e-14, against a 2.9e-14 tolerance where `locg` reached
    1.9e-14.
  - Restarting from the Ritz vector alone after a failed check clears the recurrence's accumulated error.
    That float64 case then converges in 88 matvecs at 1.1e-14, and no float32 case refuses.
- **The verified solve's floor matches `ground_locg`'s**: honesty ≤ 1.05, against 1.07 at 0.5 eps. It
  costs +1 matvec per solve where the first check passes (+3%).
- **A Rayleigh-quotient θ did not lower the floor.** Taken from the verifying matvec and tried first, it
  refused one case fewer in 16 and was dropped. Its arm is not in the committed solver.

## 5. Sharding: it shards, with fewer collectives per solve

`collectives.py` uses 4 CPU virtual devices and `test/sharded/allreduce_count.py`'s tridiagonal operator
at `N = 4096`. That operator pays one `all-gather` per application, as `sqd`'s gather does, and a batched
pair pays one. The table counts collective events in each compiled `while` body:

| solver | loop body | `all-reduce` | `all-gather` | matvecs |
| --- | --- | --- | --- | --- |
| `ground_locg` (`batch_matvec`) | iteration | 12 | 2 | 3 |
| `ground_locg`, one fresh image (§6) | iteration | 12 | 1 | 1 |
| `jl6:2` | step | 3 | 1 | 1 |
| `jl6:2` | restart, around `M − K` steps | 1 | 0 | 0 |

- **What is gathered.** Every `all-gather` is the operator's `(N,)` or `(2, N)` vector, never the basis.
  Every arm's eigenvector comes back `P('x')`, with its eigenvalue within 4.4e-16 of a one-device run.
- **The mesh needs explicit shardings.** Under an explicit mesh, `jnp.zeros` makes a replicated basis, so
  the first row update raised. And `basis @ w` contracts the sharded axis, so its output sharding must be
  named. The fix is `P(None, 'x')` for the basis and replicated projection coefficients.

Scaled by §2's matvec counts, `jl6:2` pays about 3.7–6.6× fewer `all-reduce`s and 2.9–4.2× fewer
`all-gather`s per solve. This is an estimate, not a compiled whole-solve count:

| case | `jl6:2` | `ground_locg` + prefilter |
| --- | --- | --- |
| `type1` `2^19` | ~205 all-reduces, 63 all-gathers | ~750 and ~180 |
| `type2` `2^21` | ~310 and 95 | ~2060 and ~400 |

The prefilter's 64 terms pay one of each. These are counts only: virtual devices cannot time an
interconnect.

## 6. `ground_locg` with carried images: honest, 1.09–1.22×, dominated

The idea was to apply §4's fix to `ground_locg` itself.

- **The unmeasured shape.** `NOTES.md`'s "Reusing `Ax`" closed cutting `body()`'s three matvecs, but left
  one shape unmeasured: full replacement on a rare trigger. That is §4's shape: a carried residual
  nominates, a fresh `A x` decides, and a failed check rebuilds every image.
- **The rebuild is faithful.** `locg_reuse.py` builds it from the library's own steps. Its `fresh = 3`
  arm reproduces `ground_locg`'s matvec count exactly, with bit-identical energies (`r3`: 289 and 271 at
  `2^16`).
- **The arms.** `r1` computes only `A p` per iteration and carries `A x` and `A y` through every linear
  step, re-orthogonalization included. `r2` computes `A y` and `A p` batched and carries `A x` (the
  closed 3→2). All are verified, and all use the prefilter unless marked `-nopf`.

`solvers.py --jl 6:2 --ncv 20`, a separate run from §2's table:

| case | `ground_locg` + pf | `r1` | `r2` | `r1-nopf` | `jl6:2` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^19` | 238 mv, 0.533 s | 126 mv, 1.09× | 182 mv, 1.13× | 114 mv, 0.75× | 63 mv, 1.67× |
| `type1` `2^21` | 331 mv, 2.215 s | 157 mv, 1.09× | 244 mv, 1.09× | 130 mv, 0.88× | 63 mv, 2.02× |
| `type2` `2^19` | 460 mv, 1.209 s | 200 mv, 1.20× | 330 mv, 1.16× | 168 mv, 1.10× | 75 mv, 2.87× |
| `type2` `2^21` | 565 mv, 5.741 s | 238 mv, 1.22× | 404 mv, 1.11× | 211 mv, 1.09× | 95 mv, 2.99× |
| `O(N)` vectors | 9.0 | 10.0 | 10.0 | 10.0 | 9.0 |

Float32 honesty (`honesty.py --jl 6:2`), the worst true residual over the claimed tolerance, at
`2^16` / `2^19`:

| `rtol` | `ground_locg` + pf | `r1`, unverified | `r1` | `r2` |
| --- | --- | --- | --- | --- |
| 4 eps | 0.94 / 0.89 | 0.95 / 0.99 | 0.95 / 0.99 | 0.84 / 0.93 |
| 1 eps | 0.93 / 0.98 | 1.80 / 1.76 | 0.96 / 0.94 | 0.99 / 0.91 |
| 0.5 eps | 1.07 / 1.06 | 4.89 / 3.94 | 1.00 / 1.02 | 1.01 / 1.02 |

- **Verification makes it honest, with no iteration penalty.** `r1` runs 1–4 iterations more than
  `ground_locg` (≤ 2.4%), against the +22.1% "delayed convergence" `NOTES.md` cites. Unverified, it
  overclaims 4.9× in float32 and 1.72× in float64 (`type1` `2^16`).
- **Halving the matvecs buys only 1.09–1.22×.** The batched pair already made two of three matvecs cheap,
  and carrying images doubles every linear step's vector work. Without the prefilter it is slower still.
- **It costs a vector** (the carried `A y`). It also refuses 1–2 of 8 float32 cases at `2^16` below 4 eps,
  where `ground_locg` and `jl6:2` refuse none.
- **The verified Lanczos dominates it** at every point: 1.67–2.99× at 9 vectors. So the gap is
  `ground_locg`'s vector work per iteration, not its matvec count, and no matvec reuse inside it closes
  that gap.

## 7. Through `sqd` end to end: 1.43–5.29×, every kernel

`end_to_end.py` times whole `sqd()` calls, build and check included. Each solve runs in its own
subprocess, and the figure is the median of 3 warm calls.

- **The patch.** A Lanczos child rebinds `ground_locg`, the name `_solve` reads, to a `jl6:2` adapter
  before anything is traced. So the seed vector, the kernel, the build and `sqd`'s residual check are all
  as shipped.
- **Proof that it took.** Every child reports `traces=1` if the adapter ran, and `0` for the shipped arm.
- **The adapter** ignores `prefilter` and maps `maxiter` to `3 × maxiter` matvecs.

The table gives shipped `sqd`'s time, then the Lanczos's speed against it. `onthefly`'s columns are at
`2^12` and `2^14` instead of `2^19` and `2^21`.

| kernel | `type1` `2^19` | `type1` `2^21` | `type2` `2^19` | `type2` `2^21` |
| --- | --- | --- | --- | --- |
| `bcsr` | 0.816 s → 1.44× | 3.840 s → 1.89× | 1.308 s → 1.48× | 7.193 s → 2.05× |
| `pairs` | 0.745 s → 1.43× | 4.514 s → 2.10× | 3.665 s → 2.51× | 22.183 s → 2.92× |
| `indices` | 12.636 s → 3.03× | 83.812 s → 4.35× | 24.176 s → 3.20× | 135.737 s → 3.87× |
| `tables` | 5.999 s → 2.65× | 38.848 s → 4.13× | 14.743 s → 3.09× | 84.570 s → 3.75× |
| `onthefly` (`2^12`, `2^14`) | 0.439 s → 4.84× | 3.800 s → 5.29× | 1.031 s → 4.01× | 7.085 s → 4.13× |

Every Lanczos solve passes `sqd`'s own check, with recomputed residuals of 7.5e-15–3.0e-14 against
thresholds of 3.4e-13 / 6.0e-13. Every Lanczos energy matches the shipped one to 1.4e-14.

- **The gain grows with `N` and is largest where the matvec is dearest**: 3.0–4.4× on the dense kernels
  `TABLES` and `INDICES`, against 1.4–2.9× on the sparse ones, whose build and check are a larger share.
- **`"bcsr"` through `sqd` now roughly matches Fulqrum's all-core CSR**: 2.04 / 3.50 s at `2^21`, against
  `poc/fulqrum.md` §1's 2.63 / 3.21 s, from separate runs on the same machine.

## 8. Maintenance, and what a migration would be

- **Size.** `rqutils/ground_locg.py` has 570 code lines (docstrings and comments excluded) against
  `solver.py`'s 80. The difference is mostly what the Lanczos does not need:
  - the Cardano `eigenpair_3x3`, replaced by `jnp.linalg.eigh` on an `M × M` matrix;
  - the Chebyshev prefilter and its `prefilter_hi` bound;
  - the seed-step special cases;
  - the balancing and zero-direction masks `markdown/locg.md` catalogues.
- **No dependency.** The solver is pure JAX, and ARPACK appears only as §2's reference arm.
- **Not yet carried over**: `ground_locg`'s guard contracts. These are a zero or non-finite start, a zero
  `β` beyond its guard, `atol`, `debug`, and the tests that pin them.
- **A migration would be a clean break, not a shim.** `sqd`'s solver options would shrink to `rtol`,
  `atol`, `maxiter` and the basis shape (`M`, `K`), and `prefilter`, `prefilter_hi` and `batch_matvec`
  would raise `TypeError` as `cache_level` and `tol` do. It is gated on the library's tests and on a
  measurement on spinchain's own Hamiltonian (Open 1).
- **Degeneracy is out of reach.** A single-vector Lanczos cannot detect an exactly degenerate ground
  space, which spinchain's request D2 asks for, any more than `ground_locg` can. A block Lanczos could,
  unmeasured.

## 9. What it means

- **The eigensolver is `sqd`'s largest lever on this fixture.** On the device, a JAX Lanczos turns
  Lanczos's 3.9–8.0× fewer matvecs into 1.65–2.80× per solve at `ground_locg`'s 9 vectors (§2), and into
  1.43–5.29× per whole `sqd()` call on every kernel (§7).
- **It is honest in float32 only with both fixes**: it verifies its convergence and restarts fresh on a
  failed check (§4). The estimate alone repeats the `Ax`-reuse defect.
- **It shards, with 3.7–6.6× fewer reductions per solve**, though only counted, not timed (§5).
- **`ground_locg` itself has no comparable lever.** Carrying images with a verified decision, the shape
  `NOTES.md` left unmeasured, is honest but buys 1.09–1.22× at +1 vector (§6).
- **Not yet a case for replacing `ground_locg`.** This is CPU only, one Hamiltonian family, sizes to
  `2^21`, and none of `ground_locg`'s guard tests (§8).

## 10. Open

1. **Spinchain's Hamiltonian** at its sizes (`TABLES` at N ≥ 1.5M, near-degenerate gaps), which is the
   migration's measurement gate.
2. **GPU timing, and sharded timing on a real interconnect** (§5 counts only).
3. **`ground_locg`'s guard contracts** under the Lanczos (§8). A restart cap or stagnation stop for a
   tolerance below the floor is also untested: no case here reached one.
4. **A block Lanczos** for a degenerate ground space (§8).
5. **Upstream.** `main` has diverged from `dev` (`CLAUDE.md`, Git), so a Lanczos offered there is built
   against `main`'s `rqutils/sqd.py`, not ported from this branch.

## 11. The scripts

`poc/lanczos/`. `common.py` and the two solver modules are imported, not run. Each runnable script is
`uv run python poc/lanczos/<script>`.

| script | measures | arguments |
| --- | --- | --- |
| `common.py` | the fixture (`operator`, `uniform`, `residual`, `held_vectors`) and the arms `locg`, `lanczos`, `reuse`, each returning `(theta, x, matvecs, converged, estimate)`; a module | — |
| `solver.py` | §1's solver, `lanczos_ground(matvec, x0, args, m, keep, max_matvecs, rtol, verify)`; a module | — |
| `locg_reuse.py` | §6's solver, `locg_reuse(matvec, x0, args, hi, fresh, verify, maxiter, rtol, prefilter) -> (theta, x, matvecs, converged)`; a module | — |
| `solvers.py` | §2, §6, `poc/fulqrum.md` §4: `ground_locg` against `solver.py`, `locg_reuse.py` and ARPACK on one `"bcsr"` operator | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--log2-sizes` 19 21, `--ncv` 8 20 40, `--jl` 6:2 8:3 12:4, `--reuse` 3 1 2 1-nopf, `--rounds` 5; an empty `--jl` or `--reuse` drops those arms |
| `honesty.py` | §4, §6: float32 honesty of `ground_locg`, `solver.py` and `locg_reuse.py` | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--log2-sizes` 16 19, `--starts` 4, `--rtol-eps` 4 1 0.5, `--jl` 6:2 8:3 12:4 |
| `collectives.py` | §5: collectives per loop body on 4 virtual devices | `--n` 4096 |
| `end_to_end.py` | §7: whole `sqd()` calls, shipped against a `jl6:2` adapter, one subprocess per solve | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--kernels` bcsr pairs indices (§7 adds tables), `--log2-sizes` 19 21, `--onthefly-log2` 12 14, `--arms` locg jl6:2, `--repeats` 3 |

The tables in §2, §4, §6 and §7 were measured with these scripts before they moved here from `poc/`.
Since then, `solvers.py` takes `ground_locg`'s matvecs from its iteration count instead of a counting
callback, and gained the `r3` arm. The two counts agree: 289 and 271 at `2^16`. The moved scripts were
re-run only at small sizes:

- `solvers.py` and `honesty.py` at `2^16` reproduce the earlier logs' counts, and `honesty.py` its lines
  exactly.
- `collectives.py` reproduces §5's counts, at `N = 1024`.
- `end_to_end.py` at `2^12` reproduces `traces=1`.

They were not re-run at §2's sizes.
