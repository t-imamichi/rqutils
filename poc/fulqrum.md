# Fulqrum against `sqd` on one CPU node

Fulqrum (arXiv:2603.18731, `qiskit-fulqrum` 0.5.0 from PyPI) against `sqd` on branch `fulqrum`, one
Apple M5 Max (6 performance + 12 efficiency cores, 64 GiB), jax 0.12.1, 2026-12-24. Every number below
comes from `poc/fulqrum_compare.py`, `poc/lanczos_vs_locg.py` (with `poc/jax_lanczos.py`) or `poc/sparse/gpu_bcsr.py` (§11); the
paper's own figures are quoted, not reproduced. Fixture throughout: n=60 open XXZ (`xxz`, δ = 0.5) on
Hamming-shell subspaces, `type1` (1.9 stored entries per row) and `type2` (11.0).

## The question

Is this repo as scalable as Fulqrum, on one node and across nodes? Fulqrum is C++17 with OpenMP over row
blocks, a hash-map subspace, a Pauli alphabet extended with projectors and ladder operators, and no
eigensolver of its own: it hands a CSR matrix or a matrix-free `LinearOperator` to SciPy or PRIMME.
The paper benchmarks one node only, and lists MPI as future work. **The current repository is ahead of
the paper**: its `GPU_INSTALL.md` describes a single-GPU `GPUHamiltonian` and a distributed
`distributed_primme_eigsh` over MPI with optional NCCL, tested on one node with four H100s, with no
benchmark numbers. Neither GPU path is measured here.

## 1. Whole solves

Each arm in its own subprocess, the median of 3 runs after a warm-up; `rss` is that process's high-water
mark, interpreter included (JAX's baseline is ~0.35 GiB, Fulqrum's ~0.06). Fulqrum on all cores, with
ARPACK (`eigsh(k=1, which="SA")`, uniform `v0`, as the paper's XXZ section); `sqd` at its defaults.
Energies agree to ≤ 7.6e-14 everywhere.

| case | `sqd` `"bcsr"` | `sqd` `"pairs"` | Fulqrum CSR | Fulqrum matrix-free |
| --- | --- | --- | --- | --- |
| `type1` `2^19` | 0.789 s, 0.79 GiB | 0.712 s, 0.79 GiB | 0.636 s (1.24×), 0.47 GiB | 1.585 s (0.50×), 0.39 GiB |
| `type1` `2^21` | 3.787 s, 1.92 GiB | 4.326 s, 1.78 GiB | 2.634 s (1.44×), 1.74 GiB | 7.737 s (0.49×), 1.41 GiB |
| `type2` `2^19` | 1.346 s, 1.05 GiB | 3.673 s, 1.04 GiB | 0.695 s (1.94×), 0.68 GiB | 2.658 s (0.51×), 0.39 GiB |
| `type2` `2^21` | 7.157 s, 3.10 GiB | 22.102 s, 2.98 GiB | 3.213 s (2.23×), 2.65 GiB | 15.197 s (0.47×), 1.41 GiB |

Ratios are speed against `sqd` `"bcsr"`. At `2^17` (time only) Fulqrum's CSR mode is 2.13× / 2.52× and
its matrix-free mode 1.02× / 0.78×. Fulqrum's CSR makes **61–71 matvecs** per solve.

Retracted from the first run: `sqd`'s memory read 3.96 / 4.48 GiB at `2^21`, because its child generated
the Hamming shells itself while Fulqrum's read them from a file. Both now load the same saved states.

## 2. Threads: Fulqrum's lead is mostly its threaded build

`--threads 1`, `2^21`:

| case | Fulqrum CSR, all cores | Fulqrum CSR, 1 thread | `sqd` `"bcsr"` | matrix-free, 1 thread |
| --- | --- | --- | --- | --- |
| `type1` | 2.63 s (build 0.64, solve 1.96) | 4.40 s (build 2.08, solve 2.31) | 3.79 s | 69.6 s |
| `type2` | 3.21 s (build 0.84, solve 2.37) | 7.51 s (build 3.90, solve 3.61) | 7.16 s | 185.7 s |

On one thread `sqd` is 1.16× / 1.05× faster. Threads speed Fulqrum's build 3.2–4.6× but its CSR solve
only 1.18–1.53×, since ARPACK's vector work is host BLAS; its matrix-free mode is 9.0–12.2× slower on
one thread than on all cores. So the all-core gap has two parts: OpenMP (mostly the build) and the solver's matvec
count (§3–§5).

## 3. Where `sqd`'s time goes

`poc/sparse/gpu_bcsr.py` on this CPU, `2^21`, `"bcsr"`:

| case | build | solve | check | iterations | one matvec | the `(2, N)` pair |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` | 0.457 s | 2.861 s | 0.449 s | 120 | 2.86 ms | 4.71 ms |
| `type2` | 0.920 s | 5.452 s | 0.641 s | 147 | 5.52 ms | 8.65 ms |

A `"bcsr"` matvec is the cheap side of the comparison: Fulqrum's CSR solve spends 32 ms per matvec on
`type1` (1.96 s / 61), ARPACK's own work included. The time goes to the count: ~424 matvecs per `type1`
solve (3 per iteration, 3 in the seed steps, 64 in the prefilter) costing ~1.1 s of the 2.86 s, the rest
being LOBPCG's vector work. That split is computed from the per-matvec times above, not measured.

## 4. Lanczos against `ground_locg` on one operator

`poc/lanczos_vs_locg.py`: every arm applies the same `"bcsr"` operator, built as `sqd` builds it, from the
same uniform start vector. `locg` is `ground_locg` as `sqd` runs it (`batch_matvec`, `rtol` 4 eps);
`eigshK` is ARPACK with `ncv=K`, `tol=0`. Matvecs are counted in one extra run per arm, a batched pair as
two; times are 5 interleaved warm rounds. Every arm's recomputed residual is 9e-15–1.2e-13 and the
energies agree to 1.0e-13.

| case | `locg` + prefilter | `locg`, none | `eigsh8` | `eigsh20` | `eigsh40` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^19` | 238 mv, 0.527 s | 321 mv, 0.67× | 61 mv, 0.75× | 61 mv, 0.90× | 61 mv, 0.73× |
| `type1` `2^21` | 331 mv, 2.248 s | 378 mv, 0.78× | 61 mv, 0.85× | 61 mv, 1.02× | 61 mv, 0.84× |
| `type2` `2^19` | 460 mv, 1.263 s | 492 mv, 0.88× | 73 mv, 1.61× | 61 mv, 2.10× | 61 mv, 1.79× |
| `type2` `2^21` | 565 mv, 6.214 s | 612 mv, 0.87× | 89 mv, 1.75× | 71 mv, 2.38× | 81 mv, 1.65× |
| `O(N)` vectors | 9.0 | 9.0 | 12 | 24 | 44 |

(Median speed against `locg` + prefilter.) `locg`'s vectors are XLA's `memory_analysis` of the jitted
solve, temp plus arguments less the operator, in vectors of `16 N` bytes; ARPACK's are its documented
workspace, `ncv + 4` — a formula, not a measurement.

- **Lanczos needs 3.9–8.0× fewer matvecs on the identical operator** (its best `ncv` per case: 3.9–5.4×
  on `type1`, 6.3–8.0× on `type2`), so §1's count is the solver's, not
  Fulqrum's kernels'.
- **It wins on wall time only where the matvec is expensive**: 1.61–2.38× on `type2`, 0.73–1.02× on
  `type1`, where each step's reorthogonalization against the basis and, in this harness, a host copy
  each way per matvec outweigh the matvecs saved.
- **At `ncv=8`, matched to within 3 vectors of LOBPCG's memory, it still wins 1.61–1.75× on `type2`.**
  The memory argument that kept LOBPCG over Davidson (`NOTES.md`, "Davidson vs `ground_locg`") does not
  obviously hold against Lanczos, which that measurement did not cover.
- **The prefilter recovers only part of the gap**: 32–83 matvecs saved net of the 64 it spends,
  1.14–1.49× in time. Lanczos does that job implicitly.

## 5. A JAX Lanczos on the same operator

`poc/jax_lanczos.py`: a Krylov–Schur thick-restart Lanczos in one jitted `while_loop`, one matvec per
step, classical Gram–Schmidt twice per step. `jlM:K` keeps `K` Ritz vectors of an `M`-vector basis at
each restart. Convergence is `ground_locg`'s test, `‖r‖ < rtol·(|θ| + ‖Ax‖)` at 4 eps: the Ritz estimate
only nominates, one matvec recomputes `r` and decides (`verify`), and a failed check restarts from the
Ritz vector alone (§5.2 has why). Same harness and operator as §4 (`--ncv 8 20`), with no host copy per
matvec, unlike ARPACK:

| case | `locg` + prefilter | `jl6:2` | `jl8:3` | `jl12:4` | `eigsh20` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^19` | 238 mv, 0.528 s | 63 mv, 1.65× | 59 mv, 1.50× | 53 mv, 1.22× | 61 mv, 0.93× |
| `type1` `2^21` | 331 mv, 2.201 s | 63 mv, 2.02× | 59 mv, 1.75× | 61 mv, 1.19× | 61 mv, 1.06× |
| `type2` `2^19` | 460 mv, 1.195 s | 75 mv, 2.80× | 88 mv, 2.16× | 69 mv, 1.96× | 61 mv, 2.08× |
| `type2` `2^21` | 565 mv, 5.465 s | 95 mv, 2.77× | 84 mv, 2.66× | 77 mv, 2.14× | 71 mv, 2.22× |
| `O(N)` vectors | 9.0 | **9.0** | 12.0 | 17.0 | 24 (formula) |

Energies agree with `locg` to 2.8e-14 and every recomputed residual is 5e-15–2.9e-14, each under its
own tolerance.

- **`jl6:2` is 1.65–2.80× faster than `locg` + prefilter at the same 9 vectors**, on both fixtures, so
  the matched-memory comparison `CLAUDE.md` asks for goes to Lanczos here. A larger `M` saves a few
  matvecs and loses more to projecting against the whole basis.

### 5.1 Memory: `M + 3` vectors

XLA's `memory_analysis`, temp plus arguments less the operator: `M + 3`, the basis's `M + 1` rows and
two working vectors. The compiled loop holds no basis-sized copy. Four forms held more, each found in the
optimized HLO:

| form | `jl6:2` vectors |
| --- | --- |
| first cycle outside the loop, `conj(V) @ w` | 27 at `M = 8` |
| `conj(V @ conj(w))` (no conjugated copy of the basis) | 26 at `M = 8` |
| one loop; restart as one `(M+1, M+1) @ basis` product | 14, `2(M + 1)`: old and new basis live together |
| restart writing rows in place, `basis[:M]` contracted | 20: the slice materialized, and two updates forced a copy |
| **one update of the `K + 1` head rows, the dot over the whole basis, stale rows masked out of each projection** | **9** |

### 5.2 Float32: the Ritz estimate overclaims, and a verified solve needs a fresh restart

`poc/lanczos_f32.py`: the same operator and vector in complex64, 4 start vectors (uniform, 3 random
complex) × 2 fixtures, at `rtol` 4, 1 and 0.5 float32 eps. Honesty is the true residual, recomputed in
float32 from the returned pair, over the tolerance `converged` claims; above 1 the flag is false. The
float64 residual of the same pair is 0.59–1.61× the float32 one, so the verdicts below are about
float32 arithmetic. Worst honesty of a
`converged=True` result, 8 cases per cell, `2^16` / `2^19`:

| `rtol` | `locg` + prefilter | Lanczos, estimate only | Lanczos, `verify` + fresh restart |
| --- | --- | --- | --- |
| 4 eps | 0.94 / 0.89 | 1.03 / 0.95 | 0.85 / 0.95 |
| 1 eps | 0.93 / 0.98 | 2.69 / 3.26 | 0.99 / 1.01 |
| 0.5 eps | 1.07 / 1.06 | 3.97 / 6.52 | 1.05 / 1.00 |

No arm refused a case. Matvecs at 0.5 eps: `locg` 142–526 / 127–205, the verified Lanczos 46–583 /
42–184 (`jl6:2` 46–89 / 42–80).

- **The estimate alone is the `Ax`-reuse defect in another solver.** It understates the true residual up
  to 85×, never refuses, and near the floor reports convergence 2–6.5× above the tolerance — at 4 eps
  too (1.03, `jl6:2`). In float64 it overclaimed at `sqd`'s default: `jl8:3` on `type2` `2^19`
  reported converged with a residual 1.28× its tolerance.
- **Verification without the fresh restart is honest but stalls.** A first `verify` refused 3–7 of 8
  cases per arm at 1 eps and 7–8 of 8 at 0.5 eps in float32, the residual drifting *up* to 1–2e-5 over 4000
  matvecs; in float64 it burned the whole budget at 3.2e-14 against a 2.9e-14 tolerance where `locg`
  reached 1.9e-14. Restarting from the Ritz vector alone after a failed check clears the recurrence's
  accumulated error: that float64 case converges in 88 matvecs at 1.1e-14, and no float32 case refuses.
- **The verified solve's floor matches `ground_locg`'s** (honesty ≤ 1.05 against 1.07 at 0.5 eps), at
  +1 matvec per solve where the first check passes (+3%).
- A Rayleigh-quotient θ from the verifying matvec, tried first, did not lower the floor (one refusal
  fewer in 16) and was dropped.

### 5.3 Sharding: it shards, with fewer collectives per solve

`poc/lanczos_collectives.py`: 4 CPU virtual devices, `test/sharded/allreduce_count.py`'s tridiagonal
operator (one `all-gather` per application, as `sqd`'s gather; a batched pair pays one), `N = 4096`.
Collective events in each compiled `while` body:

| solver | loop body | `all-reduce` | `all-gather` | matvecs |
| --- | --- | --- | --- | --- |
| `ground_locg` (`batch_matvec`) | iteration | 12 | 2 | 3 |
| `ground_locg`, one fresh image (§5.4) | iteration | 12 | 1 | 1 |
| `jl6:2` | step | 3 | 1 | 1 |
| `jl6:2` | restart, around `M − K` steps | 1 | 0 | 0 |

Every `all-gather` is the operator's `(N,)` or `(2, N)` vector, never the basis, and every arm's
eigenvector comes back `P('x')`, its eigenvalue within 4.4e-16 of a one-device run. The prototype did
not shard as first written: `jnp.zeros` for the basis is replicated under an explicit mesh, so the first
row update raised, and `basis @ w` contracts the sharded axis, which needs its output sharding named.
Both are fixed (`P(None, 'x')` for the basis, replicated projection coefficients).

Scaled by §5's matvec counts — an estimate, not a compiled whole-solve count — `jl6:2` pays about 205
`all-reduce`s and 63 `all-gather`s on `type1` `2^19`, against `ground_locg` + prefilter's ~750 and
~180 (the prefilter's 64 terms pay one of each); on `type2` `2^21`, ~310 and 95 against ~2060 and ~400.
That is 3.7–6.6× fewer reductions and 2.9–4.2× fewer gathers. Counts only: virtual devices cannot time an
interconnect.

### 5.4 `ground_locg` with carried images: honest, 1.09–1.22×

The idea from these experiments was to apply the Lanczos fix to `ground_locg`. `NOTES.md`'s "Reusing
`Ax`" closed cutting `body()`'s three matvecs, and left one shape unmeasured, full replacement on a
rare trigger. That is the shape §5.2 needed: a carried residual nominates, a fresh `A x` decides, and a
failed check rebuilds every image. `poc/locg_reuse.py` builds it from the library's own steps, its
`fresh = 3` arm reproducing `ground_locg`'s iteration count exactly (74, 68 at `2^16`, bit-identical
energies). `r1` computes only `A p` per iteration and carries `A x` and `A y` through every linear step,
re-orthogonalization included; `r2` computes `A y` and `A p` batched and carries `A x` (the closed 3→2).
All verified, all with the prefilter unless `-nopf`:

| case | `ground_locg` + pf | `r1` | `r2` | `r1-nopf` | `jl6:2` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^19` | 238 mv, 0.533 s | 126 mv, 1.09× | 182 mv, 1.13× | 114 mv, 0.75× | 63 mv, 1.67× |
| `type1` `2^21` | 331 mv, 2.215 s | 157 mv, 1.09× | 244 mv, 1.09× | 130 mv, 0.88× | 63 mv, 2.02× |
| `type2` `2^19` | 460 mv, 1.209 s | 200 mv, 1.20× | 330 mv, 1.16× | 168 mv, 1.10× | 75 mv, 2.87× |
| `type2` `2^21` | 565 mv, 5.741 s | 238 mv, 1.22× | 404 mv, 1.11× | 211 mv, 1.09× | 95 mv, 2.99× |
| `O(N)` vectors | 9.0 | 10.0 | 10.0 | 10.0 | 9.0 |

(`poc/lanczos_vs_locg.py --jl 6:2 --ncv 20`, a separate run from §5's table.) Float32 honesty
(`poc/lanczos_f32.py --jl 6:2`), worst true residual over the claimed tolerance, `2^16` / `2^19`:

| `rtol` | `ground_locg` + pf | `r1`, unverified | `r1` | `r2` |
| --- | --- | --- | --- | --- |
| 4 eps | 0.94 / 0.89 | 0.95 / 0.99 | 0.95 / 0.99 | 0.84 / 0.93 |
| 1 eps | 0.93 / 0.98 | 1.80 / 1.76 | 0.96 / 0.94 | 0.99 / 0.91 |
| 0.5 eps | 1.07 / 1.06 | 4.89 / 3.94 | 1.00 / 1.02 | 1.01 / 1.02 |

- **Verification makes it honest, and there is no iteration penalty**: `r1` runs 1–4 iterations more
  than `ground_locg` (≤ 2.4%), against the +22.1% "delayed convergence" `NOTES.md` cites. Unverified, it
  overclaims 4.9× in float32 and 1.72× in float64 (`type1` `2^16`).
- **Halving the matvecs buys 1.09–1.22×**: the batched pair already made two of three matvecs cheap, and
  carrying images doubles every linear step's vector work. Without the prefilter it is slower still.
- **It costs a vector** (the carried `A y`) and refuses 1–2 of 8 float32 cases at `2^16` below 4 eps,
  where `ground_locg` and `jl6:2` refuse none.
- **The verified Lanczos dominates it** at every point: 1.67–2.99× at 9 vectors. So the gap is
  `ground_locg`'s vector work per iteration, not its matvec count, and no matvec reuse inside it closes
  that.

### 5.5 Through `sqd` end to end: 1.43–5.29×, every kernel

`poc/sqd_lanczos.py`: whole `sqd()` calls, build and check included, each solve in its own subprocess,
the median of 3 warm calls. A Lanczos child rebinds the name `_solve` reads, `ground_locg`, to a
`jl6:2` adapter before anything is traced, so the seed vector, the kernel, the build and `sqd`'s
residual check are all as shipped; every child reports whether its patch took (`traces=1`, `0` for
the shipped arm). The adapter ignores `prefilter` and maps `maxiter` to `3 × maxiter` matvecs.

| kernel | `type1` `2^19` | `type1` `2^21` | `type2` `2^19` | `type2` `2^21` |
| --- | --- | --- | --- | --- |
| `bcsr` | 0.816 s → 1.44× | 3.840 s → 1.89× | 1.308 s → 1.48× | 7.193 s → 2.05× |
| `pairs` | 0.745 s → 1.43× | 4.514 s → 2.10× | 3.665 s → 2.51× | 22.183 s → 2.92× |
| `indices` | 12.636 s → 3.03× | 83.812 s → 4.35× | 24.176 s → 3.20× | 135.737 s → 3.87× |
| `tables` | 5.999 s → 2.65× | 38.848 s → 4.13× | 14.743 s → 3.09× | 84.570 s → 3.75× |
| `onthefly` (`2^12`, `2^14`) | 0.439 s → 4.84× | 3.800 s → 5.29× | 1.031 s → 4.01× | 7.085 s → 4.13× |

(Shipped `sqd`'s time, then the Lanczos's speed against it; `onthefly`'s columns are `2^12` and `2^14`.)
Every Lanczos solve passes `sqd`'s own check (recomputed residual 7.5e-15–3.0e-14 against thresholds
3.4e-13 / 6.0e-13) and matches the shipped energy to 1.4e-14.

- **The gain grows with `N` and is largest where the matvec is dearest**: 3.0–4.4× on the dense kernels
  `TABLES` and `INDICES`, against 1.4–2.9× on the sparse ones, whose build and check are a larger share.
- **`"bcsr"` through `sqd` now roughly matches Fulqrum's all-core CSR**: 2.04 / 3.50 s at `2^21` against
  §1's 2.63 / 3.21 s, from separate runs of the same machine.

## 6. `"onthefly"` against Fulqrum's matrix-free mode

Both store nothing and recompute every element each matvec. `poc/fulqrum_compare.py --arms sqd-onthefly
sqd-bcsr fq-free --log2-sizes 12 14`, all cores:

| case | `sqd` `"onthefly"` | `sqd` `"bcsr"` | Fulqrum matrix-free |
| --- | --- | --- | --- |
| `type1` `2^12` | 0.438 s | 0.024 s | 0.036 s (12×), 31 mv |
| `type1` `2^14` | 3.761 s | 0.063 s | 0.040 s (93×), 51 mv |
| `type2` `2^12` | 1.027 s | 0.033 s | 0.087 s (12×), 41 mv |
| `type2` `2^14` | 6.968 s | 0.105 s | 0.056 s (123×), 51 mv |

(Speed against `"onthefly"`; energies agree to 3e-14.) `"onthefly"` grows 6.8–8.6× for 4× the states.
The differences, from `matvec.hpp`: Fulqrum looks a partner up in a hash map rather than binary
search (`get_xsource`, 66–97% of an `"onthefly"` solve, `CLAUDE.md`); visits each pair once by the
triangle test, and skips a row on one bit before building its partner; caches the diagonal, where
`"onthefly"` recomputes it every matvec; threads over row blocks; and makes 31–51 matvecs, where `ground_locg` made 238–565 at §4's sizes.
Which of these dominates is not separated.

## 7. Fulqrum's ideas, against this repo

From its `core/src` headers (`matvec.hpp`, `csr.hpp`, `diag.hpp`, `bitset_hashmap.hpp`):

| Fulqrum | here | verdict |
| --- | --- | --- |
| Lanczos (ARPACK, `ncv` 20) or PRIMME, the solver left to the caller | `ground_locg`, LOBPCG with 7 vectors | the lever (§4, §5); Open 1 |
| OpenMP over 128-row blocks (`FQ_BLK`), the group loop outside the row loop | jaxlib's single-threaded CSR call | the same gap as the unpackaged native handler (`poc/sparse/cpu-kernels.md`, 5–19×) |
| the lower triangle by the group's highest flipped bit | adopted from this paper | done (`poc/sparse/triangle.md`) |
| each transition once, atomic updates to both ends | `"pairs"` stores each transition once | done |
| a hash map with a bucket-occupancy bitset | binary search (`get_xsource`) | helps `"onthefly"` only, which searches per matvec (§6); the Bloom pre-filter, its nearest analogue here, is closed for the stored kernels |
| real arithmetic when the operator is real | `.c` is float64 without an odd-Y term, and the vector follows | done |
| a two-pass, copy-free CSR build | `"bcsr"` from the searched pairs | not needed: our build is faster here (0.457 against 0.644 s) |
| projectors, ladder operators, spin-sector caches, tensor-product subspaces | Pauli strings only | out of scope; the chemistry results rest on these |
| drop elements below an absolute tolerance | exact zeros only (`_nonzero_pairs`) | no: it changes the answer |

## 8. Fulqrum's automatic int64

From `core/csrlike.pyx`, `core/spmv.pyx` and `core/csr.pyx`:

1. **Matrix-free has no limit**: bitstrings sit in a hash map indexed by `size_t`, and the matvec indexes
   rows and columns as `size_t` throughout.
2. **The fast CSR path picks its column-index type at construction**: int64 iff `num_rows > INT32_MAX`,
   since a column is always below the row count.
3. **Conversion to a SciPy CSR checks both limits**: int64 if `num_rows + 1 > INT32_MAX` or
   `nnz > INT32_MAX`, and then *both* `indptr` and `indices` widen, because SciPy requires one dtype.
4. **The two-pass builder counts in int64 and narrows**: pass 1 fills an int64 `indptr`, and only once
   the total is known does it downcast to int32 and allocate int32 `indices`, if both fit.
5. **It checks memory before allocating**: the exact byte count for the chosen dtypes against `psutil`'s
   available memory, raising rather than running out.
6. **One fused-type matvec** covers int32/int64 × real/complex.

Here `N ≤ 2^31 − 1` is enforced everywhere (`_MAX_STATES`), and `_check_entries`
(`rqutils/sqd/_sparse.py`) raises once stored entries pass `2^31 − 1`, suggesting `Matvec.INDICES`. The
entry count is the realistic trigger: at `type2`'s 11 per row it passes `2^31` near 1.95×10⁸ states, 11×
below the cap on `N`. Step 4's pattern fits that case — the count is known on the host before the jitted
solve, so the dtype can be chosen statically, at one extra compiled variant, for +4 B per entry (+20% on
a complex `"bcsr"` operator). Lifting the cap on `N` itself touches the search, uniquification and every
index table, and only pays across nodes: `2^31` states hold ~240 GB of solver vectors.

## 9. What it means

- **On one CPU node `sqd` loses 1.24–2.23× to Fulqrum's CSR mode, at comparable memory** (1.92 against
  1.74 GiB, 3.10 against 2.65 GiB at `2^21`), and beats its matrix-free mode ~2×.
- **Per thread `sqd` is ahead** (§2); the gap is OpenMP and the eigensolver's matvec count.
- **The eigensolver is the larger lever**: 3.9–8.0× fewer matvecs, and on the device a JAX Lanczos
  turns that into 1.65–2.80× per solve on both fixtures at the same 9 vectors, honest in float32 once it
  verifies its convergence and restarts fresh on a failed check (§5). With §3's build
  and check that would put `type1` `2^21` near Fulqrum's all-core 2.63 s — estimated, not measured. Not
  yet a case for replacing `ground_locg`: CPU only, its sharding counted but not timed (§5.3), one Hamiltonian
  family, and none of `ground_locg`'s tests.
- **Through `sqd` the Lanczos is 1.43–5.29× faster on every kernel** (§5.5), 3.0–4.4× on the dense ones
  spinchain runs, and every result passes `sqd`'s own residual check.
- **`ground_locg` itself has no comparable lever**: carrying images with a verified decision, the shape
  `NOTES.md` left unmeasured, is honest but buys 1.09–1.22× at +1 vector (§5.4).
- **`"onthefly"` is 12–123× behind Fulqrum's matrix-free mode** (§6), and the gap grows with `N`: the
  binary search is the one Fulqrum idea that bears on it.
- **Across nodes neither is measured faster than one node.** `sqd`'s multi-node runs shard memory and
  lose speed (`poc/sqd-multinode.md` §4); Fulqrum's distributed GPU path exists but publishes no numbers.
- **Chemistry is Fulqrum's domain, not this repo's**: its 10⁸-state Fe₄S₄ result rests on an operator
  representation this repo does not have.

## 10. Open

1. **The JAX Lanczos beyond §5**: GPU timing, sharded timing on a real interconnect (§5.3 counts
   only), other Hamiltonians (spinchain's, `TABLES` at N ≥ 1.5M, near-degenerate gaps), and `ground_locg`'s
   guard contracts (a zero or non-finite start, a zero `β`, `debug`). A restart cap or a stagnation stop
   for a tolerance below the floor is untested: no case here reached one.
2. **PRIMME**, which the paper's chemistry runs used (`PRIMME_LOBPCG_OrthoBasis` with a dynamic-shift
   Jacobi preconditioner), is not installed or tested; the shift there comes from the running Ritz value,
   which is not one of the bound-derived shifts `NOTES.md` closes — unchecked whether any of its six
   rejected routes covers it.
3. **Fulqrum on a GPU and across GPUs**, against `sqd` on the same hardware.
4. **The int64 entry path** (§8), and whether jaxlib's `BCSR` requires `indptr` and `indices` to share
   a dtype, as SciPy does.
5. **Other fixtures**: one Hamiltonian family, Hamming-shell subspaces, sizes to `2^21`.

## 11. The scripts

| script | measures | arguments |
| --- | --- | --- |
| `poc/fulqrum_compare.py` | §1–§2, §6: whole solves of `sqd` and Fulqrum, one subprocess per arm, with RSS | `--fulqrum-python` (required), `--num-qubits` 60, `--patterns` type1–4, `--delta` 0.5, `--log2-sizes` 17 19 21, `--arms` sqd-bcsr sqd-pairs fq-csr fq-free (any `sqd-<Matvec>`), `--repeats` 3, `--threads` |
| `poc/lanczos_vs_locg.py` | §4–§5.4: `ground_locg` against ARPACK, the JAX Lanczos and `poc/locg_reuse.py` on one `"bcsr"` operator | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--log2-sizes` 19 21, `--ncv` 8 20 40 (§5: 8 20), `--jl` 6:2 8:3 12:4, `--reuse` 1 2 1-nopf, `--rounds` 5 |
| `poc/jax_lanczos.py` | §5's solver, `lanczos_ground(matvec, x0, args, m, keep, max_matvecs, rtol, verify)`; a module, no CLI | — |
| `poc/lanczos_collectives.py` | §5.3: collectives per loop body on 4 virtual devices | `--n` 4096 |
| `poc/sqd_lanczos.py` | §5.5: whole `sqd()` calls, shipped against a `jl6:2` adapter, one subprocess per solve | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--kernels` bcsr pairs indices (§5.5 adds tables), `--log2-sizes` 19 21, `--onthefly-log2` 12 14, `--arms` locg jl6:2, `--repeats` 3 |
| `poc/locg_reuse.py` | §5.4's solver, `locg_reuse(matvec, x0, args, hi, fresh, verify, maxiter, rtol, prefilter)`; a module, no CLI | — |
| `poc/lanczos_f32.py` | §5.2, §5.4: float32 honesty of the Lanczos, `poc/locg_reuse.py` and `ground_locg` | `--num-qubits` 60, `--patterns` type1 type2, `--delta` 0.5, `--log2-sizes` 16 19, `--starts` 4, `--jl` 6:2 8:3 12:4, `--rtol-eps` 4 1 0.5 |
| `poc/sparse/gpu_bcsr.py` | §3's stage split (run on CPU; written for the GPU `"bcsr"`/`"pairs"` question) | `--num-qubits`, `--patterns`, `--delta`, `--log2-sizes`, `--repeats`, `--rounds`, `--oracle-log2`, `--device` |

Fulqrum is not a dependency. It is built into its own interpreter, which `fulqrum_compare.py` runs as a
child, fed the Pauli terms and states through files. On macOS under this sandbox the build needed:

```bash
uv venv -p 3.14 /tmp/fq/.venv
# Apple clang rejects a bare -fopenmp: /tmp/fq/bin/clang{,++} rewrite it to -Xpreprocessor -fopenmp.
OMP=/opt/homebrew/opt/libomp
PATH=/tmp/fq/bin:$PATH FQ_BUILD_PARALLEL=0 CC=/tmp/fq/bin/clang CXX=/tmp/fq/bin/clang++ \
  CPPFLAGS="-I$OMP/include" LDFLAGS="-L$OMP/lib -lomp -Wl,-rpath,$OMP/lib" \
  uv pip install --python /tmp/fq/.venv/bin/python --no-deps fulqrum
uv pip install --python /tmp/fq/.venv/bin/python "numpy>=2.0" orjson psutil "scipy>=1.14.1"
```

`FQ_BUILD_PARALLEL=0` because Cython's process pool needs semaphores the sandbox refuses; `--no-deps`
because `pyscf` has no 3.14 wheel and its source build clones `libcint` from GitHub. Fulqrum imports
without it. Bit order: column `q` of the unpacked states is character `q` of Fulqrum's bitstring —
checked on an asymmetric random-field fixture (−5.4955720789357 both), where the reversed order gave
−5.1194989207837; the Hamming-shell fixture cannot tell the two apart.
