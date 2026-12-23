# Changelog

Releases are tags on `dev`; the package version stays `0.2.0` across the `dev-0.2.x` tags.

## Unreleased

Changes since `dev-0.2.7` (`887e982`).

### Breaking

- **`ground_locg` returns `eigval` NaN with `converged=False` for a zero or non-finite iterate.** That covers
  a zero, NaN or inf `xinit`, or an operator producing inf or NaN, and the iteration now stops there.
  - It used to return `0.0` with `converged=True` for a zero `xinit`, and NaN with `converged=True` for a
    non-finite one.
  - `maxiter=0` reports such a seed as NaN too.
  - A caller that checks `converged` is unaffected. One that reads `eigval` without checking it now sees NaN.
- **`PauliSumXZ.from_paulisum` raises `ValueError` on a NaN or infinite coefficient**, a NaN imaginary part
  included. Such a coefficient used to reach the solve, where `sqd` blamed its own iterate.

### Added

- **`Matvec.BCSR`**: `"pairs"`' entries stored by row as CSR, through `jax.experimental.sparse.BCSR`. Like
  `"pairs"` it is `sqd`-only.
  - On a CPU (n=60 XXZ at `2^21`), a solve runs 1.3× `"pairs"` on `type1` and 4.6–5.0× on `type2`.
  - It costs 16–32% more memory (`poc/sparse/cpu-kernels.md`).

### Fixed

- **A high `prefilter` degree returned a silent wrong answer.** The Chebyshev recurrence overflowed
  float64: `prefilter=(512, 1)` at `2^21` states gave eigenvalue 0.0 with `converged=True`, against a
  true −13.52. Each step now rescales, so any degree is safe.
- **`sqd`'s independent check passed a zero eigenvector.** It now takes the residual per unit `‖v‖`, so a
  zero eigenvector raises `EigenpairCheckError`.
  - A non-finite eigenvalue raises `EigenpairCheckError` too, before the convergence check, so it never
    reads as "did not converge".

### Changed

- **The prefilter's rescale is folded into the next step's pass.** It measured 1.12–1.25× faster on the
  filter and 1.00–1.16× per solve, on `"bcsr"` at `2^21` (`poc/prefilter-rescale.md`).
- **The `"pairs"`/`"bcsr"` build searches only rows whose highest flipped bit is 0**, so each pair is found
  once. The pairs are bit-identical; the search runs 1.7× faster at `2^21`, and a solve 1.01–1.02×
  (`poc/sparse/triangle.md`).

## dev-0.2.7 (2026-12-14)

Changes since `dev-0.2.6` (`f5a981a`).

### Breaking

- **Python 3.14 is required** (`requires-python = ">=3.14"`, was `>=3.13`), as is Read the Docs' build.
  3.13 was a temporary floor for a missing `qiskit-aer` wheel on linux aarch64, which 0.18.0 now ships.

### Changed

- **`sqd(matvec=Matvec.PAIRS)` builds subspaces it used to reject.** The int32 entry guard now counts
  the entries it stores, after dropping those whose factor is exactly zero, not every searched pair. A
  subspace past 2^31 − 1 searched pairs only because of zeros (XX+YY hops cancel on aligned spins: 86% of
  an n=60 XXZ chain's `type1` pairs, 32–38% of `type2`'s) no longer raises. The `ValueError` and its
  message are unchanged.
- **The `"pairs"` build filters zeros before the cross-group sort**, so the device sort handles only
  stored entries. The operator is bit-identical to `dev-0.2.6`'s. Warm build time on CPU (n=60 XXZ,
  interleaved against `dev-0.2.6`) is 0.61–0.96× from `2^15` states up, and 1.11–1.16× (+0.2–0.4 ms) at
  `2^12`. GPU timing and the effect on peak device memory are unmeasured.

### Compatibility

- **jax 0.12.1** can differ from 0.11 in the last ulp. A `Matvec.TABLES` solve with real-group splitting
  was bit-identical to the unsplit solve on 0.11 and is 1 ulp apart on 0.12.1.

### Documentation

- The `sqd` API reference says `Matvec.PAIRS` drops exact zeros, and names its int32 entry ceiling
  (2^31 − 1 stored entries, over the whole operator even under a mesh) beside the `N` ceiling.
- `poc/sparse/gpu.md` withdraws "`pairs` raises under a mesh" as the reason `Matvec.INDICES` is the
  default. `Matvec.PAIRS` has run term-parallel under a mesh since `dev-0.2.6`. The default stays for
  generality: `"pairs"`' memory advantage needs a low hit rate, and multi-process `"pairs"` has never run.
- New notes: `markdown/sqd-workflow.md` (one `sqd` call, stage by stage) and `markdown/tam-review.md`
  (truncated-Arnoldi TAM/TPM against `rqutils`).

### Internal

- Tooling follows ty 1.3 (renamed rules; `missing-union-attribute` checked, with `svsim`'s narrowing fixed
  at its source and per-line suppressions elsewhere) and rumdl 0.3.11.
- The host pair search uses `Executor.map(buffersize=)` again, and annotations are unquoted, as 3.14
  allows.
- `poc/sparse/prune.py`'s no-drop arm and `poc/sparse/drop_jit.py` bypass the new filter, so they measure
  what their write-ups describe.

## Known breaks carried from earlier releases

Downstream-visible breaks and hard limits that predate `dev-0.2.7`; `CLAUDE.md`, "Known rough edges", has
the reasons.

- **`matvec=` replaced `cache_level`** (2026-09-26): `(0, 0)` → `Matvec.ONTHEFLY`, `(1, 0)` →
  `Matvec.INDICES`, `(1, 2)` → `Matvec.TABLES`. `cache_level=`, a tuple or a plain string for `matvec`,
  and `xcache_groups=` raise `TypeError`. The other three tuples, `apply_h(diag_signs=)`,
  `get_diag_signs` and `compute_diagonal` were removed, as were the `"csr"` and `"ell"` kernels.
- **`tol` replaced by `atol`/`rtol`**, with no alias, and `tol=` raises `TypeError`. `tol=x` on the
  absolute form is `atol=x, rtol=0.0`; the relative form has no exact equivalent. `ground_locg`'s
  positional signature gained a slot.
- **`apply_h` is keyword-only**, and the positional `(scanned, cache_level)` form raises `TypeError`.
  With `xsignatures=`, the `states` count must divide `mesh.size`.
- **`apply_h` with a real `vec` and complex128 coefficients raises.**
- **`hproj` raises under a mesh**, and `hproj(unique_states=True)` raises on unsorted or duplicate input.
- **`sqd(..., packed=True)` returns packed states.**
- **`N ≤ 2^31 − 1` subspace states**, enforced in `sqd`, `hproj` and `uniquify_states`.
- **`paulis(dim)`** caps at about 17 subsystems, and `sparse=True` for products raises
  `NotImplementedError`.
- **Multi-process host reads go through `_host_scalar`**; `main` and `metal` still carry the unfixed
  `float(eigval)` line.
