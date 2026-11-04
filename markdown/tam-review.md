# Truncated Arnoldi review

Review of the [`truncated-arnoldi`](https://github.ibm.com/ibm-q-research/truncated-arnoldi) package
(TAM/TPM) against rqutils, compared with branch `dev`.
2026-11-04. Experiments were throwaway scripts; none is committed.

**Recommendation:** leave rqutils unchanged. Treat TAM as a candidate *subspace selector* for
whoever builds subspaces (SKQD / spinchain), with `rqutils.sqd` as its diagonalizer. If selection
quality becomes a priority, commit a proper `poc/tam_selection.py` study (§4).

## 1. The package

A maturin Rust/Python package (`arnoldi`, about 1.4k lines of Rust and 0.5k of Python). It
estimates the lowest eigenvalue of a Pauli-sum Hamiltonian by growing a sparse Krylov-like support,
starting from one computational basis state.

**Truncated Arnoldi (TAM)**, per iteration:

1. Apply H matrix-free to the last basis vector. The Rust core accumulates per-thread
   `HashMap<u128, c64>` maps and merges them.
2. Orthogonalize, in one of two modes:
   - `standard`: one pass of classical block Gram–Schmidt against dense columns over a shared
     pool that only grows.
   - `bitstring`: drop indices already in the pool.
3. Truncate to the top *k* magnitudes, keeping entries strictly above the *k*-th largest + 1e-12.
4. Normalize, and add the vector's support to the pool.

**Truncated power method (TPM):** the same loop without orthogonalization or a pool. It has an
optional Rayleigh quotient, and an `energy_shift` that makes the ground state the dominant
eigenvector.

**Energy estimation** is pluggable: a `diagonalizer(H, bitstrings) -> (E, vec, allowed)` callback
runs every `diag_interval` steps. Their cluster setup (Fulqrum CSR + PRIMME) measured 173 s at a
2,006,022-state pool on a 192-core CPU node, scaling as about `pool^1.23`.

### Issues in TAM itself

- **Truncation can empty the vector.** The "strictly above the *k*-th + 1e-12" rule keeps nothing
  when the top magnitudes are tied (for example a uniform superposition), and the run raises
  "Arnoldi breakdown". The rule was inherited deliberately from the reference implementation.
- **Memory grows as pool size × number of vectors.** Basis columns are dense across the whole pool.
  Their README lists a sparse-column version as deferred work.
- **Gram–Schmidt is single-pass**, so orthogonality degrades as the basis grows. Truncation breaks
  it anyway.
- **Python-side bit unpacking** goes through object arrays, which is slow at millions of states.

## 2. TAM compared with `dev`

My first review read only `main` and proposed three changes to `sqd`. On `dev`, each one either
already exists or was declined with evidence.

| TAM feature / earlier proposal | Status on `dev` | Where |
|---|---|---|
| Warm start across growing subspaces (a `vinit` parameter on `sqd`) | declined | `markdown/skqd-warmstart-negative-result.md` |
| Round `states_size` into fixed buckets for repeated calls | already there | `sqd` docstring; NOTES "states_size's power-of-two padding" |
| Pass states already packed or unique | already there | `sqd(..., packed=True)` |
| Complex Hamiltonians (odd-Y terms) | already there | complex X groups, `num_real_groups` |
| Push-style sparse H·v into a support not known in advance | different job | `dev` works on a fixed subspace, where `Matvec.PAIRS`/`INDICES` measured best |
| Single-pass Gram–Schmidt | weaker | `ground_locg`'s fixed 2-pass measured best (NOTES) |

**Why warm start does not help on XXZ.** `dev` measured it on XXZ Krylov subspaces grown from
|Néel⟩:

- **Zero padding hurt.** Seeding with the previous eigenvector padded with zeros raised the
  iteration count (79 → 129), and once converged to the wrong eigenvalue (|dE| = 0.74).
- **A refined seed was inconclusive.** It gave no usable verdict in 19 of 19 rounds.
- **The solver explains it.** `ground_locg` is a block-size-1 LOBPCG. It converges on what the
  residual can still expose, not on how close the start already is.
- **The physics leaves little to gain.** The XXZ ground state is concentrated (about 99% of the
  weight in the top 256 states), and the relative gap levels off near 4e-2.
- **It is also risky.** A caller-supplied start reopens a silent-wrong-answer failure: a one-hot
  start can't leave its connected component.

## 3. Experiments

### 3.1 `sqd` as TAM's diagonalizer

I compared `sqd(H, bts, return_eigvec=False)` with TAM's reference callback
(`truncated-arnoldi/examples/projected_diag.py`):

- **Hamiltonians:** random 6-qubit, with a random 30-state support.
- **Bit order:** TAM's convention, where column j is bit j of the key.

| Branch | Hamiltonian | TAM reference | rqutils `sqd` | Result |
|---|---|---:|---:|---|
| main | real (even-Y terms only) | −3.928905934956 | −3.928905934956 | match, 6e-15 |
| main | same, columns reversed | −3.928905934956 | −4.259848641131 | differs, so the test does check bit order |
| dev | complex (odd-Y terms) | −5.428529748899 | −5.428529748899 | match, 2e-14 |

To run `dev` locally, I used the command below. `dev`'s uv environment fails to build h5py when
`pkg-config` is missing.

```bash
uv run --python 3.14 --no-project --with jax,qiskit,scipy,numpy --with-editable <dev worktree> python ...
```

### 3.2 Subspace quality: TAM selection vs hop-BFS

The test compares three ways of choosing the same number of states, then scores each by exact
projected ground energy:

- **Model:** 1D periodic XXZ, n = 16.
- **TAM:** run in numpy with 2-pass Gram–Schmidt, top-*k* keeping ties, d = 40 iterations.
- **BFS:** the same number of states, taken in breadth-first order of nearest-neighbour hops from
  |Néel⟩. This is `dev`'s `xxz_krylov` fixture.
- **Oracle:** the best possible subspace of that size, the states with the largest |ψ₀|.

Errors are E − E₀ in Hamiltonian units; lower is better. E₀ = −28.569 at Δ = 1 (half-filling
sector, 12,870 states).

| Δ | k | size | TAM error | BFS error | oracle error | TAM / BFS |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 16 | 2748 | 0.905 | 0.978 | 0.767 | **0.92** |
| 0.5 | 256 | 4175 | 0.494 | 0.688 | 0.272 | **0.72** |
| 1.0 | 16 | 2470 | 0.630 | 0.728 | 0.460 | **0.87** |
| 1.0 | 256 | 3091 | 0.530 | 0.610 | 0.275 | **0.87** |
| 2.0 | 16 | 1918 | 0.530 | 0.192 | 0.112 | 2.75 (worse) |
| 2.0 | 256 | 2651 | 0.153 | 0.163 | 0.051 | **0.94** |

- **Where TAM helps:** at Δ ≤ 1, where the ground state is most spread out, TAM's subspaces are
  8–28% closer to E₀ than hop-BFS at the same size.
- **Where it loses:** at Δ = 2 with small *k* it is 2.75× worse. There the ground state sits near
  Néel, which hop-BFS covers exactly.
- **What neither closes:** both stay 1.3–2× further from E₀ than the oracle, so most of the
  selection gap is still open.
- **Limits:** one n, one random seed, no repeats. Read this as a trend, not a measurement.

## 4. Recommendations

1. **No changes to `rqutils/`.** Every solver-side idea from TAM already exists on `dev` or was
   measured and declined there.
2. **Document the integration.** If anyone pairs TAM with rqutils, the diagonalizer is one line
   and needs no conversion:

   ```python
   run_arnoldi(..., diagonalizer=lambda H, b: (sqd(H, b, return_eigvec=False), None, b))
   ```

   Set `states_size` by hand once N passes about 1e5. The pool grows on every call, so the
   power-of-two default wastes up to 2× memory.
3. **If selection quality matters, commit a study.** Put it in `poc/tam_selection.py` with a
   write-up beside it, following `dev`'s poc convention. It should include:
   - several seeds, and n from 16 to 24;
   - a sweep over Δ;
   - a third arm using `recovery.py`-style occupancy resampling, the selector spinchain actually
     uses;
   - as the metric, the energy error at equal subspace size, plus the gap to the top-|ψ₀| oracle.

   `markdown/spinchain/rqutils-multiobs-response.md` §7 names selection quality as the lever that
   could change priorities.
4. **Pass the TAM-side issues upstream** to its authors if useful: truncation emptying the vector on
   ties, the dense basis growing as pool × vectors, and the single-pass Gram–Schmidt.
