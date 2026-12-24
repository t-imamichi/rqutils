# TODO

Open work as of 2026-12-24, on `dev` at `297b74d`. Each item names what decides it, and where to read
first.

## 1. Evaluate `Matvec.BCSR` on a GPU

`"bcsr"` is measured on a CPU only (`poc/sparse/cpu-kernels.md`), where its speed is jaxlib's CSR call.
On a GPU the question is whether `jax.experimental.sparse.BCSR` reaches cuSPARSE or silently falls back.
`poc/sparse/gpu_bcsr.py` is written for this and smoke-tested off a GPU only.

`BCSR` lowers to cuSPARSE only with `jax_bcoo_cusparse_lowering` set (default `False`) and int32 indices
(`poc/sparse/cpu-kernels.md`, Open 5). The script does not set the flag, so a plain run measures the
generic fallback.

- [ ] Run `uv run python poc/sparse/gpu_bcsr.py --device 0` twice: once as is, and once with
  `JAX_BCOO_CUSPARSE_LOWERING=1` in the environment (the children inherit it). Its defaults are
  `type1`–`type4` at `2^17 2^19 2^21`, 3 repeats and 30 matvec rounds.
- [ ] Check the `kernel` line first. An empty custom-call list for `bcsr` is the fallback, and its
  timings then measure the wrong kernel. The CPU call is skipped the same way when `data`'s dtype
  differs from the vector's.
- [ ] Compare `bcsr` against `pairs`:
  - the solve's build, solve and check stages;
  - `peak` device memory;
  - the one-vector and `(2, N)` matvecs, by paired win count.
- [ ] Add `"pairs"`' entries as a `jax.experimental.sparse.BCOO` arm under the same flag. That is cuSPARSE's
  coordinate-format SpMV in place of `_scan_add`'s scatter. The expected gain is small, since that SpMV uses atomics
  much as the scatter does, and it is redundant if `BCSR` wins. `cpu-kernels.md` rules `BCOO` out on a
  CPU only, where it has no kernel.
- [ ] If `bcsr` wins on the GPU too, decide whether it should replace `INDICES` as `sqd`'s default for
  spinchain-sized runs. That default is kept for generality (`poc/sparse/gpu.md`).
- [ ] Write `poc/sparse/gpu-bcsr.md` following `poc/sparse/pairs.md`, and add a `NOTES.md` verdict.
- [ ] While on the GPU, run `poc/lanczos/end_to_end.py` too (item 3, gate 3).

## 2. `jnp.searchsorted(method=...)` in `get_xsource`

`get_xsource` calls `jnp.searchsorted` with the default `method="scan"` (`rqutils/sqd/_states.py:294`).
jax also offers `"scan_unrolled"`, `"sort"` and `"compare_all"`, and `"sort"` is usually faster on a GPU
for many queries. The search is 66–97% of an `"onthefly"` solve, so this could narrow `"onthefly"`'s
12–123× gap to Fulqrum's matrix-free mode (`poc/fulqrum.md` §6). For the stored kernels the search is
4.5–8.4% of a solve, capping the gain at 1.09×. Only the `uint64`-key path (`B ≤ 8` bytes) uses
`searchsorted`; the wider path is an explicit binary search.

- [ ] A/B the four methods through whole `"onthefly"` solves, warm and interleaved, on a CPU and a GPU,
  at sizes that span the crossover. Assert the arms' lowered text differs (`CLAUDE.md`, Measuring).
- [ ] If one wins, pin the method per platform with `platform_dependent`, as `_scan_add` does, and record
  the result in a `poc/*.md` write-up with a `NOTES.md` verdict.

## 3. Lanczos integration

A jitted thick-restart Lanczos makes whole `sqd()` calls 1.43–5.29× faster on every kernel, at
`ground_locg`'s 9 vectors, and is honest in float32 once it verifies (`poc/lanczos/lanczos.md`). That is
measured on a CPU, on one Hamiltonian family, to `2^21`.

**Gates, before any library change:**

- [ ] **Spinchain's Hamiltonian at its sizes**: `TABLES` at N ≥ 1.5M, with their `atol`/`rtol`, a mesh,
  and near-degenerate gaps. This is the gate that decides it (`lanczos.md` Open 1). It needs a fixture
  built from their Hamiltonian, not `xxz`.
- [ ] **Sharded timing on a real interconnect.** Only the collective counts are measured (`lanczos.md`
  §5), and `poc/sqd-multinode.md` §4 shows multi-node runs losing speed today.
- [ ] **GPU timing** of `end_to_end.py`.

**Design, if the gates pass.** This is a clean break with no compatibility shims, per the agreed direction:

- [ ] Choose the interface. `sqd`'s solver options shrink to `rtol`, `atol`, `maxiter` and the basis shape
  `(m, keep)`. `prefilter`, `prefilter_hi` and `batch_matvec` raise `TypeError`, as `cache_level` and
  `tol` do. `ground_locg` goes, along with `eigenpair_3x3` (Cardano) and the Chebyshev prefilter.
- [ ] Carry over `ground_locg`'s guard contracts, each with a test that fails without it:
  - a zero or non-finite start returns NaN with `converged=False`;
  - a zero `β` (an invariant subspace) beyond the current guard;
  - `atol`, and the accept-anything checks `_check_tols` makes;
  - the `debug` trajectory, or a replacement instrument;
  - a stop when the tolerance is below the floor (untested: no case reached one).
- [ ] Keep `verify` plus the fresh restart as the only convergence path. The Ritz estimate alone overclaims
  up to 6.5× in float32 and 1.28× in float64 (`lanczos.md` §4).
- [ ] Keep the `M + 3` memory form: one `dynamic_update_slice` of the head rows, with stale rows masked
  (`lanczos.md` §3). Assert the vector count with `memory_analysis` in a test, since four natural forms
  hold 14–27 vectors.
- [ ] Port the sharded form (`P(None, *spec)` basis, replicated coefficients). Add a `test/sharded/*.py`
  case asserting the collective counts and the eigenvector spec.
- [ ] Rewrite `CLAUDE.md`'s `ground_locg.py` section and the closed investigations that assume LOBPCG:
  Davidson, the `(3, N)` restack, the `Ax` reuse, the 7-vector working set.
- [ ] Decide on degeneracy separately. Spinchain's request D2 (the degenerate ground eigenspace) needs a
  block Lanczos, which is unmeasured.

## 4. Port important `dev` changes to upstream `main`

`main` and `dev` share only `dc63162`. `origin/main` (`9b1450b`) still has a single `rqutils/sqd.py`, its
`ground_locg` with `tol=` and `orth=`, and `from_paulisum(force_real=)`. So each port is built against
`main`'s code as a small PR, not cherry-picked (`CLAUDE.md`, Git). Fetch first: `origin/main` is as of
the last fetch.

**Silent wrong answers, still present on `main`, in order of how directly they hit a user.** These are
checked against `origin/main`'s source.

- [ ] **The `n` factor in the convergence scale.** `ground_locg.py` has `reltol *= xcurr.shape[0]`, and
  at large `n` the bound exceeds `‖A‖`, so the first iterate can report convergence on an arbitrary
  eigenpair. `dev`'s rule: `CLAUDE.md`, "Do not put an `n` factor in `rtol`'s scale". The smallest port
  drops the factor. The full `atol`/`rtol` split is a signature change, which is upstream's call.
- [ ] **A one-hot seed at the diagonal minimum.** `run_sqd`'s `vinit` is an index (`jnp.argmin`). A
  one-hot cannot leave its connected component, so a Hamiltonian that splits into blocks returns that
  block's minimum. `dev` uses a pseudo-random spread (`_spread_seed`) plus a weight carrying the seed
  component's sign.
- [ ] **Multi-process scalar read.** `sqd` does `float(result[0])`, which raises "spans non-addressable
  devices" on a multi-process mesh (`CLAUDE.md`, `_host_scalar`; `poc/sqd-multinode.md` §1). The port is
  a non-collective local read.
- [ ] **A zero or non-finite iterate reports convergence.** There is no `isfinite` guard. A zero start
  returns a converged `0.0` (`NOTES.md`, "ground_locg.ground_locg: a zero or non-finite iterate reported
  convergence").
- [ ] **A non-finite coefficient reaches the solve.** `from_paulisum` has no check. `dev` raises
  `ValueError`.
- [ ] **`hproj(unique_states=True)` on unsorted or duplicated input** returns a non-symmetric projection
  without raising. `dev` raises.
- [ ] **No independent residual check after the solve.** `dev`'s `sqd` recomputes the residual and raises
  `EigenpairCheckError`. It is larger to port, and it is what caught several of the defects above.

**Features: offer, don't push.** These are upstream's call, and each is larger:

- [ ] `Matvec` kernels, including `"pairs"`/`"bcsr"` (sparse, 1.3–5.0× on a CPU) and the real-group float64
  diagonal cache.
- [ ] The Chebyshev prefilter (1.49× median end to end), or the Lanczos instead, if item 3 lands first.
- [ ] `batch_matvec`, which cuts the sharded all-gathers 3 → 2.

**Process:**

- [ ] Open an issue first, listing the defects with their reproducers, before any PR. `main`'s
  maintainer works through reviewed PRs, and `orth=` excited states and the sharded `uniquify_states`
  exist only there.
- [ ] Each PR gets a regression test that fails on `main` as it is: an independent reference, not
  self-consistency (`CLAUDE.md`, Writing tests).

## 5. int64 indices

Two ceilings, and they bind at very different sizes (`poc/fulqrum.md` §8, `markdown/scaling-beyond-int32.md`
§1):

- **Stored entries**: `_check_entries` (`rqutils/sqd/_sparse.py:78`) raises once `"pairs"`/`"bcsr"`
  store more than 2^31 − 1, suggesting `Matvec.INDICES`. This is the realistic one. At `type2`'s 11
  entries per row it binds near 1.95×10⁸ states, 11× below the cap on `N`.
- **States**: `N ≤ 2^31 − 1` (`_MAX_STATES`), at `uniquify_states`' iota, `get_xsource`'s positions and
  every index table. Lifting it only pays across nodes: 2^31 states hold ~240 GB of solver vectors.

**Entries first, chosen per solve.** Follow Fulqrum's pattern. The count is known on the host before the
jitted solve, so pick int32 or int64 statically from it, at one extra compiled variant. Below the ceiling,
the int32 path stays byte-identical.

- [ ] Widen `"bcsr"`'s `indptr` and `indices` together, at +4 B per entry (+20% on a complex
  operator). Measured on a CPU (jax 0.12.1, 2026-12-24): jaxlib's native CSR call takes int32/int32 or
  int64/int64, but **a mixed pair silently falls back** to the generic path, with the right answer.
  Assert the native call in the test, as `TestBcsrKernel` does for `data`'s dtype. For `"pairs"`, widen
  the chunk offsets and build accumulators.
- [ ] Check whether the cuSPARSE lowering (item 1) accepts int64 at all. It is documented for int32.
- [ ] Replace `_check_entries`' raise with the dtype choice, keeping a raise for anything that cannot
  widen.
- [ ] Test the switch without a 2^31-entry fixture: patch the threshold down in a fresh subprocess,
  assert the int64 arm is taken (`memory_analysis` or the lowered text), and check the energy against
  the int32 arm. Then make one real run past 2^31 entries on a large-memory node.
- [ ] Mirror Fulqrum's memory check: compute the operator's bytes for the chosen dtypes before
  allocating, and raise rather than run out.

**States only if the target needs it.** `scaling-beyond-int32.md` §1 makes it a static `index_dtype`
defaulting to int32, never a global switch: `xsource` doubles per state per X group, and the gather
kernels are memory-bound.

- [ ] Defer until a workload needs N > 2^31 − 1 across nodes. Check that document's §5 first: there,
  cutting `J` mattered before raising `N`.

## 6. A small Qiskit-native `sqd`: Lanczos + `"bcsr"` only

The end state items 1 and 3 point to. This is a clean break (no compatibility shims), and `rqutils.sqd`
migrates to it rather than living beside it: the MLX port is the precedent for not keeping two solver
implementations. It is about 550 lines against today's ~3,500 for the same job.

**Targets**: one device, a mesh and multiple nodes. **Gates**: item 1 (`BCSR` reaches cuSPARSE on the GPU),
and item 3's gates (spinchain's Hamiltonian, sharded timing). Until both pass, build it as a prototype and A/B it against `sqd`.

**Public surface: two functions, Qiskit types in and out.**

- `ground(H: SparsePauliOp, states, *, rtol, atol, maxiter) -> (energy, vector, basis)`
- `expvals(ops: Sequence[SparsePauliOp], basis, vector)`: spinchain's many-observable contraction (87
  operators at n=30, 8–21% of a run), each operator a BCSR built once.
- No `Matvec`, `prefilter`, `batch_matvec`, `debug` or `packed`. The `(labels, coeffs)` input form goes.

**`PauliSumXZ` is removed, not redesigned.** With one host-built kernel, the Pauli form never reaches
the device:

- [ ] Read `SparsePauliOp`'s `paulis.x`, `paulis.z`, `paulis.phase` and `coeffs` directly. The math is
  already Qiskit's, `P = (-i)^{q} Z^z X^x` with `q` = label phase + `popcount(x & z)`, and
  `paulis.x[:, q]` is qubit `q`, so nothing is reversed. A matrix element is
  `⟨s ⊕ x| c P |s⟩ = c · (-i)^{phase + popcount(x&z)} · (-1)^{popcount(z & (s ⊕ x))}`.
- [ ] Group by X inside the build (`np.unique(x, axis=0, return_inverse=True)`).
- [ ] Drop everything only the dense kernels needed: the Z-group rectangle, `num_real_groups`,
  `term_counts`, `identity_first`, `zfree_first`, the pad bit, `255` fillers and the decode shift.
  Several `CLAUDE.md` silent-wrong-answer rules go with them.
- [ ] Move `from_paulisum`'s checks (Hermitian, finite coefficients) into the build, porting its tests.
- [ ] Use float64 `data` when no term has an odd number of Y factors, complex128 otherwise. It must match
  the vector's dtype, or jaxlib silently skips its CSR call.

**States in `BitArray`'s layout.**

- [ ] Accept Qiskit's `BitArray` directly, plus a bool `[N, n]` array where column `q` is qubit `q`,
  packed once into the same layout. Verified (qiskit 2.6.3, n = 5, 8, 13, 60):
  - uint8 rows, big-endian, bit `q` at byte `nbytes − 1 − q//8`, position `q % 8`;
  - `get_bitstrings()` puts bit `q` at character `n − 1 − q`;
  - `BitArray.from_bool_array(b, order="little")` takes column `q` = bit `q` directly and round-trips
    exactly, equal to `np.packbits` of the reversed, left-padded columns.
- [ ] Sort, deduplicate and search the rows as fixed-width byte strings. `memcmp` order is numeric order
  (verified with the layout). Use `uint64` keys as a fast path for `n ≤ 64`.
- [ ] Return the basis in the same layout. A `BitArray` is indexed by classical bit, so the qubit map
  stays the caller's.

**Sharded and multi-node: a row-partitioned BCSR.**

- [ ] Give each device a contiguous block of rows, split by **entry count**, not row count, as
  `"pairs"`' term-parallel slices are. Its output is then the `P('x')` slice the Lanczos vector already
  uses, with the basis sharded as now (3 all-reduces per step).
- [ ] Renumber each block's columns to the distinct ones it touches, with a local column map. One
  gather per matvec brings in those vector entries, as `sqd`'s single all-gather does today.
- [ ] Keep each block's `indptr` and `indices` int32 whenever the block's own entries fit, even past
  2^31 global states or entries. Only the column map is int64, and it is a plain gather, outside the
  CSR call's dtype pairing. This makes item 5 mostly unnecessary for this design.
- [ ] First build: every process holds all samples on the host, deduplicates and sorts them identically,
  and builds only its own row block. That is 8 B per state at n = 60, ~17 GB per node at 2^31 states. A
  partner can be any state, so the search needs the whole sorted list. This also removes "every
  process builds the whole operator", the reason multi-process `"pairs"` has never run.
- [ ] Later, if host memory binds: range-partition the states with exchanged splitters, as
  `poc/partition-states.md` built bit-identical for `uniquify_states`.
- [ ] Measure per-device memory, not only time. For a general Hamiltonian the gather reaches arbitrary
  columns, so a matvec still holds about a full vector: the `13 N`-style floor.
- [ ] Test on real processes. Virtual devices cannot reach the multi-process failure class. Follow
  `CLAUDE.md`'s rules:
  - read host scalars through `_host_scalar`;
  - assert `addressable_shards` against `sharding.num_devices`;
  - put no collective behind a host-side conditional. The Lanczos's `verify` is a `lax.cond` inside the
    jit with a replicated predicate, which is safe.
  - Follow `examples/svsim.py`'s per-rank output convention for the returned vector.

**Kept, ported with their tests:**

- [ ] The host pair search with the triangle trick (`_search_pairs`). Port it rather than re-derive it:
  it holds the sorted-states, key-width and 8-byte-boundary invariants.
- [ ] The Lanczos with `verify` plus the fresh restart, at `M + 3` vectors (item 3).
- [ ] An independent residual check after the solve.

**Open:**

- [ ] **Memory.** `"bcsr"` stores every entry. At `type2`'s density it is 0.22–0.23× `"tables"` on a CPU,
  but a denser Hamiltonian has no fallback kernel.
- [ ] **`svsim`** also uses `PauliSumXZ` to compile gates. Give it its own small form, or leave it out of
  this package.
- [ ] **Degeneracy** (spinchain's D2) is unsolved by either solver.
