# Recommendation: accelerating `sqd`'s `"pairs"` solves on macOS and on NVIDIA

Status: **for review**, 2026-12-20, from the `mlx-pairs` branch (nothing merged to `dev`). Figures marked
*measured* come from `poc/sparse/mlx-pairs.md` (cited by section) or `poc/sparse/tune.md`; *estimated* means
arithmetic on those, not a run; *unmeasured* means no one has run it. The Mac is an M5 Max (6 performance and 12
efficiency cores, 40 GPU cores, 64 GiB), jax 0.12.1. Fixtures are `xxz` at n=60: `type1` (0.4–0.5 pairs per
state) and `type2` (about 5), both with complex factors. §23's matvec and solve timings, and one of the two
`2^24` runs, were taken while other work loaded the machine.

## 1. Summary

One addition is worth making to the library: **a row-layout matvec that stores no factors (`"coded"`), first as
a native CPU kernel, later as a Pallas kernel for NVIDIA.** It is the only change measured to make solves both
faster and smaller than `"pairs"`. Everything else is either a cheaper partial step, a tip for users, or a
measurement to make first.

| rank | change | platform | gain | memory | new code | status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | row-layout `"coded"` matvec, CPU `jax.ffi` | macOS, Linux CPU | solve 1.53× / 6.28×, end to end 1.43× / 5.17× at `2^24` | operator 0.70–0.77× / 0.42–0.43× `pairs`' | ~740 lines C++ + Python in the proof of concept, plus packaging | *measured* in `poc/` |
| 2 | a `jax.experimental.sparse.BCSR` kernel, replacing `"tables"` | macOS, Linux CPU | solve 1.33× / 4.96×, end to end 1.25× / 3.66× `pairs` at `2^24` (~1.27× / ~4.06× with a direct build, *estimated*); 11–13× `"tables"` at `2^21` | operator 1.7–2.1× `pairs`', solve +16–32%; 0.22–0.23× `"tables"`' | ~30 lines, pure JAX | *measured* at `2^21`, `2^24` |
| 3 | 6 virtual CPU devices, existing mesh path | macOS | end to end 0.84× `type1`, 1.86× `type2` | unmeasured | none (a documentation note) | *measured* at `2^17`, `2^21` |
| 4 | cuSPARSE `BCSR` A/B against tuned `"pairs"` | NVIDIA | expected about a tie | ~2× `pairs`' | a flag and the rank-2 code | *unmeasured* |
| 5 | `"coded"` as a Pallas kernel | NVIDIA | unknown; memory is the prize | ~0.4–0.8× `pairs`' (*estimated*) | a Pallas kernel, shared layout builder | *unmeasured* |
| 6 | profile, then fuse, the solver's vector work | both | the remaining 70–86% of a Mac solve | — | depends on the profile | *unmeasured* |

## 2. Why the matvec layout, and why it is now the solver that limits

`"pairs"` stores each transition once and scatters it into both endpoints. On XLA's CPU backend that scatter
runs far below memory speed. **The row layout** gathers each row's entries instead, both directions of every pair,
so rows are independent and need no scatter (`mlx-pairs.md` §14, §20). That one change, as a native CPU
`jax.ffi` call on a thread pool, gave (*measured*, §20):

| fixture | matvec vs `pairs`, width 1 / 2 | solve vs `pairs` | end to end |
| --- | --- | --- | --- |
| `type1` `2^24` | 5.7× / 5.5× | 1.59× (1.39× in a second, loaded run) | 1.35× |
| `type2` `2^24` | 16.5× / 10.2× | 6.23× (6.02×) | 4.32× |

It matches the Apple GPU kernel's 1.56× / 5.31× (§19) without the GPU. **After it, the matvec is only 11–41%
of a solve on the Mac**: the rest is `ground_locg`'s own vector work (§19, §20). That fixes the order of
everything below.

## 3. macOS

### 3.1 Ship the `"coded"` row-layout matvec as an opt-in CPU kernel

**What it is** (§22, §23):

- **No stored factors.** Each entry holds its source (4 B) and a 1 B code.
- **The code indexes a table of the operator's distinct factors**: 4 on both fixtures. `lean`, the fallback past
  65,536 distinct factors, stores the X group instead and recomputes the factor from the state bits per matvec.
- **The diagonal and the states are read from the solve's own arrays**, so the operator copies neither.
- **Deterministic**: each row is summed in one fixed order, independent of the thread count.

*Measured* results:

| | `type1` | `type2` |
| --- | --- | --- |
| operator memory vs `pairs` (`2^21`, `2^24`) | 0.77×, 0.70× | 0.43×, 0.42× |
| `lean` solve vs `pairs` (`2^21` quiet; `2^24`) | 1.48×; 1.39× | 4.28×; 4.61× (loaded) |
| `coded` matvec vs `lean`, `2^21` (loaded) | 1.3–1.9× | 1.3–1.9× |
| `coded` solve / end to end vs `pairs`, `2^24` (load 4–8) | 1.53× / 1.43× | 6.28× / 5.17× |
| accuracy | 5 ulp of scipy, eigenvalues within 7e-15 | 7 ulp, within 7e-15 |

**How it would fit the library**:

- **A new `Matvec` member**, `sqd`-only like `"pairs"`, built on the host from the same `_group_pairs` search.
  The zero filter already runs inside the native load (§22), keeping exactly the entries `_nonzero_pairs` keeps.
- **The residual check stays the independent one** (`_sparse_residual`). It reads none of the operator, so a wrong
  operator cannot vouch for itself. Using the fast matvec for it would save about 10% end to end, but only
  as an explicit opt-in.
- **Under a mesh it is simpler than `"pairs"`**: each device owns a contiguous range of rows, so a matvec needs one
  all-gather of `x` and no reduce-scatter. `"pairs"`' term-parallel form needs both
  (`markdown/pairs-mesh-proposal.md`). This is *unmeasured*.

**The hard part is packaging, not code.** An XLA FFI handler is C++ compiled against jaxlib's headers. The proof
of concept compiles at first use with `xcrun clang++` (`poc/sparse/ffi_build.py`), so it needs Xcode's
command-line tools. The options:

1. **Prebuilt wheels** per platform and jaxlib ABI: most robust, most CI work.
2. **Compile at first use**, falling back to `"pairs"` with a warning when no compiler is found: no CI, but the
   first call is slower and depends on the user's toolchain.
3. **Stay pure JAX** and take §3.2 instead.

This is the decision that shapes the rest (§6).

**Before building it**, rerun on a quiet machine (`mlx-pairs.md`, Open items 8–10):

- `coded` at `2^24`;
- interleaved `pairs` / `lean` / `coded` solves at `2^21` and `2^24`;
- the thread count (6 against 18), rows per block, and a default prefetch distance.

### 3.2 If native code is ruled out: a `jax.experimental.sparse.BCSR` kernel

- **What it is**: `BCSR`'s `bcsr_dot_general` lowers on CPU to jaxlib's own CSR kernel. Its output is
  bit-identical to the native layout's.
- **Gain** (*measured*, §21): the matvec is 1.4–2.1× `pairs` on `type1` and 6.8–9.9× on `type2`. It is
  single-threaded, so the native kernel is 1.4–3.3× faster.
- **Solve gain** (*measured*, §21, light load): 1.32× / 4.31× at `2^21` and 1.33× / 4.96× at `2^24` on
  `type1` / `type2`; end to end 1.21× / 3.17× and 1.25× / 3.66×. Its host-side layout build is the slowest of
  the arms, 19.5 s against `pairs`' 11.4 s on `type2` `2^24`. `coded` was 1.53× / 6.28× in the same run.
- **A direct build closes that gap** (*measured*, §21, load 2–6.5): 1.64× / 1.75× faster on `type2` at `2^21` /
  `2^24` (19.5 → 11.1 s, level with `pairs`' own), 1.07–1.08× on `type1`, the same entries in every row. It
  replaces `_sparse_operator` plus a host column sort with:
  - one factor pass, where the library computes every factor twice;
  - the zeros dropped on the host;
  - placement group by group with a running counter per row, sort-free because a state is in at most one pair
    per X group. This is the library's old `_sort_by_target`; here it beats a stable device sort by row 2.5×.

  With it, `type2` `2^24` end to end would be about 4.06× `pairs`' (*estimated*, from the earlier solve times).
  `type1` gains little: the shared state uniquification, pair search and 1.1 s diagonal dominate its build.
  Its build-time peak is unmeasured.
- **Cost** (*measured*, §21, `2^21`): it stores a complex factor per entry in both directions, 1.7–2.1× `pairs`'
  operator with the diagonal included. The solver's own vectors, the same for every arm, dilute that to 16% more
  memory for the whole solve on `type1` and 32% on `type2`. Its host-side layout build also has the highest peak,
  14% above `pairs`' on `type2`. `coded`, for comparison, is 21% below `pairs` on `type2`.
- **Against `"tables"`** (*measured*, §21, `2^21`, load 4–6): 11.4× / 12.7× faster end to end at 0.22× / 0.23×
  the solve's memory, with identical eigenvalues and iterations. `"tables"` holds an index and a factor for every
  X group and state, misses included; `BCSR` holds only the entries inside the subspace. It is the one other
  kernel `BCSR` can replace: `"indices"` and `"onthefly"` store no factors, and jaxlib's kernel reads stored ones.
  The gap is larger than the library docs' `"pairs"` at 3.1–4.0× `"tables"` predicts (4–5×); no `"pairs"` arm ran
  alongside.
- **It cannot be made faster in pure JAX** (*measured*, §21, matvec at `2^21`):
  - split into row blocks, the CSR calls run one after another: up to 2.4× slower;
  - over 4–16 virtual devices, the per-matvec all-gather costs more than the split saves, and even without it
    the split gives `type1` 1.5–1.7× and `type2` nothing;
  - keeping the diagonal out of the matrix saves 20 B/state (about a tenth of `type1`'s solve memory) for a
    6–29% slower matvec. Not worth it on `type2`, and only a memory knob on `type1`.

  The cheap gain left was the build, and the direct build above takes it.
- **Recommendation**: add it as a kernel in place of `"tables"`, which it beats on both axes, and enable it
  only where pairs per state are high. On `type1` its +16% memory over `"pairs"` buys 1.2–1.25× end to end, on
  `type2` its +32% buys 3.2–3.7×. Select it from a memory budget computed after the pair search, falling back
  to `"pairs"`, and pin its lowering to jaxlib's CSR call in a test, since the API is experimental. Build it
  directly from the searched pairs, not through `_sparse_operator`.

**Ruled out, read from jax 0.12.1's source:**

- `BCOO`: no CPU kernel, only the generic gather plus scatter-add.
- Pallas: no compiled CPU backend, only `interpret=True`.
- XLA CPU flags: none parallelizes a scatter.

### 3.3 A free tip: six virtual CPU devices for `type2`-like Hamiltonians

`"pairs"` already runs under a mesh. Started with `--xla_force_host_platform_device_count=6` and a 1-D mesh,
`sqd` ran (*measured*, §21, end to end at `2^21`):

| fixture | 6 devices | 12 devices |
| --- | --- | --- |
| `type2` | 1.86× | 1.49× |
| `type1` | 0.84× | 0.58× |

- **Why 6 and not 12**: 6 matches the performance cores; the efficiency cores slow the per-matvec collectives.
- **How to ship it**: a documentation note, not a default. Name the switch only after measuring more
  Hamiltonians than two.

### 3.4 Next: the solver's vector work

With a fast matvec, `ground_locg`'s vector operations are 70–86% of a Mac solve (§19, §20). Unknown so far:

- **How that time divides among operations.**
- **Whether complex arithmetic is the cost.** Complex JAX vector ops ran at about 101 GB/s against about 300 GB/s
  for real ones (§15).
- **Whether fusing the post-matvec dot products and norms pays.**

**Profile before touching it.** CLAUDE.md's constraints apply: no second solver implementation, and the
re-orthogonalization and balancing guards stay.

### 3.5 Not recommended for the library

- **The Apple GPU path (MLX / Metal).** It matches the CPU kernel's speed but emulates float64 on a GPU without
  it, needs Metal-specific buffer plumbing, and its vector-op port would be the second solver CLAUDE.md
  forbids (§15, §19). Keep it as the proof of concept.
- **Float32 anywhere in the solve.** It is closed (CLAUDE.md, "Reduced precision in `ground_locg`").
- **Two small kernel ideas, tried and dropped** (§23):
  - a float64 copy of the diagonal: about 1% of a solve, for +8 B/state;
  - assigning codes during the load: no measurable gain.

## 4. NVIDIA

None of the CPU results transfer automatically. On a GH200, `"pairs"`' scatter-add uses fast atomics and is
already tuned, and the row-sorted layouts measured there lost or were mixed (`poc/sparse/tune.md` §3):

- `"ell"`: 0.28–1.50× tuned `"pairs"` per iteration, at +36% operator memory.
- `"csr"`: dominated. It was a target-sorted scatter in XLA ops, not jaxlib's CSR kernel, so it says nothing
  about §4.1.

### 4.1 One cheap A/B first: cuSPARSE `BCSR`

- **What is new**: `BCSR` lowers to cuSPARSE on CUDA, which has never been tried here.
- **Conditions**: it does so only with `jax.config.update("jax_bcoo_cusparse_lowering", True)` (default `False`),
  int32 indices, and matching data and vector dtypes. Otherwise it silently uses the generic path.
- **Expectation** (*estimated*): about a tie with tuned `"pairs"`. It reads about twice the operator bytes, but
  needs no atomics.
- **Cost**: §3.2's code plus the flag. If it wins, it replaces `"tables"` on NVIDIA too.

### 4.2 The real prize is memory: `"coded"` as a Pallas kernel

- **Why memory**: device memory is the binding constraint on a GPU. An operator at about 0.4–0.8× `"pairs"`'
  (*estimated* from the CPU's 0.42–0.77×) means a larger subspace per GPU, or fewer GPUs for the same one.
- **Why it suits a GPU**:
  - recomputing a factor or looking it up in a tiny table is cheap;
  - per-row gathers write each output once, with no atomics.
- **Why Pallas**: it compiles through JAX itself (Mosaic GPU), so there is no C++ build to package. It can share
  the direct, sort-free layout builder of §3.2.
- **Speed**: *unmeasured*. Prototype it on a GH200 against tuned `"pairs"`, at the sizes you target.

### 4.3 Profile before optimizing anything else

On HBM, the split between matvec and vector work may differ from the Mac's. That split decides whether §4.2 is
a memory feature or also a speed one, and whether the solver's vector work is worth fusing there.

## 5. Proposed order

1. **Quiet reruns on the Mac** (§3.1), to confirm the `coded` and `2^24` numbers. Add one cheap A/B for the
   library as it is: whether group-by-group placement also beats `"pairs"`' device sort by `i`, 3.3 s of
   `type2`'s `2^24` build (`mlx-pairs.md`, Open item 10). Computing `"pairs"`' factors once instead of twice is
   not worth it, about 0.2% end to end (§21).
2. **The packaging decision** (§6), then **the `"coded"` CPU kernel as an opt-in `Matvec`**, with tests: against
   an independent reference, per CLAUDE.md, and the width-2 columns-`2^30`-apart check the proof of concept
   already runs.
3. **The cuSPARSE `BCSR` A/B on a GH200** (§4.1).
4. **A Pallas `"coded"` prototype on a GH200** (§4.2), if memory per GPU matters for the target sizes.
5. **A profile of the solver's vector work on both machines** (§3.4, §4.3).

## 6. Decisions needed

- **Packaging for the native kernel**: prebuilt wheels, compile at first use with a fallback, or pure JAX only
  (§3.1).
- **Whether an opt-in fast residual check is acceptable**, trading the check's independence for about 10% end to
  end (§3.1).
- **Target sizes on NVIDIA**: whether memory per GPU binds, which decides whether §4.2 is worth building.
- **Whether `BCSR` replaces `"tables"`** or sits beside it as a fifth kernel (§3.2). Removing `"tables"` is a
  public-API break, like the `"csr"` and `"ell"` removals.

## References

- `poc/sparse/mlx-pairs.md`:
  - §14: row layout;
  - §15: vector ops on the GPU;
  - §19: Metal `jax.ffi`;
  - §20: CPU `jax.ffi`;
  - §21: native JAX (`BCSR`, against `"pairs"`, `"tables"` and its native speed-ups) and the virtual mesh;
  - §22: `lean`;
  - §23: `coded` and the dropped ideas;
  - Open: items 8–11.
- `poc/sparse/tune.md` §3: GPU tuning of `"pairs"`, `"ell"` and `"csr"`.
- `poc/sparse/pairs.md` §9–§10: the library's `"pairs"`, and ELL on CPU.
- `markdown/pairs-mesh-proposal.md`: `"pairs"` under a mesh.
- Code on `mlx-pairs`:
  - `poc/sparse/cpu_ffi/cpu_pairs.cc` and `poc/sparse/cpu_pairs.py`;
  - `poc/sparse/ffi_build.py`;
  - `poc/sparse/mlx_solve.py`, arms `cpu`, `lean`, `coded` and `bcsr`.
