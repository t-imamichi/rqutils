# Recommendation: a `BCSR` kernel beside `"tables"`, for `sqd` on a CPU

Status: **for review**, 2026-12-22. Evidence: `poc/sparse/cpu-kernels.md` (CPU kernels, `BCSR`, the build, virtual
devices) and `poc/sparse/apple-gpu.md` (the Apple GPU), cited by section. Hardware: an M5 Max, jax 0.12.1.
Fixtures: `xxz` at n=60, `type1` (0.4–0.5 pairs per state) and `type2` (about 5).

## 1. Decision

**Add one kernel: `"pairs"`' operator laid out by row as CSR, applied with `jax.experimental.sparse.BCSR`, as a
new `Matvec` member beside `"tables"`.** It is a one-line `BCSR` product in pure JAX on a sort-free host build (`poc/sparse/rows.py`). Do not
retire `"tables"` until spinchain's benchmark has run it (§3).

| | `BCSR` vs `"pairs"` | `BCSR` vs `"tables"` |
| --- | --- | --- |
| speed | solve 1.32–1.33× / 4.62–4.96×, end to end 1.24–1.25× / 3.65–3.66× (`cpu-kernels.md` §4) | 11.4× / 14.7× end to end (§6) |
| memory | the solve +16% / +32% (§4) | 0.22× / 0.23× (§6) |

## 2. Why this kernel

- **The row layout is the gain.** `"pairs"` scatters each transition into both endpoints, and XLA's CPU scatter
  is slow; by row, a matvec only gathers (§1).
- **`BCSR` gets it without native code.** Its CPU lowering is jaxlib's CSR kernel, bit-identical to a native
  handler on the same layout (§4). A threaded C++ `jax.ffi` handler (`cpu`) or a factor-coded one (`coded`) is
  faster, at 1.5–1.6× / 5.6–6.3× `"pairs"`' solve, and `coded` is smaller than `"pairs"`. But both need a
  compiled handler, which is a packaging problem, and `coded`'s gain rests on few distinct factors (§1–§3).
- **Its build is level with `"pairs"`' own.** Each factor is computed once and placed group by group with a
  running counter per row, sort-free (§7).
- **Nothing native makes it faster.** Row blocks run serially, the diagonal outside the matrix only trades speed
  for memory, and virtual devices lose to the all-gather (§5).
- **The solver now dominates.** After the row layout the matvec is 11–41% of a solve (§1), so further kernel
  speed moves the end-to-end figure little.

## 3. What it must not break: `"tables"`

`BCSR` is a compressed `"tables"`, storing only the hits, and `"tables"` is the one kernel it can replace:
`"indices"` and `"onthefly"` store no factors (§6). But downstream, spinchain's benchmark found `"tables"` faster
than every sparse kernel at n=30, a hit rate near 20%, because a sparse kernel's host build is paid on every
`sqd` call there (`markdown/spinchain/rqutils-sparse-build-request.md`). So:

1. **Ship `BCSR` as an opt-in `Matvec`**, `sqd`-only like `"pairs"`, built from the same `_group_pairs` search.
   Keep the residual check on `_sparse_residual`, which reads none of the operator.
2. **Pin its lowering to jaxlib's CSR call in a test**: the API is experimental, and a dtype mismatch falls back
   silently to the generic path.
3. **Run spinchain's n=30 A/B with `BCSR` in it.** Retire `"tables"` only if `BCSR` wins there, as a public-API
   break like the `"csr"` and `"ell"` removals.
4. **Select it from a memory budget** computed after the pair search, falling back to `"pairs"`: its operator is
   2–4× `"pairs"`'.

## 4. Later, not now

- **NVIDIA**: `BCSR` lowers to cuSPARSE only with `jax_bcoo_cusparse_lowering` set and int32 indices, so the A/B
  against tuned `"pairs"` on a GH200 is one flag (`cpu-kernels.md` Open 5). A Pallas `coded` kernel is the memory
  prize there, unmeasured.
- **A native CPU handler** (`coded`, or `lean` when the factors are many): 1.1–1.3× `BCSR`'s end to end on these
  fixtures, and the only arm below `"pairs"`' memory. It waits on a packaging decision: prebuilt wheels, or
  compiling at first use with a fallback.
- **The solver's vector work**, 59–89% of a solve after the row layout (`cpu-kernels.md`, What it means). Profile
  before touching it; CLAUDE.md's constraints hold: no second solver, and the guards stay. Profiled
  2026-12-23: a stacked `(3, N)` basis measured no gain, and the remaining levers are capped near
  1.07× per solve (`NOTES.md`, "a stacked `(3, N)` basis does not cut the vector work").
- **Virtual CPU devices** give `"pairs"` a gain on `type2` and a loss on `type1` (§8): a documentation note at
  most.

**Not recommended**: the Apple GPU path. Its Metal kernel works at float64-class accuracy (`apple-gpu.md` §1–§2),
but it emulates float64, needs Metal buffer plumbing, and the CPU handler matches it (`apple-gpu.md`, What it
means).
