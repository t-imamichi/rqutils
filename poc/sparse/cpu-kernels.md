# `sqd`'s `"pairs"` operator by row on the CPU: native kernels and `BCSR`

`poc/sparse/rows_solve.py` (whole solves, every arm against `"pairs"`) and `poc/sparse/rows_study.py` (the
`BCSR` arm's memory, build, matvec variants, and the library's mesh path), with the layout in
`poc/sparse/rows.py` and the native kernels in `poc/sparse/cpu_pairs.py` and `cpu_ffi/cpu_pairs.cc`; Apple M5 Max
(6 performance and 12 efficiency cores, 64 GiB), jax 0.12.1. Every `2^21` number is a rerun of these scripts
on 2026-12-22 with the machine loaded by other work (load average 7–13), so `"pairs"`' own matvec ran 1.5× slower
than on a quiet run and the ratios against it are high; compare within a table. The `2^24` numbers are from
2026-12-20, under load average 4–8, by the scripts these replaced (`mlx_solve.py`, `mlx_fixed.py` and
uncommitted scratch scripts; §1's ran on a quiet machine), at `3cf39e8` beside the dated record (`poc/sparse/mlx-pairs.md`).

Fixture throughout: spinchain's open-XXZ `xxz` at n=60, `δ = 0.5`, Hamming-shell subspaces around both Néel
states. `type1` has 0.4–0.5 pairs per state (`J` = 62 X groups) and `type2` about 5 (`J` = 120); both have
complex factors. Every arm's eigenvalue is within 3.6e-15 of `"pairs"`' at `2^21` (7.1e-15 at `2^24`), with the
same iteration count, 120 / 147.

## 1. The row layout, and `cpu`: a native kernel on it

**`"pairs"` stores each transition once and scatters it into both endpoints**, and XLA's CPU scatter runs far
below memory speed. **The row layout** (`rows.layout`) holds, for row `r`, both directions of every nonzero
pair touching it, then its diagonal: `src[k]` and `f[k] = H[r, src[k]]` for `k` in `indptr[r]:indptr[r+1]`,
which is CSR. Rows are independent, so a matvec gathers and needs no scatter.

**`cpu`** runs it as a float64 `jax.ffi` handler (`CpuPairs`): rows in blocks of 4096 from a shared counter on a
persistent pool of 18 threads, each row summed in one fixed order, built with `-ffp-contract=off`, so the output
does not depend on the thread count. A width-2 call runs both columns in one pass. Every arm is checked against
scipy's CSR product (worst 4–7 ulp, widths 1–3, real and complex) and its width-2 columns, `2^30` apart in
magnitude, against each column alone (bit-identical).

Matvec on complex vectors, best ms, width 1 / 2:

| fixture | `"pairs"` | `cpu` |
| --- | --- | --- |
| `type1` `2^21` | 5.75 / 10.64 | 1.03 / 1.63 (5.6× / 6.5×) |
| `type2` `2^21` | 49.98 / 60.18 | 3.60 / 5.53 (13.9× / 10.9×) |
| `type1` `2^24` | 40.53 / 61.49 | 7.07 / 11.24 (5.7× / 5.5×) |
| `type2` `2^24` | 506.41 / 504.23 | 30.61 / 49.49 (16.5× / 10.2×) |

Whole solves, median of 3 (`2^24` on a quiet machine), with the handler's own time inside the solve:

| fixture | `"pairs"` build / solve / check | `cpu` build / solve | vs `"pairs"`, solve / end to end | `cpu`'s solve = handler + rest |
| --- | --- | --- | --- | --- |
| `type1` `2^21` | 0.60 / 5.09 / 0.54 s | 0.62 / 3.13 s | 1.63× / 1.45× | 0.42 + 2.71 s |
| `type2` `2^21` | 1.37 / 27.53 / 0.85 s | 1.32 / 4.92 s | 5.59× / 4.20× | 1.74 + 3.19 s |
| `type1` `2^24` | — / 45.15 s / — | — / 28.39 s | 1.59× / 1.35× | — |
| `type2` `2^24` | — / 268.50 s / — | — / 43.11 s | 6.23× / 4.32× | — |

- **After it the matvec is 11–41% of a solve**; `ground_locg`'s own vector work is the rest. That caps every
  kernel below: `coded`'s faster handler moves the end-to-end ratio by 3–11%.
- **The `2^24` builds were the old two-step one** (`_sparse_operator`, then a host column sort; 17.5 against
  11.2 s on `type2`), most of the gap between 6.23× and 4.32× there. §7's direct build, which these scripts use,
  is level with `"pairs"`' own.
- **It matches the Apple GPU kernel** (1.56× / 5.31× solve at `2^24`, `poc/sparse/apple-gpu.md` §4) without a
  GPU.
- **Retracted**: a first check timed real vectors against `"pairs"`' complex operator, so the handler ran its
  real variant at half the bytes; it reported 6.1–29×.

**The cost is memory**: a complex factor and a 4 B source per entry, 40.5 / 213.1 B/state at `2^21` (beside the
solve's 16 B/state diagonal) against `"pairs"`' 10.5 / 120.0.

## 2. `lean`: factors recomputed from the state bits

**`lean`** (`cpu_pairs.LeanOperator`, handler `CpuPairsLean`) stores no factors. Each entry holds its source and
its X group (1 B for up to 256 groups), and the factor is recomputed per matvec from the row's packed state,
`Σ_k c_k (1 − 2·parity(state & z_k))` as `_entry_factors` does. `H[s, t]` is computed at row `s`, so only the
row's own state is needed. The diagonal and the states are the solve's own arrays, passed beside the vector, so
the operator copies neither. It is built from `_group_pairs`' searched pairs; the C++ load lays out the rows and
drops the exactly-zero factors, keeping the entries `_nonzero_pairs` keeps.

| fixture | operator B/state, `"pairs"` / `cpu` / `lean` | `lean` matvec ms, width 1 / 2 | `lean` solve / end to end vs `"pairs"` |
| --- | --- | --- | --- |
| `type1` `2^21` | 10.5 / 40.5 / **8.1** | 1.53 / 2.11 | 1.52× / 1.41× |
| `type2` `2^21` | 120.0 / 213.1 / **51.3** | 4.94 / 6.80 | 4.81× / 3.97× |
| `type1` `2^24` | 13.5 / 49.8 / **9.5** | 9.69 / 14.44 | 1.39× / — |
| `type2` `2^24` | 144.0 / 251.7 / **59.9** | 36.25 / 56.50 | 4.61× / — |

`2^24`'s `cpu` column predates dropping the per-row degree array (4 B/state). **Recomputing costs 1.1–1.5×
`cpu`'s matvec**, mostly the per-entry Z-term loop. A row's entries are summed in a different order from
`cpu`'s, which moved `type2` `2^24` to 196 iterations against 195.

## 3. `coded`: one byte per entry indexing the distinct factors

**`coded`** (`LeanOperator(codes=True)`) replaces each entry's group with the index of its factor among the
operator's distinct values. Both fixtures have 4, so one byte indexes a 64-byte table and the matvec reads
neither states nor Z terms. Its memory is `lean`'s, and its output is bit-identical to `lean`'s. Past 65,536
distinct factors it keeps the groups and recomputes, so it is never worse than `lean`, but its gain depends on
the Hamiltonian having few distinct factors.

| fixture | `coded` matvec ms, width 1 / 2 | `coded` solve / end to end vs `"pairs"` | `coded`'s solve = handler + rest |
| --- | --- | --- | --- |
| `type1` `2^21` | 0.84 / 1.36 | 1.63× / 1.49× | 0.36 + 2.75 s |
| `type2` `2^21` | 2.67 / 5.12 | 5.91× / 4.65× | 1.34 + 3.32 s |
| `type1` `2^24` | 5.50 / 9.84 | 1.53× / 1.43× | 3.3 + 27.6 s |
| `type2` `2^24` | 22.24 / 40.98 | 6.28× / 5.17× | 15.1 + 30.4 s |

- **It is 1.3–1.9× `lean` and 1.1–1.4× `cpu` on the matvec**, reading 5 B per entry against `cpu`'s 20, at
  0.19–0.24× `cpu`'s operator memory.
- **Its build is the fastest**: 0.93 against `"pairs"`' 1.37 s on `type2` `2^21`, 7.5 against 11.4 s at `2^24`.
- **Prefetching `x` ahead** (`--cpu-prefetch`) gained about 17% of `type1`'s matvec at 16 or 64 entries and was
  mixed on `type2`, measured under load average 12–15 (`mlx-pairs.md` §23, at `3cf39e8`); unsettled.
- **Tried and dropped** (scratch scripts, not committed): a float64 copy of the diagonal halving its reads, about
  1% of a solve for +8 B/state (interleaved, 25 rounds, 16–25 wins); and codes assigned during the load instead of
  a second pass, within noise.

## 4. `BCSR`: the layout in native JAX, single-threaded

**`jax.experimental.sparse.BCSR` on the row layout is bit-identical to `cpu`.** In jax 0.12.1 its
`bcsr_dot_general` lowers on CPU to jaxlib's own CSR kernel (`_csr_spmm_cpu_lowering`, float or complex data,
int32 or int64 indices), single-threaded. Its data dtype must match the vector's, or it falls back to the
generic path. `rows.solve_bcsr` is the whole kernel: `(BCSR((f, src, indptr), shape=(n, n)) @ vec.T).T`.

| fixture | `BCSR` matvec ms, width 1 / 2 (vs `"pairs"`) | solve / end to end vs `"pairs"` |
| --- | --- | --- |
| `type1` `2^21` | 2.96 / 5.27 (1.9× / 2.0×) | 1.32× / 1.24× |
| `type2` `2^21` | 5.85 / 10.62 (8.3× / 5.8×) | 4.62× / 3.65× |
| `type1` `2^24` | 18.01 / 29.46 (2.0× / 2.1×) | 1.33× / 1.25× |
| `type2` `2^24` | 50.95 / 73.69 (9.9× / 6.9×) | 4.96× / 3.66× |

- **`cpu`'s thread pool makes its matvec 1.5–3.2× faster**, and `coded`'s solve is 3.11 / 4.66 s against
  `BCSR`'s 3.84 / 5.96 s at `2^21`.
- **`2^24`'s end to end used the old build** (19.5 against `"pairs"`' 11.4 s on `type2`). With §7's, it would be
  about 1.27× / 4.06× (*estimated*: that build's time with this table's solve and check).
- **Nothing else in native JAX competes**: `BCOO` has no CPU kernel, only the generic gather and scatter-add;
  Pallas has no compiled CPU backend, only `interpret=True`; no XLA CPU flag parallelizes a scatter. Bucketed
  dense gathers by row degree (`pairs.md` §10's ELL) took 0.65–2.7× `BCSR`'s matvec time, slower in 6 of 8
  cells, at 1.10–1.41× the entries in slots (scratch, not committed).

**Memory at `2^21`** (`rows_study.py --study memory`), one solve per arm in a fresh process: the operator's own
arrays beside the 16 B/state diagonal, XLA's `memory_analysis()` of the compiled solve, and the process's peak
RSS (`ru_maxrss`, over jax, the fixture, compilation and the build):

| fixture | arm | operator | XLA arguments + temporaries (+ handler) | peak RSS |
| --- | --- | --- | --- | --- |
| `type1` | `"pairs"` | 10.5 B/state | 69 + 289 = 358 MiB | 3,629 MiB |
| `type1` | `BCSR` | 40.5 B/state | 129 + 288 = 417 MiB (+16%) | 3,774 MiB (+4%) |
| `type1` | `coded` | 8.1 B/state | 64 + 288 + 16 = 368 MiB (+3%) | 3,643 MiB |
| `type2` | `"pairs"` | 120.0 B/state | 288 + 289 = 577 MiB | 4,384 MiB |
| `type2` | `BCSR` | 213.1 B/state | 474 + 288 = 762 MiB (+32%) | 4,557 MiB (+4%) |
| `type2` | `coded` | 51.3 B/state | 64 + 288 + 103 = 455 MiB (−21%) | 3,699 MiB (−16%) |

- **The solver's temporaries are the same for every arm**, 288–289 MiB, about 144 B/state of complex working
  vectors, which dilutes `BCSR`'s 2–4× operator to +16% / +32% of the solve.
- **`coded` passes the states as an argument**, which the others do not, offsetting its smaller operator on
  `type1`. Its handler's arrays are outside XLA's accounting and added by hand.
- **The direct build removed `BCSR`'s peak**: with the old two-step build its `type2` peak was 4,870 MiB, +14%,
  set before the solve began.

## 5. `BCSR` cannot be made faster in native JAX

`rows_study.py --study matvec`, `2^21`, complex vectors, best of 15, ms. Every variant but the replicated one is checked
bit-identical to the base call; that one omits the diagonal and times the work alone:

| fixture, width | base | diagonal outside | 12 / 18 row blocks | mesh, 4 / 8 / 16 devices | vector replicated, 4 / 8 / 16 |
| --- | --- | --- | --- | --- | --- |
| `type1`, 1 | **3.15** | 3.49 | 6.65 / 6.78 | 3.36 / 3.38 / 4.67 | 2.14 / 1.62 / 1.52 |
| `type1`, 2 | **4.91** | 5.38 | 10.75 / 10.96 | 6.70 / 9.96 / 16.12 | 4.66 / 6.50 / 10.71 |
| `type2`, 1 | **6.59** | 6.53 | 6.33 / 6.23 | 6.66 / 7.55 / 7.67 | 5.36 / 5.05 / 5.22 |
| `type2`, 2 | **10.57** | 11.28 | 10.43 / 11.23 | 13.24 / 14.54 / 20.74 | 10.52 / 11.28 / 15.62 |

- **The diagonal outside the matrix** (`A @ v + d0 * v`) saves 20 B/state, about a tenth of `type1`'s solve
  memory, for a 10–11% slower `type1` matvec (−1% to +7% on `type2`). A memory knob on `type1` at most.
- **Row blocks** (contiguous ranges balanced by entries, one `BCSR` each, concatenated) run one after another:
  XLA's CPU runtime does not run the separate CSR calls concurrently. `type1` is 2.1–2.2× slower, `type2` level
  (0.95–1.06×).
- **Rows over virtual devices** (`shard_map`, one all-gather of the vector per matvec): the gather costs more
  than the split saves, 1.01–3.3× slower. With the vector replicated beforehand (not a usable matvec), width 1
  gains 1.5–2.1× on `type1` and 1.2–1.3× on `type2`, and width 2 nothing. Even a free gather would not reach
  `cpu`'s thread pool, 1.6–3.2× `BCSR` (§4).
- A 2026-12-20 run at load average 2.5–6.4 (scratch, not committed) agreed, except row blocks on `type2` at
  1.03–1.09× slower and the replicated `type2` at 0.82–1.01×.

## 6. `BCSR` against `"tables"`

`"tables"` is the other kernel that stores its factors: an index and a factor for every X group and state,
misses included (`J` = 62 / 120 here), gathered group by group each matvec. `BCSR` holds only the entries inside
the subspace, so it is a compressed `"tables"`. `"indices"` and `"onthefly"` store no factors, and jaxlib's
kernel reads stored ones, so `"tables"` is the one kernel it can replace. `rows_study.py --study memory`,
`2^21`; `"tables"` builds inside `run_sqd`'s jitted solve, so its build is in its solve:

| fixture | arm | build + solve | XLA arguments + temporaries | peak RSS |
| --- | --- | --- | --- | --- |
| `type1` | `"tables"` | 0.39 + 52.56 = 52.95 s | 16 + 1,890 = 1,906 MiB (945 B/state of temporaries) | 5,094 MiB |
| `type1` | `BCSR` | 0.68 + 3.95 = 4.63 s (11.4×) | 129 + 288 = 417 MiB (0.22×) | 3,774 MiB |
| `type2` | `"tables"` | 0.67 + 109.07 = 109.74 s | 16 + 3,234 = 3,250 MiB (1,617 B/state) | 6,527 MiB |
| `type2` | `BCSR` | 1.34 + 6.11 = 7.45 s (14.7×) | 474 + 288 = 762 MiB (0.23×) | 4,557 MiB |

The eigenvalues are identical and so are the iteration counts. A 2026-12-20 run at load average 4–6 gave 11.4× /
12.7× at the same memory. **This is the fixture's result, not the library's**: downstream, spinchain's
benchmarks found `"tables"` faster than every sparse kernel at n=30, a hit rate near 20%, because a sparse
kernel's host build is paid on every `sqd` call there
(`markdown/spinchain/rqutils-sparse-build-request.md`). Retiring `"tables"` needs that A/B with `BCSR` in it.

## 7. The build: direct and sort-free, level with `"pairs"`' own

`rows.layout` builds the row layout straight from `_group_pairs`' searched pairs:

1. **each factor computed once** (`_entry_factors`), where `_sparse_operator` computes every factor twice, once
   for its zero filter;
2. **the zeros dropped on the host**, and each row's degree counted;
3. **placement group by group** with a running counter per row (`place="groups"`), sort-free because a state is
   in at most one pair per X group. This is the library's old `_sort_by_target`. The alternative is a stable
   device sort of every directed entry by row (`"sort"`).

`rows_study.py --study build --log2-sizes 21 24`, median of 3, the two placements checked to hold the same
entries in every row, beside `_sparse_operator`'s stages for `"pairs"`. The shared stages ran once per arm, so
they are given as ranges:

| stage, s | `type1` `2^21` | `type2` `2^21` | `type1` `2^24` | `type2` `2^24` |
| --- | --- | --- | --- | --- |
| uniquify + pair search, shared | 0.34 | 0.60–0.63 | 3.40–3.45 | 5.41–5.63 |
| diagonal, shared | 0.14–0.15 | 0.15–0.20 | 1.31–1.57 | 1.27–1.52 |
| `"pairs"`: factors twice, device sort by `i`, compaction | 0.071 | 0.525 | 0.906 | 5.889 |
| `BCSR`, group by group: factors, counts, placement | 0.082 | 0.482 | 1.392 | 5.379 |
| `BCSR`, device sort: factors, counts, placement | 0.154 | 0.905 | 2.230 | 10.205 |
| **total**: `"pairs"` / group by group / device sort | 0.558 / 0.566 / 0.643 | 1.285 / 1.304 / 1.686 | 5.872 / 6.213 / 6.966 | 12.69 / 12.21 / 17.34 |

- **The direct build is level with `"pairs"`' own**: within 5% of its time, and 1.04× faster on `type2` `2^24`.
- **Group-by-group placement beats the device sort** in every cell, 1.12–1.42× the whole build. `poc/sparse/pairs-sort.md` measured the
  opposite for `"pairs"`' one direction on an M1 and a GH200 host at `2^19`–`2^22`, so whether it would also
  speed up `"pairs"`' own sort by `i` is open.
- **`type1` is set by what every arm shares**: the state uniquification and pair search and the diagonal, the
  identity group's 59 Z terms per state.
- **`"pairs"`' second factor pass** is 0.06–0.67 s at `2^24`, about 0.2% end to end: not worth removing alone.
- **Superseded**: the old two-step build (`_sparse_operator`, then a host `np.argsort` of the column) ran
  19.47 s against the direct build's 11.12 s on `type2` `2^24` (1.75×; 1.64× at `2^21`, 1.07–1.08× on
  `type1`), the sort 4.5 s of it.

## 8. The library's mesh path on virtual CPU devices

`"pairs"` already runs term-parallel under a mesh. `rows_study.py --study mesh`: `sqd(matvec=Matvec.PAIRS)` end
to end, median of 3, a 1-D `Explicit` mesh over `--xla_force_host_platform_device_count` devices:

| fixture | 1 device | 6 devices | 12 devices |
| --- | --- | --- | --- |
| `type1` `2^21` | 6.18 s | 6.92 s (0.89×) | 9.03 s (0.68×) |
| `type2` `2^21` | 29.66 s | 13.73 s (2.16×) | 13.79 s (2.15×) |

Eigenvalues are identical at every device count. **`type2`'s scatter splits across the cores and beats the
per-matvec all-gather and reduce-scatter; `type1`'s 0.4 pairs per state cannot.** The load average reached 16 by
the end, so 6 against 12 devices is not settled: a 2026-12-20 run at lower load gave 1.86× / 1.49× on `type2`,
0.84× / 0.58× on `type1`, and at `2^17` 1.30× / 0.88× and 0.55× / 0.42× (scratch, not committed). Even at its
best this is about half of what the row-layout kernels give `type2` end to end.

## What it means

**The row layout is the change that matters on a CPU, and `BCSR` gets most of it with no native code.** Gathers
by row instead of `"pairs"`' scatter make the matvec 2–10× faster in native JAX and 5–19× with a thread pool. A
solve then runs 1.3× / 4.6–5.0× `"pairs"` with `BCSR` and 1.5–1.6× / 5.6–6.3× with `cpu` or `coded`, on
`type1` / `type2`, and is bounded by `ground_locg`'s vector work, 59–89% of the solve.

**`BCSR` costs memory and `coded` saves it.** `BCSR`'s stored factors in both directions make the solve 16–32%
larger than `"pairs"`'; `coded` is 3% larger to 21% smaller, but needs a compiled C++ handler and its speed rests
on few distinct factors. `lean` is the general form at 1.25–1.5× `cpu`'s matvec.

**Against `"tables"`, `BCSR` wins on both axes at this fixture**, 11–15× faster at under a quarter of the memory,
and nothing native in JAX makes it faster. Whether it can replace `"tables"` is decided by spinchain's hit rate,
not by this fixture (§6).

**Virtual devices are a free 1.3–2.2× for `"pairs"` on a `type2`-like Hamiltonian** and a loss on `type1`;
documentation, not a default.

## Open

1. **`BCSR` in spinchain's `"tables"` A/B at n=30** (§6), before `"tables"` is retired.
2. **Quiet-machine reruns**: every `2^21` number here ran at load average 7–13, and the `2^24` ones at 4–8 with 1–2
   repeats.
3. **The native handler's knobs**: threads (the 6 performance cores against all 18), rows per block (fixed
   4096), and a prefetch distance (§3).
4. **Group-by-group placement for `"pairs"`' one direction** against its device sort by `i` (§7), 3.3 s of
   `type2`'s `2^24` build.
5. **`BCSR` through cuSPARSE on NVIDIA**: it lowers there only with `jax_bcoo_cusparse_lowering` set (default
   `False`) and int32 indices; unmeasured.
6. **The virtual-mesh switch point** across more Hamiltonians than these two (§8).

## The scripts

Both scripts build the fixture (`eigenpair_check_scale.xxz`, Hamming shells by `patterns`), the states
(`uniquify_states`) and the searched pairs (`_group_pairs`) once per size, and run on CPU only (the `metal` arm
aside).

`rows_solve.py` checks each arm's operator against scipy and its width-2 columns, times its matvec against
`_apply_pairs`, then times build, solve and check (`_sparse_residual`, the library's independent residual) for
every arm, interleaved per repeat after one warm-up. It checks the eigenvalues against `hproj` with `eigsh`
first, at sizes up to `--oracle-log2`. An arm whose handler cannot start (no Metal device) prints `skipped`.

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 60 | n |
| `--patterns` | `type1 type2` | Hamming-shell subspaces |
| `--delta` | 0.5 | XXZ anisotropy |
| `--log2-sizes` | `17 21` | subspace sizes, as `log2(N)` |
| `--arms` | `pairs bcsr cpu lean coded` | also `metal` (`poc/sparse/apple-gpu.md`) |
| `--repeats` | 3 | timed solves per arm, after one warm-up |
| `--oracle-log2` | 14 | largest size checked against `hproj` |
| `--cpu-threads` | 0 | the native arms' threads; 0 uses all |
| `--cpu-prefetch` | 0 | `lean` / `coded`: prefetch `x` this many entries ahead |

`rows_study.py` runs each measurement in a fresh subprocess, so peak RSS and the virtual device count are its
own. `--study memory` §4 and §6, `build` §7, `matvec` §5, `mesh` §8.

| flag | default | meaning |
| --- | --- | --- |
| `--study` | required | `memory`, `build`, `matvec` or `mesh` |
| `--num-qubits` | 60 | n |
| `--patterns` | `type1 type2` | Hamming-shell subspaces |
| `--delta` | 0.5 | XXZ anisotropy |
| `--log2-sizes` | 21 | subspace sizes, as `log2(N)`; §7 ran `21 24` |
| `--arms` | `pairs tables bcsr coded` | `memory` only |
| `--devices` | `1 4 8 16` (`matvec`), `1 6 12` (`mesh`) | virtual CPU device counts |
| `--repeats` | 3 | timed runs per measurement |

The 2026-12-22 reruns were `rows_solve.py --log2-sizes 21` and `rows_study.py --study {memory, matvec, mesh}`
with defaults, and `--study build --log2-sizes 21 24`. The `2^24` solves of §1–§4 have no committed script at
this revision's arguments; `rows_solve.py --log2-sizes 24` reproduces their form.
