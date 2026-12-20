# MLX sparse matvecs on an Apple GPU, and whole `sqd` solves with them

`poc/sparse/mlx_pairs.py` (matvec only), `poc/sparse/mlx_solve.py` (whole solves), `poc/sparse/mlx_vecops.py`
(the solver's vector operations) and their shared kernels in
`poc/sparse/mlx_fixed.py`; Apple M5 Max (18 CPU cores, 40 GPU cores, 64 GiB), jax 0.12.1 on the CPU, mlx
0.33.0 on the GPU, 2026-12-19. The session that wrote the scripts could not open the Metal device
(`MTLCopyAllDevices()` returned none), so §1–§3, §5, §8, §10, §12, §14 and §15's MLX checks ran against a numpy stand-in kept
in `/tmp`, uncommitted. Every GPU number is the user's run from their own terminal: §4 at `d931f01`, §6 at
`dff0f61` (which did not reproduce §4, after which the timing loop changed), §7 two runs at `d3e3fe2`, §9 at
`70f39cf`, §11 at `b994af9`, §12 at `92f064d` and `b1e2696`, §13 at `17f661b`, §15's GPU table after `a756c19`, §16 after
`2cf1be7`, §18's GPU tables at `fa9046f`, `4fab7e3`,
`3e01a89` and `3eb1f13`, §19's at `5086f44`, `290b010` and `b5337e1`, and §20's second `2^24` run. §17, §18 and
§20–§23 are this session's CPU measurements, on 2026-12-19–20; §21's native-JAX and virtual-mesh numbers and §23's
dropped ideas come from scripts kept in an uncommitted `scratch-mlx-pairs/` directory, which no committed script
reproduces.

## The question

Whether an MLX sparse matvec on the Apple GPU is fast enough to justify porting a solver. This is the gate
before any port: the deleted MLX port lost to JAX on the CPU by 1.85× per iteration even at f32
(`markdown/mlx-metal-kernels.md`), mostly from its per-iteration Python loop, and a faster matvec does not
remove that. The GPU has no float64, so the MLX arms are f32, except two in double-float (df64), about
48 bits of float64's 53.

Every arm applies one `(2, N)` batch, as `run_sqd`'s batched pair does, to the same transitions: the
library's own `"pairs"` build (`_sparse_operator`, padding dropped), and for ELL the same zero-filtered
pairs (`_nonzero_pairs`) through `poc/sparse/legacy.py`'s builder, which as it was predates the filter.

| arm | what it runs |
| --- | --- |
| `jax64` | the shipped `_apply_pairs`, complex128, CPU: the baseline and the reference |
| `jax32` | the same at complex64, so a precision win is not credited to MLX |
| `mlx` | `out.at[i].add(...)` twice on complex64, through `mx.compile` |
| `mlxs` | `mlx` on split float32 real and imaginary parts, in case complex scatter is slow |
| `mlxr` | `mlxs` with real-factor entries apart, one real multiply each (`P2R` in `pairs.md`) |
| `jell64` | legacy `"ell"`: both directions, rows bucketed by degree on a ×1.25 grid, complex128/float64 |
| `jell32` | `jell64` at complex64/float32 |
| `mlxell` | the same buckets in MLX ops, split float32, size-class padding rows dropped |
| `mlxk` | a Metal kernel (`mx.fast.metal_kernel`): one thread per row pulling its entries, CSR order, no atomics |
| `mlxkd` | `mlxk` with rows ordered by degree, so a SIMD group's threads share a trip count |
| `mlxk64` / `mlxkd64` | `mlxk` / `mlxkd` in double-float (df64): two float32 words per value, TwoSum/TwoProd with `fma` |
| `mlxkfx` | `mlxk` in 53-bit fixed point on `int32` limbs, products and sums in `long`; diagonal folded in as an entry |

The scatter-based MLX arms use an `(N, 2)` layout so each scatter indexes the leading axis. That layout
lost on the CPU (`NOTES.md`, "sqd sparse kernels: a state-major `(N, 2)` gather layout loses on CPU"), and
is untested on the GPU. They are unchunked: one scatter over every entry. `mlxk`/`mlxkd` are the
pull-style kernel `"ell"` approximates, without its padding: every row is written exactly once, so no
atomics are needed and the result is deterministic. That is also what makes df64 possible, since a
two-word value cannot be scatter-added atomically. The df64 kernel reads each entry's indices once for
both batch columns, and stores 2× the f32 kernel's vector and factor bytes, the same as float64.

## 1. The JAX baseline

One interleaved run of four arms, 25 rounds each after 3 warm-up calls; ns/state of one `(2, N)` matvec,
CPU multithreaded. Ratios are against `jax64`, with the paired win count out of 25:

| pattern, N | entries / state | ELL slots / entries | `jax64` | `jax32` | `jell64` | `jell32` |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.26 | 5.34 | 2.94 ns | 2.55, 1.15× (25) | 4.26, 0.69× (0) | 3.78, 0.78× (0) |
| `type1` `2^21` | 0.41 | 1.19 | 3.12 ns | 2.36, 1.32× (24) | 4.37, 0.72× (0) | 3.35, 0.93× (0) |
| `type2` `2^17` | 3.56 | 1.40 | 17.10 ns | 15.99, 1.07× (25) | 16.05, 1.07× (25) | 13.93, 1.23× (25) |
| `type2` `2^21` | 4.73 | 1.12 | 23.95 ns | 20.96, 1.14× (25) | 26.20, 0.91× (0) | 19.53, 1.23× (25) |

"Entries" counts each stored pair once; "ELL slots / entries" is ELL's slot count over both directions'
entries, so 1.00 would mean no padding. The padding comes from rounding each width's piece count to a
size class, which bounds the number of compiled shapes. At `2^12` it reached 19–216×.

`jax64` matches `hproj` to 3.8e-16 (`type1` `2^14`) and 5.6e-16 (`type2` `2^14`); `jell64` matches `jax64`
to 4e-16 to 9e-16; the f32 arms are 9e-8 to 4.6e-7 off, which is f32 rounding.

- **f32 alone buys 1.07–1.32× for `"pairs"` on the CPU.** The cost is the random `vec[j]` gathers and
  scatters, not the factor bytes.
- **ELL against `"pairs"` on the CPU is mixed, as `poc/sparse/tune.md` §3 found.** It loses on `type1`,
  where rows hold under one entry on average and the per-bucket overhead dominates, and it is level at f64
  on `type2` (1.07× at `2^17`, 0.91× at `2^21`). At f32 it gains more than `"pairs"` does (1.23× on
  `type2`), plausibly because its scatter-free row sums are compute rather than scatter bound.

## 2. The MLX arithmetic, checked without a GPU

A numpy stand-in for the `mlx.core` calls the script makes (`array`, `conj`, `compile`, `eval`,
`.at[...].add` as `np.add.at`, and `fast.metal_kernel` as a line-by-line Python transcription of the
kernel's MSL) gives every MLX arm the same f32 error against `jax64` as `jax32`/`jell32`: 7e-8 to 3.1e-7
at `type1`/`type2` `2^12`. That checks the formulas (conjugation, the real/imaginary split, the
real-entry partition, the `(N, 2)` transpose) and the host side of the kernels (the CSR layout, the
degree order, the argument order).

It does not check MLX itself: that `.at[i].add` accumulates repeated indices (the stand-in's `np.add.at`
does by construction), that complex64 scatter is supported on the GPU, or that the MSL compiles and does
what its transcription does. A real run's `err=` column checks all three.

The df64 kernel's transcription runs in `np.float32` scalars, with `fma` computed exactly (an f32×f32
product fits in float64): 6.5e-15 on `type1` `2^12` and 2.0e-14 on `type2`, against f32's 1.2e-7 and
3.1e-7. So the algorithm reaches about 2^-48 as it should. What it cannot check is the Metal compiler:
fast math may reassociate `(a + b) - a` to `b` and so collapse TwoSum to plain f32. Safe math mode is
reported to still allow FMA contraction (§3), so the script compiles with both
`#pragma METAL fp math_mode(safe)` and `#pragma METAL fp contract(off)`, drops them one at a time if
they fail to compile, and says which form it got. An `err=` near 1e-7 on a df64 arm is that collapse. A kernel that fails to compile
prints `FAILED` with MLX's message, and the remaining arms still run. The stand-in's timings are numpy's
and are not recorded.

## 3. Prior work

Searched 2026-12-19. The first two sources were read in full; the arXiv papers' pages refused the
connection, so their claims below are from search snippets and abstracts and are unverified.

- **MLX will not emulate float64 on the GPU.** Feature request
  [ml-explore/mlx#1905](https://github.com/ml-explore/mlx/issues/1905) was closed as not planned on
  2025-12-03. A maintainer's reason was that emulation "is going to be quite slow and there's a good chance
  it will wipe out any speed improvements", and the suggested alternative was low precision on the GPU and
  high precision on the CPU. The fork [MLXPorts/mlx-precise](https://github.com/MLXPorts/mlx-precise)
  develops double-double float64 on Metal on a branch, with no published op coverage or numbers.
- **Double-float on Apple GPUs is fragile under compiler optimization.** The
  [fem-lab numerics note](https://github.com/andeplane/fem-lab/blob/main/docs/research/02-webgpu-wasm-numerics.md),
  citing [luma.gl](https://luma.gl/docs/api-guide/shaders/gpu-floating-point-precision), says WGSL may
  reassociate and contract, so luma.gl does its error-free transforms with integer operations on Apple
  adapters. That is WGSL, not MSL with safe math. Its verdict is df64 for reductions, "not for the whole
  SpMV/CG". An [Apple Developer Forums thread](https://developer.apple.com/forums/thread/844598) reports
  that MSL's safe mode makes f32 `+ - * fma` correctly rounded but leaves contraction on, and that
  denormal flushing is still allowed. VMAF's Metal build
  ([meson.build](https://github.com/VMAFx/vmafx/blob/master/core/src/metal/meson.build)) uses
  `-fno-fast-math -ffp-contract=off`. Flushing only affects low words below about 1e-38, which is
  negligible normwise here.
- **Emulation libraries for Metal** exist but are unfinished:
  [philipturner/metal-float64](https://github.com/philipturner/metal-float64) (archived 2024-08, planning
  stage) projects double-single at about 1/7–1/18 of f32 throughput, with no measurements.
- **Ozaki-style emulation targets dense GEMM, and on this hardware specifically.**
  [arXiv:2612.18788](https://arxiv.org/abs/2612.18788) runs Ozaki-II on M5 GPU Neural Accelerators
  (INT8, 60.4 TOPS on an M5 Pro): DGEMM at 3.57 TFLOPS, 6.9× Accelerate. Nothing in `sqd` is a GEMM.
  [arXiv:2606.06510](https://arxiv.org/pdf/2606.06510) and
  [arXiv:2611.13332](https://arxiv.org/html/2611.13332) say SpMV and GEMV are conversion- or memory-bound
  under such emulation and do not benefit.
- **Ozaki for SpMV exists for accuracy, not speed.** Mukunoki, Ozaki, Ogita and Imamura's
  [infinite-precision SpMV](https://link.springer.com/content/pdf/10.1007/978-3-031-30442-2_4) (CPU and
  Ampere GPU) reports 10–25× overhead over FP64 for its inner product. This is the route-2 slicing scheme,
  and it rules it out as a speed option.
- **No source measured a double-float SpMV.** The closest is that memory-bound kernels hide arithmetic:
  double-double CholQR on a recent NVIDIA GPU ran only 1.4× slower than standard
  ([Yamazaki et al.](https://pure.manchester.ac.uk/ws/files/47811215/mixed_precision_cholesky_qr.pdf)).
  A two-f32 value moves the same 8 bytes as an f64, so a df64 SpMV is bound by the same traffic as an f64
  one. That is the case `mlxk64` tests.

## 4. On the GPU

All twelve arms, one interleaved run, 25 rounds each; median ns/state of one `(2, N)` matvec, with the
ratio against `jax64`. One run, in a fixed arm order; §6 found that order moved GPU times 2–4×, and §7's
reruns under a shuffled loop reproduce this table's `mlxk`/`mlxk64` times at `type2` `2^21`. The arms §7
did not rerun (the scatter, ELL and degree-ordered ones) stand on this run alone.

| arm | `type1` `2^17` | `type1` `2^21` | `type2` `2^17` | `type2` `2^21` | err |
| --- | --- | --- | --- | --- | --- |
| `jax64` | 3.00 | 3.21 | 17.21 | 23.68 | reference |
| `jax32` | 2.55, 1.17× | 2.35, 1.36× | 15.95, 1.08× | 20.58, 1.15× | 3.3e-7 to 4.6e-7 |
| `mlx` | 1.62, 1.85× | 0.89, 3.58× | 9.01, 1.91× | 3.84, 6.17× | 3.2e-7 to 4.9e-7 |
| `mlxs` | 1.57, 1.91× | 0.71, 4.53× | 2.80, 6.14× | 2.55, 9.30× | 3.3e-7 to 4.7e-7 |
| `mlxr` | 1.77, 1.70× | 0.47, 6.77× | 2.66, 6.48× | 2.02, 11.72× | 2.9e-7 to 4.4e-7 |
| `jell64` | 4.40, 0.68× | 4.46, 0.72× | 15.31, 1.12× | 26.19, 0.90× | 4e-16 to 9e-16 |
| `jell32` | 3.53, 0.85× | 3.46, 0.93× | 14.13, 1.22× | 19.31, 1.23× | 9e-8 to 1.2e-7 |
| `mlxell` | 2.65, 1.13× | 1.15, 2.78× | 11.65, 1.48× | 8.63, 2.74× | 8.6e-8 to 1.3e-7 |
| **`mlxk`** | **1.37, 2.18×** | **0.32, 10.16×** | **1.91, 9.01×** | **0.52, 45.11×** | 3.4e-7 to 4.8e-7 |
| `mlxkd` | 1.47, 2.05× | 0.53, 6.10× | 2.22, 7.76× | 1.65, 14.37× | 3.4e-7 to 4.8e-7 |
| **`mlxk64`** | **1.57, 1.92×** | **0.73, 4.37×** | **2.93, 5.87×** | **1.54, 15.36×** | **9.9e-15 to 2.1e-14** |
| `mlxkd64` | 1.71, 1.75× | 0.96, 3.33× | 3.28, 5.25× | 4.41, 5.37× | 9.9e-15 to 2.1e-14 |

The df64 kernel printed `compiled with 2 of 2 pragmas`.

- **Every error is what its precision predicts.** So MLX's `.at[].add` accumulates repeated indices,
  complex64 scatter works on the GPU, the MSL compiles and matches its transcription, and df64 survived
  compilation: 1e-14, not the 1e-7 a collapsed TwoSum would give.
- **The f32 row kernel is the fastest arm in every cell**: 1.86–39.6× `jax32`, the like-for-like CPU
  arm. At `type2` `2^21` it moves about 19.8M directed entries of ~28 B in 1.10 ms, roughly 500 GB/s,
  which is near this chip's memory bandwidth.
- **df64 costs 1.15–2.96× the f32 kernel and still beats `jax64` 1.9–15.4×**, at 1e-14 against complex128.
  The gap to f32 widens with size, consistent with df64 moving twice the bytes.
- **Row order beats degree order everywhere** (`mlxkd` 0.32–0.93× `mlxk`, worst at `type2` `2^21`).
  Lex-ordered neighbouring rows share sources and write contiguously, which matters more than equal trip
  counts within a SIMD group.
- **Among the scatter arms, split parts beat complex64**, and the real-factor partition (`mlxr`) is the
  best at `2^21`. All lose to the row kernel. MLX's ELL ops lose to both, paying for `(rows, w)` gathers.
- At `2^17` every MLX arm sits at 0.18–0.23 ms whatever it computes, which looks like a dispatch floor, so
  the small-size ratios understate the kernels.

## 5. Fixed point on integer limbs

Added after §4's run, so it has no GPU number. Each value of `vec` and of the factors is scaled by a power of
two into (−1, 1), rounded to 52 fraction bits, and split into a signed 27-bit high limb and a 26-bit low limb
stored as `int32`. The diagonal is folded in as one more entry per row so that everything shares one scale.
The kernel multiplies limbs in `long` and keeps three accumulators per output (weights 2^52, 2^26, 1 of the
product's 2^-104). With under about 50 entries per row every partial sum stays below 2^63, so all of it is
exact.

Integer addition is associative, so no compiler setting, fast math included, can change the result, and it
is bit-reproducible run to run. That is the property luma.gl chose integer arithmetic for on Apple GPUs (§3).
The trade is that accuracy is normwise: a component far below the vector's largest keeps fewer bits. The
solver's residual is normwise too.

Against the numpy stand-in (exact `int64`, as on the GPU) it matches `jax64` to 3.2e-16 to 8.4e-16 at `2^12`
and `2^17`, f64 level and tighter than df64's 1e-14. Its output is 12 `int64` limbs per row, combined into
complex128 on the host; that decode is untimed, and is what a solver would have to do on the device instead.
Per entry it reads the same 20 B as `mlxk64` (an index and four factor limbs) and gathers the same 32 B.

## 6. A second run, and the GPU's run-to-run spread

The user's run of `--arms jax64 mlxk mlxk64 mlxkfx` at `dff0f61`, median ns/state:

| arm | `type1` `2^17` | `type1` `2^21` | `type2` `2^17` | `type2` `2^21` | err |
| --- | --- | --- | --- | --- | --- |
| `jax64` | 3.02 | 3.14 | 16.84 | 23.59 | reference |
| `mlxk` | 1.49, 2.02× | 0.78, 4.03× | 8.33, 2.02× | 1.90, 12.43× | 3.4e-7 to 4.8e-7 |
| `mlxk64` | 1.70, 1.77× | 0.49, 6.45× | 3.58, 4.71× | 4.40, 5.37× | 9.9e-15 to 2.1e-14 |
| `mlxkfx` | 1.53, 1.97× | 0.51, 6.20× | 2.25, 7.50× | 1.42, 16.61× | 4.8e-16 to 9.4e-16 |

- **`mlxkfx` is correct on the GPU at f64 level**, 4.8e-16 to 9.4e-16: the MSL compiled and the limb
  arithmetic is exact, as §5's stand-in predicted.
- **The GPU times did not reproduce §4.** `jax64` agrees across the two runs to 1–2%, but `mlxk` is
  2.4–4.4× slower here (0.52 → 1.90 ns/state at `type2` `2^21`, 1.91 → 8.33 at `type2` `2^17`), and
  `mlxk64` moves both ways (0.73 → 0.49 at `type1` `2^21`, 1.54 → 4.40 at `type2` `2^21`). Within this run
  min and median differ by up to 1.8× (`mlxk` 1.06 against 1.90).
- **The likeliest cause is the loop, not the kernels.** Each round ran the arms in a fixed order, and
  `jax64` keeps the GPU idle for up to 50 ms. Here `mlxk` always ran straight after it, where it would pay
  the GPU's clock ramp; in §4 it followed four other MLX arms. That is a hypothesis: no run has isolated it.
- **So no ranking among the GPU arms is established**, including §4's "f32 fastest" and this run's
  "fixed point fastest". What both runs agree on is that every row kernel beats `jax64` in every cell,
  at least 1.8×, and by 5–17× at `type2` `2^21`.

The loop now shuffles the arm order each round (seeded), gives each arm one untimed call per round to
re-warm the device, and times `--inner` back-to-back calls per sample. Rerun before quoting any GPU ratio.

## 7. Two runs under the shuffled loop: the ranking settles

The user's two runs of `--arms jax64 jax32 mlxk mlxk64 mlxkfx` at `d3e3fe2`, default `--inner 5`, back to
back. Median ns/state, run A / run B, ratio against `jax64` from run A:

| arm | `type1` `2^17` | `type1` `2^21` | `type2` `2^17` | `type2` `2^21` | err |
| --- | --- | --- | --- | --- | --- |
| `jax64` | 2.76 / 2.76 | 3.11 / 3.09 | 16.92 / 17.40 | 23.83 / 24.07 | reference |
| `jax32` | 2.42 / 2.41, 1.14× | 2.24 / 2.25, 1.38× | 15.83 / 16.11, 1.07× | 20.57 / 21.03, 1.16× | 3.3e-7 to 4.6e-7 |
| `mlxk` | 1.31 / 1.31, 2.10× | 0.24 / 0.24, 13.20× | 1.74 / 1.91, 9.74× | 0.50 / 0.50, 47.61× | 3.4e-7 to 4.8e-7 |
| `mlxkfx` | 1.49 / 1.47, 1.85× | 0.50 / 0.52, 6.23× | 3.10 / 3.38, 5.45× | 1.16 / 1.15, 20.48× | 4.8e-16 to 9.4e-16 |
| `mlxk64` | 1.60 / 1.56, 1.73× | 0.66 / 0.65, 4.72× | 4.67 / 4.99, 3.62× | 1.55 / 1.54, 15.42× | 9.9e-15 to 2.1e-14 |

- **The two runs agree**: within 1–3% at `2^21`, and within 10% at `type2` `2^17`, the noisiest cell,
  where `mlxk64`'s min and median still differ by 1.6× (2.85 against 4.67). They also agree with §4's
  `mlxk` and `mlxk64` at `type2` `2^21` (0.50 against 0.52, 1.55 against 1.54). So §6's slow GPU numbers
  were a property of the loop, not the kernels: the same kernels returned to §4's times once only the loop changed. The loop changed three things at once (shuffle, re-warm, back-to-back calls), so which of them mattered is not isolated.
- **f32 is fastest in every cell**: 1.86–40.6× `jax32`, its like-for-like CPU arm.
- **Fixed point beats df64 in every cell**, 1.07–1.51×, and is 20× more accurate (about 1e-15 against
  1e-14). It reads the same bytes per entry, so the difference is arithmetic: integer limb products in
  `long` against about 20 f32 operations per df64 multiply-add.
- **Fixed point costs 1.13–2.32× the f32 kernel** and beats `jax64` by 1.85–20.5×.

## 8. Whole solves: the global-scale fixed point fails, an exponent-aligned one does not

`poc/sparse/mlx_solve.py`, the gate after the matvec one. It is a hybrid on purpose: the solver is the
library's own `_solve`, so `ground_locg` with every guard, the default prefilter and f64 vectors, all in JAX on
the CPU. Only the matvec moves, through `jax.pure_callback` to the Metal kernel. Both arms build the same
operator and run `sqd`'s own independent residual check (`_sparse_residual`, then `_checked_eigval`), so a
wrong eigenpair raises. No second solver is written, which CLAUDE.md warns against.

**The global-scale kernel (`mlxkfx`, §5) cannot serve the solver.** On the numpy stand-in at `2^12` it did
not converge on `type1` in 1000 iterations, against `pairs`' 43, and took 75 iterations against 61 on
`type2`. The matvec benchmark could not see this: its test vector is random, which is the worst
possible fixture for it. Against an exact rational reference (`fractions.Fraction` over the library's
own entries), ‖Δy‖ / (‖H‖·‖v‖) in units of eps at `2^12`:

| vector | library f64 `"pairs"` | global-scale fixed point | exponent-aligned |
| --- | --- | --- | --- |
| `type1`, random | 0.09 | 0.97 | 0.00 |
| `type1`, ground state | 8.34 | 3.34 | 0.00 |
| `type2`, random | 0.27 | 0.79 | 0.00 |
| `type2`, ground state | 1.07 | 6.02 | 0.00 |

One scale per array makes the error absolute: 2^-53·max|v| in every component. So it grows as
√N·max|v|/‖v‖, which is 34–47 for a ground state at `2^12` against 2.9 for the random vector. **The size of
the error does not decide convergence**, though: the library's f64 kernel has the *larger* error on
`type1`'s ground state and converges. The likely difference is direction. f64 rounds each component
relative to itself, so its error lies largely along `x`, where θ absorbs it; the fixed-point error is
uniform noise across all N components, which lands in the residual. That fits both measurements, but no
experiment has isolated it. The way to judge a kernel here is the solve, not the matvec error.

**The exponent-aligned kernel (`mlxkal`, `mlx_fixed.AlignedMatvec`) is float64-class and leaves the
trajectory unchanged.** Each value carries its own exponent next to its 53-bit mantissa limbs. Each row first
finds its largest product exponent, then sums every product, shifted to it with rounding, in integers.
Against the exact reference it is 0.00 eps in all four cells. That normwise figure does not show
per-element rounding: per element it is correctly rounded on these fixtures, but only because the XXZ
factors have short mantissas, and with general factors it is float64-class (§15).
Through the solver it took exactly `pairs`' iteration counts, 43 and 61, with eigenvalues within 5.3e-15 of
`pairs`' and 1.6e-14 of `hproj` + `eigsh`. Equal iteration counts are the test CLAUDE.md asks for when a
change must not alter the solve. It keeps the integer kernel's properties: exact accumulation, no
dependence on compiler settings, bit-reproducible. Its costs are more bytes (an `int32` exponent per value:
28 B per entry and 24 B per complex value, against 20 and 16) and a second pass over each row's entries.

The stand-in's times are numpy's. **No GPU timing of a solve exists yet**, nor of `mlxkal`'s matvec. What
the solve reports is meant to settle that: `solve` splits into the callback's `encode` (f64 to limbs, and
upload), `kernel`, `decode` (download, and limbs to complex128) and `rest`, the solver's own work plus
callback dispatch. Applied columns per iteration were 3.9–4.6 on the stand-in. `body()`'s third matvec
applies one column, which the kernel pads to two, so a quarter of the kernel's work is wasted.

## 9. Whole solves on the GPU: correct, and lost to the host conversions

The user's runs at `70f39cf`: `mlx_solve.py` at its defaults (3 repeats per arm), and `mlx_pairs.py --arms
jax64 mlxk mlxk64 mlxkal`.

**Correctness holds on the GPU.** `aligned` converged in every cell to within 5.3e-15 of `pairs`' eigenvalue,
at `pairs`' iteration count in three cells (105, 120, 147) and one more in the fourth (105 against 106, `type2`
`2^17`). It is not bit-identical: a matvec rounding differently from f64's lets the trajectories part by an
iteration. `fixed` failed in three of four cells, unconverged at 1000 iterations; at `type2` `2^17` it
converged in 98. That confirms §8's stand-in result on the device.

**Time: 0.08–0.38× `pairs`, and the conversions are why.** Median seconds of one solve:

| pattern, N | `pairs` solve | `aligned` solve | encode | kernel | decode | rest | columns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.212 | 2.635, 0.08× | 0.552 | 0.299 | 1.540 | 0.247 | 384 |
| `type1` `2^21` | 3.533 | 43.054, 0.08× | 10.218 | 1.417 | 28.468 | 2.903 | 429 |
| `type2` `2^17` | 0.718 | 2.893, 0.25× | 0.541 | 0.526 | 1.585 | 0.245 | 384 |
| `type2` `2^21` | 20.162 | 53.550, 0.38× | 11.780 | 4.906 | 33.337 | 3.486 | 510 |

- **The decode is 110–130 ms per two-column call at `2^21`, and the encode 40–50 ms.** The kernel writes six
  `int64` per complex output, 201 MB per call at `2^21`, which numpy then copies, converts and sums.
- **The kernel stage is 3.7× its benchmark inside the solve**: 19.2 ms per call at `type2` `2^21` against
  `mlx_pairs.py`'s 5.15 ms. The benchmark reuses one set of buffers; the solve allocates new inputs and that
  201 MB output every call. That cause is inferred, not measured.
- **`rest` caps the win, and it depends on the pattern.** It is the solver's own vector work plus callback
  dispatch: 2.9–3.5 s at `2^21`. With free conversions and the benchmark's kernel time, the best case is
  20.162 / (1.3 + 3.5) ≈ 4.2× at `type2` `2^21`, and 3.533 / (0.28 + 2.9) ≈ 1.1× at `type1` `2^21`. That bound
  takes `rest` as fixed. §17 finds a quarter of it is the callback's own copies, so it is not.

The matvec benchmark, median ns/state, against `jax64`:

| arm | `type1` `2^17` | `type1` `2^21` | `type2` `2^17` | `type2` `2^21` | err |
| --- | --- | --- | --- | --- | --- |
| `jax64` | 2.80 | 3.09 | 16.85 | 23.98 | reference |
| `mlxk` (f32) | 1.32, 2.12× | 0.23, 13.19× | 1.61, 10.48× | 0.50, 48.42× | 3.4e-7 to 4.8e-7 |
| `mlxk64` (df64) | 1.67, 1.68× | 0.53, 5.87× | 3.17, 5.31× | 1.65, 14.55× | 9.9e-15 to 2.1e-14 |
| `mlxkal` (aligned) | 1.97, 1.43× | 0.62, 4.95× | 3.93, 4.29× | 2.46, 9.77× | 3.5e-16 to 7.9e-16 |

`mlxkal` costs 1.17–1.49× df64 for 20–30× its accuracy, and 1.49–4.92× f32. Its `mlx_pairs.py` time has the
limbs uploaded once and decodes untimed, as §5 says. This section's solve times are the honest ones.

## 10. The conversions on the device

`mlx_fixed.DeviceMatvec`, arm `device` in `mlx_solve.py` and `mlxkdev` in `mlx_pairs.py`. It is §8's
exponent-aligned kernel with both conversions moved into it:

- **In:** `vec`'s `(B, N)` complex128 values reach the kernel as their raw `uint32` words, a numpy view
  with no arithmetic. `unpack` takes each value's sign, exponent and 53-bit mantissa with integer
  operations, giving exactly the host encoder's limbs and exponent (`floating`).
- **Out:** `assemble` turns each row's three accumulators into f64 bits. It forms the 128-bit
  two's-complement sum, finds the leading bit (`clz` on 32-bit halves), rounds to nearest with ties to
  even, and packs sign, exponent and mantissa. The host views the downloaded words as complex128.
- **Layout and width:** the kernel uses the solver's own `(B, N)` layout, so nothing is transposed, and
  `B` is a template parameter, so a single-column matvec runs at width 1 instead of padding to 2.
- **Bytes:** the output is 16 B per complex value against §9's 48 B, and the host does no per-element
  arithmetic in either direction.
- **Limits:** subnormals are read and written as zero, and an overflow writes ±inf. Neither can occur in
  this solver's normalized vectors.

**Checks, none on a GPU yet.** Line-by-line Python transcriptions of `unpack` and `assemble`, with
explicit 64-bit wrapping, agree exactly with the host encoder on 20,006 values (random magnitudes over
1e±300, ±0, the extremes, the smallest normal). They also agree with exact rational rounding (`Fraction` to
`float`) on 100,080 accumulator cases: random spans up to 2^61 per limb, both signs, and constructed ties
and rounding carries. On the stand-in at `2^12` the solve gives `aligned`'s eigenvalues to every printed
digit and `pairs`' exact iteration counts (43 and 61). Its matvec agrees with `mlxkal`'s error to every
printed digit (1.96e-16 and 5.61e-16). The transcriptions and the stand-in live outside the repo (in
`/tmp`), so no committed script reproduces these checks.

What a GPU run will show is §9's breakdown without the conversions: `encode` becomes the upload of the raw
words, and `decode` the download.

## 11. The device conversions on the GPU: 3.0–3.4× at `type2` `2^21`, short of it on `type1`

The user's runs at `b994af9`: `mlx_solve.py --arms pairs aligned device` and `mlx_pairs.py --arms jax64
mlxkal mlxkdev`. Median seconds of one solve:

| pattern, N | `pairs` | `device` | ratio | encode | kernel | decode | rest | iterations, `pairs` / `device` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.209 | 0.270 | 0.78× | 0.011 | 0.084 | 0.012 | 0.163 | 105 / 96 |
| `type1` `2^21` | 3.497 | 3.697 | 0.95× | 0.205 | 0.844 | 0.217 | 2.416 | 120 / 120 |
| `type2` `2^17` | 0.787 | 0.874 | 0.90× | 0.018 | 0.532 | 0.020 | 0.303 | 106 / 105 |
| `type2` `2^21` | 22.686 | 6.610 | 3.43× | 0.284 | 2.436 | 0.290 | 3.601 | 147 / 147 |

- **Correct in every cell.** Eigenvalues are within 3.6e-15 of `pairs`', and `sqd`'s independent residual
  check passed. The iteration counts match in two cells and differ by 1 and 9 in the others. A correctly
  rounded matvec is not f64's, so the trajectories can part, as §9 found for `aligned`.
- **The conversions are gone**: `encode` + `decode` fell from 47.9 s to 0.57 s at `type2` `2^21`. What is
  left is one upload and one download copy per call.
- **The win is 3.0–3.4× at `type2` `2^21`.** This run's CPU arms were 10–20% slower than in earlier runs
  (`pairs`' solve 22.7 s against §9's 20.2 s; `mlx_pairs.py`'s `jax64` 28.4 against 24.0 ns/state at
  `type2` `2^21`), and against §9's `pairs` time the ratio is 3.05×. §9 predicted a ceiling of about 4.2×.
- **`type1` stays short of `pairs`, as §9 predicted**: `rest` alone is 2.42 s, 69% of `pairs`' whole solve.
- **`rest` is now the largest stage at `2^21`**: 54% of the solve on `type2` and 65% on `type1`. It is the
  solver's own vector work in JAX on the CPU, plus callback dispatch.
- **The kernel still runs slower inside the solve than in the benchmark.** 2.44 s for 510 columns is roughly
  1.6× what `mlxkdev`'s 5.94 ms per two-column call would give, if every call carried two columns. Most of
  them do not (§12).

The matvec benchmark: `mlxkdev` costs 1.08–1.27× `mlxkal` for the on-device conversions, with identical errors
(3.5e-16 to 7.9e-16), and is 5.71–10.0× `jax64` at `2^21`. At `type1` `2^17` both MLX arms were noisy (`mlxkal`'s
min 2.39 against median 4.14 ns/state, 3 of 25 paired wins), at a size where a call takes about 0.5 ms.

## 12. The launch mix, buffer reuse, and launches that run slower inside a solve

`mlx_solve.py` now splits `kernel` by launch width, and the stand-in (§2) gives the mix exactly: **69
width-1 launches plus one per iteration, and one width-2 launch per iteration**. That's the prefilter's
single columns, the seed steps, and `body()`'s third matvec, against the batched pair. At §11's `type2`
`2^21` (147 iterations) that is 216 width-1 and 147 width-2 launches, whose 216 + 294 = 510 columns are §11's
measured total.

**The mix explains little of the gap.** The user's `mlx_pairs.py --arms jax64 mlxkdev mlxkdev1` at
`92f064d`, median ms per launch:

| pattern, N | `mlxkdev` (width 2) | `mlxkdev1` (width 1) | width 1 / width 2 |
| --- | --- | --- | --- |
| `type1` `2^17` | 0.395 | 0.297 | 0.75 |
| `type1` `2^21` | 1.995 | 0.973 | 0.49 |
| `type2` `2^17` | 1.247 | 0.876 | 0.70 |
| `type2` `2^21` | 6.226 | 3.580 | 0.58 |

I had expected a width-1 launch to cost nearly a width-2 one, since both read every entry's index and
factor. At `2^21` it costs about half, so the vector reads dominate there. With §11's 5.94 ms and this ratio, the
363 launches at `type2` `2^21` would take 1.61 s against the 1.51 s that 255 width-2 launches would. The
solve's kernel stage measured 2.44 s, so a 1.5× gap remains that the launch mix does not explain. Errors are
identical between the arms (3.5e-16 to 7.9e-16). `mlxkdev` reproduces §11 to 5%, while `jax64` ran 1.3–1.6×
slower than in §7 and §11 (37.96 against 23.83 and 28.4 ns/state at `type2` `2^21`), so this run's ratios
against `jax64` are inflated and are not quoted.

A candidate the benchmark cannot see is the GPU idling between launches. In a solve, `rest`'s CPU work
(about 10 ms per iteration at `type2` `2^21`) separates every launch, while the benchmark issues them
back to back after a re-warm call. That is the clock ramp §6 suspected, and it is unmeasured.

The `reuse` arm (`DeviceMatvec(reuse=True)`) tests the allocation side. It writes each upload into one
persistent buffer per width, through a writable NumPy view of the MLX array's memory, falling back to a
fresh copy if MLX exposes none. It also returns a lone launch's output as a view instead of copying it.
The kernel's output buffer cannot be reused: `metal_kernel` allocates its outputs, and MLX's allocator
already recycles freed buffers. On the stand-in `reuse` gives the same eigenvalue and iteration count as
`device`, and its in-place path is the one taken. Since `encode` + `decode` were 0.57 s at `type2` `2^21`,
that bounds what it can save there unless allocation also hides in `kernel`.

**Reuse saves the decode copy and nothing else.** The user's `mlx_solve.py --arms pairs device reuse` at
`92f064d`, median seconds:

| pattern, N | `pairs` | `device` | `reuse` | `device` encode / decode | `reuse` encode / decode | `device` build − `pairs` build |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.259 | 0.407 | 0.393 | 0.014 / 0.014 | 0.014 / 0.001 | 0.009 |
| `type1` `2^21` | 4.845 | 4.813 | 4.804 | 0.257 / 0.286 | 0.321 / 0.006 | 0.177 |
| `type2` `2^17` | 0.932 | 0.899 | 0.859 | 0.015 / 0.026 | 0.014 / 0.003 | 0.070 |
| `type2` `2^21` | 24.083 | 6.519 | 6.470 | 0.275 / 0.319 | 0.288 / 0.007 | 1.798 |

`decode` falls to almost nothing, but `encode` does not move: writing the upload in place is one copy, as
`mx.array` is. The whole solve changes by 0.1–4.4%, inside the run-to-run noise (`type1` `2^21`'s `reuse`
kernel stage rose 0.33 s while its solve did not). Eigenvalues and iteration counts match `device` in every
cell, and `pairs` within 3.6e-15.

**Every launch runs slower inside the solve, at both widths and with or without reuse.** Per-launch
time in `device`'s solve over `mlx_pairs.py`'s:

| pattern, N | width 2 | width 1 |
| --- | --- | --- |
| `type1` `2^17` | 2.05× | 1.66× |
| `type1` `2^21` | 1.84× | 2.49× |
| `type2` `2^17` | 2.17× | 1.68× |
| `type2` `2^21` | 1.41× | 1.53× |

So it is neither the launch mix nor host allocation.

**The GPU idling between launches is the cause.** The user's `mlx_pairs.py --arms mlxkdev mlxkdev1
--log2-sizes 21` at `b1e2696`, back to back and with `--gap-ms 10` (an untimed sleep before every timed
call), median ms per launch:

| pattern | back to back, width 2 / 1 | `--gap-ms 10`, width 2 / 1 | slowdown, gap | slowdown, in the solve |
| --- | --- | --- | --- | --- |
| `type1` | 1.365 / 0.797 | 4.662 / 3.561 | 3.42× / 4.47× | 2.68× / 3.04× |
| `type2` | 5.949 / 3.297 | 7.445 / 4.213 | 1.25× / 1.28× | 1.48× / 1.67× |

The pause alone reproduces the in-solve slowdown's size: an overshoot on `type1` and 75–85% of it on `type2`.
The solve's own gap is about the same, `rest` over launches being 9.8 ms on `type1` and 9.6 ms on `type2`. What
differs is the launch length. A 1.4 ms `type1` launch ends before the clock has ramped, while a 6 ms `type2`
one spends most of its run ramped. That the sleep overshoots on `type1` but undershoots on `type2` is
unexplained. One candidate is that sleeping idles the whole chip where the solve keeps the CPU busy, but
nothing has tested it. Back-to-back `type1` with no CPU arm interleaved is 1.365 ms, against 1.995 ms when
`jax64` shared the rounds earlier in this section: the same effect, under another name.

If launches ran inside the solve at back-to-back speed, `type2` `2^21`'s kernel stage would fall from 2.46 s
to 1.59 s. That takes the solve stage from 3.69× to 4.27× `pairs`, and end to end from 2.53× to 2.76×. That is
the ceiling on this lever. Neither Metal nor MLX exposes a GPU performance state, so reaching it means
keeping the GPU busy between launches, which is what moving `rest` onto it would do (Open 2).

**The build is not free either.** `device`'s build costs 1.8 s more than `pairs`' at `type2` `2^21`: the
host CSR layout and its upload. Counting build, solve and check, that cell is 2.53× (`reuse` 2.56×), against
3.69× for the solve stage alone. This run's `pairs` solve, 24.1 s, was again slower than §9's 20.2 s.

## 13. `2^22` and `2^23`: the solve stage reaches 4.1–4.4×, and the build becomes a quarter of the call

The user's `mlx_solve.py --arms pairs device --log2-sizes 22 23` at `17f661b`, median seconds:

| pattern, N | `pairs` build / solve / check | `device` build / solve / check | solve ratio | end-to-end ratio | build delta, share of `device` | iterations |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^22` | 1.223 / 8.878 / 1.049 | 1.715 / 9.113 / 1.047 | 0.97× | 0.94× | 0.49 s, 4% | 126 / 126 |
| `type1` `2^23` | 2.568 / 14.670 / 2.217 | 3.494 / 15.355 / 2.047 | 0.96× | 0.93× | 0.93 s, 4% | 103 / 102 |
| `type2` `2^22` | 2.951 / 47.428 / 1.385 | 7.038 / 10.784 / 1.442 | 4.40× | 2.69× | 4.09 s, 21% | 129 / 129 |
| `type2` `2^23` | 5.724 / 85.808 / 2.625 | 14.640 / 20.884 / 2.796 | 4.11× | 2.46× | 8.92 s, 23% | 124 / 124 |

- **Correct in every cell**: eigenvalues within 3.6e-15 of `pairs`', the residual check passed, and the
  iteration counts match except for one off by 1.
- **`type2`'s solve stage grows from 3.69× at `2^21` (§12) to 4.40× and 4.11×.** `pairs`' solve scales with
  `N` (24.1, 47.4, 85.8 s). `device`'s `rest` does as well (3.5, 6.5, 11.5 s).
- **`device`'s kernel grows faster than `N` from `2^22` to `2^23`**: 2.65× per width-2 launch (13.6 to 35.9
  ms) and 2.16× per width-1 launch. That is unexplained, and it is why `2^23`'s ratio is below `2^22`'s.
- **The host build is the end-to-end cap at these sizes.** `device`'s build costs 4.1–8.9 s more than `pairs`',
  21–23% of its whole call on `type2`. Removing that difference entirely would make the end-to-end ratio
  3.41× and 3.20×, against the measured 2.69× and 2.46×. Most of it is one stable argsort over `2N + 2E`
  entries, run twice, because `AlignedMatvec` repeats `FixedMatvec`'s whole build. On synthetic `type2`
  `2^21`-sized data the argsort is 4.5 s of the setup's 5.0 s.
- **`type1` stays at 0.93–0.97×** end to end, with `rest` at 66–68% of the solve.

## 14. The row layout, built once with one unstable sort

`mlx_fixed.row_layout` places each entry into its row by counting. Only `j` is sorted (and `i` only when it
arrives unsorted), and the sort is unstable. `AlignedMatvec` no longer runs `FixedMatvec`'s whole build
before its own. Order within a row differs from the stable sort's. No kernel here can see that: the
aligned kernels find the row's largest exponent in a first pass and then round each product independently
before an integer sum, and the global-scale one sums exact integers. On the stand-in, all three classes'
outputs are bit-identical to the previous layout's for `(2, N)`, `(N,)` and real inputs at `type1` and `type2`
`2^11`, and for `i` shuffled. The layouts do differ, so the comparison is not vacuous.

`DeviceMatvec`'s host build, timed in this session on the real fixture (stand-in uploads are host copies),
median of 3, the two interleaved:

| pattern, N | entries | before | after | ratio |
| --- | --- | --- | --- | --- |
| `type1` `2^21` | 863,832 | 0.179 s | 0.095 s | 1.89× |
| `type2` `2^21` | 9,914,099 | 1.688 s | 0.779 s | 2.17× |
| `type2` `2^23` | 43,469,382 | 9.230 s | 3.607 s | 2.56× |

The "before" column matches the GPU runs' build differences against `pairs` (1.8 s at `type2` `2^21`, 8.9 s
at `2^23`, §12 and §13), so the stand-in measures the right thing. The 4× of §13's synthetic data does not
carry over: a real `j` is partly ordered, which made the old stable sort cheaper. At `type2` `2^21`, 0.42 s
of the remaining 0.78 s is the sort of `j`, 0.16 s the factors' limbs and 0.01 s the copies.

If the GPU runs' build differences fall by these ratios, `type2`'s end-to-end ratio becomes about 2.8×
at `2^21`, 3.1× at `2^22` and 2.9× at `2^23`, against 2.53×, 2.69× and 2.46×. That is a projection, not a
measurement.

## 15. Float64 vector operations on the GPU, and what "correctly rounded" held for

`poc/sparse/mlx_vecops.py` asks whether the solver's own vector work, `rest` (§11–§13), would run faster on
the GPU, the measurement CLAUDE.md asks for before a second solver implementation. MLX's GPU has no
float64, and the solver cannot use float32 or double-float (CLAUDE.md, "Reduced precision in `ground_locg`").
So float64 is emulated in integers, on complex128 vectors resident on the device as raw f64 words, for the
two operations `rest` is made of:

- **`axpy`, `y + a·x`**, summed as the matvec kernel sums a row: `DEVICE_HEADER`'s `add_product`, then
  `assemble`.
- **`axpyx`**: the same, with each product formed exactly in 128 bits and shifted whole.
- **`dot`, `⟨x|y⟩`**: each thread adds its strided share of 128-bit exact products at a running maximum
  exponent, a second kernel adds 256 partials per thread, and the host sums the rest exactly with
  `math.fsum` and rounds once.

The arms are `jax64` (jitted, on the CPU), `mlx32` (MLX's native complex64: the bandwidth ceiling, at
float32 accuracy) and `mlxf64`.

**The stand-in's exact check** (512 elements, `fractions.Fraction` reference, worst error per component in
ulps of the exact value, and how many components are not correctly rounded):

| data | `axpy` | `axpyx` | `dot`, re / im | numpy's `vdot` |
| --- | --- | --- | --- | --- |
| random | 2048 ulp, 200 of 1024 | 0.5 ulp, 0 | 0.19 / 0.04 ulp | 0.81 / 1.04 ulp |
| `y ≈ −a·x` | 8.8e12 ulp, 826 of 1024 | 0.5 ulp, 0 | | |
| magnitudes over 2^-60..2^0 | 11.5 ulp, 229 of 1024 | 0.5 ulp, 0 | 0.01 / 0.36 ulp | 1.99 / 1.64 ulp |

**`add_product` is float64-class, not correctly rounded.** It shifts each of a product's three limbs by `sh`,
rounding at the limb's own weight, so the top limb's rounding costs up to 2^51 units of 2^`emax`. Measured
against the largest term, `axpy`'s error is 0.97–1.48 eps, against numpy's 0.65–1.53 for the same elements:
the same class as plain float64. The ulp figures are large for numpy too wherever the terms cancel.
The first `dot`, built on `add_product`, was off by 1.6e-14 to 8.4e-14 relative to `Σ|x_k y_k|` and is
replaced by the 128-bit form above.

**The matvec kernels share `add_product`, and they are correctly rounded on every fixture measured, for a
reason that does not generalize.** Per element against the exact sum at `2^10` (2048 components each):

| pattern, vector | library f64 `"pairs"` | `DeviceMatvec` |
| --- | --- | --- |
| `type1`, random | 5.5 ulp, 82 not correctly rounded | 0.5 ulp, 0 |
| `type1`, ground state | 2.43 ulp, 63 | 0.5 ulp, 0 |
| `type2`, random | 134 ulp, 806 | 0.5 ulp, 0 |
| `type2`, ground state | 3.38 ulp, 605 | 0.5 ulp, 0 |

The XXZ factors have short mantissas, so their low limb is zero and the limbs' shifted-out bits are zero:
exact. A Hamiltonian with general coefficients would make the matvec float64-class, as `axpy` is. This
changes no recorded solve, since all of them ran on these fixtures and passed the residual check. It
does correct §8, §9 and "What it means", which called the kernel correctly rounded outright. `axpyx`'s
128-bit form is the fix if correct rounding is wanted, at some cost in integer work. §14's bit-identity
across layouts is unaffected: each product still rounds independently of order.

**On the GPU the emulation is free at size, and the gate passes only at `2^24`.** The user's run of
`mlx_vecops.py` at its defaults, after `a756c19`. Median ns/element, and the ratio to `jax64`:

| N | `axpy` `jax64` / `mlx32` / `mlxf64` | `axpyx` `mlxf64` | `dot` `jax64` / `mlx32` / `mlxf64` |
| --- | --- | --- | --- |
| `2^20` | 0.558 / 0.269 / 0.685 (0.81×) | 0.777 (0.67×) | 0.829 / 0.350 / 1.252 (0.66×) |
| `2^22` | 0.570 / 0.128 / 0.420 (1.36×) | 0.429 (1.31×) | 0.851 / 0.159 / 0.473 (1.80×) |
| `2^24` | 0.473 / 0.075 / 0.160 (2.95×) | 0.160 (2.96×) | 0.737 / 0.101 / 0.194 (3.79×) |

- **At `2^24` the integer work is hidden behind memory traffic.** `mlxf64` moves 300 GB/s on `axpy` (48
  B/element) against `mlx32`'s 320 (24 B/element), and 165 against 158 GB/s on `dot`. `jax64` moves 101 and
  43 GB/s. So the ratio is the bandwidth ratio, about 3×, and correct rounding (`axpyx`) costs nothing over
  `axpy`.
- **Below that, a fixed cost per call dominates.** `mlxf64` loses at `2^20` and reaches 1.3–1.8× at `2^22`,
  short of §15's 3× gate at the size the gate named.
- **Errors**: `mlxf64`'s are at float64's level in every cell (1.2e-16 to 2.2e-16 for `axpy`, 1.4e-17 to 3.6e-17
  for `dot`, as `jax64`'s); `mlx32`'s are float32's.

**What that bounds.** In §16's run, `rest` is 28.3 s of `type1` `2^24`'s 39.6 s solve. If a port ran it 3× faster
and removed the copies, the solve would be about 15.9 s, 2.7× `pairs`. At 1.5× it would be 1.7×. On `type2`
`2^24` the same arithmetic gives 8.4× and 6.4×, against the hybrid's measured 4.67×. These are ceilings, not
estimates. They assume the port's kernels move as few bytes as XLA's fused CPU loops do, and that the
matvec keeps its in-solve speed. A port issues one launch per operation, at a fixed cost each, and at
`2^22` that cost already halves the per-operation ratio.

## 16. The new row layout on the GPU, `2^21` to `2^24`

The user's `mlx_solve.py --arms pairs device --log2-sizes 21 22 23 24`. The run prints the per-width lines,
and its build differences are §14's ratios smaller, so it ran §14's layout; its exact commit was not
recorded. Median seconds; "before" is the build difference in §12 and §13, and at `2^24` in an earlier run
of the old layout:

| pattern, N | solve ratio | end-to-end ratio | build difference, now / before | iterations |
| --- | --- | --- | --- | --- |
| `type1` `2^21` | 0.97× | 0.96× | 0.09 s | 120 / 120 |
| `type1` `2^22` | 1.00× | 0.98× | 0.18 / 0.49 s | 126 / 126 |
| `type1` `2^23` | 1.06× | 1.02× | 0.42 / 0.93 s | 103 / 102 |
| `type1` `2^24` | 1.09× | 1.05× | 1.50 / 2.18 s | 167 / 167 |
| `type2` `2^21` | 3.98× | 2.98× | 0.77 / 1.80 s | 147 / 147 |
| `type2` `2^22` | 4.24× | 2.89× | 1.77 / 4.09 s | 129 / 129 |
| `type2` `2^23` | 5.53× | 3.63× | 4.11 / 8.92 s | 124 / 124 |
| `type2` `2^24` | 4.67× | 3.44× | 9.32 / 23.38 s | 195 / 195 |

- **Correct in every cell**: eigenvalues within 3.6e-15 of `pairs`', the residual check passed, iteration
  counts equal except one off by 1.
- **The build difference fell 2.2–2.5× on `type2`**, as §14 measured on the host. That takes `type2`'s
  end-to-end ratio from 2.46–2.69× (§13) to 2.9–3.6×.
- **`type2` `2^23`'s 5.53× is flattered.** Its `pairs` solve took 106.4 s, against 77.5 and 85.8 s in earlier
  runs. Against 85.8 s it would be 4.46×. `2^24` (275 s, 290 s before) is consistent.
- **`type2` `2^24` is 4.67× in the solve and 3.44× end to end**, at 16.8M states, the size closest to
  spinchain's 20M.
- **`type1` reaches 1.05× end to end at `2^24`**, and stays within 4% of 1× elsewhere.

## 17. Where `type1`'s time goes: the matvec is most of `pairs`' solve, and the host traffic eats the win

Measured in this session on the CPU at `type1` `2^24` (16,777,216 states), median of 7, each against the
call mix of §16's solve (236 width-1 and 167 width-2 matvecs):

- **`pairs`' matvec**: 47.0 ms at width 1 and 76.5 ms at width 2, so 23.9 s of `pairs`' 43.0 s solve. The other
  19.1 s is the solver's own work.
- **A `jax.pure_callback` round trip** with an identity host function: 11.1 ms at width 1 and 23.9 ms at width
  2, 6.6 s over the call mix. That is a cost the hybrid pays and `pairs` does not.

`device`'s 39.6 s solve in §16 then splits as follows:

| part | seconds |
| --- | --- |
| GPU kernel | 6.4 |
| `encode` + `decode` (upload and download copies) | 4.8 |
| callback round trips (measured here) | 6.6 |
| the solver's own work (`pairs`' solve less its matvec) | 19.1 |
| unattributed | 2.7 |

**The kernel is 3.7× the CPU matvec, and 14.1 s of host traffic around it eats the gain.** A matvec cut
from 23.9 to 6.4 s would make the solve 25.5 s, 1.69× `pairs`, if the traffic were gone. That is the
ceiling with the solver left on the CPU. A "free matvec" ceiling of 1.44–1.59×, which takes `rest` as all
solver work, is wrong for the same reason. The solver's 19.1 s are the floor for any hybrid.

Removing the traffic means handing the Metal kernel XLA's own buffers, since unified memory makes them
the same physical memory. A `jax.ffi` custom call would get the input and output pointers; `pure_callback`
cannot, and returning the kernel's buffer uncopied (§12's `reuse`) only moved the copy into XLA. Whether
XLA's CPU buffers meet Metal's no-copy requirement (page alignment for `newBufferWithBytesNoCopy`) is
unchecked, and it decides whether this works at all.

## 18. `jax.ffi` on XLA's own buffers: the precondition holds

`poc/sparse/metal_ffi.py` builds `metal_ffi/metal_ffi.mm`, an XLA FFI handler, with the command-line tools'
`clang++` and registers it as a CPU target. Inside `jax.jit` the handler receives XLA's input and output
buffers. It wraps them with `newBufferWithBytesNoCopy`, in place, and runs a stand-in kernel that negates
each float64 by flipping its sign bit, which is exact and checkable bit for bit. MLX is not involved. The
arms are `nocopy` (in place), `copy` (through fresh Metal buffers, as the MLX path does), `probe` (the FFI
call copying input to output on the CPU, no GPU), `callback` (`jax.pure_callback` identity) and `cpu` (`-x`
in XLA).

Measured in this session, which has no Metal device: the library builds and registers, and the two Metal
arms fail with the handler's own message rather than a crash. **Every buffer XLA passed the FFI call was
page-aligned** (16 KiB): input and output, widths 1 and 2, from `2^12` to `2^24` values, and for an odd size
too. A solve's vectors are always whole pages, since `states_size` rounds `N` up to a power of two (16·N
bytes is a multiple of 16 KiB once N ≥ 1024). The handler refuses a no-copy call that is not, rather than
assume anything past the allocation. Median ms:

| width, N | `probe` (FFI + one copy) | `callback` | `cpu` |
| --- | --- | --- | --- |
| 1, `2^20` | 0.323 | 0.827 | 0.237 |
| 2, `2^20` | 0.533 | 1.425 | 0.503 |
| 1, `2^24` | 4.592 | 9.525 | 2.088 |
| 2, `2^24` | 8.494 | 19.080 | 3.952 |

The FFI dispatch with one copy already costs half the `pure_callback` round trip, before the copy is
removed.

**On the GPU, Metal accepts XLA's memory in place, but a per-call cost that grows with size takes most of
the gain.** The user's run at `fa9046f`, median ms:

| width, N | `nocopy` | its GPU kernel | `nocopy` less the kernel | `callback` | `copy` | `probe` |
| --- | --- | --- | --- | --- | --- | --- |
| 1, `2^20` | 0.657 | 0.099 | 0.56 | 0.666 | 3.220 | 0.335 |
| 2, `2^20` | 1.616 | 0.205 | 1.41 | 1.081 | 6.450 | 0.511 |
| 1, `2^22` | 2.544 | 0.412 | 2.13 | 2.106 | 11.361 | 1.042 |
| 2, `2^22` | 3.674 | 0.705 | 2.97 | 4.103 | 22.425 | 2.038 |
| 1, `2^24` | 6.639 | 1.229 | 5.41 | 8.189 | 41.669 | 3.998 |
| 2, `2^24` | 11.274 | 2.274 | 9.00 | 16.358 | 83.681 | 8.060 |

- **Every Metal arm is bit-identical**, and the off-page size is refused with the handler's message
  (`bytes mod page 16`) while `copy` still runs.
- **The kernel moves about 440 GB/s** (512 MB in 1.229 ms at width 1, `2^24`).
- **Everything else in `nocopy` grows with size**: 0.56 ms at 16 MiB, 5.41 ms at 256 MiB and 9.00 ms at 512 MiB,
  so it is not launch overhead. It leaves `nocopy` at 0.6–1.5× `callback`'s round trip.
- **`copy` is 5–7× slower than `nocopy`**: Metal allocating and filling fresh buffers.

**The cost is after submit, not in wrapping.** The user's rerun with the split, median ms:

| width, N | wrap | submit-to-complete | GPU kernel | submit-to-complete less kernel |
| --- | --- | --- | --- | --- |
| 1, `2^20` | 0.012 | 0.467 | 0.055 | 0.41 |
| 1, `2^22` | 0.024 | 1.869 | 0.534 | 1.34 |
| 1, `2^24` | 0.039 | 5.330 | 1.575 | 3.76 |
| 2, `2^24` | 0.053 | 9.016 | 2.569 | 6.45 |

Creating the no-copy buffers is cheap; what grows with size happens once the command buffer runs. That fits
Metal mapping the pages for the GPU on the first use of each new buffer object, which no measurement here
isolates. XLA reused one input address and three output addresses over all 125 calls. So keeping the
wrapped buffers across calls, keyed by address, would nearly always reuse one.

**A cache keyed by address is only safe if a remap is detected, and a VM object id alone does not detect one.**
The handler's `cached` arm reuses a buffer only while `mach_vm_region_recurse` reports the same `object_id`
behind the address. In this session, mapping fresh memory over one address three times gave the ids
`1831589829, 212069242, 1831589829`: the kernel recycles a freed object's id, so the third mapping looks like
the first (reproduced in a second run). The check can still hold if a cached Metal buffer keeps the old
object alive, since its id then cannot be recycled. Whether it does is Metal's behaviour, and the script's
`remap_test` measures it on the device. It wraps memory through the cache, maps fresh pages with other values
over it, applies the kernel through the cache again, and reports whether the output was served stale. A churn
test also checks every result bit for bit across fresh arrays of varying sizes. In this session the churn saw
6 addresses, none of them backed by more than one object. That exercises nothing: XLA did not remap here.

**On the GPU the cache is safe in the remap test and removes the mapping cost when it hits, but it hit too
rarely at `2^24`.** The user's run at `3e01a89`:

- **`remap_test`: SAFE.** The second call missed, rewrapped and computed the right output. The VM object id
  changed, so the cached buffer had kept the old object alive. That is one test of one remap, not a proof.
- **Churn**: 60 calls, 0 wrong, 13 hits, 7 addresses, none seen over two objects.
- **Timings**, median ms, and the cache's hits over 125 calls:

| width, N | `nocopy` | `cached` (min) | its GPU kernel | input / output hits | `callback` |
| --- | --- | --- | --- | --- | --- |
| 1, `2^20` | 0.564 | 0.276 (0.229) | 0.068 | 125 / 124 | 0.459 |
| 2, `2^20` | 0.992 | 0.480 (0.361) | 0.163 | 125 / 124 | 0.949 |
| 1, `2^22` | 2.298 | 1.647 (1.014) | 0.802 | 125 / 124 | 1.886 |
| 2, `2^22` | 3.829 | 2.266 (0.969) | 1.068 | 125 / 104 | 3.793 |
| 1, `2^24` | 5.204 | 4.960 (1.489) | 1.433 | 48 / 50 | 7.663 |
| 2, `2^24` | 9.465 | 9.122 (2.833) | 2.378 | 27 / 19 | 15.115 |

A hit leaves almost nothing but the kernel: `cached`'s minimum at width 1, `2^24` is 1.489 ms against a 1.433 ms
kernel, and 0.276 ms against `callback`'s 0.459 at `2^20`. **At `2^24` most calls missed**, though the input array
never changed. There were two candidates. The cache held 8 entries and evicted an arbitrary one, with
earlier sizes' entries still in it. And it keyed on the start of the VM map entry, which the kernel can move by
merging neighbouring entries over unchanged memory. The handler now evicts the least recently used entry,
keys on the object and the offset within it, and reports each miss's reason (`other object`, `other offset`,
`other size`, `new`).

**With those two changes every call hits, and a wrapped call costs the kernel plus 0.2–0.9 ms.** The user's
rerun at `3eb1f13` hit 125 of 125 inputs and 124 of 125 outputs at every size; the one miss is the first output,
`new`. Every result was bit-identical, the off-page size was refused, churn found 0 wrong in 60 calls (86 hits
of 120 lookups), and `remap_test` was SAFE again, the miss now reported as `other object`. Median ms:

| width, N | `cached` (min) | its GPU kernel | `nocopy` | `callback` | `callback` / `cached` |
| --- | --- | --- | --- | --- | --- |
| 1, `2^20` | 0.259 (0.232) | 0.052 | 0.570 | 0.455 | 1.76× |
| 2, `2^20` | 0.477 (0.341) | 0.145 | 0.953 | 0.978 | 2.05× |
| 1, `2^22` | 1.736 (0.935) | 0.858 | 2.031 | 1.891 | 1.09× |
| 2, `2^22` | 1.974 (1.208) | 1.063 | 3.660 | 3.790 | 1.92× |
| 1, `2^24` | 2.172 (1.448) | 1.410 | 5.460 | 7.647 | 3.52× |
| 2, `2^24` | 3.307 (2.380) | 2.375 | 9.151 | 15.061 | 4.55× |

`callback` is `pure_callback` on the CPU, with no GPU work, so the last column is the round trip a `jax.ffi`
matvec saves, not a matvec speedup. At `2^24` that is 5.5 ms per width-1 call and 11.8 per width-2. §17's
measured round trip inside a `type1` solve was 11.1 and 23.9 ms, so the saving there is likely larger than
this microbenchmark's. The `cpu` arm negates on the CPU and is no baseline for the matvec.

## 19. The matvec as a `jax.ffi` call: `type1` reaches 1.56× `pairs`' solve at `2^24`, and a width-2 defect

**`mlx_solve.py`'s `ffi` arm runs §10's kernel in a `jax.ffi` handler on XLA's own buffers, so a matvec makes
no copy and no `pure_callback` round trip.** The handler is `MetalPairs` in `metal_ffi/metal_ffi.mm`, driven by
`poc/sparse/metal_pairs.py`:

- **The kernel is `mlx_fixed.DEVICE_SOURCE`, unchanged.** It is compiled from the same strings with a Metal
  signature around it, for widths 1 and 2. So on a complex vector it should be bit-identical to the `device` arm.
- **A float64 vector runs a real variant.** It reads half the words and only the factors' real parts, so the
  result is the complex product's real part. It is bit-identical to it whenever the factors are real, since
  the dropped terms are skipped below any row's exponent. **No solve here uses it**: both fixtures' factors are
  complex128 (`0.5i` on `type1`, `−0.5+0.5i` on `type2`, `poc/sparse/prune.md` §1), so the solver's vectors are
  complex. A draft of this section said they were real.
- **The operator is copied once per solve into Metal buffers**, timed in `build`. Loading clears the
  wrapped-buffer cache, so pages pinned by one solve are held until the next load and no longer.
- **A buffer that does not start on a page is widened to the pages it lies in.** Inside the solver's loop the
  vectors are XLA temporaries, which §18 never saw, and may sit at any offset in a larger allocation. Every
  page holding one of the buffer's bytes is mapped, and the kernel touches only the buffer's own bytes. If
  Metal still refuses the memory, the call copies through Metal-owned buffers and counts it.
- **Each call is one command buffer**, two columns per dispatch, so a width-3 batch is one submit.

Before timing, the arm checks the handler's matvec on each fixture's operator:

- against scipy, in ulps of each row's `sum |term|`, over real and complex vectors of widths 1–3;
- its real variant against the complex one's real part, bit for bit;
- with mlx present, against `DeviceMatvec`, bit for bit.

The solve then reports the handler's time split into `wrap`, `submit` (submit to complete) and `other`, the
cache's hits and misses, and how many buffers were widened or copied.

**What ran here**: the library builds, and without a device the arm fails with the handler's error. The driver's
check and reporting ran end to end against `DeviceMatvec` on the numpy stand-in, put in the handler's place:
2.50 ulp at worst against scipy at `2^12`, with eigenvalues matching `pairs` to 5.3e-15 on `type1` and 1.8e-15
on `type2`. That shows the driver works, not that the Metal source compiles: no Metal compiler is installed here.

**On the GPU (the user's run at `5086f44`) `ffi` beat both `pairs` and `device` at every fixture**, at
`pairs`' iteration counts and with eigenvalues 0 to 3.6e-15 from it. Solve seconds, medians of 3:

| fixture | `pairs` | `device` (vs `pairs`) | `ffi` (vs `pairs`) | `ffi` = wrap + submit + rest | end to end, `device` / `ffi` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^21` | 3.536 | 3.670 (0.96×) | 3.202 (1.10×) | 0.088 + 1.064 + 2.052 | 0.95× / 1.05× |
| `type1` `2^24` | 43.359 | 37.936 (1.14×) | 27.795 (1.56×) | 0.231 + 5.992 + 21.564 | 1.09× / 1.38× |
| `type2` `2^21` | 20.369 | 5.544 (3.67×) | 4.407 (4.62×) | 0.152 + 1.815 + 2.426 | 2.74× / 3.18× |
| `type2` `2^24` | 283.117 | 61.752 (4.58×) | 53.338 (5.31×) | 0.364 + 26.338 + 26.347 | 3.32× / 3.74× |

- **`type1` `2^24` is at 1.56×, near §17's 1.69× ceiling for removing the host traffic.** The traffic is gone.
  What is left is the solver's CPU work, `rest` at 21.6 s, and the matvec, `submit` at 6.0 s.
- **Kernel times are not comparable across the two arms**: `ffi` reports the GPU's own time, `device` its
  host-timed launch, upload and wait included. A draft credited the gap on `type1` (6.27 against 12.71 ms at
  `2^24`) to the real variant, which never ran. On `type2` `ffi`'s GPU time is above `device`'s host-timed one:
  38.8 against 37.0 ms at `2^24`, and 74.1 against 65.0 at width 2, so its kernel is the slower. Why is
  unmeasured. Candidates are `N` as a runtime constant where MLX compiles it in, and
  XLA's 16 KiB pages behind a random gather where MLX's buffers may use larger ones.
- **Input buffers hit the cache on all but 3 calls; output buffers on only 65**, the same count at every
  fixture. Every miss pays the page mapping inside `submit`: `submit` exceeds GPU time by 1.3 s at `type1`
  `2^24`, 3.3 ms per call, which is §18's uncached cost. The handler now counts each miss's reason and the
  distinct addresses, for the next run. No buffer needed widening to whole pages, and none was copied.

**The check found a defect in §10's kernel, shared with `device`**: a width-2 launch aligned both columns of a row
to one exponent, the larger column's. A column much smaller than the other in some row was then rounded at the
larger one's scale. At `type1` `2^24` the worst row was 2^24 ulp of its own `sum |term|` off (3.25–5 ulp
elsewhere): random draws at 16.8M rows reach that ratio. On the stand-in, a column `2^24` smaller than its
partner came out 1.9e9 ulp from the same column applied alone. Every solve above still matched `pairs`' iteration
counts and eigenvalues, presumably because `ground_locg` batches vectors of similar scale. Each column now has
its own exponent. On the stand-in a width-2 call is then bit-identical to each column alone at every ratio
tried, up to `2^40`, and the worst error at `2^12` falls from 2.50 to 1.00 ulp. The check now tests this
directly, with columns `2^30` apart. The timings above predate the fix, which adds one register per column and
should not change them. `AlignedMatvec` (§8) still shares the exponent; it is superseded and left as measured.

**On the GPU the fix holds** (the user's `ffi`-only rerun at `290b010`, one solve each). The worst error is 3.25–5
ulp at every fixture, `type1` `2^24` included. A width-2 call on columns `2^30` apart is bit-identical to each
column alone, and the kernel to `DeviceMatvec`. Eigenvalues and iteration counts are unchanged. The solve times
were 4–18% slower than the first run's, `rest` included, which this one-repeat run cannot separate from noise.

**The output misses had one cause: size.** Of 242–392 misses per solve, all but 2 were `other size`, over just
2 output addresses. XLA writes a `(N,)` result and a `(2, N)` result to the same address, so a cache holding one
entry per address evicted itself on every call. The cache is now keyed by address and size.

**Keyed by size, every call hits but the first three of each solve** (the user's rerun at `b5337e1`, one solve
each). The mapping cost, `submit` less GPU time, falls with it, and the checks pass as before:

| fixture | output hits | `submit` − GPU, before → after | solve | vs the first run's `pairs` |
| --- | --- | --- | --- | --- |
| `type1` `2^21` | 304 / 307 | 0.27 → 0.19 s | 3.673 s | 0.96× |
| `type1` `2^24` | 398 / 401 | 1.39 → 0.34 s | 28.051 s | 1.55× |
| `type2` `2^21` | 358 / 361 | 0.27 → 0.26 s | 5.407 s | 3.77× |
| `type2` `2^24` | 454 / 457 | 2.77 → 0.47 s | 53.162 s | 5.33× |

The saving is real, but the solve times move by more than it between runs: `rest` alone spans 22.6–23.3 s
at `type1` `2^24` over the three runs, so the ratios here are within the first run's, not above them. **At
`type1` `2^24` the matvec's GPU time is now 4.8 s of a 28.1 s solve.** The other 22.6 s is the solver's CPU
work, so a faster matvec can no longer move the solve much.

## 20. The row layout as a native CPU `jax.ffi` call: 1.4–1.6× `pairs`' solve on `type1`, 5.2–6.2× on `type2`

**`mlx_solve.py`'s `cpu` arm runs §14's row layout in a native float64 CPU `jax.ffi` handler**: `CpuPairs` in
`cpu_ffi/cpu_pairs.cc`, driven by `poc/sparse/cpu_pairs.py`, with no GPU and no emulation. Each row gathers its
own entries, both directions of every pair and its diagonal, so rows are independent and there is no scatter.
Rows go in blocks of 4096 to a persistent thread pool (18 threads), each row summed in one fixed order and built
with `-ffp-contract=off`, so the result does not depend on the thread count. A width-2 call runs both columns in
one pass. The check is §19's: against scipy, and width-2 columns `2^30` apart against each alone.

**The matvec on vectors of the solve's dtype**, complex here (best ms, 18 threads):

| fixture | width | `pairs` | `cpu` |
| --- | --- | --- | --- |
| `type1` `2^21` | 1 / 2 | 3.61 / 6.64 | 0.78 / 1.19 (4.6× / 5.6×) |
| `type2` `2^21` | 1 / 2 | 45.10 / 53.85 | 2.71 / 4.42 (16.7× / 12.2×) |
| `type1` `2^24` | 1 / 2 | 40.53 / 61.49 | 7.07 / 11.24 (5.7× / 5.5×) |
| `type2` `2^24` | 1 / 2 | 506.41 / 504.23 | 30.61 / 49.49 (16.5× / 10.2×) |

A first version of the check timed real vectors against `pairs`' complex operator, so the handler ran its real
variant at half the bytes; it reported 6.1–29×, which is retracted.

**Solves** (median of 3, same iteration counts as `pairs`, eigenvalues within 3.6e-15, worst 3.5–5 ulp):

| fixture | `pairs` | `cpu` | vs `pairs`, solve / end to end | `cpu`'s solve = matvec + rest |
| --- | --- | --- | --- | --- |
| `type1` `2^21` | 3.52 s | 2.30 s | 1.53× / — | 0.32 + 1.98 s |
| `type2` `2^21` | 20.42 s | 3.94 s | 5.18× / — | 1.27 + 2.67 s |
| `type1` `2^24` | 45.15 s | 28.39 s | 1.59× / 1.35× | — |
| `type2` `2^24` | 268.50 s | 43.11 s | 6.23× / 4.32× | — |

A second `2^24` run, by the user under load from a concurrent run (`out.txt`, not committed), gave 1.39× and
6.02×: 34.6 against 48.2 s and 46.7 against 281.1 s, `cpu`'s solve 4.4 s matvec + 30.2 s rest on `type1`.
**Without a GPU this matches §19's Metal handler**, 1.56× / 5.31× at `2^24`. On both, the matvec is now
11–41% of the solve and the solver's vector work the rest, as §19 found.

**The cost is memory**: the layout stores a complex factor and a source per entry, 44.5 / 217.1 B/state at
`2^21` and 49.8 / 251.7 at `2^24` against `pairs`' 10.5 / 120.0 and 13.5 / 144.0, each beside a 16 B/state
diagonal. `6f1eccf` dropped the per-row degree array (4 B/state less) after these were measured. The build
also grows on `type2` `2^24`, 17.46 against 11.24 s, which is most of the gap between 6.23× and 4.32×.

## 21. Native JAX instead of an FFI: `BCSR` matches the layout bit for bit at 1.4–3.3× its time

The row layout needs no custom code to run. Two native forms were measured on the same operators, matvec only,
complex vectors, best ms (`scratch` script `rowjax.py`, not committed; `pairs` and `cpu` columns from the same
run):

| fixture, width | `pairs` | bucketed gathers | `BCSR` | `cpu` |
| --- | --- | --- | --- | --- |
| `type1` `2^21`, 1 | 3.66 | 1.68 | 2.57 | 0.78 |
| `type1` `2^21`, 2 | 6.73 | 4.91 | 4.47 | 1.20 |
| `type2` `2^21`, 1 | 44.20 | 9.00 | 4.76 | 2.74 |
| `type2` `2^21`, 2 | 53.69 | 21.24 | 7.93 | 4.38 |
| `type1` `2^24`, 1 | 36.75 | 18.25 | 18.01 | 7.01 |
| `type1` `2^24`, 2 | 60.75 | 38.27 | 29.46 | 11.21 |
| `type2` `2^24`, 1 | 506.05 | 99.28 | 50.95 | 30.62 |
| `type2` `2^24`, 2 | 510.48 | 200.84 | 73.69 | 49.17 |

- **`jax.experimental.sparse.BCSR` is bit-identical to `cpu`.** In jax 0.12.1 its `bcsr_dot_general` has a CPU
  lowering to jaxlib's own CSR kernel (`_csr_spmm_cpu_lowering`, float or complex data, int32/int64 indices).
  The FFI's thread pool makes `cpu` 1.4–3.3× faster.
- **Bucketed gathers** (rows grouped by degree, one dense `(rows, k)` gather and sum per degree, §10 of
  `pairs.md`'s ELL) agree with `cpu` to 2–5e-16, with 1.10–1.41× the entries in slots.
- **Neither can store less than `pairs`**: both hold a complex factor per entry, in both directions.
- **`BCOO` has no CPU kernel**, only the generic gather and scatter-add; dedicated lowerings are registered for
  `cuda` and `rocm`. Pallas has no compiled CPU backend, only `interpret=True`. On NVIDIA, `BCSR` lowers to
  cuSPARSE only with `jax_bcoo_cusparse_lowering` set, default `False`, and int32 indices; unmeasured there.

**`BCSR` in a whole solve** (`mlx_solve.py --arms pairs bcsr coded --cpu-prefetch 16`, `2^21`, median of 3,
load average 3–5, so `pairs` ran 13–25% slower than on §20's quiet run): the same eigenvalues within 3.6e-15 and
the same 120 / 147 iterations as `pairs`. Its product with a `(N,)` or `(2, N)` vector lowers to
jaxlib's CSR kernel, not the generic fallback (checked on a small matrix, not on the solve's own lowering).

| fixture | arm | build | solve | check | solve / end to end vs `pairs` |
| --- | --- | --- | --- | --- | --- |
| `type1` | `pairs` | 0.61 s | 4.41 s | 0.58 s | — |
| `type1` | `bcsr` | 0.69 s | 3.34 s | 0.60 s | 1.32× / 1.21× |
| `type1` | `coded` | 0.55 s | 2.49 s | 0.53 s | 1.77× / 1.57× |
| `type2` | `pairs` | 1.40 s | 23.60 s | 0.79 s | — |
| `type2` | `bcsr` | 1.84 s | 5.48 s | 0.82 s | 4.31× / 3.17× |
| `type2` | `coded` | 0.92 s | 4.45 s | 0.90 s | 5.30× / 4.11× |

**At `2^24`** (the same command, `--repeats 2`, median of 2, load average 4–8): eigenvalues within 7.1e-15 of
`pairs`' and the same iterations, but `coded` on `type2` at 196 against 195 (§22's summation order). Output kept
as `scratch-mlx-pairs/bcsr24.txt`.

| fixture | arm | build | solve | check | solve / end to end vs `pairs` |
| --- | --- | --- | --- | --- | --- |
| `type1` | `pairs` | 5.04 s | 47.21 s | 4.51 s | — |
| `type1` | `bcsr` | 5.78 s | 35.57 s | 4.06 s | 1.33× / 1.25× |
| `type1` | `coded` | 4.51 s | 30.95 s | 4.12 s | 1.53× / 1.43× |
| `type2` | `pairs` | 11.37 s | 285.38 s | 6.03 s | — |
| `type2` | `bcsr` | 19.48 s | 57.59 s | 5.77 s | 4.96× / 3.66× |
| `type2` | `coded` | 7.54 s | 45.45 s | 5.60 s | 6.28× / 5.17× |

`bcsr` stores the `cpu` arm's operator, 44.5 / 217.1 B/state at `2^21` and 49.8 / 251.7 at `2^24` against
`pairs`' 10.5 / 120.0 and 13.5 / 144.0 (§20, not remeasured here). Its build, the host-side layout and sort, is
the slowest: 19.5 s against `pairs`' 11.4 s on `type2` `2^24`, most of the gap between its 4.96× solve and 3.66×
end to end.

**Memory at `2^21`**, one solve per arm in a fresh process (`scratch-mlx-pairs/bcsrmem/mem.py`, not committed):
the arrays the solve holds, XLA's `memory_analysis()` of the compiled solve, and the process's peak RSS
(`ru_maxrss`, a high-water mark over the whole process: jax, the fixture, compilation and the build). The
operator includes the 16 B/state diagonal each arm keeps; `coded`'s includes what its handler holds.

| fixture | arm | operator | XLA arguments + temporaries (+ handler) | peak RSS |
| --- | --- | --- | --- | --- |
| `type1` | `pairs` | 26.5 B/state, 53 MiB | 69 + 289 = 358 MiB | 3,472 MiB |
| `type1` | `bcsr` | 56.5 B/state, 113 MiB (2.1×) | 129 + 288 = 417 MiB (+16%) | 3,566 MiB |
| `type1` | `coded` | 24.1 B/state, 48 MiB (0.91×) | 64 + 288 + 16 = 368 MiB (+3%) | 3,497 MiB |
| `type2` | `pairs` | 136.0 B/state, 272 MiB | 288 + 289 = 577 MiB | 4,283 MiB |
| `type2` | `bcsr` | 229.1 B/state, 458 MiB (1.7×) | 474 + 288 = 762 MiB (+32%) | 4,870 MiB (+14%) |
| `type2` | `coded` | 67.3 B/state, 135 MiB (0.49×) | 64 + 288 + 103 = 455 MiB (−21%) | 3,544 MiB (−17%) |

- **The solver's temporaries are the same for every arm**, 288–289 MiB, about 144 B/state of complex working
  vectors. On `type1` that is 5× the operator, so `bcsr`'s doubled operator costs 16% of the solve's memory.
- **`coded` passes the states as an argument**, which the other arms' solves do not take. That offsets its
  smaller operator on `type1`.
- **`bcsr`'s `type2` peak is its build**: 4,868 MiB before the solve began, from the host layout's full-size
  copies. The other arms' solves raised their peaks by 290–322 MiB, about XLA's temporaries.

**Against the library's `"tables"`**, the other kernel storing its factors (`scratch-mlx-pairs/tables/tvb.py`,
not committed; one fresh process per arm, warm, median of 3, `2^21`, load average 4–6). `"tables"` builds its
tables inside `run_sqd`'s jitted solve, so its build is in the solve column. The eigenvalues are identical to 12
digits, and the iteration counts are the same (120 / 147).

| fixture | arm | build + solve | XLA arguments + temporaries | peak RSS |
| --- | --- | --- | --- | --- |
| `type1` | `"tables"` | 41.60 s | 16 + 1,890 = 1,906 MiB (945 B/state of temporaries) | 4,754 MiB |
| `type1` | `bcsr` | 0.63 + 3.03 = 3.65 s (11.4×) | 129 + 288 = 417 MiB (0.22×) | 3,718 MiB |
| `type2` | `"tables"` | 91.55 s | 16 + 3,234 = 3,250 MiB (1,617 B/state) | 6,100 MiB |
| `type2` | `bcsr` | 1.84 + 5.36 = 7.20 s (12.7×) | 474 + 288 = 762 MiB (0.23×) | 4,943 MiB |

`"tables"` holds an index and a factor for every X group and state, misses included (`J` = 62 / 120 here), and
gathers each group per matvec; `BCSR` holds only the entries inside the subspace. It is a compressed
`"tables"`, and `"indices"` and `"onthefly"` cannot use it, since jaxlib's kernel reads stored entries. The
library docs put `"pairs"` at 3.1–4.0× `"tables"` on one CPU (`poc/sparse/gpu.md` §9, other fixtures), which with
`bcsr`'s 1.21–1.32× here predicts 4–5×, not 11–13×; no `"pairs"` arm ran alongside to settle which holds.

**Three ways to speed `BCSR` up natively, all lost** (`scratch-mlx-pairs/bcsrplus/mv.py`, not committed; matvec
only, complex vectors, best of 15 ms, `2^21`, load average 2.5–6.4). Every variant's output is bit-identical to
the base call.

| fixture, width | base | diagonal outside | 12 / 18 row blocks | mesh, 4 / 8 / 16 devices | mesh, vector replicated, 4 / 8 |
| --- | --- | --- | --- | --- | --- |
| `type1`, 1 | **2.65** | 3.42 | 6.36 / 5.77 | 3.21 / 3.00 / 3.51 | 1.79 / 1.57 |
| `type1`, 2 | **4.76** | 5.06 | 9.02 / 8.73 | 6.65 / 8.19 / 13.81 | 3.97 / 5.53 |
| `type2`, 1 | **4.47** | 5.10 | 4.78 / 4.88 | 5.11 / 5.53 / 6.76 | 4.69 / 4.43 |
| `type2`, 2 | **8.34** | 8.89 | 8.72 / 8.62 | 10.97 / 12.56 / 17.89 | 8.74 / 10.17 |

- **The diagonal outside the matrix** (`A @ v + d0 * v`) costs 6–29% of the matvec for 20 B/state: `type1`'s
  operator would fall from 56.5 to 36.5 B/state, about a tenth of its solve's memory, and `type2`'s by 9%.
- **Row blocks** (contiguous ranges balanced by entries, one `BCSR` each, concatenated): XLA's CPU runtime runs
  the separate CSR calls in turn, so only the concatenation is added.
- **Rows over virtual devices** (`shard_map`, one all-gather of the vector per matvec): the gather costs more
  than the split saves, more so with more devices. With the vector replicated beforehand (the last column,
  work only) `type1` reaches 1.5–1.7× at width 1 and `type2` nothing. The `cpu` arm's thread pool gets 1.6–1.9×
  on the same matrices (the first table), so native JAX does not recover it.

**`BCSR`'s build, profiled and rebuilt** (`scratch-mlx-pairs/bcsrbuild/prof.py` and `direct.py`, not
committed; median of 3 at `2^21` and of 2 at `2^24`, load average 2–6.5). The current build runs the library's
`_sparse_operator` and then `mlx_fixed.row_layout`. A direct one computes each factor once, drops zeros on the
host, and places entries group by group with a running counter per row, sort-free because a state is in at
most one pair per X group: the library's old `_sort_by_target`. A third arm replaces that placement with a
stable device sort of every directed entry by row. All three store the same entries in every row; the matvecs
differ by up to 2.1e-14 on values of order 30, from the summation order within a row.

| build | `type1` `2^21` | `type2` `2^21` | `type1` `2^24` | `type2` `2^24` |
| --- | --- | --- | --- | --- |
| current | 0.619 s | 1.770 s | 5.460 s | 19.47 s |
| direct, group by group | 0.579 s (1.07×) | 1.081 s (1.64×) | 5.036 s (1.08×) | 11.12 s (1.75×) |
| direct, device sort by row | 0.642 s (0.96×) | 1.525 s (1.16×) | 5.793 s (0.94×) | 16.05 s (1.21×) |
| `pairs`' own build, for reference | 0.54 s | 1.20 s | 4.7 s | 10.9–11.8 s |

- **The current build's extra over `pairs`' is the column sort**: `np.argsort` of `j`, 0.43 s of `type2`'s 0.61 s
  extra at `2^21` and 4.5 s at `2^24`. A packed `uint64` key `(j, index)` sorts it at 0.54–0.61× the time; the
  direct build drops the sort.
- **Group-by-group placement beats the device sort here**, 3.2 s against 7.8 s on `type2` `2^24`, two directions
  at `2^21`–`2^24` on an M5 Max. `poc/sparse/pairs-sort.md` measured the opposite for `pairs`' one direction on
  an M1 and a GH200 host at `2^19`–`2^22`.
- **`type1` barely moves**: the shared state uniquification and pair search (2.8 s at `2^24`) and the
  diagonal, the identity group's 59 Z terms per state (1.1 s), are most of its build.
- **`_sparse_operator` at `2^24`** (`type1` / `type2`): diagonal 1.12 / 1.09 s, zero filter (a first factor
  pass) 0.44 / 0.98 s, flatten and device sort by `i` 0.27 / 3.30 s, the second factor pass 0.06 / 0.58 s,
  compaction 0.03 / 0.29 s. Computing the factors once would save `pairs` 3–9% of its build, about 0.2% end to
  end; its device sort is the larger target, unmeasured against a one-direction group-by-group placement.

With the direct build, `bcsr`'s `type2` `2^24` end to end would be about 4.06× `pairs`' and `type1`'s 1.27×,
against 3.66× and 1.25× (estimated: this build time with the earlier `2^24` table's solve and check).

**The library's own mesh path, on virtual CPU devices** (`--xla_force_host_platform_device_count`, a 1-D
`Explicit` mesh, `sqd(matvec="pairs")` end to end, median of 3, `scratch` script `vmesh/run.py`, not committed):

| fixture | 1 device | 6 devices | 12 devices |
| --- | --- | --- | --- |
| `type1` `2^17` | 0.32 s | 0.58 s (0.55×) | 0.77 s (0.42×) |
| `type2` `2^17` | 1.00 s | 0.77 s (1.30×) | 1.13 s (0.88×) |
| `type1` `2^21` | 5.44 s | 6.51 s (0.84×) | 9.45 s (0.58×) |
| `type2` `2^21` | 23.39 s | 12.60 s (1.86×) | 15.69 s (1.49×) |

Eigenvalues are identical at every device count. `type2`'s scatter work splits across the six performance
cores and beats the per-matvec all-gather and reduce-scatter; `type1`'s 0.4 pairs per state cannot. The load
average reached about 15 by the end of the `2^21` run, so its 12-device row may be contended. Even at 1.86× this
is about half of what the FFI arms give end to end on `type2` `2^21`.

## 22. The `lean` operator: factors recomputed from the state bits, below `pairs`' memory

**`lean` keeps the layout's speed without its memory** (`cpu_pairs.LeanOperator`, handler `CpuPairsLean`):

- **No factors are stored**: each entry holds its source and its X group (1 B for up to 256 groups). The factor
  is recomputed per matvec from the row's packed state, `Σ_k c_k (1 − 2·parity(state & z_k))` as
  `_entry_factors`; it needs only the row's own state, since `H[s, t]`'s factor is computed at row `s`.
- **The diagonal and the states are the solve's own arrays**, passed to the handler beside the vector, so the
  layout has no diagonal entry and copies neither.
- **It is built from `_group_pairs`' searched pairs**, without `_sparse_operator`. Since `6f1eccf` and
  `1fd77e5` the load lays the rows out in C++ and drops the exactly-zero factors itself, keeping the same
  entries as `_nonzero_pairs` (the same B/state at every size measured).

| fixture | operator B/state, `pairs` / `cpu` / `lean` | `lean` matvec ms, width 1 / 2 | `lean` solve vs `pairs` |
| --- | --- | --- | --- |
| `type1` `2^21` | 10.5 / 44.5 / **8.1** | 1.08 / 1.42 | 1.48× (2.37 s) |
| `type2` `2^21` | 120.0 / 217.1 / **51.3** | 3.83 / 5.49 | 4.28× (4.77 s) |
| `type1` `2^24` | 13.5 / 49.8 / **9.5** | 9.69 / 14.44 | 1.39× (30.16 s) |
| `type2` `2^24` | 144.0 / 251.7 / **59.9** | 36.25 / 56.50 | 4.61× (60.93 s, under load) |

Eigenvalues are within 7.1e-15 of `pairs`', the worst error 5–7 ulp. Iteration counts match, except `type2`
`2^24` at 196 against 195, and 93 / 87 against 98 / 88 at `2^14`: a row's entries are summed in a different
order from `cpu`'s. **Recomputing costs 1.25–1.4× `cpu`'s matvec**, mostly the per-entry Z-term loop.

## 23. `coded`: a byte per entry indexing the distinct factors, and what did not pay

**`coded` replaces each entry's group with the index of its factor among the operator's distinct values**
(`LeanOperator(codes=True)`): both fixtures have 4, so one byte indexes a 64-byte table and the matvec reads
neither states nor Z terms. Memory is `lean`'s; past 65,536 distinct factors it keeps the groups and recomputes,
so it is never worse than `lean`. Its output is bit-identical to `lean`'s, real and complex, widths 1–3.

**Matvec, `2^21`, best ms, width 1 / 2**, measured with the machine under load from other work (load average
about 12–15), so compare within a row:

| fixture | prefetch | `cpu` | `lean` | `coded` |
| --- | --- | --- | --- | --- |
| `type1` | 0 | 1.10 / 1.48 | 1.18 / 1.68 | **0.84 / 1.33** |
| `type1` | 16 | 0.88 / 1.55 | 1.15 / 1.43 | **0.69 / 1.12** |
| `type1` | 64 | 0.93 / 1.41 | 1.32 / 1.49 | **0.70 / 1.18** |
| `type2` | 0 | 3.44 / 4.97 | 4.19 / 6.55 | **2.34 / 4.03** |
| `type2` | 16 | 2.93 / 5.17 | 4.57 / 6.03 | **2.47 / 3.96** |
| `type2` | 64 | 2.95 / 4.73 | 4.15 / 5.13 | **2.34 / 3.44** |

- **`coded` is 1.3–1.9× `lean` and 1.0–1.5× `cpu`**, reading 5 B per entry against `cpu`'s 20.
- **`--cpu-prefetch`** (software prefetch of `x` that many entries ahead) gains about 17% on `type1` at either
  distance and is mixed on `type2`. Not settled under this load.
- **Solves under that load** swung up to 1.8× between runs, so none is quoted from them. Lighter-load runs
  (§21's `bcsr` tables, load average 3–8) give `coded` 1.77× / 5.30× `pairs`' solve at `2^21` and 1.53× / 6.28×
  at `2^24`, 1.57× / 4.11× and 1.43× / 5.17× end to end.
- **At `2^24`** its matvec is 5.50 / 9.84 ms on `type1` and 22.24 / 40.98 on `type2` (widths 1 / 2), below
  `cpu`'s 7.07 / 11.24 and 30.61 / 49.49 at 0.19× / 0.24× its operator memory (9.5 / 59.9 B/state). In its
  `type2` solve the matvec is 15.1 s and the solver's own work 30.4 s; on `type1`, 3.3 and 27.6 s.

**Builds.** Moving the layout and the zero filter into the C++ load cut `lean`'s `type2` `2^21` build from
1.44–1.56 s to 0.90 s under load, against `pairs`' 1.37 s; at `2^24` `coded`'s is 7.5 s against 11.4 s. Of that build, the library's pair search is about
0.56 s and the C++ load 0.11 s.

**Tried and dropped**, each measured in a fresh process, scripts in the uncommitted `scratch` directory:

- **A float64 copy of the diagonal** for the handler, halving its reads: bit-identical output, 2–8% on `type1`'s
  matvec and 0.6–1.1% on `type2`'s (interleaved, 25 rounds, 16–25 wins), about 1% of a solve, for +8 B/state.
- **Codes assigned during the load** instead of a second pass: the load was 0.029 → 0.020 s on `type1` and
  0.126 → 0.113 s on `type2` at `2^21`, within noise, for per-thread maps and a remap step.

## What it means

**With its matvec on this Apple GPU, an `sqd` solve's solve stage is 4.0–5.5× the library's CPU `"pairs"` on
`type2` from `2^21` to `2^24`, and 2.9–3.6× counting build and check (the top of each against one slow CPU run), at the same accuracy and through the same
checks** (§16; 3.0–3.7× and 2.5× at `2^21` before §14's row layout, §11 and §12). The kernel that got there is the
exponent-aligned integer one with its f64 conversions on the device (§10). It is float64-class (correctly
rounded on every fixture measured, §15), deterministic, and immune to compiler settings, and the solver around it is the library's own, unchanged.

Two earlier conclusions are superseded. §7 ranked the global-scale fixed-point kernel first, but a solve
with it does not converge (§8, §9). And the matvec speedups of §4–§7 do not carry over to whole solves by
themselves: host conversions first cost 73–90% of the solve (§9), and after they moved to the device the
solver's own vector work became the cap.

**Where it pays is set by the Hamiltonian, through the host traffic.** The matvec is most of `pairs`' solve on
both patterns: 56% on `type1` at `2^24`, where the GPU kernel does it 3.7× faster (§17). On `type2`, with 4.7
entries per state, that saving dwarfs the per-call copies and the GPU wins. On `type1`, with 0.4, the copies
and callback round trips eat it, and the hybrid's solve stage is 0.97–1.09× `pairs`' (§16). A `jax.ffi` call removes that traffic: 1.56× in the
solve and 1.38× end to end at `2^24`, near the 1.69× ceiling, after which the solver's CPU vector work is what
remains (§19).

**The GPU is not needed for that.** The same row layout as a native CPU `jax.ffi` call solves 1.4–1.6× `pairs`
on `type1` and 5.2–6.2× on `type2` (§20), matching the Metal handler. Recomputing each factor from the state
bits (`lean`), or indexing a table of the few distinct factors (`coded`), brings the operator below `pairs`'
own memory, 0.70–0.77× on `type1` and 0.42–0.43× on `type2`, at 1.4–1.8× and 4.3–6.3× its solve (§22, §23; `coded` 1.43× / 5.17× end to end at `2^24`).
Native JAX gets part of the way: `BCSR`, the same kernel single-threaded, solves 1.32–1.33× / 4.31–4.96× `pairs`
(1.21–1.25× / 3.17–3.66× end to end, `2^21`–`2^24`) at 1.7–2.1× its operator memory, 16–32% more for the
whole solve at `2^21`, and 11–13× the library's `"tables"` at under a quarter of its memory; six
virtual CPU devices give `"pairs"` 1.86× on `type2` and lose on `type1` (§21). f32 would be faster still, but it gives a 1e-7 matvec, which the repo has
closed for the solver (CLAUDE.md, "Reduced precision in `ground_locg`").

## Open

1. **The hybrid's host traffic on `type1`**: 14.1 of 39.6 s at `2^24` (§17). A `jax.ffi` call giving the
   kernel XLA's own buffers would remove it. Those buffers are page-aligned and Metal wraps them in place (§18),
   and a cache of wrapped buffers removes the mapping cost
   on a hit (§18), safe in the one remap tested. With LRU eviction every call hits, leaving the kernel plus
   0.2–0.9 ms against `pure_callback`'s 7.6–15.1 ms at `2^24`. On it the `type1` solve reaches 1.56× (§19).
   Keyed by address and size, every call but the first three hits (§19). What remains at `type1` `2^24` is the
   solver's CPU work, 22.6 of 28.1 s.
2. **`rest`, now the largest stage** (§11). §15 measured the vector operations: float64 emulated on the GPU
   is 2.95–3.79× JAX's CPU at `2^24` and 1.3–1.8× at `2^22`, which bounds a port at about 2.7× `pairs` on
   `type1` `2^24`. Building one is the second solver implementation CLAUDE.md warns against, and pays
   only from about `2^24`. Moving the solver's vectors to the GPU needs f64-class vector
   arithmetic there (dot products and updates), which is the reduction-only use of df64 that §3's sources
   recommend, or an integer form. That is the second solver implementation CLAUDE.md warns against, so it
   needs a measurement of how much of `rest` is vector work and how much is callback dispatch first. It
   would also keep the GPU from clocking down between launches (§12).
3. **Sizes past `2^23`**, toward spinchain's 20M, and why the kernel grows faster than `N` from `2^22` to `2^23`
   (§13).
4. **Launches run 1.5–3.0× slower inside a solve than back to back**, because the GPU clocks down during the
   CPU's ~10 ms between them (§12). Worth at most 4.27× solve-stage at `type2` `2^21`, against 3.69×. The row
   kernel's threadgroup is also a fixed 256 and untuned.
5. **The host build of the row layout** is 2.2–2.6× faster on `type2` (§14), awaiting a GPU run. What is
   left is mostly the sort of `j`, which MLX's GPU `argsort` could take; that is untested.
6. **`body()`'s single-column matvec** is padded to two columns in `fixed`/`aligned`, wasting a quarter
   of the kernel's work (§8). `device` runs it at width 1.
7. The scatter, ELL and degree-ordered arms were not rerun under the new loop.
8. **The CPU arms' solves on a quiet machine** (§23): `pairs` / `lean` / `coded` / `bcsr` interleaved at `2^21`
   and `2^24`, with more than 2 repeats. §21's and §23's runs had load averages of 3–15.
9. **The CPU handler's knobs**: thread count (6 performance cores against all 18), rows per block (fixed 4096)
   and a default prefetch distance (§23), each a sweep on a quiet machine.
10. **The build at `2^24`**: split into the pair search, the diagonal and the load before writing a C++ search.
    At `2^21` the search is about 60% of `lean`'s build (§23).
    `bcsr`'s is split (§21): with its direct build, the search and the diagonal are most of what is left. Whether
    group-by-group placement also beats `pairs`' device sort by `i` (3.3 s of `type2` `2^24`) is unmeasured.
11. **`BCSR` through cuSPARSE on a GPU** (§21), unmeasured, and the virtual-mesh switch point across more
    Hamiltonians than these two.

## The script

`poc/sparse/mlx_pairs.py`, checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 60 | qubits of the `xxz` fixture |
| `--patterns` | `type1 type2` | field patterns, as `poc/eigenpair_check_scale.patterns` |
| `--delta` | 0.5 | XXZ anisotropy |
| `--log2-sizes` | `17 21` | subspace sizes, Hamming shells around both Néel states |
| `--arms` | all sixteen | any of `jax64 jax32 mlx mlxs mlxr jell64 jell32 mlxell mlxk mlxkd mlxk64 mlxkd64 mlxkfx mlxkal mlxkdev mlxkdev1` |
| `--rounds` | 25 | interleaved timed rounds per arm |
| `--warmup` | 3 | untimed calls per arm before any timing |
| `--inner` | 5 | back-to-back calls per timed sample, after one untimed call per arm per round |
| `--gap-ms` | 0 | untimed sleep before each timed call; 0 times the `--inner` calls back to back |
| `--mlx-device` | `gpu` | `gpu` or `cpu`, MLX's device for its arms |
| `--oracle-log2` | 15 | largest size at which `jax64` is checked against `hproj` |

MLX is loaded through `importlib`, so `ty` is clean without it. Without MLX, or without a Metal device,
the MLX arms are skipped with a warning and the JAX arms still run. The ELL build only runs when an ELL
arm is selected.

`poc/sparse/mlx_solve.py` (§8), checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits`, `--patterns`, `--delta`, `--log2-sizes` | 60, `type1 type2`, 0.5, `17 21` | the fixture, as above |
| `--arms` | `pairs fixed aligned device reuse ffi cpu lean coded bcsr` | the library's `"pairs"`; the solver with the global-scale, exponent-aligned, or device-converting kernel, the last with and without buffer reuse, or as a `jax.ffi` call (§19); the row layout as a native CPU `jax.ffi` call (§20); its factors recomputed (§22) or coded (§23); or the row layout as a native JAX `BCSR` matrix (§21) |
| `--cpu-threads` | 0 | the CPU arms' threads; 0 uses every hardware thread |
| `--cpu-prefetch` | 0 | `lean` / `coded`: prefetch `x` this many entries ahead; 0 off (§23) |
| `--repeats` | 3 | timed solves per arm, alternating, after one untimed warm-up solve each |
| `--oracle-log2` | 14 | largest size checked against `hproj` + `eigsh` |

`poc/sparse/mlx_vecops.py` (§15), checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--log2-sizes` | `20 22 24` | vector lengths |
| `--ops` | `axpy axpyx dot` | `y + a·x` as the matvec rounds, the same exact in 128 bits, and `⟨x|y⟩` |
| `--arms` | `jax64 mlx32 mlxf64` | JAX float64 on the CPU, MLX complex64 on the GPU, emulated float64 on the GPU |
| `--dot-threads` | 32768 | first-pass threads of the dot: a multiple of 256, with `N / it · 256 ≤ 2^18` |
| `--rounds`, `--warmup`, `--inner` | 25, 3, 5 | as `mlx_pairs.py` |

`poc/sparse/metal_ffi.py` (§18), checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--log2-sizes` | `20 22 24` | values per column; one extra run at the first size plus one, which is not whole pages |
| `--widths` | `1 2` | columns per call |
| `--rounds`, `--warmup`, `--inner` | 25, 3, 5 | as `mlx_pairs.py` |

`cpu_pairs.py` (§20, §22, §23) builds `cpu_ffi/cpu_pairs.cc` the same way, through `ffi_build.py`, which
`metal_build.py` also uses; the cache key also holds jaxlib's version. `metal_build.py` builds the library both scripts load into the temp directory, keyed by a hash of
`metal_ffi/metal_ffi.mm` and jaxlib's FFI headers' path, so editing the source rebuilds it. `mlx_solve.py`'s
`ffi` arm needs no mlx; without it the check skips `DeviceMatvec`.

The three MLX scripts load the kernels from `poc/sparse/mlx_fixed.py`. A solve that fails `_checked_eigval` is
reported as `FAILED` with the error's first sentence, and the remaining arms still run.
