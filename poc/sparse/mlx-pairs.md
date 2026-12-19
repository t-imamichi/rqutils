# The `"pairs"` and `"ell"` matvecs in MLX against JAX on the CPU

`poc/sparse/mlx_pairs.py`, Apple M5 Max (18 CPU cores, 40 GPU cores, 64 GiB), jax 0.12.1 on the CPU, at
`90724fa` plus the ELL arms, 2026-12-19. **The MLX arms have not run on a GPU yet**: the session that wrote
the script could not open the Metal device (`MTLCopyAllDevices()` returned no devices with or without the
sandbox, and `import mlx.core` raises without one). So §1 is the JAX baseline alone, and §2 is the
arithmetic check that ran in place of a GPU.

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

## What it means

Nothing yet about MLX. The baseline sets the bar: on this CPU the best f64 kernel is 2.9–24 ns/state, and
the best f32 one 2.4–20 ns/state. An MLX arm needs to beat `jax64` by well over the 1.85× per-iteration
penalty the old port measured before a solver port is worth starting. The comparison that isolates the
GPU is against the faster of `jax32` and `jell32`, not against `jax64`.

## Open

1. **Run the MLX arms on the GPU** from a terminal that can see the Metal device:
   `uv run --with mlx python poc/sparse/mlx_pairs.py`. Check every f32 `err=` is around 1e-7 and every
   df64 one around 1e-14 before reading a time: a much larger f32 one means `.at[].add` dropped repeated
   indices or the kernel is wrong, and a df64 one near 1e-7 means fast math collapsed TwoSum.
2. **The df64 cost against f32 on the same kernel** is the question the df64 arms answer: about 20 f32
   operations per df64 multiply-add, against a kernel bound by memory latency, which may hide them.
   Against `jax64` it is the only like-for-like accuracy comparison here.
3. The kernel's threadgroup is a fixed 256 and its layout is not tuned; a sweep belongs after (1) shows
   it worth tuning.
4. Sizes past `2^21`, where the CPU's caches stop holding `vec`.

## The script

`poc/sparse/mlx_pairs.py`, checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 60 | qubits of the `xxz` fixture |
| `--patterns` | `type1 type2` | field patterns, as `poc/eigenpair_check_scale.patterns` |
| `--delta` | 0.5 | XXZ anisotropy |
| `--log2-sizes` | `17 21` | subspace sizes, Hamming shells around both Néel states |
| `--arms` | all twelve | any of `jax64 jax32 mlx mlxs mlxr jell64 jell32 mlxell mlxk mlxkd mlxk64 mlxkd64` |
| `--rounds` | 25 | interleaved timed rounds per arm |
| `--warmup` | 3 | untimed calls per arm before any timing |
| `--mlx-device` | `gpu` | `gpu` or `cpu`, MLX's device for its arms |
| `--oracle-log2` | 15 | largest size at which `jax64` is checked against `hproj` |

MLX is loaded through `importlib`, so `ty` is clean without it. Without MLX, or without a Metal device,
the MLX arms are skipped with a warning and the JAX arms still run. The ELL build only runs when an ELL
arm is selected.
