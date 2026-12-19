# The `"pairs"` matvec in MLX against JAX on the CPU

`poc/sparse/mlx_pairs.py`, Apple M5 Max (18 CPU cores, 40 GPU cores, 64 GiB), jax 0.12.1 on the CPU, at
`c03d4fc`, 2026-12-19. **The MLX arms have not run on a GPU yet**: the session that wrote the script could
not open the Metal device (`MTLCopyAllDevices()` returned no devices with or without the sandbox, and
`import mlx.core` raises without one), so §1 is the JAX baseline alone and §2 is the arithmetic check that
ran in place of a GPU.

## The question

Whether an MLX `"pairs"` matvec on the Apple GPU is fast enough to justify porting a solver. This is the
gate before any port: the deleted MLX port lost to JAX on the CPU by 1.85× per iteration even at f32
(`markdown/mlx-metal-kernels.md`), mostly from its per-iteration Python loop, and a faster matvec does
not remove that. The GPU has no float64, so the MLX arms are f32/complex64 only.

Every arm applies the entries the library's own build stores (`_sparse_operator`, padding dropped) to one
`(2, N)` batch, as `run_sqd`'s batched pair does:

| arm | what it runs |
| --- | --- |
| `jax64` | the shipped `_apply_pairs`, complex128, CPU: the baseline and the reference |
| `jax32` | the same at complex64, so a precision win is not credited to MLX |
| `mlx` | `out.at[i].add(...)` twice on complex64, through `mx.compile` |
| `mlxs` | `mlx` on split float32 real and imaginary parts, in case complex scatter is slow |
| `mlxr` | `mlxs` with real-factor entries apart, one real multiply each (`P2R` in `pairs.md`) |

The MLX arms use an `(N, 2)` layout so each scatter indexes the leading axis. That layout lost on the CPU
(`NOTES.md`, "sqd sparse kernels: a state-major `(N, 2)` gather layout loses on CPU"); on the GPU it is
untested. MLX arms are unchunked: one scatter over every entry.

## 1. The JAX baseline

Interleaved rounds, 25 per arm after 3 warm-up calls; ns/state of one `(2, N)` matvec, CPU multithreaded:

| pattern, N | entries / state | real factors | `jax64` median | `jax32` median | `jax32` vs `jax64` |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.26 | 77.7% | 2.81 ns (0.37 ms) | 2.47 ns (0.32 ms) | 1.13×, 25/25 paired |
| `type1` `2^21` | 0.41 | 81.9% | 3.17 ns (6.65 ms) | 2.37 ns (4.96 ms) | 1.34×, 25/25 paired |
| `type2` `2^17` | 3.56 | 96.8% | 16.93 ns (2.22 ms) | 15.92 ns (2.09 ms) | 1.06×, 25/25 paired |
| `type2` `2^21` | 4.73 | 96.9% | 23.61 ns (49.5 ms) | 20.51 ns (43.0 ms) | 1.15×, 25/25 paired |

`type1` `2^17` is from a separate run of the same script. `jax64` matches `hproj` to 3.8e-16 (`type1` `2^14`) and 5.6e-16 (`type2` `2^14`). `jax32` is off by 3.3e-7 to
4.6e-7, which is f32 rounding.

**f32 alone buys 1.06–1.34× on the CPU.** That is what the GPU must beat by more than the solver-loop
penalty. Halving the factor bytes moves little, because the cost is the random `vec[j]` gathers and
scatters, not the factor stream.

## 2. The MLX arithmetic, checked without a GPU

With a numpy stand-in for the five `mlx.core` calls the script makes (`array`, `conj`, `compile`, `eval`,
and `.at[...].add` as `np.add.at`), every MLX arm matches `jax64` to f32 rounding: 1.24e-7 on `type1`
`2^14`, 2.47e-7 to 2.72e-7 on `type2` `2^14`, the same as `jax32`. That checks the formulas (conjugation,
the real/imaginary split, the real-entry partition, the `(N, 2)` transpose). It does not check MLX's own
semantics: that `.at[i].add` accumulates duplicate indices (the stand-in's `np.add.at` does by
construction), or that complex64 scatter is supported on the GPU. The `err=` column of a real run checks
both. The stand-in's timings are numpy's and are not recorded.

## What it means

Nothing yet about MLX. The baseline sets the bar: on this CPU, f64 `"pairs"` is 2.8–23.6 ns/state, and
f32 on the same CPU is a further 1.06–1.34×. An MLX arm needs to beat `jax64` by well over the 1.85×
per-iteration penalty the old port measured before a solver port is worth starting, and the comparison
that isolates the GPU is against `jax32`, not `jax64`.

## Open

1. **Run the MLX arms on the GPU** from a terminal that can see the Metal device:
   `uv run --with mlx python poc/sparse/mlx_pairs.py`. Check every `err=` is around 1e-7 before reading a
   time: a much larger one means `.at[].add` dropped duplicates.
2. If MLX's scatter is the bottleneck, a pull-style kernel: both directions sorted by row, one thread
   per row through `mx.fast.metal_kernel`, with no atomics. That is also the only layout a df64 kernel
   could use.
3. Sizes past `2^21`, where the CPU's caches stop holding `vec`.

## The script

`poc/sparse/mlx_pairs.py`, checked against its argparse:

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 60 | qubits of the `xxz` fixture |
| `--patterns` | `type1 type2` | field patterns, as `poc/eigenpair_check_scale.patterns` |
| `--delta` | 0.5 | XXZ anisotropy |
| `--log2-sizes` | `17 21` | subspace sizes, Hamming shells around both Néel states |
| `--arms` | all five | any of `jax64 jax32 mlx mlxs mlxr` |
| `--rounds` | 25 | interleaved timed rounds per arm |
| `--warmup` | 3 | untimed calls per arm before any timing |
| `--mlx-device` | `gpu` | `gpu` or `cpu`, MLX's device for its arms |
| `--oracle-log2` | 15 | largest size at which `jax64` is checked against `hproj` |

MLX is loaded through `importlib`, so `ty` is clean without it. Without MLX, or without a Metal device,
the MLX arms are skipped with a warning and the JAX arms still run.
