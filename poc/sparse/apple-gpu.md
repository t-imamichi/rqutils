# `sqd`'s `"pairs"` matvec on an Apple GPU, with float64 emulated in integers

`poc/sparse/rows_solve.py --arms pairs metal`, its matvec in `poc/sparse/metal_pairs.py` and
`metal_ffi/metal_ffi.mm`; Apple M5 Max (6 performance and 12 efficiency CPU cores, 40 GPU cores, 64 GiB), jax
0.12.1, mlx 0.33.0, 2026-12-19–20. The sessions that wrote the scripts had no Metal device, so every GPU number
is the user's run, at the commit cited with it. Five scripts produced §1, §2, §3's first half and §5, and are
removed: `mlx_pairs.py` (matvec arms), `mlx_solve.py` (the `pure_callback` solves), `mlx_vecops.py` (vector
operations), `metal_ffi.py` (the buffer-wrapping prototype and its remap test) and `mlx_fixed.py` (their
kernels). They remain at `3cf39e8`, beside the dated record of every run (`poc/sparse/mlx-pairs.md`). The
`metal` arm is the `ffi` arm of `mlx_solve.py`, rebuilt on `rows.layout`. In that form it compiles and fails
cleanly without a device, but has not run on a GPU.

Fixture throughout: spinchain's open-XXZ `xxz` at n=60, `δ = 0.5`, Hamming-shell subspaces around both Néel
states. `type1` has 0.4–0.5 pairs per state and `type2` about 5; both have complex factors.

## 1. The kernel: one thread per row, float64 emulated in integers

**One Metal thread per row** gathers that row's entries: both directions of every pair, plus the diagonal. Each
output is written once, so no atomics are needed. In row order the kernel beat a degree-ordered one in every
cell, and every scatter form in MLX ops.

The GPU has no float64, and four kinds of arithmetic were measured. Matvec of one `(2, N)` batch, median ns/state, the
user's run at `70f39cf` (the global-scale fixed point at `d3e3fe2`), with the ratio against JAX's complex128
`"pairs"` on the CPU:

| arithmetic | `type1` `2^21` | `type2` `2^21` | error vs complex128 | serves the solver |
| --- | --- | --- | --- | --- |
| JAX `"pairs"`, CPU | 3.09 | 23.98 | reference | yes |
| float32 | 0.23, 13.2× | 0.50, 48.4× | 3.4e-7 to 4.8e-7 | no: closed for `ground_locg` |
| double-float (two float32 words) | 0.53, 5.9× | 1.65, 14.6× | 9.9e-15 to 2.1e-14 | not tried in a solve |
| fixed point, one scale per array | 0.50, 6.2× | 1.16, 20.5× | 4.8e-16 to 9.4e-16 | **no**: unconverged at 1000 iterations in 3 of 4 cells |
| **fixed point, an exponent per value** | 0.62, 5.0× | 2.46, 9.8× | 3.5e-16 to 7.9e-16 | **yes** |

- **The kernel that serves stores each value as a 53-bit mantissa in two `int32` limbs, plus an exponent.** Each
  row first finds its largest product exponent, then shifts every limb product to it with rounding and sums
  in `long`, exactly. No compiler setting can change the result, and it is bit-reproducible.
- **One scale per array fails** because it makes the error absolute, `2^-53·max|v|` in every component. Its
  error is no larger than f64's, but it is noise spread over all `N` components, which lands in the residual.
  f64 rounds each component relative to itself. That explanation fits both measurements; no experiment
  isolated it. **Judge a kernel here by the solve, not the matvec error.**
- **Double-float** survived the Metal compiler under `#pragma METAL fp math_mode(safe)` and `fp contract(off)`. It
  lost to the integer kernel on both speed and accuracy, so no solve used it.
- **Time GPU arms in a shuffled order, each re-warmed.** In a fixed order, the arm after a CPU arm ran 2.4–4.4×
  slower, paying the GPU's clock ramp. That made one run rank the arms wrongly.

## 2. Accuracy: float64-class, correctly rounded here only because the factors are short

Per element against the exact sum, at `2^10`:

| pattern, vector | JAX f64 `"pairs"` | integer kernel |
| --- | --- | --- |
| `type1`, random | 5.5 ulp, 82 of 2048 not correctly rounded | 0.5 ulp, 0 |
| `type2`, random | 134 ulp, 806 | 0.5 ulp, 0 |
| `type2`, ground state | 3.38 ulp, 605 | 0.5 ulp, 0 |

The XXZ factors have short mantissas, so the bits each limb shifts out are zero. With general coefficients the
kernel is float64-class instead: an `axpy` built the same way measured 0.97–1.48 eps of the largest term, against
numpy's 0.65–1.53. Forming each product exactly in 128 bits before the shift makes it correctly rounded. At
`2^24` that cost nothing on the GPU, as an `axpy`.

**A width-2 call aligned both columns to one exponent**, so a column much smaller than the other rounded at the
larger one's scale, up to `2^24` ulp at `type1` `2^24`. Each column now has its own exponent. `rows_solve.py`'s
check tests this directly, with columns `2^30` apart, against each column applied alone.

## 3. Getting the kernel into the solve: the host traffic, and `jax.ffi` on XLA's own buffers

**Through `jax.pure_callback`, host conversions took 73–90% of the solve**, at 0.08–0.38× `"pairs"` (`70f39cf`).
Moving the f64 conversion onto the device brought `type2` `2^21` to 3.0–3.4× (`b994af9`). `type1` stayed below `"pairs"`.

**What remained on `type1` was traffic, not arithmetic.** At `type1` `2^24` the solve was 39.6 s:

| part | seconds |
| --- | --- |
| GPU kernel | 6.4 |
| upload and download copies | 4.8 |
| `pure_callback` round trips | 6.6 |
| the solver's own work | 19.1 |
| unattributed | 2.7 |

The kernel was 3.7× the CPU matvec, but 14.1 s of host traffic around it ate the gain.

**A `jax.ffi` handler wraps XLA's buffers in place**, since on unified memory a CPU buffer is the GPU's memory too:

- **Alignment:** every buffer XLA passed was page-aligned (16 KiB), from `2^12` to `2^24` values. A buffer that
  does not start on a page is widened to the pages it lies in.
- **The cost is mapping, not wrapping:** `newBufferWithBytesNoCopy` is cheap. The cost that grows with size
  comes after submit, on each new buffer object's first use (0.4 ms at `2^20`, 3.8 ms at `2^24`, `4fab7e3`).
- **A cache of wrapped buffers removes it.** The cache is keyed by address and size, since XLA writes a `(N,)`
  and a `(2, N)` result to one address. It reuses an entry only while the same VM object and offset back it,
  and evicts the least recently used entry.
- **Hit rate:** every call hits except the first three of each solve (`b5337e1`). A hit costs the kernel plus
  0.2–0.9 ms, against `pure_callback`'s 7.6–15.1 ms at `2^24`.
- **A VM object id alone does not detect a remap:** the kernel recycles freed ids. A wrapped buffer keeps its
  object alive, so its id cannot be recycled while cached. The remap test, mapping fresh pages over cached
  memory, was served fresh output twice (`3e01a89`, `3eb1f13`). That is two runs of one test, not a proof.

## 4. Whole solves through the handler

The user's run at `5086f44`, medians of 3. Eigenvalues are 0 to 3.6e-15 from `"pairs"`', at `"pairs"`'
iteration counts, through `sqd`'s independent residual check:

| fixture | `"pairs"` solve | GPU solve | ratio | handler's GPU part + the rest | end to end |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^21` | 3.54 s | 3.20 s | 1.10× | 1.06 + 2.05 s | 1.05× |
| `type1` `2^24` | 43.36 s | 27.80 s | 1.56× | 5.99 + 21.56 s | 1.38× |
| `type2` `2^21` | 20.37 s | 4.41 s | 4.62× | 1.82 + 2.43 s | 3.18× |
| `type2` `2^24` | 283.12 s | 53.34 s | 5.31× | 26.34 + 26.35 s | 3.74× |

- **The solver's CPU work is now the cap.** At `type1` `2^24` the matvec's GPU time is 4.8 s of 28.1 s after the
  cache fix. The other 22.6 s is `ground_locg`'s vector work in JAX on the CPU.
- **Launches run 1.4–2.5× slower inside a solve than back to back**, because the GPU clocks down during the
  CPU's ~10 ms between them. An untimed 10 ms sleep before each benchmark call reproduced it. Back-to-back speed
  would take `type2` `2^21`'s solve from 3.69× to 4.27× (`b1e2696`, through `pure_callback`).
- **The build** (the layout and its copy into Metal buffers) is most of the gap between solve and end to end.

## 5. Moving the solver's vector work to the GPU: the bound, not a port

`ground_locg`'s vector work would need float64 on the GPU too, emulated as in §1. Median ns per complex element,
`axpy` (`y + a·x`) and `dot` (`⟨x|y⟩`, with 128-bit exact products), against JAX's float64 on the CPU, after
`a756c19`:

| N | `axpy` | `dot` |
| --- | --- | --- |
| `2^20` | 0.81× | 0.66× |
| `2^22` | 1.36× | 1.80× |
| `2^24` | 2.95× | 3.79× |

Errors were at float64's level throughout. At `2^24` the integer work hides behind memory traffic: 300 GB/s on
`axpy`, against float32's 320. Below that size, a fixed cost per call dominates. A port running the vector work
3× faster would bound `type1` `2^24` at about 2.7× `"pairs"`, and the ratio halves by `2^22`. That port is the
second solver implementation CLAUDE.md forbids, so it is not built.

## What it means

**The GPU matvec works: float64-class, deterministic, through the library's own solver and checks.** As a
`jax.ffi` call it gives 1.56× / 5.31× `"pairs"`' solve at `2^24`. **It is not worth shipping.** The same row
layout as a native CPU `jax.ffi` call matches it with no GPU, at 1.59× / 6.23× (`poc/sparse/cpu-kernels.md` §1).
What remains in both is the solver's CPU vector work. The GPU path also needs Metal buffer plumbing, a page cache
whose safety rests on Metal's behaviour, and integer emulation of float64. float32 would be faster still, but
it is closed for the solver (CLAUDE.md, "Reduced precision in `ground_locg`").

## Open

1. **How much of the remaining solver time is vector work, and how much dispatch.** That decides whether
   anything but a forbidden solver port could use the GPU further (§5).
   - On the CPU, at `2^21`, it is bandwidth, not dispatch. `ground_locg`'s loop body writes 51 full-length
     vectors per iteration, at about 0.29 ms each, which is the `axpy` floor's rate.
   - This is in `NOTES.md`, "a stacked `(3, N)` basis does not cut the vector work". The GPU side is
     still open.
2. **The kernel grows faster than `N` from `2^22` to `2^23`**, 2.65× per width-2 launch, unexplained. Its
   threadgroup is a fixed 256 and untuned.
3. **The `metal` arm as rebuilt on `rows.layout`** has not run on a GPU. Each row's sum is order-independent,
   so its output should be bit-identical to the `ffi` arm's.

## The scripts

`poc/sparse/rows_solve.py --arms pairs metal` runs this write-up's solves; its flags are in
`poc/sparse/cpu-kernels.md`'s closing section. Without a Metal device the `metal` arm prints `skipped` with the
handler's message, and the other arms still run. `metal_pairs.py` builds `metal_ffi/metal_ffi.mm` with
`ffi_build.py` (Xcode's `clang++`, cached under the temp directory by a hash of the source, the flags and
jaxlib's version). It compiles the kernel's four pipelines (widths 1 and 2, real and complex) at first use.
