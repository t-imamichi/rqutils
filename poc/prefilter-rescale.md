# Chebyshev prefilter: the per-step rescale, deferred

`poc/prefilter_rescale.py`, Apple M5 Max CPU (6 performance and 12 efficiency cores, 64 GiB), jax 0.12.1,
2026-12-23. The deferred form is in the library (`rqutils.ground_locg._chebyshev_prefilter`); the
script's `divided` arm is the overflow fix as first committed.

## 1. The two forms

The overflow fix (`NOTES.md`, "ground_locg._chebyshev_prefilter: the recurrence overflows without a
rescale") divides each step's pair by `||nxt||`:

- **`divided`:** `(current / scale, nxt / scale)`. These are two O(N) passes, and XLA cannot fuse them
  across `scan` iterations, so both are written to memory every step.
- **deferred (library):** the carry is `(previous, current, sp, sc)`, representing the pair
  `(sp · previous, sc · current)`. The next step computes
  `nxt = 2 · sc · (A·current − centre · current) / half − sp · previous` in one fused pass, then
  carries `(current, nxt, sc / ||nxt||, 1 / ||nxt||)`.

Both forms take one norm per step and keep three live O(N) vectors (the scales are scalars). Each
stored vector is one step's output, so nothing grows across steps, and degree 512 stays finite exactly
as in `divided`. The recurrence is linear, so the deferred form changes only the rounding.

Under 4 virtual devices with `P('x')` vectors, both compile to one single-operand all-reduce per step
and two per cycle (θ, the final `normalize`), with no all-gather, and the output keeps `P('x')`.
`TestChebyshevPrefilter.test_one_reduction_per_step_and_no_gather_on_a_mesh` pins it
(`test/sharded/prefilter_collectives.py`). It counts operands: XLA's combiner merged a second per-step
norm into the same all-reduce, so an op count passed it.

## 2. Measured, `"bcsr"` at `2^21`

n=60 `xxz` at `δ = 0.5`, Hamming-shell states, `cycles = 2`, 7 interleaved rounds per cell, both arms
warm, lowered texts asserted distinct. Load average 7.1 at the start and 13.3 at the end. "solve" is a
whole `ground_locg` from an explicitly filtered start.

| cell | `divided` min | library min | ratio min / median | library faster |
| --- | --- | --- | --- | --- |
| `type1` filter `(32, 2)` | 305.4 ms | 244.5 ms | 1.249× / 1.240× | 7/7 |
| `type1` filter `(128, 2)` | 1286.6 ms | 1043.2 ms | 1.233× / 1.236× | 7/7 |
| `type2` filter `(32, 2)` | 497.8 ms | 432.1 ms | 1.152× / 1.145× | 7/7 |
| `type2` filter `(128, 2)` | 1887.7 ms | 1686.7 ms | 1.119× / 1.136× | 7/7 |
| `type1` solve `(32, 2)` | 2286.5 ms | 2246.6 ms | 1.018× / 1.003× | 6/7 |
| `type1` solve `(128, 2)` | 1874.7 ms | 1645.7 ms | 1.139× / 1.156× | 7/7 |
| `type2` solve `(32, 2)` | 4499.2 ms | 4377.9 ms | 1.028× / 1.045× | 4/7 |
| `type2` solve `(128, 2)` | 3783.1 ms | 3562.0 ms | 1.062× / 1.054× | 7/7 |

**Accuracy.**

- The filtered vectors differ by `2.0e-15` at degree 32 and `2.8e-13` at degree 128 (`type1`). The
  filter amplifies rounding differences.
- The solved eigenvalues agree to `≤ 7.1e-15`.
- Iteration counts are equal, except `type2 (32, 2)`, which took 128 / 127.

An earlier run with a scratch copy of the script, while the deferred form was still a local function,
gave the same picture at load average 2.3–13: filter 1.25 / 1.26 / 1.15 / 1.15×, solve 1.03 / 1.14 /
1.02 / 1.08×.

## 3. What it means

- **The saving is vector passes, not matvecs.** It is about 0.9 ms per step at `2^21`. So it is largest
  where the matvec is cheapest: `type1` gains more than `type2` because `type2`'s `"bcsr"` matvec costs
  1.8× as much.
- **End to end it scales with the filter's share of the solve.** At the `(32, 2)` default it is 1–3%,
  within this load's noise (`type2` won 4/7). At `(128, 2)`, the degree the `"bcsr"` sweep favoured, it
  is 1.05–1.16×.
- **It should never lose.** It removes two passes per step and adds no reduction, collective or live
  vector. A costlier matvec shrinks the gain toward 1× but cannot turn it into a loss.

## 4. Open

- **GPU.** Unmeasured. The removed passes are bandwidth-bound there too, but XLA's GPU fusion of the
  `scan` body may differ.
- **The dense kernels.** Unmeasured. Their matvec is several times `"bcsr"`'s, so the expected gain is
  smaller.
- **Against no rescale at all.** No arm here measures the unscaled recurrence. So "the deferred form
  recovers the ~2% the overflow fix cost" is an inference, not a measurement.

## 5. The script

`poc/prefilter_rescale.py`; checked against its argparse:

- `--log2` (default 21) sets the subspace size `2^log2`.
- `--degrees` (default `32 128`) lists the filter degrees to run.
- `--cycles` (default 2) sets the filter cycles.
- `--patterns` (default `type1 type2`) lists the field patterns.
- `--rounds` (default 7) sets the interleaved rounds per cell.
- `--num-qubits` (default 60) sets the chain length.

A run at the defaults takes about 5 minutes on this machine, and it asserts that every solve
converged.
