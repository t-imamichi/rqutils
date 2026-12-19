"""Float64-class vector operations on an Apple GPU through MLX, timed against JAX's float64 on the CPU.

The question is whether ``ground_locg``'s own vector work, the ``rest`` that caps ``mlx_solve.py``'s hybrid
solve (``poc/sparse/mlx-pairs.md`` §11–§13), would run faster on the GPU. MLX has no float64 there, and the
solver cannot use float32 or double-float (CLAUDE.md, "Reduced precision in ``ground_locg``"), so
float64 is emulated in integers, as in ``mlx_fixed.DeviceMatvec``. Two operations, on complex128
vectors resident on the device as raw f64 words:

* ``axpy`` -- ``y + a * x``, as the matvec kernel sums a row (``mlx_fixed.DEVICE_HEADER``): each product's
  limbs rounded where they are shifted to the largest, which is float64-class (about 1.5 eps of the largest
  term), not correctly rounded, once a coefficient has a long mantissa (``mlx-pairs.md`` §15);
* ``axpyx`` -- the same, each product exact in 128 bits and shifted whole: correctly rounded;
* ``dot`` -- ``<x|y>`` (``x`` conjugated): each thread adds its strided share of the products, each exact in
  128 bits, at a running maximum exponent; a second pass adds 256 partials per thread, and the host sums the
  rest exactly (``math.fsum``) and rounds once.

Arms (``--arms``): ``jax64`` (``a * x + y`` and ``jnp.vdot``, jitted, on the CPU), ``mlx32`` (the same in MLX's
native complex64 on the GPU: the bandwidth ceiling, at float32 accuracy) and ``mlxf64`` (the emulated kernels).
Arms are interleaved in a shuffled order per round, each sample ``--inner`` back-to-back calls after an
untimed one, as ``mlx_pairs.py``. Each reports min/median ns/element and its error against numpy's
complex128: ``max|out - ref| / max|ref|`` for ``axpy`` and ``axpyx``, ``|out - ref| / sum|x_k y_k|`` (float64's dot error
bound's scale) for ``dot``.

MLX is not a dependency and needs a Metal device. Without one the MLX arms are skipped with a warning.

Run: uv run --with mlx python poc/sparse/mlx_vecops.py [--log2-sizes 20 22 24] [--ops axpy axpyx dot]
     [--arms jax64 mlx32 mlxf64] [--dot-threads 32768] [--rounds 25] [--warmup 3] [--inner 5]
"""

import argparse
import importlib
import math
import platform
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

try:
    mx = importlib.import_module("mlx.core")  # dynamic, so ty is clean without mlx installed
except ImportError:
    HAS_MLX = False
else:
    HAS_MLX = True
    import mlx_fixed

ARMS = ["jax64", "mlx32", "mlxf64"]
OPS = ["axpy", "axpyx", "dot"]
parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[20, 22, 24])
parser.add_argument("--ops", nargs="+", default=OPS, choices=OPS)
parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
parser.add_argument(
    "--dot-threads", type=int, default=1 << 15, help="threads of the f64 dot; each sums N / this"
)
parser.add_argument("--rounds", type=int, default=25, help="interleaved timed rounds per arm")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument(
    "--inner",
    type=int,
    default=5,
    help="back-to-back calls per timed sample, after one untimed call",
)
options = parser.parse_args()

AXPY_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    long arh, arl, aih, ail, xrh, xrl, xih, xil, yrh, yrl, yih, yil;
    int ear, eai, exr, exi, eyr, eyi;
    unpack(a[0], a[1], arh, arl, ear);
    unpack(a[2], a[3], aih, ail, eai);
    uint w = 4u * t;
    unpack(x[w], x[w + 1], xrh, xrl, exr);
    unpack(x[w + 2], x[w + 3], xih, xil, exi);
    unpack(y[w], y[w + 1], yrh, yrl, eyr);
    unpack(y[w + 2], y[w + 3], yih, yil, eyi);
    const long oh = 1L << 26, ol = 0;  // 1.0 as limbs: 2^52 * 2^-52
    const int eo = -52;
    int er = max(max(ear + exr, eai + exi), eyr + eo);
    int ei = max(max(ear + exi, eai + exr), eyi + eo);
    long re[3] = {}, im[3] = {};  // re = ar xr - ai xi + yr, im = ar xi + ai xr + yi
    add_product(re, arh, arl, xrh, xrl, er - ear - exr, 1);
    add_product(re, aih, ail, xih, xil, er - eai - exi, -1);
    add_product(re, yrh, yrl, oh, ol, er - eyr - eo, 1);
    add_product(im, arh, arl, xih, xil, ei - ear - exi, 1);
    add_product(im, aih, ail, xrh, xrl, ei - eai - exr, 1);
    add_product(im, yih, yil, oh, ol, ei - eyi - eo, 1);
    uint2 r = assemble(re[0], re[1], re[2], er);
    uint2 i = assemble(im[0], im[1], im[2], ei);
    out[w] = r.x;
    out[w + 1] = r.y;
    out[w + 2] = i.x;
    out[w + 3] = i.y;
"""

DOT_HEADER = """
// (fh 2^26 + fl)(vh 2^26 + vl) exactly, as a signed 128-bit (h, l), as assemble() forms it.
inline void product128(long fh, long fl, long vh, long vl, thread long& h, thread ulong& l) {
    long p0 = fh * vh, p1 = fh * vl + fl * vh, p2 = fl * vl;
    l = (ulong)p2;
    h = p2 >> 63;
    ulong x = (ulong)p1 << 26;
    ulong s = l + x;
    h += (p1 >> 38) + (s < l ? 1 : 0);
    l = s;
    x = (ulong)p0 << 52;
    s = l + x;
    h += (p0 >> 12) + (s < l ? 1 : 0);
    l = s;
}
// (h, l) times 2^-sh, rounded to nearest (ties up), for sh >= 0.
inline void shift128(thread long& h, thread ulong& l, int sh) {
    if (sh <= 0) return;
    if (sh >= 127) {
        h = 0;
        l = 0;
        return;
    }
    ulong r = sh - 1 < 64 ? 1ul << (sh - 1) : 0ul;
    long rh = sh - 1 >= 64 ? 1L << (sh - 65) : 0L;
    ulong s = l + r;
    h += rh + (s < l ? 1 : 0);
    l = s;
    if (sh < 64) {
        l = (l >> sh) | ((ulong)h << (64 - sh));
        h >>= sh;
    } else {
        l = (ulong)(h >> (sh - 64));
        h >>= 63;
    }
}
inline void add128(thread long& ah, thread ulong& al, long h, ulong l, long sign) {
    if (sign < 0) {
        l = ~l + 1;
        h = ~h + (l == 0 ? 1 : 0);
    }
    ulong s = al + l;
    ah += h + (s < al ? 1 : 0);
    al = s;
}
// (h, l) times 2^emax to the nearest f64, through assemble()'s limbs: exact while |(h, l)| < 2^115.
inline uint2 assemble128(long h, ulong l, int emax) {
    long a0 = (long)(((ulong)h << 12) | (l >> 52));
    return assemble(a0, (long)((l >> 26) & 0x3fffffful), (long)(l & 0x3fffffful), emax);
}
inline void add_term(thread long& ah, thread ulong& al, long fh, long fl, long vh, long vl, int sh, long sign) {
    long h;
    ulong l;
    product128(fh, fl, vh, vl, h, l);
    shift128(h, l, sh);
    add128(ah, al, h, l, sign);
}
"""

DOT_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T) return;
    int emax = -1000000;
    long rh = 0, ih = 0;  // conj(x) y as 128-bit integers times 2^emax
    ulong rl = 0, il = 0;
    for (uint k = t; k < N; k += T) {
        uint w = 4u * k;
        long xrh, xrl, xih, xil, yrh, yrl, yih, yil;
        int exr, exi, eyr, eyi;
        unpack(x[w], x[w + 1], xrh, xrl, exr);
        unpack(x[w + 2], x[w + 3], xih, xil, exi);
        unpack(y[w], y[w + 1], yrh, yrl, eyr);
        unpack(y[w + 2], y[w + 3], yih, yil, eyi);
        int e = max(max(exr + eyr, exi + eyi), max(exr + eyi, exi + eyr));
        if (e > emax) {
            shift128(rh, rl, e - emax);
            shift128(ih, il, e - emax);
            emax = e;
        }
        add_term(rh, rl, xrh, xrl, yrh, yrl, emax - exr - eyr, 1);
        add_term(rh, rl, xih, xil, yih, yil, emax - exi - eyi, 1);
        add_term(ih, il, xrh, xrl, yih, yil, emax - exr - eyi, 1);
        add_term(ih, il, xih, xil, yrh, yrl, emax - exi - eyr, -1);
    }
    ex[t] = emax;
    acc[4 * t] = rh;
    acc[4 * t + 1] = (long)rl;
    acc[4 * t + 2] = ih;
    acc[4 * t + 3] = (long)il;
"""

AXPYX_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= N) return;
    long arh, arl, aih, ail, xrh, xrl, xih, xil, yrh, yrl, yih, yil;
    int ear, eai, exr, exi, eyr, eyi;
    unpack(a[0], a[1], arh, arl, ear);
    unpack(a[2], a[3], aih, ail, eai);
    uint w = 4u * t;
    unpack(x[w], x[w + 1], xrh, xrl, exr);
    unpack(x[w + 2], x[w + 3], xih, xil, exi);
    unpack(y[w], y[w + 1], yrh, yrl, eyr);
    unpack(y[w + 2], y[w + 3], yih, yil, eyi);
    const long oh = 1L << 26, ol = 0;
    const int eo = -52;
    int er = max(max(ear + exr, eai + exi), eyr + eo);
    int ei = max(max(ear + exi, eai + exr), eyi + eo);
    long rh = 0, ih = 0;  // each product exact in 128 bits, shifted whole: the sum rounds once
    ulong rl = 0, il = 0;
    add_term(rh, rl, arh, arl, xrh, xrl, er - ear - exr, 1);
    add_term(rh, rl, aih, ail, xih, xil, er - eai - exi, -1);
    add_term(rh, rl, yrh, yrl, oh, ol, er - eyr - eo, 1);
    add_term(ih, il, arh, arl, xih, xil, ei - ear - exi, 1);
    add_term(ih, il, aih, ail, xrh, xrl, ei - eai - exr, 1);
    add_term(ih, il, yih, yil, oh, ol, ei - eyi - eo, 1);
    uint2 r = assemble128(rh, rl, er);
    uint2 i = assemble128(ih, il, ei);
    out[w] = r.x;
    out[w + 1] = r.y;
    out[w + 2] = i.x;
    out[w + 3] = i.y;
"""

# Each thread of the second pass adds G of the first pass's partials, aligned to their largest exponent.
COMBINE_SOURCE = """
    uint t = thread_position_in_grid.x;
    if (t >= T / G) return;
    int top = -1000000;
    for (uint k = t * G; k < (t + 1) * G; ++k) top = max(top, ex_in[k]);
    long rh = 0, ih = 0;
    ulong rl = 0, il = 0;
    for (uint k = t * G; k < (t + 1) * G; ++k) {
        long h = acc_in[4 * k];
        ulong l = (ulong)acc_in[4 * k + 1];
        shift128(h, l, top - ex_in[k]);
        add128(rh, rl, h, l, 1);
        h = acc_in[4 * k + 2];
        l = (ulong)acc_in[4 * k + 3];
        shift128(h, l, top - ex_in[k]);
        add128(ih, il, h, l, 1);
    }
    ex[t] = top;
    acc[4 * t] = rh;
    acc[4 * t + 1] = (long)rl;
    acc[4 * t + 2] = ih;
    acc[4 * t + 3] = (long)il;
"""
GROUP = 256
_KERNELS = {}


def kernel(name):
    """The emulated-f64 kernel ``name``, made once per process."""
    if name not in _KERNELS:
        inputs, outputs, source = {
            "vec_axpy_f64": (["a", "x", "y"], ["out"], AXPY_SOURCE),
            "vec_axpyx_f64": (["a", "x", "y"], ["out"], AXPYX_SOURCE),
            "vec_dot_f64": (["x", "y"], ["ex", "acc"], DOT_SOURCE),
            "vec_dot_combine": (["ex_in", "acc_in"], ["ex", "acc"], COMBINE_SOURCE),
        }[name]
        _KERNELS[name] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=mlx_fixed.DEVICE_HEADER + DOT_HEADER,
        )
    return _KERNELS[name]


def words(z):
    """Complex128 values as the kernels' ``uint32`` words, on the device."""
    return mx.array(np.ascontiguousarray(z, np.complex128).view(np.uint32).ravel())


def combine(ex, acc):
    """The second pass's 128-bit partials, summed exactly by ``math.fsum`` and rounded once to complex128.

    Each partial ``h * 2^64 + l`` splits into three chunks of at most 44 bits, so every float is exact.
    """
    ex = np.asarray(ex).astype(np.int64)
    acc = np.asarray(acc).reshape(-1, 2, 2)
    h, l = acc[..., 0], acc[..., 1].view(np.uint64)
    chunks = (
        (h >> 22, 86),
        (((h & ((1 << 22) - 1)) << 20) | (l >> np.uint64(44)).astype(np.int64), 44),
        ((l & np.uint64((1 << 44) - 1)).astype(np.int64), 0),
    )
    parts = [
        math.fsum(
            math.ldexp(float(v), int(e) + shift)
            for c, shift in chunks
            for v, e in zip(c[:, k], ex, strict=True)
        )
        for k in range(2)
    ]
    return complex(*parts)


def mlxf64_arm(op, a, x, y):
    """``(run, wrap)``: the thunk of the emulated kernel, and its output as complex128."""
    n = len(x)
    xb, yb = words(x), words(y)
    if op in ("axpy", "axpyx"):
        ab = words(np.array([a]))
        fn = kernel(f"vec_{op}_f64")

        def run():
            out = fn(
                inputs=[ab, xb, yb],
                template=[("N", n)],
                grid=(n, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(4 * n,)],
                output_dtypes=[mx.uint32],
            )[0]
            mx.eval(out)
            return out

        return run, lambda out: mlx_fixed.host_view(out, n)
    threads = min(options.dot_threads, n)
    if (
        threads % GROUP or (n // threads) * GROUP > 1 << 18
    ):  # 2^107-sized terms: more would overflow 128 bits
        raise ValueError(
            f"--dot-threads {threads}: a multiple of {GROUP}, with N / it * {GROUP} <= 2^18"
        )
    dot, comb = kernel("vec_dot_f64"), kernel("vec_dot_combine")

    def run():
        ex, acc = dot(
            inputs=[xb, yb],
            template=[("N", n), ("T", threads)],
            grid=(threads, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(threads,), (4 * threads,)],
            output_dtypes=[mx.int32, mx.int64],
        )
        ex, acc = comb(
            inputs=[ex, acc],
            template=[("T", threads), ("G", GROUP)],
            grid=(threads // GROUP, 1, 1),
            threadgroup=(min(256, threads // GROUP), 1, 1),
            output_shapes=[(threads // GROUP,), (4 * threads // GROUP,)],
            output_dtypes=[mx.int32, mx.int64],
        )
        mx.eval(ex, acc)
        return combine(ex, acc)  # the host's share is part of the operation

    return run, lambda out: out


def mlx32_arm(op, a, x, y):
    c64 = lambda z: mx.array(np.ascontiguousarray(z, np.complex64))
    xs, ys = c64(x), c64(y)
    if op != "dot":
        av = mx.array(np.complex64(a))
        fn = mx.compile(lambda a, x, y: a * x + y)
        args = (av, xs, ys)
    else:
        fn = mx.compile(lambda x, y: mx.sum(mx.conj(x) * y))
        args = (xs, ys)

    def run():
        out = fn(*args)
        mx.eval(out)
        return out

    return run, lambda out: np.asarray(out).astype(np.complex128)


@jax.jit
def jax_axpy(a, x, y):
    return a * x + y


def jax64_arm(op, a, x, y):
    xs, ys = jnp.asarray(x), jnp.asarray(y)
    if op != "dot":
        av = jnp.asarray(a)
        return (lambda: jax.block_until_ready(jax_axpy(av, xs, ys))), np.asarray
    vdot = jax.jit(jnp.vdot)
    return (lambda: jax.block_until_ready(vdot(xs, ys))), lambda out: complex(out)


def error(op, out, ref, x, y):
    if op != "dot":
        return float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))
    return float(abs(out - ref) / np.sum(np.abs(x) * np.abs(y)))


def measure(log2):
    n = 1 << log2
    rng = np.random.default_rng(1)
    x, y = (rng.standard_normal(n) + 1j * rng.standard_normal(n) for _ in range(2))
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)  # unit vectors, as the solver carries
    a = complex(rng.standard_normal(), rng.standard_normal())
    print(f"\nN=2^{log2} ({n})", flush=True)
    for op in options.ops:
        ref = np.vdot(x, y) if op == "dot" else a * x + y
        thunks = {}
        for arm in options.arms:
            if arm != "jax64" and not HAS_MLX:
                continue
            try:
                build = {"jax64": jax64_arm, "mlx32": mlx32_arm, "mlxf64": mlxf64_arm}[arm]
                thunks[arm] = build(op, a, x, y)
                thunks[arm][0]()  # a compile failure drops the arm, not the run
            except (RuntimeError, ValueError, TypeError) as exc:  # MSL compiles only on a device
                thunks.pop(arm, None)
                print(f"  {op:4s} {arm:6s} FAILED: {type(exc).__name__}: {exc}", flush=True)
        for run, _ in thunks.values():
            for _ in range(options.warmup):
                run()
        times, order = {arm: [] for arm in thunks}, np.random.default_rng(2)
        for _ in range(options.rounds):
            for arm in order.permutation(list(thunks)):
                run = thunks[arm][0]
                run()
                t0 = time.perf_counter()
                for _ in range(options.inner):
                    run()
                times[arm].append((time.perf_counter() - t0) / options.inner)
        base = np.median(times["jax64"]) if "jax64" in times else None
        for arm, (run, wrap) in thunks.items():
            err = error(op, wrap(run()), ref, x, y)
            t = np.asarray(times[arm])
            vs = (
                ""
                if base is None or arm == "jax64"
                else f"  vs jax64 {base / np.median(t):5.2f}x"
                f" (paired {int(np.sum(t < np.asarray(times['jax64'])))}/{len(t)})"
            )
            print(
                f"  {op:4s} {arm:6s} min={1e9 * t.min() / n:6.3f}  median={1e9 * np.median(t) / n:6.3f}"
                f" ns/element  ({1e3 * np.median(t):8.3f} ms){vs}  err={err:.2e}",
                flush=True,
            )


print(
    f"{platform.machine()} {platform.processor() or ''}, jax {jax.__version__}"
    f" ({jax.default_backend()}, {len(jax.devices())} device)"
    + ("" if not HAS_MLX else f", mlx {mx.__version__} on {mx.default_device()}"),
    flush=True,
)
if not HAS_MLX:
    print("mlx not importable: only jax64 runs", flush=True)
for log2 in options.log2_sizes:
    measure(log2)
