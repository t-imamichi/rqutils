"""A Metal kernel on XLA's own CPU buffers through ``jax.ffi``, against ``jax.pure_callback``'s round trip.

``poc/sparse/mlx-pairs.md`` §17 found that the hybrid solve's host traffic, ``encode`` / ``decode`` copies and
``pure_callback`` round trips, eats the GPU kernel's 3.7× on ``type1``. On unified memory an XLA CPU buffer
and a Metal shared buffer are the same physical memory, so an FFI handler can wrap XLA's input and output
with ``newBufferWithBytesNoCopy`` and run a kernel on them in place. This prototype checks that it works
before any matvec is rebuilt on it. Its kernel (``metal_ffi/metal_ffi.mm``) negates each float64 by flipping
its sign bit: exact, and checked bit for bit.

Arms, timed interleaved in a shuffled order per round, on complex128 ``(width, N)`` arrays inside ``jax.jit``:

* ``nocopy`` -- the FFI call wrapping XLA's buffers in place;
* ``cached`` -- ``nocopy`` keeping each wrapped buffer across calls, keyed by address and reused only while
  the same VM object (``mach_vm_region_recurse``'s ``object_id``) backs it, so a remapped address is rewrapped;
* ``copy`` -- the same call copying into fresh Metal buffers and back, as the MLX path does;
* ``probe`` -- the FFI call copying input to output on the CPU, no GPU: it reports the buffers' alignment
  wherever there is no Metal device, and times the FFI dispatch plus one copy;
* ``callback`` -- ``jax.pure_callback`` with an identity host function: the round trip alone, no GPU work;
* ``cpu`` -- ``-x`` in XLA on the CPU: one memory pass, the floor.

Three hazard checks follow, since a cache keyed by address would serve stale pages if XLA freed a buffer and
the address came back over other memory. ``remap_check`` watches VM object ids across remaps with nothing
holding the old memory. A churn test calls ``cached`` (``probe`` without a device) on fresh arrays of varying
sizes, freeing each, and checks every result bit for bit. ``remap_test`` maps fresh pages over memory the
cache has wrapped, inside the library, and reports whether the next call was served stale; it needs a device.

Each FFI call also reports its buffers' addresses (and modulo the page size), and the ``nocopy`` and ``copy``
arms split their time into wrapping the buffers, submit-to-complete, and the GPU's own time. A size that is
not a whole number of pages must fail on ``nocopy`` with a clear error and still run on ``copy``.

The library is built with the Xcode command-line tools' ``clang++`` into the temp directory, keyed by a hash
of the source and jaxlib's FFI headers' location. Without a Metal device every FFI arm reports the handler's
error, and the other arms still run.

Run: uv run python poc/sparse/metal_ffi.py [--log2-sizes 20 22 24] [--widths 1 2] [--rounds 25] [--inner 5]
"""

import argparse
import ctypes
import hashlib
import os
import subprocess
import tempfile
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[20, 22, 24])
parser.add_argument("--widths", type=int, nargs="+", default=[1, 2])
parser.add_argument("--rounds", type=int, default=25, help="interleaved timed rounds per arm")
parser.add_argument("--warmup", type=int, default=3)
parser.add_argument(
    "--inner",
    type=int,
    default=5,
    help="back-to-back calls per timed sample, after one untimed call",
)
options = parser.parse_args()

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metal_ffi", "metal_ffi.mm")


def build():
    """The handler library's path, compiled once per source revision."""
    include = jax.ffi.include_dir()
    with open(SOURCE, "rb") as f:
        key = hashlib.sha256(f.read() + include.encode()).hexdigest()[:16]
    lib = os.path.join(tempfile.gettempdir(), "rqutils-metal-ffi", f"libmetal_ffi-{key}.dylib")
    if not os.path.exists(lib):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        cmd = ["xcrun", "clang++", "-std=c++17", "-O2", "-fobjc-arc", "-shared", f"-I{include}"]
        cmd += ["-framework", "Metal", "-framework", "Foundation", "-o", lib, SOURCE]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"build failed:\n{result.stderr}")
    return lib


LIB = ctypes.cdll.LoadLibrary(build())
jax.ffi.register_ffi_target("metal_negate", jax.ffi.pycapsule(LIB.MetalNegate), platform="cpu")


def remap_check():
    """Whether memory mapped afresh over one address gets a new VM object id, with nothing holding the old."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    LIB.MetalFfiObject.restype = ctypes.c_uint64
    LIB.MetalFfiObject.argtypes = [ctypes.c_void_p]
    size, rw, anon, fixed = (
        4 * os.sysconf("SC_PAGE_SIZE"),
        0x3,
        0x1002,
        0x10,
    )  # PROT_READ|WRITE, MAP_ANON|PRIVATE
    seen = []
    addr = None
    for _ in range(3):
        addr = libc.mmap(addr, size, rw, anon | (fixed if addr else 0), -1, 0)
        ctypes.memset(addr, 1, size)  # touched, so the region has an object
        seen.append(LIB.MetalFfiObject(addr))
    libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    distinct = 0 not in seen and len(set(seen)) == len(seen)
    print(
        f"remap ids, nothing holding the old memory: {seen} at one address:"
        f" {'all distinct' if distinct else 'an id recurred, so an id alone cannot prove the same memory'}",
        flush=True,
    )


remap_check()


def metal_negate(x, nocopy):
    out = (jax.ShapeDtypeStruct(x.shape, x.dtype), jax.ShapeDtypeStruct((12,), jnp.float64))
    return jax.ffi.ffi_call("metal_negate", out)(x, nocopy=np.int64(nocopy))


ARMS = {
    "nocopy": jax.jit(lambda x: metal_negate(x, 1)),
    "cached": jax.jit(lambda x: metal_negate(x, 3)),
    "copy": jax.jit(lambda x: metal_negate(x, 0)),
    "probe": jax.jit(lambda x: metal_negate(x, 2)),
    "callback": jax.jit(
        lambda x: (jax.pure_callback(np.asarray, jax.ShapeDtypeStruct(x.shape, x.dtype), x), None)
    ),
    "cpu": jax.jit(lambda x: (-x, None)),
}


OUTCOMES = {
    1: "hit",
    0: "new",
    -1: "other object",
    -2: "other offset",
    -3: "other size",
    -4: "unknown",
}


def outcomes(codes):
    """wrap_cached's outcomes, counted: ``hit 120 / new 1 / other object 4``."""
    values, counts = np.unique(np.asarray(codes).astype(int), return_counts=True)
    return " / ".join(
        f"{OUTCOMES[int(v)]} {c}" for v, c in sorted(zip(values, counts, strict=True), reverse=True)
    )


def call(fn, x):
    y, info = fn(x)
    jax.block_until_ready(y)
    return y, None if info is None else np.asarray(info)


def check(arm, x, y):
    """Bit-identical to ``-x``, or the identity for ``callback`` and ``probe``."""
    want = np.asarray(x) if arm in ("callback", "probe") else -np.asarray(x)
    return np.array_equal(np.asarray(y).view(np.uint64), want.view(np.uint64))


def measure(width, log2, extra=0):
    n = (1 << log2) + extra
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((width, n)) + 1j * rng.standard_normal((width, n)))
    label = f"width {width}, N=2^{log2}" + (f"+{extra}" if extra else "")
    print(f"\n{label} ({16 * width * n / 2**20:.1f} MiB)", flush=True)
    live = {}
    for arm, fn in ARMS.items():
        try:
            y, info = call(fn, x)
        except jax.errors.JaxRuntimeError as exc:  # the handler's own error, e.g. no Metal device
            print(
                f"  {arm:8s} FAILED: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}",
                flush=True,
            )
            continue
        live[arm] = fn
        note = ""
        if info is not None:
            note = f"  in mod page {info[2]:.0f}, out mod page {info[3]:.0f}"
        print(f"  {arm:8s} {'bit-identical' if check(arm, x, y) else 'WRONG'}{note}", flush=True)
    if extra:
        return
    for fn in live.values():
        for _ in range(options.warmup):
            call(fn, x)
    times, infos = {arm: [] for arm in live}, {arm: [] for arm in live}
    order = np.random.default_rng(2)
    for _ in range(options.rounds):
        for arm in order.permutation(list(live)):
            call(live[arm], x)
            t0 = time.perf_counter()
            for _ in range(options.inner):
                _, info = call(live[arm], x)
                if info is not None:
                    infos[arm].append(info)
            times[arm].append((time.perf_counter() - t0) / options.inner)
    for arm, t in times.items():
        t = np.asarray(t)
        note = ""
        if infos[arm]:
            r = np.asarray(infos[arm])
            med = lambda k, r=r: 1e3 * np.median(r[:, k])
            split = (
                ""
                if arm == "probe"
                else f"wrap {med(4):.3f}, submit-to-complete {med(5):.3f}, GPU {med(1):.3f} ms; "
            )
            if arm == "cached":
                split += f"input {outcomes(r[:, 8])}, output {outcomes(r[:, 9])}; "
            note = (
                f"  ({split}{len(np.unique(r[:, 6]))} input / {len(np.unique(r[:, 7]))} output addresses"
                f" over {len(r)} calls)"
            )
        print(
            f"  {arm:8s} min={1e3 * t.min():8.3f}  median={1e3 * np.median(t):8.3f} ms{note}",
            flush=True,
        )


print(
    f"jax {jax.__version__} ({jax.default_backend()}), page size {os.sysconf('SC_PAGE_SIZE')}",
    flush=True,
)
for log2 in options.log2_sizes:
    for width in options.widths:
        measure(width, log2)
measure(1, options.log2_sizes[0], extra=1)  # not a whole number of pages: nocopy must refuse it


def churn(rounds=60):
    """Fresh arrays of varying size through ``cached``, each freed after: every result must be exact."""
    rng = np.random.default_rng(3)
    for arm in ("cached", "probe"):
        fn, stats, objects = ARMS[arm], {"calls": 0, "wrong": 0, "hits": 0}, {}
        try:
            for _ in range(rounds):
                n = int(rng.choice([1 << 18, 1 << 19, 1 << 20, 3 << 18]))
                x = jnp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
                y, info = call(fn, x)
                stats["calls"] += 1
                stats["wrong"] += not check(arm, x, y)
                stats["hits"] += int(info[8] == 1) + int(info[9] == 1)
                for addr, obj in ((info[6], info[10]), (info[7], info[11])):
                    objects.setdefault(addr, set()).add(obj)
                del x, y
        except jax.errors.JaxRuntimeError as exc:
            print(f"\nchurn {arm}: FAILED: {str(exc).splitlines()[0][:160]}", flush=True)
            continue
        multi = sum(len(v) > 1 for v in objects.values())
        known = all(-1 not in v for v in objects.values())
        print(
            f"\nchurn {arm}: {stats['calls']} calls, {stats['wrong']} wrong, {stats['hits']} cache hits;"
            f" {len(objects)} addresses, {multi} seen backed by more than one VM object"
            f" (objects {'always known' if known else 'sometimes unknown'})",
            flush=True,
        )
        break  # the device arm ran: the probe adds nothing


churn()


def remap_test():
    """The cache's hazard on the device: a remapped address must be rewrapped, never served stale."""
    LIB.MetalFfiRemapTest.restype = ctypes.c_int64
    LIB.MetalFfiRemapTest.argtypes = [ctypes.POINTER(ctypes.c_double)]
    result = (ctypes.c_double * 4)()
    status = LIB.MetalFfiRemapTest(result)
    if status != 0:
        print(f"\nremap test: not run, status {status} (-1: no Metal device)", flush=True)
        return
    first, second = (OUTCOMES[int(v)] for v in result[:2])
    correct, same = bool(result[2]), bool(result[3])
    if correct and second != "hit":
        verdict = "SAFE: the remap was detected and rewrapped"
    elif correct:
        verdict = "hit, yet correct: the wrapped buffer follows the address"
    else:
        verdict = "UNSAFE: the cache served the old pages"
    print(
        f"\nremap test: first call {first}, after remap {second}, output correct {correct},"
        f" VM object id unchanged {same}: {verdict}",
        flush=True,
    )


remap_test()
