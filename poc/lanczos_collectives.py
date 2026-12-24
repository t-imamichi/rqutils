"""Collectives per matvec on a 4-device mesh: ``poc/jax_lanczos.py`` against ``ground_locg`` and ``poc/locg_reuse.py``.

Counts, not timings: CPU virtual devices (``--xla_force_host_platform_device_count``) compile the real
partitioned program but cannot time an interconnect. The operator is ``test/sharded/allreduce_count.py``'s
tridiagonal one, whose roll needs one ``all-gather`` per application (a batched pair: one), as ``sqd``'s
gather does; everything else counted is the solver's. Each compiled ``while`` body is reported with its
``all-reduce`` events (a combined reduction counts once), ``all-gather`` events and their shapes, and any
other collective; the Lanczos has two bodies, the step (one matvec) and the restart around it. Each arm's eigenvalue is checked against a run on one
device without a mesh.

Run: uv run python poc/lanczos_collectives.py [--n 4096]
"""

import argparse
import os
import re
import sys

os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
)

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # poc/
from jax_lanczos import lanczos_ground
from locg_reuse import locg_reuse

from rqutils.ground_locg import ground_locg

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=4096)
options = parser.parse_args()
COLLECTIVES = ("all-reduce", "all-gather", "reduce-scatter", "all-to-all", "collective-permute")


def matvec(vec, diag, off):
    if jax.sharding.get_abstract_mesh().empty:  # the one-device reference
        return diag * vec + off * (jnp.roll(vec, 1, axis=-1) + jnp.roll(vec, -1, axis=-1))
    full = jax.sharding.reshard(vec, PartitionSpec(*([None] * vec.ndim)))
    nbr = jnp.roll(full, 1, axis=-1) + jnp.roll(full, -1, axis=-1)
    return diag * vec + off * jax.sharding.reshard(nbr, jax.typeof(vec).sharding)


def bodies(text):
    """``{name: hlo}`` for every ``while`` body, outermost first by size."""
    out = {}
    for name in set(re.findall(r"while\(.*?body=(%?[\w.\-]+)", text)):
        start = re.search(rf"^{re.escape(name)} .*\{{$", text, re.MULTILINE).start()  # ty: ignore[missing-union-attribute]
        out[name] = text[start : text.index("\n}", start)]
    return dict(sorted(out.items(), key=lambda kv: -len(kv[1])))


def count(hlo):
    """Events of each collective, and the shapes ``all-gather`` produces."""
    events = {c: len(re.findall(rf"= [^=]*? {c}(?:-start)?\(", hlo)) for c in COLLECTIVES}
    gathers = re.findall(r"= (\S+) all-gather(?:-start)?\(", hlo)
    return events, gathers


n = options.n
arms = {
    "ground_locg": lambda x, d: ground_locg(matvec, x, (d, 0.3), maxiter=50, batch_matvec=True),
    "r1": lambda x, d: locg_reuse(matvec, x, (d, 0.3), 2.0, fresh=1, prefilter=None),
    "jl6:2": lambda x, d: lanczos_ground(matvec, x, (d, 0.3), m=6, keep=2),
}
reference = {
    name: float(jax.jit(fn)(jnp.ones(n) / n**0.5, jnp.linspace(-1.0, 1.0, n))[0])
    for name, fn in arms.items()
}  # one device, no mesh
mesh = jax.make_mesh((4,), ("x",), axis_types=(AxisType.Explicit,))
with jax.set_mesh(mesh):
    spec = NamedSharding(mesh, PartitionSpec("x"))
    diag = jax.device_put(jnp.linspace(-1.0, 1.0, n), spec)
    x0 = jax.device_put(jnp.ones(n) / n**0.5, spec)
    print(f"jax {jax.__version__}, N={n}, 4 virtual CPU devices, mesh axis 'x'")
    for name, fn in arms.items():
        solve = jax.jit(fn)
        out = solve(x0, diag)
        text = solve.lower(x0, diag).compile().as_text()
        theta = float(out[0])
        print(
            f"\n{name}: eigenvector spec {jax.typeof(out[1]).sharding.spec}, theta {theta:.15f}"
            f" ({theta - reference[name]:+.1e} against one device)"
        )
        for body, hlo in bodies(text).items():
            events, gathers = count(hlo)
            listed = ", ".join(f"{k} {v}" for k, v in events.items() if v)
            print(f"  {body}: {listed or 'none'}; all-gather shapes {gathers}")
