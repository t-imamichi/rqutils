"""Collectives in the Chebyshev prefilter's compiled loops on a mesh; see ``TestChebyshevPrefilter``."""

import re

import jax
import jax.numpy as jnp
from allreduce_count import allreduce_arities
from common import emit, mesh
from jax.sharding import NamedSharding, PartitionSpec

from rqutils.ground_locg import _chebyshev_prefilter

N = 1024
OTHERS = ("all-gather", "reduce-scatter", "collective-permute")


def counts(text):
    """All-reduce operand counts, since XLA's combiner merges independent ones; the rest by op."""
    found = {k: len(re.findall(rf" {k}(?:-start)?\(", text)) for k in (*OTHERS, "while")}
    return {"all-reduce": allreduce_arities(text), **found}


def main() -> None:
    the_mesh = mesh(4)
    with jax.set_mesh(the_mesh):
        spec = NamedSharding(the_mesh, PartitionSpec("x"))
        diag = jax.device_put(jnp.linspace(-1.0, 1.0, N), spec)
        vec = jax.device_put(jnp.ones(N), spec)
        # Elementwise, so the operator adds no collective: every one counted is the filter's own.
        prefilter = jax.jit(
            lambda v, d: _chebyshev_prefilter(lambda u, dd: dd * u, (d,), v, 16, 4, 2.0)
        )
        text = prefilter.lower(vec, diag).compile().as_text()
        assert text is not None
        out_spec = str(jax.typeof(prefilter(vec, diag)).sharding.spec)
    bodies = {}
    for name in set(re.findall(r"while\(.*?body=(%?[\w.\-]+)", text)):
        start = re.search(rf"^{re.escape(name)} .*\{{$", text, re.MULTILINE).start()  # ty: ignore[missing-union-attribute]
        body = counts(text[start : text.index("\n}", start)])
        # The per-step scan nests inside the per-cycle one, so the step body is the one with no while.
        bodies["cycle" if body.pop("while") else "step"] = body
    emit({"bodies": bodies, "module": counts(text), "out_spec": out_spec})


if __name__ == "__main__":
    main()
