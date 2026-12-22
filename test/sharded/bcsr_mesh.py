"""Row-partitioned ``sqd(matvec=Matvec.BCSR)`` under a mesh against single-device; see ``TestShardedBcsr``."""

import itertools
import re

import jax
import jax.numpy as jnp
import numpy as np
from common import emit, mesh
from jax.sharding import NamedSharding, PartitionSpec
from pairs_mesh import COLLECTIVES, STATES_SIZE, fixture

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, hproj, sqd, uniquify_states
from rqutils.sqd._sparse import _apply_bcsr, _apply_bcsr_mesh, _bcsr_operator, _group_pairs
from rqutils.sqd._states import _pad_states


def rows(operator):
    """Each row's nonzero ``(indices, data)``, the devices' rows in order: padding is zero data."""
    _, data, indices, indptr = (np.asarray(a).reshape(-1, np.shape(a)[-1]) for a in operator)
    out = []
    for d, i, p in zip(data, indices, indptr, strict=True):
        for a, b in itertools.pairwise(p):
            nonzero = d[a:b] != 0
            out.append((i[a:b][nonzero], d[a:b][nonzero]))
    return out


def case(letters, seed):
    ham, states = fixture(letters, seed)
    hamiltonian = PauliSumXZ.from_paulisum(ham)
    dense = float(np.linalg.eigvalsh(hproj(ham, states).toarray())[0])
    single = float(sqd(ham, states, return_eigvec=False, matvec=Matvec.BCSR))
    states_u = uniquify_states(
        _pad_states(PauliSumXZ.pack_states(states), STATES_SIZE), STATES_SIZE
    )
    pairs = _group_pairs(hamiltonian, states_u)
    flat = _bcsr_operator(hamiltonian, states_u, pairs)
    vec = np.random.default_rng(seed + 1).normal(size=(2, STATES_SIZE)) + 0j
    reference = np.asarray(_apply_bcsr(jnp.asarray(vec), *flat))
    flat_rows = rows(flat)
    got = {"dense": dense, "single": single, "devices": {}}
    for num_devices in (2, 4):
        m = mesh(num_devices)
        with jax.set_mesh(m):
            sharded = float(sqd(ham, states, return_eigvec=False, matvec=Matvec.BCSR))
            operator = _bcsr_operator(hamiltonian, states_u, pairs, m)
            placed = jax.device_put(jnp.asarray(vec), NamedSharding(m, PartitionSpec(None, "x")))
            compiled = jax.jit(_apply_bcsr_mesh).lower(placed, *operator).compile()
            product = compiled(placed, *operator)
        text = compiled.as_text()
        got["devices"][str(num_devices)] = {
            "eigval": sharded,
            "specs": [str(jax.typeof(a).sharding.spec) for a in operator],
            "product_spec": str(jax.typeof(product).sharding.spec),
            "product_diff": float(np.max(np.abs(np.asarray(product) - reference))),
            "rows_per_device": [s.data.shape[-1] - 1 for s in operator[3].addressable_shards],
            "same_rows": all(
                np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                for a, b in zip(rows(operator), flat_rows, strict=True)
            ),
            "collectives": {k: len(re.findall(rf" {k}(?:-start)?\(", text)) for k in COLLECTIVES},
        }
    return got


def main() -> None:
    emit({"real": case("IXZ", 5), "complex": case("IXYZ", 3)})


if __name__ == "__main__":
    main()
