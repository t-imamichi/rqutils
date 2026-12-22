"""The sparse kernels, ``"pairs"`` and ``"bcsr"``: host-side construction and the solve."""

import functools
import itertools
import logging
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse
from jax.sharding import NamedSharding, PartitionSpec, get_abstract_mesh

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd._dense import _apply_h_kernel, _pack_scanned
from rqutils.sqd._diagonal import _z_parity, get_diagonal
from rqutils.sqd._solve import _SOLVE_STATIC, Matvec, SqdResult, _solve
from rqutils.sqd._states import _MAX_STATES, StateList, _is_filler

#: Entries per scanned chunk, so the sparse kernels' temporaries are ``O(chunk)`` (``poc/sparse/pairs.md``).
_CHUNK = 1 << 15
#: ``"pairs"``' chunk on a GPU, which ``_CHUNK`` under-fills: 2.71x/1.37x per iteration on a GH200 at
#: ``2^20``/``2^22``, the smallest size on the plateau, +8 MiB temp (``poc/sparse/tune.md``).
_GPU_PAIRS_CHUNK = 1 << 19
#: Chunks of entries per :func:`_nonzero_pairs` call; groups are batched up to it.
_FILTER_CHUNKS = 64


def _chunk() -> int:
    """Entries per scanned chunk on the default backend."""
    return _GPU_PAIRS_CHUNK if jax.default_backend() == "gpu" else _CHUNK


def _flat_pairs(
    pairs: dict[int, tuple[np.ndarray, np.ndarray]], groups: Iterable[int], alloc: Callable
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """``alloc(count)``'s ``(i, j, group)`` holding ``groups``' pairs in order, then padding; and each group's count."""
    groups = list(groups)
    sizes = [len(pairs[g][0]) for g in groups]
    i, j, grp = alloc(count := sum(sizes))
    for k, out in enumerate((i, j)):  # the empty array: no group but the identity
        np.concatenate([np.empty(0, np.int32), *(pairs[g][k] for g in groups)], out=out[:count])
    grp[:count] = np.repeat(np.asarray(groups, np.int32), sizes)
    return i, j, grp, sizes


def _pairs_sorted_on_device(
    pairs: dict[int, tuple[np.ndarray, np.ndarray]], groups: range, alloc: Callable
) -> list[jax.Array]:
    """``"pairs"``' ``(i, j, group)``, each pair once, stably sorted by ``i`` on the device.

    Stable, so a row's pairs keep group order. 1.12-1.50x per build-plus-solve over a host counting sort
    on a GH200, 0.98-0.99x on an M1 (``poc/sparse/pairs-sort.md``).
    """
    i, j, grp, _ = _flat_pairs(pairs, groups, alloc)
    # Padding's i is size - 1, above every pair's i < j, so it sorts last.
    i, j, grp = map(jnp.asarray, (i, j, grp))
    order = jnp.argsort(i, stable=True)
    return [i[order], j[order], grp[order]]


def _size_class(chunks: int) -> int:
    """Round a chunk count up to ``m * 2**k`` with ``8 <= m < 16`` (exact below 16), at least 1.

    The jitted solve recompiles per class rather than per subspace, wasting at most 12.5%.
    """
    shift = max(chunks.bit_length() - 4, 0)
    return max(-(-chunks >> shift) << shift, 1)


def _class_length(count: int, chunk: int) -> int:
    """``count`` entries rounded up to whole ``chunk``s of a size class."""
    return _size_class(-(-count // chunk)) * chunk


def _check_entries(count: int) -> None:
    """Raise ValueError if ``count`` entries reach :math:`2^{31}`, past int32 indexing."""
    if count > _MAX_STATES:
        raise ValueError(
            f"the sparse operator has {count} entries, beyond the 2^31 - 1 addressable with int32 "
            "indices; use matvec=Matvec.INDICES or a smaller subspace"
        )


#: Rows per block of a host search, bounding each thread's temporaries.
_SEARCH_ROWS = 1 << 18


def _words(rows: np.ndarray) -> np.ndarray:
    """MSW-first uint64 words per row, the host twin of :func:`~rqutils.sqd._states._pack_state_words`."""
    return np.pad(rows, ((0, 0), (-rows.shape[1] % 8, 0))).view(">u8").astype(np.uint64)


def _host_sources[T](
    x: np.ndarray, states_u: StateList, reduce: Callable[[np.ndarray], T]
) -> Iterator[T]:
    """Per X signature, in order, ``reduce`` of :func:`get_xsource`'s int32 sources, one group a thread.

    Folds each row's words, MSW-first, into its rank among the states' sorted rows: ``(rank << 32) |
    word rank`` stays in uint64 while both are below :math:`2^{31}`. A state's rank is its row index;
    any other target gets some index, which the word comparison rejects. Fillers sort last and never
    pair, so only real rows are searched. ``reduce`` runs in the thread; one window of groups is live.
    """
    host = np.asarray(states_u)
    real = len(host) - int(np.count_nonzero(_is_filler(host)))
    words = _words(host[:real])

    def pack(hi, lo):
        return (hi.astype(np.uint64) << np.uint64(32)) | lo.astype(np.uint64)

    def distinct(ordered):  # sorted input: distinct values and ranks in one linear pass
        new = np.r_[True, ordered[1:] != ordered[:-1]]
        return ordered[new], np.cumsum(new) - 1

    # Rows are lex-sorted, so the first word and every rank pair are sorted; only later words sort.
    # `own` keeps each state's word ranks: a word an X signature leaves unchanged needs no search.
    first, rank = distinct(words[:, 0])
    levels, own = [], [rank]
    for w in words.T[1:]:
        values, inverse = np.unique(w, return_inverse=True)
        pairs, rank = distinct(pack(rank, inverse))
        levels.append((values, pairs))
        own.append(inverse)
    values = [first, *(v for v, _ in levels)]

    def one(xw):
        xsource = np.full(len(host), -1, np.int32)
        for lo in range(0, real, _SEARCH_ROWS):
            target = words[lo : lo + _SEARCH_ROWS] ^ xw
            rows = slice(lo, lo + len(target))
            ranks = [
                own[k][rows] if xw[k] == 0 else np.searchsorted(v, target[:, k])
                for k, v in enumerate(values)
            ]
            rank = ranks[0]
            for (_, pairs), word in zip(levels, ranks[1:], strict=True):
                rank = np.searchsorted(pairs, pack(rank, word))
            j = np.minimum(rank, real - 1).astype(np.int32)
            hit = np.all(words[j] == target, axis=1)
            xsource[lo : lo + len(target)][hit] = j[hit]
        return reduce(xsource)

    # np.searchsorted releases the GIL, so threads scale where the jitted search runs on one core.
    # buffersize bounds the groups in flight or unread, with no barrier waiting on the slowest.
    workers = os.cpu_count() or 1
    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(one, _words(np.asarray(x)), buffersize=workers)


def _search_pairs(x: np.ndarray, states_u: StateList) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per X signature, the ``(i, j)`` with ``j > i`` that :func:`get_xsource` finds."""
    rows = np.arange(states_u.shape[0], dtype=np.int32)

    def pairs(j):
        keep = j > rows  # each pair once; absent sources (-1) and fillers drop
        return rows[keep], j[keep]

    return list(_host_sources(x, states_u, pairs))


def _group_pairs(
    hamiltonian: PauliSumXZ, states_u: StateList
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """:func:`_search_pairs` keyed by group, for every group but a leading identity."""
    groups = range(int(hamiltonian.identity_first), hamiltonian.x.shape[0])
    return dict(
        zip(groups, _search_pairs(np.asarray(hamiltonian.x)[groups], states_u), strict=True)
    )


def _pair_xsources(
    x: np.ndarray, states_u: StateList, pairs: dict[int, tuple[np.ndarray, np.ndarray]]
) -> Iterator[np.ndarray]:
    """:func:`_host_sources`' sources per X signature, rebuilt from ``pairs`` rather than searched.

    XOR is an involution, so ``(i, j)`` gives both ``xsource[i] = j`` and ``xsource[j] = i``; the
    identity group, the one :func:`_group_pairs` skips, maps each real row to itself.
    """
    size = states_u.shape[0]
    real = size - int(np.count_nonzero(_is_filler(np.asarray(states_u))))
    for g in range(len(x)):
        xsource = np.full(size, -1, np.int32)
        if g not in pairs:
            xsource[:real] = np.arange(real, dtype=np.int32)
        else:
            i, j = pairs[g]
            xsource[i], xsource[j] = j, i
        yield xsource


def _sparse_residual(
    hamiltonian: PauliSumXZ,
    states_u: StateList,
    eigval: jax.Array,
    eigvec: jax.Array,
    pairs: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[jax.Array, jax.Array]:
    """``(||Hv - Ev||, ||Hv||)`` by the ``"indices"`` kernel one group at a time, from the build's ``pairs``.

    Reads none of the sparse operator, and reuses the search (:func:`_group_pairs`) as the dense kernels
    reuse cached xsources (``NOTES.md``, "sqd sparse kernels: the residual check runs on the host").
    """
    x, z, c = hamiltonian.arrays
    ax = jnp.zeros_like(eigvec)
    for g, xsource in enumerate(_pair_xsources(x, states_u, pairs)):
        scanned = _pack_scanned(Matvec.INDICES, xsource[None], z[g : g + 1], c[g : g + 1])
        ax = _apply_h_kernel(eigvec, scanned, states_u, matvec=Matvec.INDICES, init=ax)
    return jnp.linalg.norm(ax - eigval * eigvec), jnp.linalg.norm(ax)


def _padded(count: int, fill: int, chunk: int) -> np.ndarray:
    """A flat int32 array of ``count`` entries rounded up to whole ``chunk``s of a size class, all ``fill``.

    Raises:
        ValueError: See :func:`_check_entries`.
    """
    _check_entries(count)
    return np.full(_class_length(count, chunk), fill, dtype=np.int32)


@functools.partial(jax.jit, static_argnames="kmax")
def _entry_factors(
    target: jax.Array,
    source: jax.Array,
    group: jax.Array,
    z: jax.Array,
    c: jax.Array,
    states: StateList,
    kmax: int,
) -> jax.Array:
    """``H[target, source] = d_group(target)`` per chunked entry, zero where the endpoints coincide."""

    def one(chunk):
        t, s, g = chunk
        parity = jax.vmap(_z_parity, in_axes=(None, 1), out_axes=1)(states[t], z[g][:, :kmax])
        factor = jnp.sum(c[g][:, :kmax] * (1.0 - 2.0 * parity), axis=-1)
        return jnp.where(t == s, jnp.zeros_like(factor), factor)

    return jax.lax.map(one, (target, source, group))


@functools.partial(jax.jit, static_argnames="kmax")
def _nonzero_mask(t, s, g, z, c, states, kmax):
    """:func:`_entry_factors` ``!= 0`` in one program: only the bool mask is materialized."""
    return _entry_factors(t, s, g, z, c, states, kmax) != 0


def _nonzero_pairs(
    pairs: dict[int, tuple[np.ndarray, np.ndarray]],
    z: jax.Array,
    c: jax.Array,
    states_u: StateList,
    kmax: int,
    chunk: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``pairs`` without its exactly-zero-factor entries, so :func:`_check_entries` counts the stored ones.

    XX+YY hops cancel on aligned spins: 86% of spinchain's ``type1`` pairs, 32% of ``type2``'s
    (``poc/sparse/prune.md``). Groups are batched to about ``_FILTER_CHUNKS * chunk`` entries per call, each
    padded to its own size class: a full chunk per group made a small build ~10x slower. The check reads
    the unfiltered ``pairs``, so it vouches for this filter.
    """
    size, batches, held = states_u.shape[0], [[]], 0
    for grp, (i, _) in pairs.items():
        if batches[-1] and held + len(i) > _FILTER_CHUNKS * chunk:
            batches.append([])
            held = 0
        batches[-1].append(grp)
        held += len(i)

    def fit(count):
        return min(chunk, _size_class(count))

    def alloc(count):  # _sparse_operator's padding, unguarded: these are the searched counts
        return [
            np.full(_class_length(count, fit(count)), f, np.int32) for f in (size - 1, size - 1, 0)
        ]

    masks = []
    for batch in filter(None, batches):
        *flat, sizes = _flat_pairs(pairs, batch, alloc)
        width = fit(sum(sizes))
        chunks = (jnp.asarray(a.reshape(-1, width)) for a in flat)
        masks.append((batch, sizes, _nonzero_mask(*chunks, z, c, states_u, kmax)))
    out = {}
    for batch, sizes, mask in masks:
        keep = np.asarray(mask).ravel()[: sum(sizes)]
        for grp, k in zip(batch, np.split(keep, np.cumsum(sizes)[:-1]), strict=True):
            out[grp] = pairs[grp][0][k], pairs[grp][1][k]
    return out


def _drop_zeros(
    t: jax.Array, s: jax.Array, d: jax.Array, chunk: int, size: int, devices: int | None = None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(t, s, d)`` without the entries whose factor is exactly zero, order kept, re-padded to a size class.

    :func:`_nonzero_pairs` has dropped the searched zeros, so what this drops is the padding.
    ``devices`` splits them into that many contiguous slices, sizes within one (``markdown/pairs-mesh-proposal.md`` §4.1).
    """
    count = int(jnp.count_nonzero(d))
    per = count if devices is None else -(-count // devices)
    if devices is not None:
        chunk = min(chunk, _size_class(per))
    length = _class_length(per, chunk)
    return _compact(t, s, d, count, length, chunk, size, devices)


@functools.partial(jax.jit, static_argnames=["length", "chunk", "size", "devices"])
def _compact(
    t: jax.Array,
    s: jax.Array,
    d: jax.Array,
    count: int,
    length: int,
    chunk: int,
    size: int,
    devices: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """:func:`_drop_zeros`' filter as one program: 3.4-3.8x its eager first call on CPU (``poc/sparse/drop-jit.md``)."""
    rows = devices or 1
    (idx,) = jnp.nonzero((d != 0).ravel(), size=rows * length, fill_value=0)
    # Device p holds entries [start, start + held): the first count % rows devices one more.
    p, q, r = jnp.arange(rows)[:, None], count // rows, count % rows
    src = p * q + jnp.minimum(p, r) + jnp.arange(length)  # slot -> stored entry
    live = jnp.arange(length) < q + (p < r)
    src = idx[jnp.where(live, src, 0)]
    # Padding on distinct rows: one shared row serialized a GPU's atomic adds (poc/sparse/prune.md §6).
    pad = jnp.arange(rows * length, dtype=t.dtype).reshape(rows, length) % size
    shape = (-1, chunk) if devices is None else (devices, -1, chunk)
    t, s = (jnp.where(live, a.ravel()[src], pad).reshape(shape) for a in (t, s))
    return t, s, jnp.where(live, d.ravel()[src], 0).reshape(shape)


def _sparse_operator(
    hamiltonian: PauliSumXZ,
    states_u: StateList,
    pairs: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> tuple[jax.Array, ...]:
    """Build ``"pairs"``' ``(d0, i, j, d)`` on the host, each entry array ``(chunks, _chunk())``.

    Each transition once, sorted by ``i`` across groups so ``out[i]`` and ``vec[i]`` are local
    (``NOTES.md``, "sqd sparse kernels: pairs sorted by i"); padding entries have equal endpoints and a
    zero factor, and so does no stored pair (:func:`_nonzero_pairs`). ``pairs`` is :func:`_group_pairs`'
    output, searched here when not given. Under a non-empty ``mesh`` the entries are one contiguous slice
    per device, ``(devices, chunks, chunk)`` partitioned on the device axis, and ``d0`` is partitioned as
    ``vec`` is: term-parallel, for :func:`_apply_pairs_mesh`.

    Raises:
        ValueError: If the stored entry count reaches :math:`2^{31}` -- see :func:`_check_entries`.
    """
    size, chunk = states_u.shape[0], _chunk()
    z, c = jnp.asarray(hamiltonian.z), jnp.asarray(hamiltonian.c)
    pairs = _group_pairs(hamiltonian, states_u) if pairs is None else pairs
    first = int(hamiltonian.identity_first)
    d0 = get_diagonal(z[0], c[0], states_u) if first else jnp.zeros(size, c.dtype)
    groups = range(first, hamiltonian.x.shape[0])
    coeffs = np.asarray(hamiltonian.c)
    kmax = max((int(np.count_nonzero(coeffs[g])) for g in groups), default=1)

    def alloc(count):  # i, j, group
        return [_padded(count, f, chunk) for f in (size - 1, size - 1, 0)]

    nonzero = _nonzero_pairs(pairs, z, c, states_u, kmax, chunk)
    t, s, g = (a.reshape(-1, chunk) for a in _pairs_sorted_on_device(nonzero, groups, alloc))
    factors = _entry_factors(t, s, g, z, c, states_u, kmax)
    if mesh is None or mesh.empty:
        return d0, *_drop_zeros(t, s, factors, chunk, size)

    # From host arrays every process holds, so each process places only its own shards.
    def place(a, *spec):
        a = np.asarray(a)
        return jax.make_array_from_callback(
            a.shape,
            NamedSharding(mesh, PartitionSpec(mesh.axis_names, *spec)),
            lambda index: a[index],
        )

    entries = _drop_zeros(t, s, factors, chunk, size, mesh.size)
    return place(d0), *(place(a, None, None) for a in entries)


def _bcsr_operator(
    hamiltonian: PauliSumXZ,
    states_u: StateList,
    pairs: dict[int, tuple[np.ndarray, np.ndarray]],
    mesh: jax.sharding.Mesh | None = None,
) -> tuple[jax.Array, ...]:
    """Build ``"bcsr"``'s ``(d0, data, indices, indptr)`` on the host: ``"pairs"``' entries by row, as CSR.

    Row ``r`` holds both directions of each nonzero pair touching it, then its diagonal, so the matvec
    gathers and needs no scatter. Each factor is computed once, and rows are filled group by group with a
    running counter, sort-free since a state is in at most one pair per X group (``poc/sparse/cpu-kernels.md``
    §7). Padding is zero entries in the last row. Under a non-empty ``mesh`` each device holds the rows of
    its slice of ``vec``, ``data``/``indices``/``indptr`` gaining a leading device axis.

    Raises:
        ValueError: If the stored entry count reaches :math:`2^{31}` -- see :func:`_check_entries`.
    """
    size, chunk = states_u.shape[0], _chunk()
    z, c = jnp.asarray(hamiltonian.z), jnp.asarray(hamiltonian.c)
    first = int(hamiltonian.identity_first)
    d0 = get_diagonal(z[0], c[0], states_u) if first else jnp.zeros(size, c.dtype)
    groups = range(first, hamiltonian.x.shape[0])
    coeffs = np.asarray(hamiltonian.c)
    kmax = max((int(np.count_nonzero(coeffs[g])) for g in groups), default=1)

    def alloc(count):  # i, j, group; padding has i == j, so a zero factor
        return [np.full(_class_length(count, chunk), f, np.int32) for f in (size - 1, size - 1, 0)]

    i, j, g, sizes = _flat_pairs(pairs, groups, alloc)
    chunks = (jnp.asarray(a.reshape(-1, chunk)) for a in (i, j, g))
    factors = np.asarray(_entry_factors(*chunks, z, c, states_u, kmax)).ravel()
    keep = factors != 0  # also drops the padding
    stored = 2 * int(np.count_nonzero(keep)) + size
    _check_entries(stored)
    degree = np.bincount(i[keep], minlength=size) + np.bincount(j[keep], minlength=size) + 1
    indptr = np.zeros(size + 1, np.int64)
    np.cumsum(degree, out=indptr[1:])
    indices = np.empty(stored, np.int32)
    data = np.empty(stored, factors.dtype)
    nxt = indptr[:-1].copy()  # each row's next free slot
    for a, b in itertools.pairwise(np.cumsum([0, *sizes])):
        k = keep[a:b]
        gi, gj, gf = i[a:b][k], j[a:b][k], factors[a:b][k]
        rows = np.concatenate([gi, gj])  # distinct within a group
        at = nxt[rows]
        nxt[rows] += 1
        indices[at], data[at] = np.concatenate([gj, gi]), np.concatenate([gf, gf.conj()])
    indices[nxt], data[nxt] = np.arange(size, dtype=np.int32), np.asarray(d0)

    single = mesh is None or mesh.empty
    devices = 1 if single else mesh.size
    rows = size // devices
    starts = indptr[::rows]  # each device's first entry, and the end
    held = int(np.diff(starts).max())
    length = max(held, min(_class_length(held, chunk), _MAX_STATES))
    out_data = np.zeros((devices, length), data.dtype)
    out_indices = np.full((devices, length), size - 1, np.int32)
    out_indptr = np.empty((devices, rows + 1), np.int32)
    for p, (a, b) in enumerate(itertools.pairwise(starts)):
        out_data[p, : b - a], out_indices[p, : b - a] = data[a:b], indices[a:b]
        out_indptr[p] = indptr[p * rows : (p + 1) * rows + 1] - a
        out_indptr[p, -1] = length  # the padding joins the last row
    entries = (out_data, out_indices, out_indptr)
    if single:
        return d0, *(jnp.asarray(a[0]) for a in entries)

    def place(a, *spec):  # as _sparse_operator's: each process places only its own shards
        return jax.make_array_from_callback(
            a.shape,
            NamedSharding(mesh, PartitionSpec(mesh.axis_names, *spec)),
            lambda index: a[index],
        )

    return place(np.asarray(d0)), *(place(a, None) for a in entries)


def _bcsr_product(
    vec: jax.Array, data: jax.Array, indices: jax.Array, indptr: jax.Array
) -> jax.Array:
    """``A @ vec`` over ``vec``'s last axis, for ``A`` with ``len(indptr) - 1`` rows and ``vec``'s columns."""
    shape = (indptr.shape[0] - 1, vec.shape[-1])
    return (jsparse.BCSR((data, indices, indptr), shape=shape) @ vec.T).T


def _apply_bcsr(
    vec: jax.Array, d0: jax.Array, data: jax.Array, indices: jax.Array, indptr: jax.Array
) -> jax.Array:
    """``"bcsr"``: one CSR product, jaxlib's CSR kernel on CPU. ``d0`` is in the matrix; it rides in
    ``args`` for the initial vector."""
    del d0
    return _bcsr_product(vec, data, indices, indptr)


def _apply_bcsr_mesh(
    vec: jax.Array, d0: jax.Array, data: jax.Array, indices: jax.Array, indptr: jax.Array
) -> jax.Array:
    """:func:`_apply_bcsr` on a mesh operator: each device's rows applied to the all-gathered ``vec``."""
    del d0
    axis = jax.typeof(data).sharding.spec[0]
    spec = PartitionSpec(*[None] * (vec.ndim - 1), axis)

    def local(vec, data, indices, indptr):
        full = jax.lax.all_gather(vec, axis, axis=vec.ndim - 1, tiled=True)
        return _bcsr_product(full, data[0], indices[0], indptr[0])

    entries = PartitionSpec(axis, None)
    return jax.shard_map(local, in_specs=(spec, entries, entries, entries), out_specs=spec)(
        vec, data, indices, indptr
    )


def _scan_add(
    updates: Callable[[tuple[jax.Array, ...]], list[tuple[jax.Array, jax.Array]]],
    out: jax.Array,
    xs: tuple[jax.Array, ...],
) -> jax.Array:
    """``out`` after a scan adding each chunk's ``updates`` -- ``(index, value)`` -- into it.

    On CUDA a complex ``out`` is carried as its real and imaginary parts: XLA's GPU scatter otherwise
    splits the carry itself, a full pass over ``out`` per scan step. Elsewhere that costs 0.68-0.90x
    and an extra ``out`` of temp, so the carry stays complex (``poc/sparse/split.md``). No scatter is
    marked sorted: that slows a GPU scatter 2.1-3.2x and buys a CPU nothing (``poc/sparse/tune.md``).
    """

    def scan(*parts):
        def body(parts, chunk):
            for index, value in updates(chunk):
                values = (value.real, value.imag) if len(parts) == 2 else (value,)
                parts = tuple(p.at[..., index].add(v) for p, v in zip(parts, values, strict=True))
            return parts, None

        return jax.lax.scan(body, parts, xs)[0]

    def fused(out):
        return scan(out)[0]

    if not jnp.iscomplexobj(out):
        return fused(out)

    def split(out):
        re, im = scan(out.real, out.imag)
        return jax.lax.complex(re, im)

    return jax.lax.platform_dependent(out, default=fused, cuda=split)


def _apply_pairs(
    vec: jax.Array, d0: jax.Array, pi: jax.Array, pj: jax.Array, d: jax.Array
) -> jax.Array:
    """``"pairs"``: ``d0 * vec``, then per pair ``out[i] += d * vec[j]`` and ``out[j] += conj(d) * vec[i]``."""
    return _pairs_scan(vec, d0 * vec, pi, pj, d)


def _apply_pairs_mesh(
    vec: jax.Array, d0: jax.Array, pi: jax.Array, pj: jax.Array, d: jax.Array
) -> jax.Array:
    """:func:`_apply_pairs` on a mesh operator: each device's entry slice applied to the all-gathered
    ``vec``, the devices' full-length results summed by one reduce-scatter."""
    axis = jax.typeof(pi).sharding.spec[0]
    spec = PartitionSpec(*[None] * (vec.ndim - 1), axis)

    def local(vec, d0, pi, pj, d):
        full = jax.lax.all_gather(vec, axis, axis=vec.ndim - 1, tiled=True)
        out = _pairs_scan(full, jnp.zeros_like(full), pi[0], pj[0], d[0])
        return (
            jax.lax.psum_scatter(out, axis, scatter_dimension=vec.ndim - 1, tiled=True) + d0 * vec
        )

    entries = PartitionSpec(axis, None, None)
    return jax.shard_map(
        local, in_specs=(spec, PartitionSpec(axis), entries, entries, entries), out_specs=spec
    )(vec, d0, pi, pj, d)


def _pairs_scan(
    vec: jax.Array, out: jax.Array, pi: jax.Array, pj: jax.Array, d: jax.Array
) -> jax.Array:
    """``out`` plus, per pair, ``d * vec[j]`` at ``i`` and ``conj(d) * vec[i]`` at ``j``."""
    sharding = jax.typeof(vec).sharding

    def updates(chunk):
        i, j, di = chunk
        return [
            (i, di * vec.at[..., j].get(out_sharding=sharding)),
            (j, jnp.conj(di) * vec.at[..., i].get(out_sharding=sharding)),
        ]

    return _scan_add(updates, out, (pi, pj, d))


#: Each sparse kernel's matvec, single-device and under a mesh.
_SPARSE_APPLY = {
    (Matvec.PAIRS, False): _apply_pairs,
    (Matvec.PAIRS, True): _apply_pairs_mesh,
    (Matvec.BCSR, False): _apply_bcsr,
    (Matvec.BCSR, True): _apply_bcsr_mesh,
}


@jax.jit(static_argnames=_SOLVE_STATIC)
def _run_sparse(
    hamiltonian: PauliSumXZ,
    states_u: StateList,
    operator: tuple[jax.Array, ...],
    states_size: int,
    return_eigvec: bool,
    matvec: Matvec = Matvec.PAIRS,
    maxiter: int = 1000,
    atol: float = 0.0,
    rtol: float | None = None,
    prefilter: tuple[int, int] | None = (32, 2),
    log_level: int = logging.INFO,
) -> SqdResult:
    """:func:`run_sqd` for a sparse ``matvec``, given its builder's arrays, built under the same mesh.

    It runs no residual check: :func:`sqd` checks with :func:`_sparse_residual` after it returns.
    """
    sharding = None
    if not (mesh := get_abstract_mesh()).empty:
        sharding = PartitionSpec(mesh.axis_names)
        states_u = jax.reshard(states_u, sharding)  # as run_sqd's, once nothing searches it
    return _solve(
        hamiltonian,
        states_u,
        _SPARSE_APPLY[matvec, sharding is not None],
        operator,
        lambda: operator[0],
        None,
        sharding,
        return_eigvec=return_eigvec,
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
        prefilter=prefilter,
        log_level=log_level,
        check_residual=False,
    )
