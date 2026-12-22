"""The sparse builds' host search with and without the triangle test, alone and through ``sqd``.

Idea 13 of ``tmp/literature-2026-12-23.md`` (arXiv:2603.18731 §3.3.1). Rows are lex-sorted, so a
signature's target sorts above a row exactly where the row has a 0 at the highest flipped bit:
``_search_pairs`` now searches only those rows. ``all_rows`` is the search before it (``074509b``):
every real row, then ``j > i`` kept. Write-up: ``poc/sparse/triangle.md``.

``search``: both arms interleaved ``--rounds`` times, pairs checked identical, min and median with the
paired win count. ``--solve``: whole ``sqd`` calls per ``--matvec``, the search swapped by module attribute
(``_group_pairs`` reads it at call time; the jitted solve never sees it), interleaved the same way.
``--wide``: identical pairs at multi-word widths, states from ``cross_check.wide_shells``.

Run: uv run python poc/sparse/triangle.py [--log2-sizes 17 21] [--patterns type1 type2] [--solve]
     [--matvec pairs bcsr] [--wide 100 130] [--rounds 5]
"""

import argparse
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)  # poc/, for its fixtures
from cross_check import wide_shells
from eigenpair_check_scale import hamming_shells, patterns, xxz

import rqutils.sqd._sparse as sm
from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, sqd, uniquify_states
from rqutils.sqd._states import _is_filler, _pad_states

triangle = sm._search_pairs


def all_rows(x, states_u):
    """``_search_pairs`` at ``074509b``: every real row searched, then each pair kept once as ``j > i``."""
    host = np.asarray(states_u)
    real = len(host) - int(np.count_nonzero(_is_filler(host)))
    words = sm._words(host[:real])

    def pack(hi, lo):
        return (hi.astype(np.uint64) << np.uint64(32)) | lo.astype(np.uint64)

    def distinct(ordered):
        new = np.r_[True, ordered[1:] != ordered[:-1]]
        return ordered[new], np.cumsum(new) - 1

    first, rank = distinct(words[:, 0])
    levels, own = [], [rank]
    for w in words.T[1:]:
        values, inverse = np.unique(w, return_inverse=True)
        ranked, rank = distinct(pack(rank, inverse))
        levels.append((values, ranked))
        own.append(inverse)
    values = [first, *(v for v, _ in levels)]
    rows_all = np.arange(len(host), dtype=np.int32)

    def one(xw):
        xsource = np.full(len(host), -1, np.int32)
        for lo in range(0, real, sm._SEARCH_ROWS):
            target = words[lo : lo + sm._SEARCH_ROWS] ^ xw
            rows = slice(lo, lo + len(target))
            ranks = [
                own[k][rows] if xw[k] == 0 else np.searchsorted(v, target[:, k])
                for k, v in enumerate(values)
            ]
            rank = ranks[0]
            for (_, ranked), word in zip(levels, ranks[1:], strict=True):
                rank = np.searchsorted(ranked, pack(rank, word))
            j = np.minimum(rank, real - 1).astype(np.int32)
            hit = np.all(words[j] == target, axis=1)
            xsource[lo : lo + len(target)][hit] = j[hit]
        keep = xsource > rows_all
        return rows_all[keep], xsource[keep]

    workers = os.cpu_count() or 1
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, sm._words(np.asarray(x)), buffersize=workers))


def identical(a, b):
    return all(
        np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1]) for p, q in zip(a, b, strict=True)
    )


def interleave(arms, rounds):
    """``{name: [seconds]}`` with every arm run once per round, in turn."""
    times = {name: [] for name in arms}
    for _ in range(rounds):
        for name, fn in arms.items():
            start = time.perf_counter()
            fn()
            times[name].append(time.perf_counter() - start)
    return times


def summary(times):
    a, b = times["all_rows"], times["triangle"]
    wins = sum(t < s for s, t in zip(a, b, strict=True))
    return (
        f"all_rows {min(a):.3f}/{statistics.median(a):.3f} s, triangle {min(b):.3f}/"
        f"{statistics.median(b):.3f} s (min/median), {min(a) / min(b):.2f}x, {wins}/{len(a)} rounds"
    )


parser = argparse.ArgumentParser()
parser.add_argument("--num-qubits", type=int, default=60)
parser.add_argument("--delta", type=float, default=0.5)
parser.add_argument("--patterns", nargs="+", default=["type1", "type2"])
parser.add_argument("--log2-sizes", type=int, nargs="+", default=[17, 21])
parser.add_argument("--rounds", type=int, default=5)
parser.add_argument("--solve", action="store_true")
parser.add_argument("--matvec", nargs="+", default=["pairs", "bcsr"], choices=["pairs", "bcsr"])
parser.add_argument("--wide", type=int, nargs="*", default=[])
options = parser.parse_args()

n = options.num_qubits
print(f"{jax.devices()[0].device_kind}, {os.cpu_count()} threads, n={n}, delta={options.delta}")
for log2 in options.log2_sizes:
    size = 1 << log2
    states = hamming_shells(n, size, np.random.default_rng(0))
    states_u = jax.block_until_ready(
        uniquify_states(_pad_states(PauliSumXZ.pack_states(states), size), size)
    )
    for pattern in options.patterns:
        ham = PauliSumXZ.from_paulisum(xxz(n, options.delta, *patterns(n)[pattern]))
        x = np.asarray(ham.x)[int(ham.identity_first) :]
        same = identical(all_rows(x, states_u), triangle(x, states_u))
        found = sum(len(i) for i, _ in triangle(x, states_u))
        times = interleave(
            {
                "all_rows": lambda x=x, s=states_u: all_rows(x, s),
                "triangle": lambda x=x, s=states_u: triangle(x, s),
            },
            options.rounds,
        )
        print(
            f"{pattern} 2^{log2} search, {found} pairs, identical {same}: {summary(times)}",
            flush=True,
        )
        if not options.solve:
            continue
        for name in options.matvec:
            matvec = Matvec(name)
            energies = {}

            def solve(search, arm, ham=ham, states=states, matvec=matvec, energies=energies):
                sm._search_pairs = search
                energies[arm] = sqd(ham, states, return_eigvec=False, matvec=matvec)

            solve(triangle, "triangle")  # warm both arms' compilation
            solve(all_rows, "all_rows")
            times = interleave(
                {
                    "all_rows": lambda: solve(all_rows, "all_rows"),
                    "triangle": lambda: solve(triangle, "triangle"),
                },
                options.rounds,
            )
            sm._search_pairs = triangle
            delta_e = energies["triangle"] - energies["all_rows"]
            print(f"{pattern} 2^{log2} sqd {name}, dE {delta_e:+.1e}: {summary(times)}", flush=True)

for width in options.wide:
    unpacked = wide_shells(width, 1 << 16, np.random.default_rng(0))
    size = len(unpacked) + 7  # fillers too
    states_u = uniquify_states(_pad_states(PauliSumXZ.pack_states(unpacked), size), size)
    for pattern in options.patterns:
        ham = PauliSumXZ.from_paulisum(xxz(width, options.delta, *patterns(width)[pattern]))
        x = np.asarray(ham.x)
        found = triangle(x, states_u)
        print(
            f"wide n={width} ({states_u.shape[1]} B) {pattern}: {sum(len(i) for i, _ in found)} pairs, "
            f"identical {identical(all_rows(x, states_u), found)}",
            flush=True,
        )
