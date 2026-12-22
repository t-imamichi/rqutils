# The sparse builds' search: the triangle test, and a cross-kernel check at n=100

`poc/sparse/triangle.py` (§1–§2) and `poc/sparse/cross_check.py` (§3); Apple M5 Max (6 performance and 12
efficiency cores, 64 GiB), jax 0.12.1, 2026-12-23. The machine carried other work: load average 3–10 during
the `triangle.py` run, which is why both arms are interleaved and quoted as min/median with a paired win
count. Ideas 13 and 14 of `tmp/literature-2026-12-23.md`.

Fixture: spinchain's open-XXZ `xxz`, `δ = 0.5`, `type1` / `type2` field patterns. At n=60 the states are
`eigenpair_check_scale.hamming_shells` (Hamming shells around both Néel states). Past 63 qubits they are
`cross_check.wide_shells`, which builds the same shells from unpacked rows and draws the partial last shell
at random.

## 1. The triangle test is exact, and 1.7× on the search at `2^21`

Fulqrum (arXiv:2603.18731 §3.3.1) states it for integer-sorted bit-strings. A row's partner under an X
signature sorts above the row exactly when the row has a 0 at the highest bit the signature flips. Before,
`_search_pairs` searched every real row and then kept `j > i`, so half its searches found pairs it threw
away. It now searches only the rows that sort below their partner.

The full-row search, `_host_sources`, had no other caller, so it was folded into `_search_pairs`. The old
form survives as `triangle.py`'s `all_rows` arm, copied from `074509b`.

The pairs come out bit-identical:

- at n=60 on every size and pattern below;
- at n=100 and n=130 (13- and 17-byte states, two and three words), `2^16` states each, with the identity
  group included.

Search alone, n=60, 5 interleaved rounds:

| | pairs | `all_rows` min/median (s) | triangle min/median (s) | ratio of minimums | rounds won |
| --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 249,104 | 0.013 / 0.014 | 0.012 / 0.012 | 1.14× | 5/5 |
| `type2` `2^17` | 682,558 | 0.025 / 0.025 | 0.021 / 0.022 | 1.16× | 5/5 |
| `type1` `2^21` | 5,168,882 | 0.217 / 0.223 | 0.128 / 0.135 | 1.69× | 5/5 |
| `type2` `2^21` | 14,219,149 | 0.410 / 0.416 | 0.238 / 0.246 | 1.72× | 5/5 |

It is not the paper's "∼2x" for two reasons:

- the word ranks are still built once over every row;
- each group still makes one masked pass over all rows to pick the half it searches.

At `2^17` the fixed costs dominate.

## 2. Through `sqd` it is 1.01–1.02×

`triangle.py --solve` times whole `sqd` calls. The search is swapped by module attribute: `_group_pairs`
reads it at call time and the jitted solve never sees it. Each arm was warmed first, then the two were
interleaved for 5 rounds.

| | `"pairs"` `all_rows` / triangle min (s) | ratio | won | `"bcsr"` `all_rows` / triangle min (s) | ratio | won |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^17` | 0.273 / 0.271 | 1.01× | 3/5 | 0.346 / 0.343 | 1.01× | 4/5 |
| `type2` `2^17` | 0.813 / 0.806 | 1.01× | 4/5 | 0.425 / 0.422 | 1.01× | 4/5 |
| `type1` `2^21` | 4.459 / 4.377 | 1.02× | 5/5 | 3.896 / 3.834 | 1.02× | 5/5 |
| `type2` `2^21` | 22.014 / 21.839 | 1.01× | 4/5 | 6.674 / 6.581 | 1.01× | 4/5 |

The energies are identical in every row (dE = 0). The saving is the search's 0.09–0.17 s, and the search is
1.8–6% of a solve. The dense kernels' device `get_xsource` is untouched: its precompute is 4.5–8.4% of an
`"indices"`/`"tables"` solve, so the same test could buy it at most half of that.

## 3. A cross-kernel matvec at n=100 and `2^23`, against `"onthefly"`

`sqd`'s residual check rebuilds its sources from the build's own searched pairs (`_sparse_residual`), so a
search defect that appears only at scale passes it. `cross_check.py` applies one matvec three ways and
compares:

- `"onthefly"` (`apply_h(xsignatures=)`), which searches on the device every matvec and shares nothing with
  the host search, the factors or the storage;
- `"pairs"`;
- `"bcsr"`.

The vector is real Gaussian, zero on 64 filler slots.

| n=100 (13 B) | states | groups | pairs | `"onthefly"` (s) | `"pairs"` max\|diff\|/max\|Hv\| | `"bcsr"` |
| --- | --- | --- | --- | --- | --- | --- |
| `type1` `2^20` | 1,048,512 | 102 | 1,392,858 | 5.3 | 6.1e-16 | 6.8e-16 |
| `type2` `2^20` | 1,048,512 | 200 | 5,165,992 | 9.9 | 1.3e-15 | 1.1e-15 |
| `type1` `2^23` | 8,388,544 | 102 | 32,748,821 | 20.0 | 8.9e-16 | 1.2e-15 |
| `type2` `2^23` | 8,388,544 | 200 | 65,503,478 | 36.6 | 1.2e-15 | 1.6e-15 |

Every group that can pair does pair: 101/101 and 199/199 groups.

**The check is live for scale defects.** Dropping the search's final `_SEARCH_ROWS` block moves the
`type1` `2^20` product by 1.9e-01 of max\|Hv\|. `TestSearchPairs` cannot see that defect: its fixtures are far
below one block. No committed script reproduces this mutant; it was a one-line edit, restored with `cp`.

**It is blind to the triangle test's own mutants on this Hamiltonian.** Two edits leave the product
unchanged:

- keying on the last flipped word instead of the first;
- searching the wrong side of the bit.

They only reorient pairs to `(j, i)`, which both builders store in both directions. Where they do drop a
pair, it is one of aligned spins, whose XX+YY factor is exactly zero. `TestSearchPairs` kills all three
triangle mutants (wrong side, lowest bit, last word) by comparing pairs against `get_xsource`.

## What it means

**The triangle test is correct and nearly free, and it buys 1–2% of a solve.** It ships because it is a
smaller search at no cost in code. As an optimization it is noise end to end, and the build is not where
`"pairs"`/`"bcsr"` spend their time.

**Each of the two checks covers what the other cannot.** `TestSearchPairs` pins the pairs themselves,
orientation included, at small sizes. `cross_check.py` pins the operator at a size the suite cannot afford.
Neither implies the other, so a change to the search should run both.

## Open

1. **`cross_check.py` at `1e8`** (`2^27`), the top of the literature note's range. `"onthefly"` is the
   memory floor, but at n=100 the unpacked shells would need about 13 GB before packing.
2. **A Hamiltonian where orientation matters to the product**: one with a nonzero aligned-spin factor, so
   §3's check also sees the triangle mutants.

## The scripts

`triangle.py` builds the fixture once per size. It checks both arms' pairs identical, then times the
search interleaved, then optionally whole `sqd` calls. `--wide` repeats the identical-pairs check at
multi-word widths.

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 60 | n for the timed sizes |
| `--delta` | 0.5 | XXZ anisotropy |
| `--patterns` | `type1 type2` | field patterns |
| `--log2-sizes` | `17 21` | subspace sizes, as `log2(N)` |
| `--rounds` | 5 | interleaved rounds per A/B |
| `--solve` | off | also time whole `sqd` calls |
| `--matvec` | `pairs bcsr` | the kernels `--solve` times |
| `--wide` | none | widths for the multi-word identical-pairs check, `2^16` states each |

`cross_check.py` applies one matvec of each kernel and reports the relative max difference against
`"onthefly"`, with the pair count and how many groups found any pair.

| flag | default | meaning |
| --- | --- | --- |
| `--num-qubits` | 100 | n |
| `--log2-sizes` | `20 23` | subspace sizes, as `log2(N)` |
| `--patterns` | `type1 type2` | field patterns |
| `--fillers` | 64 | filler slots left at the end |
