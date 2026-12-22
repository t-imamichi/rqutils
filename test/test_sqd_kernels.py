"""Tests for :mod:`rqutils.sqd`'s building blocks: diagonals, source-index search, uniquification
and the matvec kernels. Organized by defect, like ``test_sqd.py``.
"""

import dataclasses
import functools
import warnings
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    DENSE_MATVECS,
    SPARSE_MATVECS,
    apply_h_inputs,
    apply_h_kwargs,
    eigval_of,
    lowest_projected,
    mixed_real_complex,
    pack_padded,
    real_pauli_strings,
    unique_states,
)

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import Matvec, apply_h, get_xsource, hproj, run_sqd, sqd, uniquify_states
from rqutils.sqd._dense import _bucket_args, _pack_scanned
from rqutils.sqd._solve import _SPARSE, _group_parts
from rqutils.sqd._sparse import (
    _CHUNK,
    _GPU_PAIRS_CHUNK,
    _SPARSE_KERNELS,
    _apply_bcsr,
    _apply_pairs,
    _bcsr_operator,
    _chunk,
    _group_pairs,
    _padded,
    _pair_xsources,
    _search_pairs,
    _size_class,
    _sparse_operator,
)
from rqutils.sqd._states import _is_lex_sorted, _pack_state_keys, _pad_states

# Every keyword `apply_h_kwargs` may ask for, so a caller with no real arrays can fill them all.
_APPLY_H_ARRAY_KEYS = (
    "xsources",
    "xsignatures",
    "zsignatures",
    "diagonals",
    "coeffs",
)


class TestGetXsource:
    """``get_xsource`` finds, for each state, the index of ``state ^ xsignature``."""

    def test_partner_indices_and_absent_marker(self):
        """A partner outside the subspace must be ``-1``, which the matvec turns into a zero.

        Also pins the bit alignment between a padded Hamiltonian signature and padded states: an
        off-by-one there sends every matrix element to the wrong column, which is exactly the
        ``hproj`` bug in :class:`TestHproj`.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        states = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.uint8)
        states_u = uniquify_states(pack_padded(states), 3)
        # IIIX flips the last qubit: state 0 <-> state 1, and state 2's partner is absent.
        hamiltonian = PauliSumXZ.from_paulisum((["IIIX"], [1.0]))
        assert np.array_equal(np.asarray(get_xsource(hamiltonian.x[0], states_u)), [1, 0, -1])
        # XIII flips the first qubit: state 0 <-> state 2, and state 1's partner is absent.
        hamiltonian = PauliSumXZ.from_paulisum((["XIII"], [1.0]))
        assert np.array_equal(np.asarray(get_xsource(hamiltonian.x[0], states_u)), [2, -1, 0])

    @pytest.mark.parametrize("num_qubits", [6, 7, 8, 15, 16, 23, 24, 55, 63, 64, 71, 80])
    def test_matches_dense_partner_map_across_byte_widths(self, num_qubits):
        """Defect: a source-index array that is a *permutation* of the right answer.

        ``get_xsource`` is a binary search into a lex-sorted ``S``, with a ``uint64``-key fast path
        for ``B <= 8`` bytes and a lexicographic fallback beyond. Two ways that goes wrong silently:

        - Packing bytes in the wrong significance order makes integer order disagree with row lex
          order, so the search lands on a *different but valid* index. Every consumer still gets a
          finite number and the projected matrix stays symmetric.
        - At ``B > 8`` a ``uint64`` key cannot hold the row, so distinct states alias onto one key
          and unrelated states are reported as partners. This is why the width boundary is a
          correctness check and not a tuning knob.

        The reference is a dict from state bytes to row index, built with plain Python -- it shares
        no code with the packing, the search, or the sort the search replaced. The parametrization
        straddles every byte boundary the packing crosses: ``n+1`` at 7/8/9 bits, 15/16/17, and the
        ``B = 8`` -> ``B = 9`` transition at ``n = 63``/``64`` where the fast path must hand over to
        the fallback.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        rng = np.random.default_rng(num_qubits)
        # The subspace is CONSTRUCTED to be partly closed under flipping the last qubit, not sampled
        # and hoped over (see the low-weight label below for why a sampled one passes vacuously).
        # Variation is concentrated in the TRAILING bytes so the leading 8 bytes collide across
        # states -- that is what makes a truncating uint64 key alias distinct states, the ``B > 8``
        # failure this parametrization exists to catch. Note the orientation: ``packbits`` fills from
        # the most significant end and the pad bit is at position 0, so *low* qubit indices land in
        # the *leading* bytes, the reverse of the little-endian qubit numbering.
        nvary = min(num_qubits, 12)
        base = np.zeros((200, num_qubits), dtype=np.uint8)
        base[:, num_qubits - nvary :] = rng.integers(0, 2, size=(200, nvary), dtype=np.uint8)
        # Include each state's last-qubit partner for half the rows, so partners both exist (those)
        # and are absent (the rest).
        partners = base[: base.shape[0] // 2].copy()
        partners[:, -1] ^= 1
        states = np.unique(np.concatenate([base, partners], axis=0), axis=0)
        states_p = pack_padded(states)
        states_u = np.asarray(uniquify_states(states_p, states_p.shape[0]))

        # Independent reference: explicit lookup table over the packed rows.
        row_of = {row.tobytes(): i for i, row in enumerate(states_u)}

        # At least one signature must have partners that genuinely EXIST in the subspace, or the
        # expected answer is "-1 everywhere" and any implementation returning nothing agrees with
        # it. A random wide signature almost never has a partner in a sampled subspace, so include a
        # low-weight one -- flipping one of the last qubits keeps ~half the pairs inside a subspace
        # whose variation lives in those bits.
        low_weight = "I" * (num_qubits - 1) + "X"
        labels = [low_weight]
        labels += ["".join(rng.choice(list("IXYZ"), size=num_qubits)) for _ in range(2)]
        hamiltonian = PauliSumXZ.from_paulisum((labels, [1.0] * len(labels)))
        # Guard the guard: if no signature couples anything, this test proves nothing.
        n_present = max(
            int(np.sum(np.asarray(get_xsource(np.asarray(xs), states_u)) >= 0))
            for xs in hamiltonian.x
        )
        assert n_present > 0, (
            f"n={num_qubits}: no signature has any partner in the subspace, so the expected "
            "answer is -1 everywhere and this test cannot distinguish implementations"
        )

        for xsig in hamiltonian.x:
            got = np.asarray(get_xsource(np.asarray(xsig), states_u))
            expected = np.array(
                [row_of.get(np.bitwise_xor(row, xsig).tobytes(), -1) for row in states_u],
                dtype=np.int32,
            )
            # Fill-in rows (all-255) have no source; both sides agree they are absent, but only the
            # sign is contractual there -- see the note in get_xsource's docstring.
            is_fill = states_u[:, 0] == 255
            assert np.array_equal(got[~is_fill], expected[~is_fill]), (
                f"n={num_qubits} B={states_u.shape[1]}: index array disagrees with the dense "
                f"partner map on {int(np.sum(got[~is_fill] != expected[~is_fill]))} valid rows"
            )
            assert np.all(got[is_fill] < 0), "fill rows must report no source"

    def test_absent_source_is_negative_not_wrapped(self):
        """Defect: an absent source that indexes a real vector entry instead of gathering zero.

        The contract consumers rely on is only that an absent source is *negative*, since
        ``apply_xgrp`` gathers with ``wrap_negative_indices=False``. A non-negative sentinel (0, or
        ``N``) would silently add a spurious matrix element. Pinned here because the sort-based
        implementation returned assorted negatives while the search returns exactly -1, so the
        *sign* is the invariant, not the value.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        # Single state whose IIIX partner (0001) is not in the subspace.
        states_u = uniquify_states(pack_padded(np.array([[0, 0, 0, 0]], dtype=np.uint8)), 1)
        hamiltonian = PauliSumXZ.from_paulisum((["IIIX"], [1.0]))
        got = np.asarray(get_xsource(hamiltonian.x[0], states_u))
        assert got[0] < 0, f"absent source must be negative, got {got[0]}"

    def test_wide_rows_compare_most_significant_word_first(self):
        """Defect: word significance reversed on the ``B > 8`` path, giving a *permutation*.

        The wide path packs rows into ``ceil(B/8)`` uint64 words and compares them MSW-first. If the
        word loop runs LSW-first the search still terminates and still returns in-range indices, so
        the result is a plausible permutation rather than an error --  the same silent shape as the
        byte-order defect ``test_matches_dense_partner_map_across_byte_widths`` covers.

        That test does **not** catch this: its fixture concentrates variation in the trailing bytes,
        so the leading word rarely decides a comparison and MSW-first and LSW-first agree. This one
        forces disagreement. At ``B = 9`` the padding puts byte 0 alone in word 1 and bytes 1..8 in
        word 2, so a pair differing in *both* -- with byte 0 saying "less" and the tail saying
        "greater" -- is ordered one way by MSW-first and the other by LSW-first. Only MSW-first
        matches byte-wise lexicographic order, which is what ``states`` is sorted by and what
        ``get_xsource``'s binary search requires.

        Note the *padding end* is deliberately not pinned here: leading- and trailing-padding are
        both order-preserving (a constant left-shift is monotonic), so a mutation there is not a
        defect. See ``_pack_state_words``.
        """
        # Nine-byte rows (the n=64 width) so there are two words and the word axis exists at all.
        # Chosen so byte 0 and the tail disagree on order; the values matter, not which qubits they
        # correspond to.
        rows = np.array(
            [
                [1, 255, 255, 255, 255, 255, 255, 255, 255],
                [2, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.uint8,
        )
        rows[:, 0] &= 0x7F  # keep the pad bit clear so these are not read as fillers
        states_u = np.asarray(uniquify_states(rows, rows.shape[0]))
        assert not np.any(states_u[:, 0] >> 7), "fixture must contain no filler rows"

        # Independent reference: a dict over packed rows, sharing no code with the search.
        row_of = {row.tobytes(): i for i, row in enumerate(states_u)}
        # The signature that maps one row onto the other is just their XOR, so both sources exist
        # and a permuted answer is distinguishable from the right one.
        xsig = np.bitwise_xor(states_u[0], states_u[1])
        expected = np.array(
            [row_of.get(np.bitwise_xor(row, xsig).tobytes(), -1) for row in states_u],
            dtype=np.int32,
        )
        assert np.all(expected >= 0), (
            f"both partners must exist or this test cannot see a permutation: {expected}"
        )
        got = np.asarray(get_xsource(xsig, states_u))
        assert np.array_equal(got, expected), (
            f"expected {expected}, got {got} -- word comparison is not MSW-first, so integer word "
            "order disagrees with byte-wise row order"
        )


class TestUniquifyStates:
    """``uniquify_states`` sorts, deduplicates, and pads to a fixed size with 255 fillers."""

    def test_wide_rows_sort_on_every_word_not_just_the_first(self):
        """Defect: output not lex-sorted when rows share their leading uint64 word.

        The lexsort runs on ``ceil(B/8)`` packed words with ``num_keys`` equal to the word count. Drop
        it to 1 and only the most significant word orders the rows, so any group sharing that word
        comes back in arbitrary order. Nothing raises: the array is still the right shape, still
        contains every unique row, and still has its fillers in place -- but it is no longer sorted,
        which silently breaks the precondition ``get_xsource``'s binary search depends on.

        Existing coverage misses this because most fixtures vary the leading bytes, and a group has to
        share an entire 8-byte word before ``num_keys=1`` can reorder anything. At ``B = 13`` (the
        n=100 width) the first word holds byte 0 alone, so rows agreeing on byte 0 are exactly such a
        group.

        Asserting sortedness directly rather than comparing against a reference: this is the invariant
        the downstream search needs, and it is the thing that goes wrong.
        """
        nbytes = 13  # the n=100 packed width: two words, first holding byte 0 only
        # Four rows sharing byte 0 (hence the whole first word) and differing only in the last byte,
        # deliberately supplied out of order.
        rows = np.zeros((4, nbytes), dtype=np.uint8)
        rows[:, 0] = 1
        rows[:, nbytes - 1] = [9, 3, 7, 1]
        got = np.asarray(uniquify_states(rows, rows.shape[0]))

        tails = [int(r[nbytes - 1]) for r in got]
        assert sorted(tails) == [1, 3, 7, 9], f"every input row must survive, got {tails}"
        assert tails == sorted(tails), (
            f"output must be lex-sorted, got trailing bytes {tails} -- the lexsort is not keyed on "
            "every packed word, so rows sharing the leading word come back unordered and "
            "get_xsource's binary search sees unsorted input"
        )

    def test_dedupes_and_marks_fillers(self):
        """Filler slots must be detectable via ``states_u[:, 0] >> 7``.

        That marker is what lets ``run_sqd`` keep fillers out of the argmin and out of the initial
        vector; if fillers were indistinguishable from real states the solver could place weight
        outside the subspace.
        """
        states = np.array([[0, 1], [1, 0], [0, 1], [1, 1]], dtype=np.uint8)
        states_p = pack_padded(states)
        num_unique = len(np.unique(states_p, axis=0))
        assert num_unique == 3
        out = np.asarray(uniquify_states(states_p, 6))
        assert out.shape[0] == 6
        real = out[(out[:, 0] >> 7) == 0]
        assert real.shape[0] == num_unique
        assert np.array_equal(real, np.unique(states_p, axis=0)), "real slots must be sorted-unique"
        assert np.all(out[(out[:, 0] >> 7) == 1] == 255)


class TestUint64KeyWidthBoundary:
    """``_pack_state_keys`` must reject ``B > 8`` rather than silently aliasing distinct states.

    ``get_xsource`` selects a ``uint64``-key search for ``B <= 8`` and an explicit lexicographic
    search beyond, and that dispatch is correct -- so there is no live wrong answer through the public
    path. What was missing is the guard at the packing function itself. Its docstring said "Only valid
    while ``B <= 8``; :func:`get_xsource` checks that before calling", which is a *comment*: nothing
    enforced it, and ``NOTES.md`` calls the limit "a correctness limit" while
    ``markdown/scaling-pocs.md`` calls it "a hard correctness boundary, asserted rather than documented".
    It was in fact neither asserted nor enforced.

    The failure is worse than truncation. Byte 0 is the most significant, so at ``B = 9`` its shift is
    ``8 * (9 - 1) = 64`` bits on a ``uint64`` -- the byte vanishes entirely rather than being
    coarsened, destroying lex order rather than merely weakening it. Measured: two 9-byte rows
    differing *only* in byte 0 both pack to key ``0``, as does an all-zero row.

    ``B = 9`` is reachable: ``B = ceil((n + 1) / 8)``, so ``n >= 64`` crosses it, and
    ``markdown/scaling-pocs.md`` measures at ``n = 64`` and beyond.

    The wrapper-type fix ``markdown/gotchas.md`` proposes (encoding width in item 7's packed-states type)
    is deferred, so this is defence-in-depth on a private function: it converts a silent wrong answer
    into a raise for anyone who reaches past ``get_xsource``.
    """

    @pytest.mark.parametrize("nbytes", [9, 10, 16])
    def test_wide_rows_raise(self, nbytes):
        with pytest.raises(ValueError, match="8 bytes|uint64|width"):
            _pack_state_keys(np.zeros((2, nbytes), dtype=np.uint8))

    def test_the_aliasing_it_prevents_is_real(self):
        """The premise, at the widest legal width, so the guard is not protecting a non-problem.

        Rather than call the guarded function, reproduce its arithmetic at ``B = 9`` to show that
        byte 0's 64-bit shift loses the byte outright.
        """
        shifts = np.array([8 * (9 - 1 - i) for i in range(9)], dtype=np.uint64)
        distinct = np.zeros((1, 9), dtype=np.uint8)
        distinct[0, 0] = 1
        allzero = np.zeros((1, 9), dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            key_a = (distinct.astype(np.uint64) << shifts).sum(axis=1)
            key_b = (allzero.astype(np.uint64) << shifts).sum(axis=1)
        assert key_a[0] == key_b[0], (key_a, key_b)

    @pytest.mark.parametrize("nbytes", [1, 2, 4, 8])
    def test_legal_widths_still_pack_and_preserve_lex_order(self, nbytes):
        """The guard must not narrow the fast path, and the keys must stay order-preserving."""
        rng = np.random.default_rng(20260825)
        rows = np.unique(rng.integers(0, 128, size=(64, nbytes), dtype=np.uint8), axis=0)
        rows = rows[np.lexsort(rows.T[::-1])]
        keys = np.asarray(_pack_state_keys(rows))
        assert keys.shape == (rows.shape[0],)
        # Lex order on rows must equal integer order on keys -- the whole point of the packing.
        assert np.all(np.diff(keys) > 0), keys

    def test_get_xsource_still_handles_both_sides_of_the_boundary(self):
        """The public path is unaffected: 8 bytes takes the fast path, 9 the lexicographic one."""
        from rqutils.paulis.symplectic import PauliSumXZ

        for num_qubits in (63, 64):  # B = 8 and B = 9
            hamiltonian = PauliSumXZ.from_paulisum((["X" + "I" * (num_qubits - 1)], [1.0]))
            states = np.zeros((2, num_qubits), dtype=np.uint8)
            states[1, 0] = 1
            states_p = np.asarray(PauliSumXZ.pack_states(states))
            states_u = uniquify_states(states_p, 2)
            sources = np.asarray(get_xsource(hamiltonian.x[0], states_u))
            assert sources.shape == (2,), (num_qubits, sources)
            # The X flips the character-0 qubit, so the two states are each other's source.
            assert sorted(sources.tolist()) == [0, 1], (num_qubits, sources)


class TestSingleFillerRow:
    """``_is_lex_sorted`` must reject *one* filler row, not just two or more.

    The parity hole ``markdown/gotchas.md`` item 14 names. Filler slots are all-``255`` rows, so **two**
    are duplicates and fail the strictness test -- which is what ``_is_lex_sorted``'s docstring
    claimed made it reject padded input "by design". But a **single** filler row is still strictly
    increasing and passed. Measured: ``uniquify_states(..., 3)`` on a 2-state subspace gives
    ``[[32], [64], [255]]``, and ``_is_lex_sorted`` returned True on it while returning False for the
    4-slot version. The guard rejected the easy case and admitted the hard one.

    ``hproj`` has no filler-masking step, so that row becomes a spurious basis state in the dense
    ``[N, N]`` projection: one row and column too large, still symmetric, plausible wrong eigenvalue.
    Measured end to end -- **-1.118034 against a true -1.0**.

    Note item 1's binary check cannot cover this. Unpacking a ``255`` filler at n=2 yields ``[1, 1]``,
    a perfectly legitimate binary state, so a caller who round-trips through ``unpack_states`` gets a
    silently enlarged subspace. The guard has to sit on the *packed* side, where ``255`` is
    unambiguous because ``pack_states`` makes byte 0 of every genuine state ``< 128``.
    """

    def test_one_filler_row_is_rejected(self):
        from rqutils.paulis.symplectic import PauliSumXZ

        states = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        padded = np.asarray(uniquify_states(PauliSumXZ.pack_states(states), 3))
        assert padded[-1, 0] == 255, "fixture must actually contain one filler row"
        assert not _is_lex_sorted(padded)

    def test_duplicate_rows_are_rejected(self):
        """Duplicate rows must be rejected, on filler-free input so the filler branch is not what does it.

        Was ``test_two_filler_rows_are_still_rejected``, using two all-255 rows -- which the high-bit
        filler check rejects first, making it a second copy of
        :meth:`test_one_filler_row_is_rejected`. This fixture keeps byte 0 < 128 so the rejection has
        to come from the sortedness pass instead.

        Note the ``np.all(np.any(differs, axis=1))`` line it reaches is an **early-out, not an
        independent guard**: for a duplicate pair the final ``lhs < rhs`` comparison is False too, so
        disabling the early-out leaves the suite green (measured). Nothing to pin there -- the
        behaviour is what this asserts.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        duplicated = np.asarray(PauliSumXZ.pack_states(np.array([[0, 1], [0, 1]], dtype=np.uint8)))
        assert duplicated[-1, 0] < 128, "fixture must clear the filler branch to reach sortedness"
        assert not _is_lex_sorted(duplicated)

    def test_unpack_states_silently_launders_a_filler_into_a_real_state(self):
        """A *separate* hazard, recorded rather than fixed here -- and not reachable by this guard.

        ``unpack_states`` destroys the filler marker: ``255`` unpacks to ``[1, 1]`` and repacks to
        ``96``, not ``255``. So a caller who round-trips a padded ``uniquify_states`` result hands
        ``hproj`` three *legitimately* distinct, sorted, filler-free states and gets a 3x3 projection
        where 2x2 was meant. ``_is_lex_sorted`` cannot catch that and should not try -- by then the
        input really is a valid subspace, one state too large.

        Pinned so the boundary of the filler fix is explicit: it protects callers passing **packed**
        arrays, which is the form ``uniquify_states`` returns and the form the marker survives in.
        Slice with ``~_is_filler(states)`` before unpacking.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        states = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        padded = np.asarray(uniquify_states(PauliSumXZ.pack_states(states), 3))
        unpacked = PauliSumXZ.unpack_states(padded, 2)
        repacked = np.asarray(PauliSumXZ.pack_states(unpacked))
        assert padded[-1, 0] == 255 and repacked[-1, 0] == 96, (padded, repacked)
        # Accepted, because it genuinely is a valid 3-state subspace by this point.
        assert hproj((["ZI", "XI"], [1.0, 0.5]), unpacked, unique_states=True).shape == (3, 3)

    def test_hproj_cannot_reach_this_guard_and_that_is_dimension_independent(self):
        """The guard's real boundary, which two reviewers were right to question.

        An earlier version of this test asserted ``not _is_lex_sorted(padded)`` -- a byte-for-byte
        repeat of :meth:`test_one_filler_row_is_rejected` that never called ``hproj``, while its name
        and docstring claimed end-to-end coverage.

        Trying to write the honest version showed the coverage cannot exist. ``hproj`` packs
        internally, so it only ever sees packed-from-unpacked rows -- and ``pack_states`` inserts the
        pad bit at position 0, making byte 0 of *every* genuine state ``< 128`` by construction. So an
        all-ones unpacked row repacks to 127, never 255: the round trip launders a filler into a
        legitimate state at every width, not just at ``n = 2``. ``hproj`` therefore receives a valid
        subspace one state too large, and no check on its input could tell.

        The filler guard protects callers who hand an already-packed array to ``_is_lex_sorted`` --
        the form ``uniquify_states`` returns and the only form in which the marker survives.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        for num_qubits in (2, 8, 16):
            states = np.zeros((2, num_qubits), dtype=np.uint8)
            states[1, 0] = 1
            padded = np.asarray(uniquify_states(PauliSumXZ.pack_states(states), 3))
            assert padded[-1, 0] == 255, (num_qubits, padded)
            repacked = np.asarray(
                PauliSumXZ.pack_states(PauliSumXZ.unpack_states(padded, num_qubits))
            )
            assert repacked[-1, 0] < 128, (num_qubits, repacked)

    def test_genuine_sorted_input_is_still_accepted(self):
        """The guard must not reject a legitimately sorted, unique, filler-free basis."""
        from rqutils.paulis.symplectic import PauliSumXZ

        states = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.uint8)
        assert _is_lex_sorted(np.asarray(PauliSumXZ.pack_states(states)))
        assert hproj((["ZI", "XI"], [1.0, 0.5]), states, unique_states=True).shape == (3, 3)

    def test_an_all_ones_state_is_not_mistaken_for_a_filler(self):
        """``[1, 1, ...]`` is a legitimate state; only the *packed* 255 marks a filler.

        At n=7 a genuine all-ones row packs to byte 0 = 127 (the pad bit keeps it under 128), so the
        high-bit test distinguishes them. This is why the check belongs on the packed side.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        all_ones = np.ones((1, 7), dtype=np.uint8)
        packed = np.asarray(PauliSumXZ.pack_states(all_ones))
        assert packed[0, 0] == 127, packed
        assert _is_lex_sorted(packed)


class TestApplyHArrayRoles:
    """``apply_h`` rejects an array passed under the wrong *name*, where dtype can tell.

        Going keyword-only removed *mispairing* -- declaring one strategy while having packed the arrays
        for another -- but not *misnaming*: ``apply_h(vec, xsources=x)`` where ``x`` is a signature array
        was still accepted. ``markdown/spinchain/rqutils-requests.md`` concedes that residue is "much smaller... but it
        is not zero".

    ``apply_h``'s own docstring records why a **shape** assertion cannot close it, and that is
        correct: at ``n = 15`` (2 bytes) with a 2-state subspace, X signatures and X sources are *both*
        exactly ``(2, 2)``. That counterexample is pinned by
        :meth:`TestMatvecKernels.test_shape_assertion_would_not_have_closed_this`, which also
        asserts the dtype difference this fix relies on -- rather than rebuilding the fixture here.

        What the docstring generalized too far is "naming was the only fix available". **Dtype
        discriminates precisely where shape collides**, and structurally rather than by luck: packed
        signatures are ``uint8`` (``np.packbits`` output) while source indices are ``int32`` positions
        carrying ``-1`` as the absent marker -- a ``uint8`` cannot hold ``-1``, so the two dtypes cannot
        converge. Same for ``diagonals`` (inexact) against ``zsignatures`` (``uint8``).

        Still not closed, and deliberately not claimed: swapping two arrays of the *same* role class --
        ``xsignatures`` for ``zsignatures``, say, both ``uint8`` -- remains undetectable here.
    """

    def test_signatures_passed_as_xsources_raise(self):
        """The exact misnaming the residue names: packed signatures under ``xsources=``."""
        from rqutils.paulis.symplectic import PauliSumXZ

        hamiltonian = PauliSumXZ.from_paulisum((["XZ"], [1.0]))
        vec = np.ones(2)
        with pytest.raises(ValueError, match="xsources"):
            apply_h(
                vec,
                xsources=hamiltonian.x,  # uint8 signatures where int32 indices are meant
                diagonals=np.zeros(2),
            )

    def test_sources_passed_as_xsignatures_raise(self):
        from rqutils.paulis.symplectic import PauliSumXZ

        hamiltonian = PauliSumXZ.from_paulisum((["XZ"], [1.0]))
        states = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        states_u = uniquify_states(PauliSumXZ.pack_states(states), 2)
        xsources = np.asarray(get_xsource(hamiltonian.x[0], states_u))[None]
        with pytest.raises(ValueError, match="xsignatures= expects"):
            apply_h(
                np.ones(2),
                xsignatures=xsources,  # int32 indices where uint8 signatures are meant
                zsignatures=hamiltonian.z,
                coeffs=hamiltonian.c,
                states=states_u,
            )

    def test_signatures_passed_as_diagonals_raise(self):
        """``diagonals`` is inexact; ``uint8`` there is a misnamed signature array."""
        from rqutils.paulis.symplectic import PauliSumXZ

        hamiltonian = PauliSumXZ.from_paulisum((["XZ"], [1.0]))
        states = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        states_u = uniquify_states(PauliSumXZ.pack_states(states), 2)
        xsources = np.asarray(get_xsource(hamiltonian.x[0], states_u))[None]
        with pytest.raises(ValueError, match="diagonals"):
            apply_h(np.ones(2), xsources=xsources, diagonals=hamiltonian.z[0])

    @pytest.mark.parametrize("matvec", DENSE_MATVECS)
    def test_every_valid_input_set_is_still_accepted(self, matvec):
        """The guard must not reject any of the three the kernel implements."""
        arrays = apply_h_inputs(np.random.default_rng(20260825))
        got = np.asarray(
            apply_h(
                arrays["vector"],
                states=arrays["states_u"],
                **apply_h_kwargs(matvec, arrays),
            )
        )
        expected = arrays["matrix"] @ arrays["vector"]
        assert np.abs(got - expected).max() < 1e-10


class TestMatvecKernels:
    """The matvec kernels, checked directly against a dense matrix-vector product."""

    def test_apply_h_matches_dense(self):
        """``apply_h`` (no caching) is the reference kernel the cached ones must match."""
        p = apply_h_inputs(np.random.default_rng(20260804), num_terms=5)
        got = np.asarray(
            apply_h(
                p["vector"],
                xsignatures=p["xsignatures"],
                zsignatures=p["zsignatures"],
                coeffs=p["coeffs"],
                states=p["states_u"],
            )
        ).real
        assert np.abs(got - p["matrix"] @ p["vector"]).max() < 1e-12

    @pytest.mark.parametrize("matvec", DENSE_MATVECS)
    def test_every_matvec_matches_dense(self, matvec):
        """Every resolution path of the unified kernel, each against the dense product.

        The risk in one ``matvec``-indexed kernel is a mis-wired argument slot -- feeding a Z
        signature where a coefficient belongs, say -- which would still produce a plausible finite
        vector. Checking every kernel against ``project_dense`` (an independent Kronecker
        construction) rather than against the other kernels is what catches it: cross-kernel
        agreement alone would pass if all of them broke identically.
        """
        p = apply_h_inputs(np.random.default_rng(20260805))
        kwargs = apply_h_kwargs(matvec, p)
        needs_states = matvec != "tables"
        got = np.asarray(
            apply_h(p["vector"], states=p["states_u"] if needs_states else None, **kwargs)
        ).real
        assert np.abs(got - p["matrix"] @ p["vector"]).max() < 1e-12

    @pytest.mark.parametrize(
        "names",
        [
            ("xsignatures", "zsignatures", "coeffs"),
            ("xsources", "zsignatures", "coeffs"),
            ("xsources", "diagonals"),
        ],
    )
    def test_keyword_form_matches_dense_for_every_combination(self, names):
        """The keyword form covers all three strategies and each still matches a dense reference.

        The keyword names are the only thing selecting the strategy here, so this is what pins the
        keyword-to-kernel pairing inside ``apply_h``. A mis-resolved name there would route a
        call to the wrong branch and produce a plausible finite vector, exactly the failure mode
        :meth:`test_every_matvec_matches_dense` exists for -- so the reference is dense here too,
        not the positional form (agreeing with a sibling that is wrong the same way proves nothing).
        """
        p = apply_h_inputs(np.random.default_rng(20260805))
        kwargs = {name: p[name] for name in names}
        got = np.asarray(apply_h(p["vector"], states=p["states_u"], **kwargs)).real
        assert np.abs(got - p["matrix"] @ p["vector"]).max() < 1e-12

    @pytest.mark.parametrize(
        ("names", "match"),
        [
            (("zsignatures", "coeffs"), "exactly one of xsources="),
            (("xsignatures", "xsources", "diagonals"), "exactly one of xsources="),
            (("xsources", "coeffs"), "exactly one of diagonals="),
            (("xsources", "zsignatures", "diagonals", "coeffs"), "exactly one of diagonals="),
            (("xsources", "zsignatures"), "requires coeffs="),
            (("xsources", "diagonals", "coeffs"), "already folds in coeffs="),
        ],
    )
    def test_underspecified_or_overspecified_keyword_calls_raise(self, names, match):
        """Every way of not naming exactly one X source and one diagonal strategy must raise.

        This is the substance of the change: the three valid combinations become the only *constructible*
        ones. Under the positional form each of these was either a silent wrong answer or an opaque
        failure deep inside the scan; here they fail at the call site before any array is read.
        """
        p = apply_h_inputs(np.random.default_rng(20260805))
        kwargs = {name: p[name] for name in names}
        with pytest.raises(ValueError, match=match):
            apply_h(p["vector"], states=p["states_u"], **kwargs)

    def test_removed_combinations_raise(self):
        """``xsignatures=`` with ``diagonals=`` was ``(0, 2)``, and ``diag_signs=`` was ``(*, 1)``.

        ``(0, 2)`` must raise naming its replacement rather than run a dominated level; ``diag_signs=``
        is no longer a parameter, so it is a ``TypeError`` like any unknown keyword.
        """
        p = apply_h_inputs(np.random.default_rng(20260805))
        with pytest.raises(ValueError, match="requires xsources=.*dominated by"):
            apply_h(
                p["vector"],
                xsignatures=p["xsignatures"],
                diagonals=p["diagonals"],
                states=p["states_u"],
            )
        with pytest.raises(TypeError, match="diag_signs"):
            apply_h(
                p["vector"],
                xsources=p["xsources"],
                diag_signs=np.zeros((1, 1), dtype=np.uint8),  # ty: ignore[unknown-argument]
                coeffs=p["coeffs"],
                states=p["states_u"],
            )

    def test_no_arrays_at_all_raises(self):
        """Naming nothing names what is missing, rather than failing somewhere downstream."""
        with pytest.raises(ValueError, match="exactly one of xsources= or xsignatures="):
            apply_h(np.zeros(4))

    @pytest.mark.parametrize("matvec", DENSE_MATVECS)
    def test_pack_scanned_arity_matches_what_the_kernel_unpacks(self, matvec):
        """The packer's arity is a contract with the kernel, and it is shared by two callers.

        ``_apply_h_kernel``'s scan body reads ``val[2]`` only when ``matvec != "tables"``, so the
        3-tuple/2-tuple split is a real contract: the two kernels that *compute* a diagonal need
        the coefficients, the one that reads a precomputed diagonal must not carry them.

        Asserted directly because the end-to-end tests do **not** catch a violation. Mutation-tested:
        forcing the 3-tuple for every kernel leaves all of `test_sqd.py` green, because the extra
        element is scanned and then ignored -- wasted work per group rather than a wrong number. That
        makes it invisible to any value assertion, and it is exactly the kind of silent drift the
        shared packer exists to prevent now that ``run_sqd`` and ``apply_h`` both depend on it.
        """
        marker = np.zeros(1)
        packed = _pack_scanned(matvec, marker, marker, marker)
        expected = 2 if matvec == "tables" else 3
        assert len(packed) == expected, (
            f"matvec={matvec!r} packed a {len(packed)}-tuple; the kernel expects {expected} "
            "(coeffs are carried only by the kernels that compute a diagonal)"
        )

    def test_shape_assertion_would_not_have_closed_this(self):
        """Records *why* the fix is naming rather than a per-branch shape check.

        A shape assertion is the obvious cheap mitigation and was proposed as one: X sources are
        ``(n_groups, n_states)`` while X signatures are ``(n_groups, n_bytes)``, so the trailing
        dimension "already distinguishes them". It does not, and this test pins the counterexample so
        nobody re-derives the shortcut: at ``n = 15`` the signatures are 2 bytes wide, so a 2-state
        subspace makes both arrays exactly ``(2, 2)``. Only the dtype differs, which is an
        implementation detail of ``get_xsource`` rather than a contract.
        """
        from rqutils.paulis.symplectic import PauliSumXZ

        num_qubits = 15
        strings = ["X" * 3 + "I" * 12, "I" * 4 + "ZZ" + "I" * 9]
        hamiltonian = PauliSumXZ.from_paulisum((strings, [0.5, -0.3]))
        states = np.array(
            [[int(b) for b in format(c, f"0{num_qubits}b")] for c in (0, 7)], dtype=np.uint8
        )
        states_u = uniquify_states(pack_padded(states), states.shape[0])
        xsources = np.stack([np.asarray(get_xsource(x, states_u)) for x in hamiltonian.x])

        assert hamiltonian.x.shape == xsources.shape == (2, 2), (
            "the counterexample requires the signature and index arrays to collide in shape; "
            f"got {hamiltonian.x.shape} and {xsources.shape}"
        )
        # The discriminator a shape check cannot provide, and the premise `_check_array_role` rests
        # on: uint8 packed signatures against int32 positions, which cannot converge because a uint8
        # cannot hold the -1 absent marker. Asserted on the same fixture rather than in a second copy
        # of it (see TestApplyHArrayRoles).
        assert hamiltonian.x.dtype != xsources.dtype, (hamiltonian.x.dtype, xsources.dtype)

    @pytest.mark.parametrize("matvec", ["onthefly", "indices"])
    def test_omitting_states_raises(self, matvec):
        """Only ``"tables"`` can run without the state list; the rest must say so.

        ``"tables"`` reads neither signature array, which is what lets a caller drop S after caching.
        For the other two, a missing S would otherwise surface as an opaque failure deep inside
        ``get_xsource``/``get_diagonal``.
        """
        # Shapes are irrelevant here -- the guard fires before any array is read -- so one dummy
        # stands in for every name the kernel asks for.
        dummy = np.zeros((1, 1), dtype=np.uint8)
        kwargs = apply_h_kwargs(matvec, dict.fromkeys(_APPLY_H_ARRAY_KEYS, dummy))
        with pytest.raises(ValueError, match="states is required"):
            apply_h(np.zeros(4), states=None, **kwargs)

    def test_fully_cached_level_matches_dense(self):
        """``"tables"``, the fully-precomputed kernel, against a dense reference.

        Overlaps :meth:`test_every_matvec_matches_dense` by design, and is kept separate because
        this kernel is the special case: with both the source indices and the diagonals precomputed it
        reads neither signature array, so it can run with ``states=None``. That makes it the positive
        control for the guard :meth:`test_omitting_states_raises` exercises from the other side --
        here passing None must *not* raise, and the answer must still match the dense projection.
        Fixing the input rather than parametrizing keeps that pin stable as the grid test's
        parametrization changes.
        """
        p = apply_h_inputs(np.random.default_rng(20260804), num_terms=5)
        got = np.asarray(
            apply_h(p["vector"], xsources=p["xsources"], diagonals=p["diagonals"], states=None)
        ).real
        assert np.abs(got - p["matrix"] @ p["vector"]).max() < 1e-12


class TestRealGroupSplit:
    """``run_sqd`` scans the real X groups with float64 coefficients and the complex rest separately.

    One odd-Y term makes ``.c`` complex128 for every group (``NOTES.md``, "sqd: real X groups scanned
    as float64"). The unsplit arm is the same Hamiltonian with ``num_real_groups=0``.
    """

    @staticmethod
    def split_and_unsplit():
        strings, coeffs, states = mixed_real_complex(np.random.default_rng(3))
        split = PauliSumXZ.from_paulisum((strings, coeffs))
        unsplit = dataclasses.replace(split, num_real_groups=0)
        assert [len(_group_parts(h)) for h in (split, unsplit)] == [2, 1], "one arm must not split"
        return split, unsplit, states

    def test_split_matches_unsplit(self):
        """Bit-identical on jax 0.11, 1 ulp apart on 0.12.1; casting complex groups real moves the eigenvalue 1.7."""
        split, unsplit, states = self.split_and_unsplit()
        a, b = (sqd(h, states, matvec=Matvec.TABLES) for h in (split, unsplit))
        assert a[0] == pytest.approx(b[0], rel=1e-14, abs=0)
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-13)

    def test_tables_caches_the_real_diagonals_in_float64(self):
        """8 B per state per real group less temp: the split is taken, not just computed."""
        split, unsplit, states = self.split_and_unsplit()
        size = 4096
        states_p = _pad_states(split.pack_states(states), size)
        temp = [
            run_sqd.lower(h, states_p, size, False, matvec=Matvec.TABLES)  # ty: ignore[missing-union-attribute]
            .compile()
            .memory_analysis()
            .temp_size_in_bytes
            for h in (unsplit, split)
        ]
        assert temp[0] - temp[1] >= 0.9 * 8 * split.num_real_groups * size, temp

    @pytest.mark.parametrize("matvec", [Matvec.ONTHEFLY, Matvec.INDICES])
    def test_other_kernels_do_not_split(self, matvec):
        """Only ``TABLES`` splits: it slowed ``INDICES`` to 0.92x on one Hamiltonian."""
        split, unsplit, states = self.split_and_unsplit()
        states_p = _pad_states(split.pack_states(states), 64)
        hlo = [
            run_sqd.lower(h, states_p, 64, False, matvec=matvec).as_text() for h in (split, unsplit)
        ]
        assert hlo[0] == hlo[1]


def sparse_fixture(kind, rng):
    """``(strings, coeffs, states)`` for one coefficient layout of :class:`TestSparseKernels`."""
    strings = {
        "real": real_pauli_strings(5, 8, rng),
        # Odd-Y strings make their groups complex; "XXIII" and "IIZZI" stay real.
        "mixed": ["ZIIII", "XXIII", "YZIII", "IXYII", "IIZZI", "IIIYY"],
        "none_real": ["ZIIII", "YIIII", "IYZII", "XYIII", "IIIYX"],
        "identity_only": ["ZIIII", "IZZII", "IIIZZ"],
    }[kind]
    states = unique_states(60, 5, rng)
    assert len(states) >= 20, "fixture needs 20 distinct states"
    return strings, rng.normal(size=len(strings)), states[:20]


def aligned_hops():
    """``(h, states)``: a 4-site XX+YY+ZZ chain on its full basis, 24 searched pairs of which 12 are nonzero."""
    strings = ["ZZII", "IZZI", "XXII", "YYII", "IXXI", "IYYI", "IIXX", "IIYY"]
    coeffs = [0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    states = np.array([[(k >> q) & 1 for q in range(4)] for k in range(16)], np.uint8)
    return PauliSumXZ.from_paulisum((strings, coeffs)), states


def sparse_operator_of(h, states, states_size, build=_sparse_operator):
    """``(states_u, operator)`` for unpacked ``states``, through :func:`sqd`'s own pipeline."""
    states_u = uniquify_states(_pad_states(pack_padded(states), states_size), states_size)
    return states_u, build(h, states_u)


def assert_matches_indices(apply, operator, h, states_u, num_states, rng):
    """``apply`` against ``"indices"``' product on an ``(N,)`` and a ``(2, N)`` vector."""
    xsources = np.stack([np.asarray(get_xsource(x, states_u)) for x in h.x])
    size = states_u.shape[0]
    vec = rng.normal(size=(2, size)) + 1j * rng.normal(size=(2, size))
    # Zero on fillers, as every solver vector is: there the dense identity group gathers the
    # first filler's entry rather than its own, a difference nothing can observe.
    vec[:, num_states:] = 0.0
    for v in (vec[0], vec):  # width-agnostic: (N,) and (k, N)
        want = apply_h(v, states=states_u, xsources=xsources, zsignatures=h.z, coeffs=h.c)
        got = apply(jnp.asarray(v), *operator)  # private: the solver passes jax arrays
        assert got.shape == v.shape
        assert np.abs(np.asarray(got) - np.asarray(want)).max() < 1e-11


class TestSparseKernels:
    """``"pairs"`` against ``"indices"``'s product, per coefficient layout.

    ``"pairs"`` applies ``conj(d)`` for the reverse direction; the layouts are all real, mixed, none real,
    and only the identity group (zero entries, one padding chunk).
    """

    KINDS = ("real", "mixed", "none_real", "identity_only")

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize("states_size", [20, 32])
    def test_product_matches_indices(self, kind, states_size):
        rng = np.random.default_rng(20260926)
        strings, coeffs, states = sparse_fixture(kind, rng)
        assert len(states) == 20, (
            "fixture must be exactly states_size=20 so that arm is filler-free"
        )
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, operator = sparse_operator_of(h, states, states_size)

        real = ~np.any(np.asarray(h.c).imag != 0, axis=1)[1:]
        expect = {
            "real": real.all(),
            "none_real": not real.any(),
            "mixed": 0 < real.sum() < len(real),
        }
        assert expect.get(kind, h.x.shape[0] == 1), f"{kind} fixture lost its layout: {real}"
        if kind == "identity_only":
            assert all(a.shape == (1, _CHUNK) for a in operator[1:]), "zero entries is one chunk"
        assert_matches_indices(_apply_pairs, operator, h, states_u, len(states), rng)

    @pytest.mark.parametrize("kind", KINDS)
    def test_sqd_energy_matches_indices(self, kind):
        """Energies only: another summation order shifts the trajectory, so iteration counts differ."""
        strings, coeffs, states = sparse_fixture(kind, np.random.default_rng(20260926))
        want = eigval_of(strings, coeffs, states, matvec=Matvec.INDICES)
        assert eigval_of(strings, coeffs, states, matvec=Matvec.PAIRS) == pytest.approx(
            want, abs=1e-10
        )

    def test_size_class_rounding(self):
        """Exact below 16, then ``m * 2**k`` with ``8 <= m < 16``: waste under 12.5%, at least 1."""
        counts = (0, 1, 8, 15, 16, 17, 18, 19, 33)
        assert [_size_class(c) for c in counts] == [1, 1, 8, 15, 16, 18, 18, 20, 36]
        for chunks in range(1, 5000):
            size = _size_class(chunks)
            shift = max(size.bit_length() - 4, 0)
            assert chunks <= size < chunks * 1.125 + 1
            assert size < 16 or 8 <= size >> shift < 16

    def test_one_shape_class_compiles_once(self, monkeypatch):
        """Two subspaces with different entry counts but equal operator shapes share the solve."""
        import rqutils.sqd._sparse as sparse_module

        monkeypatch.setattr(sparse_module, "_CHUNK", 16)  # so "pairs" spans several chunks too
        strings, coeffs, states = skewed_degree_fixture(np.random.default_rng(20260927))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_size = 64  # skewed_degree_fixture has 43 states
        by_shapes = {}
        for keep in range(20, len(states) + 1):
            _, operator = sparse_operator_of(h, states[:keep], states_size)
            entries = sum(int(np.count_nonzero(np.asarray(f))) for f in operator[3])
            shapes = tuple(a.shape for a in operator)
            by_shapes.setdefault(shapes, {}).setdefault(entries, states[:keep])
        shared = next(shapes for shapes, rows in by_shapes.items() if len(rows) >= 2)
        (count_a, first), (count_b, second) = list(by_shapes[shared].items())[:2]
        assert count_a != count_b, f"the pair must differ in entry count: {count_a}, {count_b}"
        other = next(next(iter(rows.values())) for s, rows in by_shapes.items() if s != shared)

        def compiles(rows):
            before = sparse_module._run_sparse._cache_size()
            sqd(h, rows, states_size=states_size, return_eigvec=False, matvec=Matvec.PAIRS)
            return sparse_module._run_sparse._cache_size() - before

        compiles(first)
        assert compiles(second) == 0, "a second subspace with the same operator shapes recompiled"
        assert compiles(other) == 1, "control: different operator shapes must compile afresh"

    def test_gpu_pairs_chunk(self, monkeypatch):
        """``"pairs"`` steps ``_GPU_PAIRS_CHUNK`` entries on a GPU, ``_CHUNK`` on a CPU: ``_CHUNK`` under-filled
        a GH200 (2.71x/1.37x per iteration at ``2^20``/``2^22``) and is a CPU's optimum (``poc/sparse/tune.md``).
        """
        import rqutils.sqd._sparse as sparse_module

        assert _GPU_PAIRS_CHUNK > _CHUNK
        assert _chunk() == _CHUNK, "the CPU keeps _CHUNK"
        monkeypatch.setattr(sparse_module.jax, "default_backend", lambda: "gpu")
        assert _chunk() == _GPU_PAIRS_CHUNK

    def test_zero_factor_pairs_are_not_stored(self):
        """XX+YY cancels on aligned spins; storing those zeros cost 1.18-1.59x per solve on CPU.

        Without :func:`_nonzero_pairs` this fixture stores 24 entries for ``hproj``'s 12 nonzero ones.
        """
        h, states = aligned_hops()
        states_u, operator = sparse_operator_of(h, states, 16)
        stored = int(np.count_nonzero(np.asarray(operator[1]) != np.asarray(operator[2])))
        dense = hproj(h, states).toarray()
        assert stored == np.count_nonzero(np.triu(dense, 1)) == 12, stored
        assert np.all(np.asarray(operator[3])[np.asarray(operator[1]) != np.asarray(operator[2])])
        assert_matches_indices(
            _apply_pairs, operator, h, states_u, len(states), np.random.default_rng(1)
        )

    def test_operator_follows_chunk(self, monkeypatch):
        """The build lays entries out in ``_chunk()``-wide rows, and the product does not move."""
        import rqutils.sqd._sparse as sparse_module

        monkeypatch.setattr(sparse_module, "_chunk", lambda: 64)
        rng = np.random.default_rng(20261002)
        strings, coeffs, states = sparse_fixture("mixed", rng)
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, operator = sparse_operator_of(h, states, 32)
        assert all(a.shape[-1] == 64 for a in operator[1:]), [a.shape for a in operator[1:]]
        assert_matches_indices(_apply_pairs, operator, h, states_u, len(states), rng)

    def test_entry_count_guard_counts_stored_entries(self, monkeypatch):
        """The int32 guard counts entries after the zero drop: it once counted 24 here, raising on 12 stored."""
        import rqutils.sqd._sparse as sparse_module

        h, states = aligned_hops()
        monkeypatch.setattr(sparse_module, "_MAX_STATES", 12)
        sparse_operator_of(h, states, 16)
        monkeypatch.setattr(sparse_module, "_MAX_STATES", 11)
        with pytest.raises(ValueError, match="12 entries"):
            sparse_operator_of(h, states, 16)

    def test_zero_filter_batches_do_not_move_the_operator(self, monkeypatch):
        """One group per :func:`_nonzero_pairs` call builds the operator that one call for all groups does.

        Every other fixture fits one batch, so only this one reaches the split across batches.
        """
        import rqutils.sqd._sparse as sparse_module

        rng = np.random.default_rng(20261002)
        strings, coeffs, states = sparse_fixture("mixed", rng)
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, whole = sparse_operator_of(h, states, 32)
        calls = mock.Mock(wraps=sparse_module._nonzero_mask)
        monkeypatch.setattr(sparse_module, "_FILTER_CHUNKS", 0)
        monkeypatch.setattr(sparse_module, "_nonzero_mask", calls)
        _, split = sparse_operator_of(h, states, 32)
        assert calls.call_count == h.x.shape[0] - int(h.identity_first), "one batch per group"
        assert all(
            np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(whole, split, strict=True)
        )
        assert_matches_indices(_apply_pairs, split, h, states_u, len(states), rng)

    def test_entry_count_guard(self):
        """Raises before allocating: the passing side is every sparse solve in this file."""
        with pytest.raises(ValueError, match="2147483648 entries"):
            _padded(2**31, 0, _CHUNK)


bcsr_operator_of = functools.partial(sparse_operator_of, build=_bcsr_operator)


def csr_matrix_of(operator):
    """``"bcsr"``'s operator as a dense matrix, read by scipy rather than by jax."""
    import scipy.sparse

    _, data, indices, indptr = (np.asarray(a) for a in operator)
    size = len(indptr) - 1
    return scipy.sparse.csr_array((data, indices, indptr), shape=(size, size)).toarray()


class TestBcsrKernel:
    """``"bcsr"``: ``"pairs"``' entries by row, both directions and the diagonal, as one CSR product."""

    @pytest.mark.parametrize("kind", TestSparseKernels.KINDS)
    @pytest.mark.parametrize("states_size", [20, 32])
    def test_product_matches_indices(self, kind, states_size):
        rng = np.random.default_rng(20260926)
        strings, coeffs, states = sparse_fixture(kind, rng)
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, operator = bcsr_operator_of(h, states, states_size)
        assert_matches_indices(_apply_bcsr, operator, h, states_u, len(states), rng)

    @pytest.mark.parametrize("kind", ["real", "none_real"])
    def test_matrix_is_hproj(self, kind):
        """Against ``hproj``'s matrix, read by scipy: a row placed on the wrong state, or a reverse
        direction missing its ``conj``, moves an entry that a Hermitian product can hide."""
        strings, coeffs, states = sparse_fixture(kind, np.random.default_rng(20260926))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        _, operator = bcsr_operator_of(h, states, len(states))
        dense = hproj(h, states).toarray()
        assert np.iscomplexobj(dense) == (kind == "none_real")
        assert np.abs(csr_matrix_of(operator) - dense).max() < 1e-13

    def test_zero_factor_pairs_are_not_stored(self):
        """Both directions of ``hproj``'s 12 nonzero pairs, not of all 24 searched."""
        h, states = aligned_hops()
        _, operator = bcsr_operator_of(h, states, 16)
        _, data, indices, indptr = (np.asarray(a) for a in operator)
        rows = np.repeat(np.arange(16), np.diff(indptr))
        off = indices != rows  # the padding sits on the last row's diagonal
        assert int(np.count_nonzero(off)) == 24, int(np.count_nonzero(off))
        assert np.all(data[off] != 0)

    def test_every_sparse_kernel_has_a_build_and_applies(self):
        """``run_sqd`` rejects ``_SPARSE`` and ``sqd`` builds from ``_SPARSE_KERNELS``: one missing a kernel strands it."""
        assert set(_SPARSE_KERNELS) == set(_SPARSE) == set(SPARSE_MATVECS)

    def test_entry_count_guard_counts_stored_entries(self, monkeypatch):
        """24 directed entries and 16 diagonal ones: the guard counts the 40 stored, not the searched pairs."""
        import rqutils.sqd._sparse as sparse_module

        h, states = aligned_hops()
        monkeypatch.setattr(sparse_module, "_MAX_STATES", 40)
        bcsr_operator_of(h, states, 16)
        monkeypatch.setattr(sparse_module, "_MAX_STATES", 39)
        with pytest.raises(ValueError, match="40 entries"):
            bcsr_operator_of(h, states, 16)

    @pytest.mark.skipif(
        jax.default_backend() != "cpu", reason="jaxlib's CSR call is the CPU lowering"
    )
    @pytest.mark.parametrize("kind", ["real", "none_real"])
    def test_lowers_to_jaxlib_csr_kernel(self, kind):
        """The speed is jaxlib's CSR call (``poc/sparse/cpu-kernels.md`` §4); a data dtype unlike the vector's
        falls back to the generic gather and scatter without an error, so the call is asserted."""
        strings, coeffs, states = sparse_fixture(kind, np.random.default_rng(20260926))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        _, operator = bcsr_operator_of(h, states, 32)
        dtype = np.asarray(h.c).dtype
        for shape in ((32,), (2, 32)):
            text = jax.jit(_apply_bcsr).lower(jnp.ones(shape, dtype), *operator).as_text()
            assert "cpu_csr_sparse_dense_ffi" in text, (kind, shape)
        # The control: a vector of another dtype misses the call, so the assertion above can fail.
        other = np.complex128 if dtype == np.float64 else np.float64
        text = jax.jit(_apply_bcsr).lower(jnp.ones(32, other), *operator).as_text()
        assert "cpu_csr_sparse_dense_ffi" not in text


class TestBucketedDiagonals:
    """``"indices"``/``"onthefly"`` sum each group's diagonal over its own term count, the identity's cached.

    ``get_diagonal``'s ``while_loop`` synced with the host per term on a GPU: the fixed-trip form is
    3.2-4.5x per iteration on a GH200 and 1.8-1.9x on CPU (``poc/dense-tune.md``). The fixture mixes
    one- and two-term groups (a uniform X field), as ``type2``/``type3`` do, against a dense oracle.
    """

    STRINGS = (
        *("I" * k + p + "I" * (4 - k) for k in range(5) for p in ("XX", "YY", "ZZ")),
        *("I" * k + "X" + "I" * (5 - k) for k in range(6)),
        "YIIIII",
        "IIIIIY",
    )

    @pytest.mark.parametrize("matvec", [Matvec.INDICES, Matvec.ONTHEFLY])
    @pytest.mark.parametrize("with_identity", [True, False])
    def test_energy_matches_dense(self, matvec, with_identity):
        strings = [s for s in self.STRINGS if with_identity or "Z" not in s]
        coeffs = np.random.default_rng(20261002).normal(size=len(strings))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        assert h.identity_first == with_identity
        assert h.term_counts is not None
        assert len(set(h.term_counts[int(with_identity) :])) > 1, "groups must differ in term count"
        states = unique_states(40, 6, np.random.default_rng(3))
        want = lowest_projected(strings, coeffs, states)
        assert eigval_of(strings, coeffs, states, matvec=matvec) == pytest.approx(want, abs=1e-10)

    @pytest.mark.parametrize("matvec", [Matvec.INDICES, Matvec.ONTHEFLY])
    def test_zfree_terms_fold_into_a_constant(self, matvec):
        """Each hop's ``XX`` leaves the parity loop for a constant, even listed after its ``YY``.

        1.28-1.50x per iteration on CPU (``poc/dense-codes.md``); without the fold every term stays.
        """
        from qiskit.quantum_info import SparsePauliOp

        # Each YY before its XX; YIYIII is a group with no Z-free term to fold.
        strings = sorted([*self.STRINGS, "YIYIII"], key=lambda s: "Y" not in s)
        coeffs = np.random.default_rng(20261003).normal(size=len(strings))
        h = PauliSumXZ.from_paulisum(SparsePauliOp(strings, coeffs))
        states = unique_states(40, 6, np.random.default_rng(3))
        buckets = _bucket_args(h, h.x, uniquify_states(pack_padded(states), 64))[0]
        kept = sum(len(b[0]) * b[2].shape[1] for b in buckets)
        assert kept == sum(h.term_counts[1:]) - 11, "5 XX hops and 6 X fields fold"
        got = float(sqd(h, states, return_eigvec=False, matvec=matvec))
        assert got == pytest.approx(lowest_projected(strings, coeffs, states), abs=1e-10)

    @pytest.mark.parametrize("matvec", [Matvec.INDICES, Matvec.ONTHEFLY])
    def test_solve_traces_no_diagonal_while_loop(self, matvec):
        """The matvec holds no ``while``: the solve's two are ``ground_locg``'s and the identity's diagonal.

        The ``while_loop`` kernel this replaced traced 10 here.
        """
        coeffs = np.random.default_rng(1).normal(size=len(self.STRINGS))
        h = PauliSumXZ.from_paulisum((self.STRINGS, coeffs.tolist()))
        states_p = pack_padded(unique_states(40, 6, np.random.default_rng(3)))

        def whiles(ham):  # every traced while, nested jaxprs walked rather than printed once
            return count_primitive(
                run_sqd.trace(ham, states_p, 64, False, matvec).jaxpr.jaxpr, "while"
            )

        assert h.identity_first
        assert whiles(h) == 2, whiles(h)


class TestComplexScanCarry:
    """On CUDA no sparse kernel scans over a ``complex128`` carry; elsewhere every one does.

    XLA's GPU scatter splits a complex carry into real and imaginary parts and rejoins it at every scan
    step, a full pass over ``out`` each: 75-88% of a GH200 ``"pairs"`` matvec from ``2^20``, the cliff
    ``poc/sparse/gpu.md`` section 3 read as L2. On CPU the split is the slower one (0.68-0.90x per
    iteration), so ``jax.lax.platform_dependent`` picks; this checks both branches as traced.
    """

    @pytest.mark.parametrize("batch", [(), (2,)])
    def test_carry_per_platform(self, batch):
        strings, coeffs, states = sparse_fixture("mixed", np.random.default_rng(20261001))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, operator = sparse_operator_of(h, states, 32)
        vec = jnp.ones((*batch, states_u.shape[0]), jnp.complex128)
        jaxpr = jax.make_jaxpr(_apply_pairs)(vec, *operator)
        switches = [e for e in jaxpr.eqns if "branches_platforms" in e.params]
        assert switches, "the kernel must choose its carry per platform"
        assert not [e for e in jaxpr.eqns if e.primitive.name == "scan"], (
            "a scan outside the switch"
        )
        want = {("cuda",): [np.float64, np.float64], None: [np.complex128]}
        for eqn in switches:
            platforms = eqn.params["branches_platforms"]
            assert set(platforms) == set(want), platforms
            for branch, key in zip(eqn.params["branches"], platforms, strict=True):
                scans = [e for e in branch.jaxpr.eqns if e.primitive.name == "scan"]
                assert len(scans) == 1, f"{key}: {len(scans)} scans"
                # The body emits no ys, so a scan's outputs are its carry.
                assert [v.aval.dtype for v in scans[0].outvars] == want[key], key


def count_primitive(jaxpr, name):
    """How many ``name`` equations ``jaxpr`` holds, every nested jaxpr walked at each of its uses."""
    total = 0
    for eqn in jaxpr.eqns:
        total += eqn.primitive.name == name
        for param in eqn.params.values():
            for sub in param if isinstance(param, tuple) else (param,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    total += count_primitive(inner, name)
    return total


def scatter_hints(jaxpr):
    """``indices_are_sorted`` of every ``scatter-add`` in ``jaxpr``, nested jaxprs included."""
    hints = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scatter-add":
            hints.append(eqn.params["indices_are_sorted"])
        for param in eqn.params.values():
            for sub in param if isinstance(param, tuple) else (param,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    hints += scatter_hints(inner)
    return hints


class TestNoSortedHint:
    """No sparse scatter carries ``indices_are_sorted``, on any platform.

    The hint slowed XLA's GPU scatter (``"csr"`` 2.12-3.24x per iteration on a GH200 without it,
    ``"pairs"`` 0.37-0.64x with it on ``out[i]``) and bought a CPU nothing, 1.00x on an M1
    (``poc/sparse/tune.md``); a real and a complex carry both checked, every platform branch walked.
    """

    @pytest.mark.parametrize("kind", ["mixed", "real"])
    def test_no_scatter_is_marked_sorted(self, kind):
        strings, coeffs, states = sparse_fixture(kind, np.random.default_rng(20261002))
        h = PauliSumXZ.from_paulisum((strings, coeffs.tolist()))
        states_u, operator = sparse_operator_of(h, states, 32)
        dtype = jnp.complex128 if np.iscomplexobj(np.asarray(h.c)) else jnp.float64
        jaxpr = jax.make_jaxpr(_apply_pairs)(jnp.ones(states_u.shape[0], dtype), *operator)
        hints = scatter_hints(jaxpr.jaxpr)
        assert hints and not any(hints), hints


def skewed_degree_fixture(rng):
    """``(strings, coeffs, states)`` whose row degrees vary widely, so operator shapes vary with the subspace.

    Every single flip and nearest-neighbour double flip on 8 qubits, odd sites as ``Y`` (complex
    groups), over the Hamming ball of radius 2 plus a few weight-3 states: inner states keep nearly
    every neighbour and outer ones few.
    """
    n = 8
    strings = ["Z" * n]
    for i in range(n):
        strings.append("I" * i + "XY"[i % 2] + "I" * (n - i - 1))
    for i in range(n - 1):
        strings.append("I" * i + "XX" + "I" * (n - i - 2))
    ball = [k for k in range(1 << n) if k.bit_count() <= 2]
    extra = rng.choice([k for k in range(1 << n) if k.bit_count() == 3], size=6, replace=False)
    codes = np.array(sorted(ball + extra.tolist()))
    states = (codes[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return strings, rng.normal(size=len(strings)), states.astype(np.uint8)


class TestSearchPairs:
    """``_search_pairs``, the sparse builders' host search, returns ``get_xsource``'s pairs.

    The rank fold sends a target absent from the subspace to some row, so it is exact only through the
    word comparison that rejects that row; one, two and three words per state. Only rows below their
    target are searched, so a triangle test keyed on the wrong bit, side or word drops or adds pairs.
    """

    @pytest.mark.parametrize("num_qubits", [40, 100, 140])
    def test_matches_get_xsource(self, num_qubits):
        rng = np.random.default_rng(num_qubits)
        # Hops at both ends and the middle leave whole words unchanged, which skips their search.
        hops = [
            "I" * k + "XX" + "I" * (num_qubits - k - 2)
            for k in (0, num_qubits // 2, num_qubits - 2)
        ]
        strings = real_pauli_strings(num_qubits, 6, rng) + hops
        h = PauliSumXZ.from_paulisum((strings, rng.normal(size=len(strings))))
        base = h.pack_states(rng.integers(0, 2, (40, num_qubits), dtype=np.uint8))
        # Random states at this n never connect; their X images do, so sources are found, not just missed.
        packed = np.unique(np.concatenate([base, *(base ^ x for x in h.x[:4])]), axis=0)
        size = len(packed) + 7  # fillers too
        states_u = uniquify_states(_pad_states(packed, size), size)
        rows = np.arange(size)
        found = 0
        for (i, j), x in zip(_search_pairs(h.x, states_u), h.x, strict=True):
            ref = np.asarray(get_xsource(x, states_u))
            keep = ref > rows
            assert np.array_equal(i, rows[keep]) and np.array_equal(j, ref[keep])
            found += len(i)
        assert found > 0, "the fixture must exercise a match"

    @pytest.mark.parametrize("num_qubits", [40, 100, 140])
    def test_pairs_rebuild_the_searched_sources(self, num_qubits):
        """The check rebuilds each group's sources from the build's pairs instead of searching again.

        Both directions come from one pair, and an identity group maps a real row to itself and a
        filler to -1; dropping either leaves a source array ``get_xsource`` would not have returned.
        """
        rng = np.random.default_rng(num_qubits + 1)
        hops = ["I" * k + "XX" + "I" * (num_qubits - k - 2) for k in (0, num_qubits // 2)]
        strings = ["Z" + "I" * (num_qubits - 1), *real_pauli_strings(num_qubits, 6, rng), *hops]
        h = PauliSumXZ.from_paulisum((strings, rng.normal(size=len(strings))))
        assert not np.asarray(h.x[0]).any(), "the fixture needs a leading identity group"
        base = h.pack_states(rng.integers(0, 2, (40, num_qubits), dtype=np.uint8))
        packed = np.unique(np.concatenate([base, *(base ^ x for x in h.x[1:4])]), axis=0)
        size = len(packed) + 7  # fillers too
        states_u = uniquify_states(_pad_states(packed, size), size)
        pairs = _group_pairs(h, states_u)
        assert sum(len(i) for i, _ in pairs.values()) > 0, "the fixture must exercise a pair"
        rebuilt = list(_pair_xsources(h.x, states_u, pairs))
        searched = [np.array(get_xsource(x, states_u)) for x in h.x]
        for sources in searched:  # get_xsource pairs identical fillers; the build never does
            sources[len(packed) :] = -1
        assert len(rebuilt) == len(searched) == h.x.shape[0]
        for g, (a, b) in enumerate(zip(rebuilt, searched, strict=True)):
            assert a.dtype == b.dtype and np.array_equal(a, b), f"group {g}"


class TestPairsOrder:
    """``"pairs"`` stores its pairs sorted by ``i`` across groups, not group by group (``NOTES.md``,
    "sqd sparse kernels: pairs sorted by i").
    """

    def test_pairs_are_sorted_by_i_and_complete(self):
        rng = np.random.default_rng(5)
        strings, coeffs, states = sparse_fixture("real", rng)
        h = PauliSumXZ.from_paulisum((strings, coeffs))
        states_u, (_, pi, pj, _) = sparse_operator_of(h, states, 32)
        i, j = (np.asarray(a).ravel() for a in (pi, pj))
        real = i < j  # padding entries have i == j
        offdiag = int(h.identity_first)  # as the build: skip an identity group
        gi, gj = (np.concatenate(a) for a in zip(*_search_pairs(h.x[offdiag:], states_u)))
        assert np.any(np.diff(gi) < 0), "the group-by-group order must not already be sorted"
        assert np.all(np.diff(i[real]) >= 0), "pairs must be sorted by i"
        assert sorted(zip(i[real].tolist(), j[real].tolist())) == sorted(
            zip(gi.tolist(), gj.tolist())
        )
