r"""
========================================================================================
GPU-efficient symplectic representation of Pauli sums (:mod:`rqutils.paulis.symplectic`)
========================================================================================

.. currentmodule:: rqutils.paulis.symplectic

Symplectic representation of a Pauli string
===========================================

Any Pauli string :math:`Q` can be expressed as

.. math::

    Q = (-i)^{xz} \left(Z^{z_{n-1}} \otimes \cdots Z^{z_{0}}\right)
                                  \left(X^{x_{n-1}} \otimes \cdots X^{x_{0}}\right)

where :math:`x` (X signature) and :math:`z` (Z signature) are binary vectors of length :math:`n`
(number of qubits) and :math:`xz` represents their inner product.

Bit layout
==========

Signatures are bit-packed into :math:`\lceil (n+1)/8 \rceil` ``uint8`` s. The extra bit sits at
position 0 and is always zero: it is a dummy identity factor that aligns the signatures with the pad
bit consumers insert into their state bitstrings, where it marks spurious (fill-in) entries. This
padding is intrinsic to the representation rather than optional, so the two sides cannot disagree on
bit alignment -- a disagreement that is silent, since every matrix element lands in the wrong column
while the result stays symmetric.

Both sides of that alignment live here: :meth:`PauliSumXZ.from_paulisum` pads the signatures, and
:meth:`PauliSumXZ.pack_states` pads the states consumers pair them with. Callers should reach for the
latter rather than open-coding the ``pad``-then-``packbits`` idiom, so there is one definition of the
layout rather than one per consumer.

Note that ``np.packbits`` fills each byte from the most significant end, so a signature's payload
occupies the *leading* entries of ``np.unpackbits`` rather than the trailing ones: bit 0 is the pad
bit, and the :math:`n` payload bits are entries 1 through :math:`n` in Pauli-string character order,
which is the reverse of the little-endian qubit numbering used on ingest. Code that decodes a packed
signature back to an integer must therefore shift by :math:`8 \lceil (n+1)/8 \rceil - (n+1)`,
counting the pad bit; dropping that :math:`+1` yields a *permutation* of the right answer, which is
finite and symmetric and therefore silent.

Symplectic Pauli sum representation API
=======================================

.. autoclass:: PauliSumXZ
   :members:
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax
import numpy as np
from jax.tree_util import register_dataclass

_PACK_ROWS = 1 << 16


def _is_sparse_pauli_op(obj: Any) -> bool:
    """True if ``obj`` is a qiskit ``SparsePauliOp``, importing qiskit only on a name match.

    The eager `from qiskit.quantum_info import SparsePauliOp` this replaces cost 230 ms of every
    interpreter start (measured: 0.59 s against 0.36 s to import this module), paid by every process
    that touches `rqutils` whether or not it ever passes a qiskit object -- the test suite's eight
    sharded subprocesses among them. The class name is checked against the MRO first so the import is
    reached only by an object that plausibly is one, which keeps the cost off the numpy/JAX path.

    Deliberately not `HAS_QISKIT`-style module state: the point is to defer the import, and a
    module-level flag would have to run it to be computed. A broken qiskit install still raises at
    this call site rather than at `import rqutils`, which is the property those guards exist for.
    """
    if not any(cls.__name__ == "SparsePauliOp" for cls in type(obj).__mro__):
        return False
    from qiskit.quantum_info import SparsePauliOp

    return isinstance(obj, SparsePauliOp)


class PackedArrays(NamedTuple):
    """The ``(x, z, c)`` arrays of a :class:`PauliSumXZ`, named so a misordered read is visible.

    ``x`` and ``z`` are same-dtype integer arrays, so a bare tuple let ``z, x, c = ham.arrays``
    type-check, run, and compute with X and Z swapped -- the hazard that got :func:`rqutils.sqd.apply_h`'s
    positional form deleted (0.44 max abs error there), one abstraction lower. A ``NamedTuple`` cannot
    stop a misordered unpacking, but it gives consumers a spelling that names what they mean, and it is
    a registered pytree, so :func:`jax.lax.scan` hands its body an instance of this type rather than a
    raw tuple -- which is what lets ``rqutils.sqd._hproj_cols_elems`` read ``ham.x`` instead of
    ``ham[0]`` inside the scan. Being a ``tuple`` subclass, every existing splat and index still works.

    Attributes:
        x: Packed X signatures, shape ``(num_xgroups, num_bytes)``.
        z: Packed Z signatures, shape ``(num_xgroups, max_zterms, num_bytes)``.
        c: Phase-folded coefficients, shape ``(num_xgroups, max_zterms)``. See
            :class:`PauliSumXZ` for the dtype rule.
    """

    x: jax.Array
    z: jax.Array
    c: jax.Array


@register_dataclass
@dataclass(frozen=True)
class PauliSumXZ:
    """Symplectic (XZ) representation of a sum of Pauli strings.

    Construct with :meth:`from_paulisum`; the fields are not meant to be assembled by hand, since the
    pad-bit alignment described under "Bit layout" above is what makes them consumable.

    Attributes:
        x: Packed unique X signatures, shape ``(num_xgroups, ceil((num_qubits + 1) / 8))``.
        z: Packed Z signatures per X group, zero-padded to a rectangle, shape
            ``(num_xgroups, max_zterms, ceil((num_qubits + 1) / 8))``.
        c: Phase-folded coefficients, shape ``(num_xgroups, max_zterms)``. **float64 exactly when
            every Pauli string has an even number of Ys, complex128 otherwise** -- an odd-Y string
            cannot be real in the :math:`Q = (-i)^{x \\cdot z} Z^z X^x` convention, because the folded
            phase turns real input complex. Check ``.c.dtype`` if you need float64; there is
            deliberately no flag to request it, since no flag could grant it.
        num_qubits: Number of qubits, static under JAX transforms.
        num_real_groups: How many leading X groups have real coefficients, static under JAX
            transforms. :meth:`from_paulisum` orders those groups first, so a complex ``c`` can
            still be read as float64 over ``c[:num_real_groups]``. ``0`` promises nothing.
        term_counts: Each X group's number of Z terms, static under JAX transforms; its row of ``c``
            is nonzero exactly there. Lets a kernel sum a group's diagonal over a fixed trip count.
        identity_first: Whether group 0 is the identity X signature, static under JAX transforms.
            :meth:`from_paulisum` puts it there whenever one exists.
        zfree_first: Per X group, whether its first term has no Z part, static under JAX transforms.
            Such a term's diagonal is the constant ``c[g, 0]``, so a kernel need not compute its
            parity. :meth:`from_paulisum` moves a group's Z-free term first.
    """

    x: np.ndarray[tuple[int, int], np.dtype[np.uint8]]
    z: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]
    c: np.ndarray[tuple[int, int], np.dtype[np.inexact]]
    num_qubits: int = field(metadata={"static": True})
    term_counts: tuple[int, ...] = field(metadata={"static": True})
    identity_first: bool = field(metadata={"static": True})
    zfree_first: tuple[bool, ...] = field(metadata={"static": True})
    num_real_groups: int = field(default=0, metadata={"static": True})

    @staticmethod
    def pack_states(
        states: np.ndarray[tuple[int, int], np.dtype[np.uint8]],
    ) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
        """Pack binary states into bytes with the leading pad bit this class's signatures carry.

        The states side of the bit-alignment contract described under "Bit layout" above. It lives on
        this class because this class is what *decides* the layout: :meth:`from_paulisum` inserts the
        signature pad bit unconditionally, and this method inserts the matching state pad bit, so the
        two halves cannot drift. Consumers call it rather than restating the idiom -- a disagreement
        is silent, putting every matrix element in the wrong column while the result stays symmetric,
        which is how ``rqutils.sqd.hproj`` once shipped a plausible wrong eigenvalue.

        The pad bit must be inserted with :func:`numpy.pad` before packing, not shifted in afterwards,
        because :func:`numpy.packbits` fills each byte from the most significant end.

        It also makes byte 0 of any genuine state ``< 128``, which is what lets ``255`` serve as an
        unambiguous fill-in marker for padded slots (see :func:`rqutils.sqd.uniquify_states`).

        Args:
            states: Binary array of computational basis states, shape ``(num_states, num_qubits)``.
                Every entry must be 0 or 1; see ``Raises``.

        Returns:
            Packed states, shape ``(num_states, ceil((num_qubits + 1) / 8))``.

        Raises:
            ValueError: If any entry is not 0 or 1. Both coercions in the packing expression are
                lossy and neither used to be checked, so the two natural caller mistakes produced a
                plausible finite energy rather than an error. :func:`numpy.packbits` maps *every*
                nonzero entry to 1, so spins in the standard :math:`\\{-1, +1\\}` convention pack to
                the all-ones bitstring for every row -- ``uniquify_states`` then collapses the whole
                subspace to one state and ``sqd`` returns its diagonal element (measured
                **0.000000** on a 4-qubit XXZ chain against a true −1.358047). And
                ``astype(np.uint8)`` wraps, so ``256`` becomes ``0``. This is the single choke point
                for both :func:`rqutils.sqd.sqd` and :func:`rqutils.sqd.hproj`, and the scan is
                ``O(N*n)`` on an array :func:`numpy.packbits` is about to walk anyway.
        """
        # Checked before the uint8 cast, which erases the evidence (256 -> 0, -1 -> 255); min/max, and
        # no min for unsigned or bool (NOTES.md, "paulis.symplectic.pack_states: the 0/1 check").
        states = np.asarray(states)
        if states.size and (
            (states.dtype.kind not in "ub" and states.min() < 0) or states.max() > 1
        ):
            bad = states[(states != 0) & (states != 1)]
            suffix = f" and {bad.size - 1} other non-binary entries" if bad.size > 1 else ""
            raise ValueError(
                f"`states` must be binary (every entry 0 or 1), but it contains {bad[0]!r}{suffix}. "
                "Note `np.packbits` maps every nonzero value to 1, so a {-1, +1} spin encoding "
                "would otherwise pack to the all-ones bitstring for every row and collapse the "
                "subspace to a single state. Convert with `(spins + 1) // 2` or `spins > 0`."
            )
        # Row chunks through one buffer, not two full copies (`astype`, then `np.pad`): 242 -> 20
        # MiB peak at 2^21 x 60 (NOTES.md, "paulis.symplectic.pack_states: chunked by rows").
        num_states, num_qubits = states.shape
        packed = np.empty((num_states, num_qubits // 8 + 1), dtype=np.uint8)
        buffer = np.zeros((min(num_states, _PACK_ROWS), num_qubits + 1), dtype=np.uint8)
        for start in range(0, num_states, _PACK_ROWS):
            rows = states[start : start + _PACK_ROWS]
            buffer[: len(rows), 1:] = rows
            packed[start : start + len(rows)] = np.packbits(buffer[: len(rows)], axis=1)
        return packed

    @staticmethod
    def unpack_states(
        states_p: np.ndarray[tuple[int, int], np.dtype[np.uint8]], num_qubits: int
    ) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
        """Unpack states packed by :meth:`pack_states`, dropping the leading pad bit.

        The inverse of :meth:`pack_states`, defined alongside it so the ``+1`` offset the pad bit
        imposes cannot drift between the two directions.

        Args:
            states_p: Packed states, shape ``(num_states, num_bytes)``.
            num_qubits: Number of qubits to recover, i.e. the original trailing dimension.

        Returns:
            Binary array of states, shape ``(num_states, num_qubits)``.
        """
        return np.unpackbits(states_p, axis=-1)[:, 1 : 1 + num_qubits]

    @classmethod
    def from_paulisum(cls, paulisum: Any, *, atol: float = 1e-12) -> PauliSumXZ:
        """Build the packed representation from a Pauli sum.

        The only constructor, and the signature half of the bit-alignment contract: it inserts the
        pad bit at position 0 unconditionally, matching what :meth:`pack_states` inserts on the state
        side. Terms are grouped by unique X signature, the Z groups zero-padded to a rectangle, the
        :math:`(-i)^{\\mathrm{popcount}(x \\wedge z)}` phase folded into the coefficients, the groups
        with real coefficients ordered first (``num_real_groups``), and the result bit-packed.

        Duplicate Pauli strings are summed and zero-coefficient terms dropped, so the term count of
        the result can be below that of the input.

        Args:
            paulisum: Either a ``(paulis, coeffs)`` tuple of a Pauli-string sequence and a matching
                coefficient sequence, or a qiskit ``SparsePauliOp``. Qiskit's ``.x``/``.z`` are
                reversed on ingest, since this class is little-endian in qubit order.
            atol: Absolute tolerance on the imaginary part of each coefficient. A coefficient whose
                ``|imag|`` exceeds this raises; anything at or below it is treated as rounding and
                discarded. The default admits operators that are Hermitian to float64 rounding --
                which is what decomposing a numerically-conjugated Hermitian matrix produces -- while
                still rejecting genuinely complex coefficients. Pass ``0.0`` for an exact test.

        Returns:
            The packed representation.

        Raises:
            ValueError: If the Pauli and coefficient sequences differ in length; if the Pauli strings
                are not all the same length; if ``paulisum`` is neither a tuple nor a
                ``SparsePauliOp``; if any coefficient is NaN or infinite; or if any coefficient's
                imaginary part exceeds ``atol`` in absolute value, since a complex coefficient makes
                the operator non-Hermitian and every consumer of this class assumes Hermiticity.
                There is no flag to bypass the last check -- ``atol`` sets where rounding ends, not
                whether the check runs.
        """
        if isinstance(paulisum, tuple):  # ([paulis], [coeffs])
            paulis, coeffs = paulisum
            if len(paulis) != len(coeffs):
                raise ValueError("Lengths of Pauli and coeff lists do not match")
            if len({len(p) for p in paulis}) != 1:
                raise ValueError("Pauli strings have non-uniform lengths")

            coeffs = np.array(coeffs)
            # Sort and consolidate the pauli strings and coefficients
            paulis = np.array([list(p.upper()) for p in paulis])
            nonzero = np.nonzero(coeffs)
            coeffs = coeffs[nonzero]
            paulis = paulis[nonzero]
            paulis, indices = np.unique(paulis, axis=0, return_inverse=True)
            # Scatter-add, never a one-hot matmul (quadratic); np.add.at as coeffs is still complex
            # (NOTES.md, "paulis.symplectic.from_paulisum: no quadratic group-bys").
            summed = np.zeros(paulis.shape[0], dtype=coeffs.dtype)
            np.add.at(summed, indices, coeffs)
            coeffs = summed
            xbits = np.logical_or(paulis == "X", paulis == "Y")
            zbits = np.logical_or(paulis == "Y", paulis == "Z")
            num_qubits = paulis.shape[1]

        elif _is_sparse_pauli_op(paulisum):
            # Remove null terms
            paulisum = paulisum.simplify()
            coeffs = paulisum.coeffs
            xbits = paulisum.paulis.x[:, ::-1]
            zbits = paulisum.paulis.z[:, ::-1]
            num_qubits = paulisum.num_qubits

        else:
            raise ValueError("Unsupported input type")

        # First, or a NaN imaginary part passes the Hermiticity test below (`nan > atol` is False).
        nonfinite = np.flatnonzero(~np.isfinite(coeffs))
        if nonfinite.size:
            raise ValueError(
                f"Coefficients of Paulis must be finite; coefficient {nonfinite[0]} is "
                f"{coeffs[nonfinite[0]]} ({nonfinite.size} non-finite in all)."
            )
        # Non-Hermitian input raises on both ingest paths, tested against `atol` so rounding passes
        # (NOTES.md, "paulis.symplectic.from_paulisum: the Hermiticity tolerance").
        imag = np.abs(coeffs.imag)
        if np.any(imag > atol):
            raise ValueError(
                "Coefficients of Paulis must be real for the Hamiltonian to be Hermitian; "
                f"largest |imag| is {imag.max():.3e}, above atol={atol:.3e}."
            )
        # Drop the sub-atol rounding so `.c` can be real; this `.real` is why `atol` is keyword-only
        # (NOTES.md, "paulis.symplectic.from_paulisum: why `atol` is keyword-only").
        coeffs = coeffs.real

        # Find unique X signatures together with correspondence pointers
        xuniq, indices, counts = np.unique(xbits, axis=0, return_inverse=True, return_counts=True)
        xsignatures = xuniq.astype(np.uint8)
        # Group the Z signatures and coeffs by X signatures
        shape = (xsignatures.shape[0], np.max(counts))
        zsignatures = np.zeros(shape + zbits.shape[-1:], dtype=np.uint8)
        phcoeffs = np.zeros(shape, dtype=np.complex128)
        # One stable sort on the group ids, never a rescan per signature (NOTES.md,
        # "paulis.symplectic.from_paulisum: no quadratic group-bys").
        order = np.argsort(indices, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(counts)))
        zbits_u8 = zbits.astype(np.uint8)
        phase_table = np.array([1.0, -1.0j, -1.0, 1.0j])
        for isig, xsig in enumerate(xsignatures):
            ipaulis = order[bounds[isig] : bounds[isig + 1]]
            # The Z-free term, at most one per group as duplicates are summed, first (`zfree_first`).
            ipaulis = ipaulis[np.argsort(zbits[ipaulis].any(axis=1), kind="stable")]
            zsigs = zbits_u8[ipaulis]
            zsignatures[isig, : counts[isig]] = zsigs
            # Multiply the coeffs by (-i)^{n_zx}
            iphases = np.sum(xsig & zsigs, axis=1) & 3
            phcoeffs[isig, : counts[isig]] = coeffs[ipaulis] * phase_table[iphases]

        # Real groups first, stably, so a kernel can hold their diagonals in float64 and the identity
        # group (always real, sorted first by np.unique) stays at index 0.
        real = np.all(phcoeffs.imag == 0.0, axis=1)
        order = np.argsort(~real, kind="stable")
        xsignatures, zsignatures, phcoeffs = xsignatures[order], zsignatures[order], phcoeffs[order]
        # Narrow to float64 only when every string has an even Y count; odd-Y is complex128 by
        # design (NOTES.md, "`paulis/symplectic`: why there is no `force_real` flag").
        if np.all(real):
            phcoeffs = phcoeffs.real

        identity = not np.any(xsignatures[0])
        counts = tuple(int(k) for k in np.count_nonzero(phcoeffs, axis=1))
        zfree = tuple(bool(k) and not zsignatures[g, 0].any() for g, k in enumerate(counts))
        # The pad bit is unconditional and the X side reuses pack_states: one alignment code path
        # (NOTES.md, "paulis.symplectic: the pad bit is unconditional").
        xsignatures = cls.pack_states(xsignatures)
        zsignatures = np.packbits(np.pad(zsignatures, {2: (1, 0)}), axis=-1)
        return cls(
            xsignatures,
            zsignatures,
            phcoeffs,
            num_qubits,
            term_counts=counts,
            identity_first=identity,
            num_real_groups=int(np.count_nonzero(real)),
            zfree_first=zfree,
        )

    @property
    def arrays(self) -> PackedArrays:
        """The packed ``(x, z, c)`` arrays, for splatting into a traced function.

        A :class:`PackedArrays` rather than a bare tuple: ``x`` and ``z`` are same-dtype integer
        arrays, so ``z, x, c = ham.arrays`` used to type-check and silently swap them. Still a
        ``tuple`` subclass and still a pytree, so splatting, indexing and
        :func:`jax.lax.scan` all behave as before.

        Returns:
            The packed X signatures, packed Z signatures, and phase-folded coefficients, as the
            named fields ``x``, ``z`` and ``c``. See the class docstring for shapes and for ``c``'s
            dtype rule.
        """
        return PackedArrays(self.x, self.z, self.c)
