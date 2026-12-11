"""
Local alignment (Smith-Waterman) of two symbol sequences, from a substitution matrix, with the alignment path.

One implementation for everything that aligns melodies:
   ``tunes.recognise`` (where a played phrase sits in a tune) and the similarity toolkit (a stretch two tunes share).
    The caller turns two symbol sequences into a matrix ``sub[i, j]`` (the score of aligning ``a[i]`` with ``b[j]`` -
    positive for a match, negative otherwise, anything in between for a near match), a gap costs ``gap`` per symbol [O(N)].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Alignment:
    """
    The best local alignment: ``a[a_start:a_end]`` with ``b[b_start:b_end]`` (ends exclusive).

    ``pairs`` are the aligned positions ``(i, j)`` in order (a match, a near match or a mismatch each), positions of the
    stretch that are in no pair are gaps. ``score == 0`` means nothing aligns (all other fields are empty / 0).
    """

    score: int = 0
    a_start: int = 0
    a_end: int = 0
    b_start: int = 0
    b_end: int = 0
    pairs: tuple[tuple[int, int], ...] = field(default=(), compare=False)

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return self.score, self.a_start, self.a_end, self.b_start, self.b_end


def fill_matrix(sub: np.ndarray, gap: int) -> np.ndarray:
    """
    The Smith-Waterman score matrix ``(la + 1, lb + 1)`` of a substitution matrix, one numpy row at a time
    (a gap along a row is a running maximum).
    """
    la, lb = sub.shape
    h = np.zeros((la + 1, lb + 1), dtype=np.int32)
    ramp = np.arange(lb + 1, dtype=np.int32) * gap
    for i in range(1, la + 1):
        prev = h[i - 1]
        row = np.zeros(lb + 1, dtype=np.int32)
        row[1:] = np.maximum(np.maximum(prev[:-1] + sub[i - 1], prev[1:] - gap), 0)
        run = np.maximum.accumulate(
            row + ramp
        )  # a gap along the row from any cell to its left
        row[1:] = np.maximum(row[1:], run[:-1] - ramp[1:])
        h[i] = row
    return h


def best_local(sub: np.ndarray, gap: int) -> Alignment:
    """
    The best local alignment of the two sequences a substitution matrix stands for.
    """
    la, lb = sub.shape
    if not la or not lb:
        return Alignment()
    sub = sub.astype(np.int32, copy=False)
    h = fill_matrix(sub, gap)
    i, j = (int(x) for x in np.unravel_index(int(h.argmax()), h.shape))
    score = int(h[i, j])
    if score <= 0:
        return Alignment()
    end_i, end_j = i, j
    pairs = []
    while h[i, j] > 0:
        if h[i, j] == h[i - 1, j - 1] + sub[i - 1, j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif h[i, j] == h[i - 1, j] - gap:
            i -= 1
        else:
            j -= 1
    return Alignment(score, i, end_i, j, end_j, tuple(reversed(pairs)))


@dataclass(frozen=True)
class NoteMoves:
    """
    What :func:`best_local_notes` needs besides the substitution matrix.

    A wrong note changes two intervals (the one that arrives at it and the one that leaves it) but not their sum, an extra note
    splits one interval in two, a missing note joins two. So, besides the moves of :func:`best_local` (one interval with one
    interval, or a gap), three moves that treat the *note* as the unit:

    * substitution: two intervals of ``a`` with two of ``b`` that have the same sum (and the first of them within ``reach`` semitones
      of the first of ``b``): the note between them is wrong;
    * extra note: two intervals of ``a`` (the second one a step of 1 or 2 semitones) with one of ``b`` of the same sum;
    * missing note: one interval of ``a`` with two of ``b`` that sum to it.

    ``a`` and ``b`` are the raw intervals (semitones, not clipped). ``sub``, ``extra`` and ``missing`` are scores (the units of the
    substitution matrix) of the three moves that end at interval ``k`` of ``a`` (the pair ``k - 1, k``, entry 0 is not used).
    """

    a: np.ndarray
    b: np.ndarray
    sub: np.ndarray
    extra: np.ndarray
    missing: np.ndarray
    reach: int = 3  # semitones


@dataclass(frozen=True)
class NoteAlignment(Alignment):
    """:class:`Alignment` with ``forgiven``: the pairs ``(i, j)`` that a note move explains although their intervals differ (the
    second interval of a wrong note, the interval after an extra or a missing one): the note they arrive at is right.
    """

    forgiven: tuple[tuple[int, int], ...] = field(default=(), compare=False)


_NEG = -(1 << 28)


def _fill_matrix_notes(sub: np.ndarray, gap: int, mv: NoteMoves) -> np.ndarray:
    la, lb = sub.shape
    h = np.zeros((la + 1, lb + 1), dtype=np.int32)
    ramp = np.arange(lb + 1, dtype=np.int32) * gap
    a, b = mv.a.astype(np.int64), mv.b.astype(np.int64)
    b2 = (
        b[:-1] + b[1:] if lb >= 2 else np.empty(0, dtype=np.int64)
    )  # b2[j - 2]: the two intervals of b that end at j
    for i in range(1, la + 1):
        prev = h[i - 1]
        row = np.zeros(lb + 1, dtype=np.int32)
        row[1:] = np.maximum(np.maximum(prev[:-1] + sub[i - 1], prev[1:] - gap), 0)
        k = i - 1
        if lb >= 2:  # a missing note: a[k] is the sum of two intervals of b
            ok = b2 == a[k]
            if ok.any():
                row[2:] = np.maximum(
                    row[2:], np.where(ok, prev[:-2] + mv.missing[k], _NEG)
                )
        if i >= 2:
            prev2 = h[i - 2]
            total = a[k - 1] + a[k]
            if lb >= 2:  # a wrong note
                ok = (b2 == total) & (np.abs(a[k - 1] - b[:-1]) <= mv.reach)
                if ok.any():
                    row[2:] = np.maximum(
                        row[2:], np.where(ok, prev2[:-2] + mv.sub[k], _NEG)
                    )
            if 1 <= abs(a[k]) <= 2:  # an extra note
                ok = b == total
                if ok.any():
                    row[1:] = np.maximum(
                        row[1:], np.where(ok, prev2[:-1] + mv.extra[k], _NEG)
                    )
        run = np.maximum.accumulate(row + ramp)
        row[1:] = np.maximum(row[1:], run[:-1] - ramp[1:])
        h[i] = row
    return h


def best_local_notes(sub: np.ndarray, gap: int, mv: NoteMoves) -> NoteAlignment:
    """:func:`best_local` with the note moves of ``mv``. ``sub[i, j]`` is for ``mv.a[i]`` and ``mv.b[j]``."""
    la, lb = sub.shape
    if not la or not lb:
        return NoteAlignment()
    sub = sub.astype(np.int32, copy=False)
    h = _fill_matrix_notes(sub, gap, mv)
    i, j = (int(x) for x in np.unravel_index(int(h.argmax()), h.shape))
    score = int(h[i, j])
    if score <= 0:
        return NoteAlignment()
    a, b = mv.a, mv.b
    end_i, end_j = i, j
    pairs: list[tuple[int, int]] = []
    forgiven: list[tuple[int, int]] = []
    while h[i, j] > 0:
        k = i - 1
        if h[i, j] == h[i - 1, j - 1] + sub[i - 1, j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif h[i, j] == h[i - 1, j] - gap:
            i -= 1
        elif (
            i >= 2
            and j >= 2
            and a[k - 1] + a[k] == b[j - 2] + b[j - 1]
            and abs(a[k - 1] - b[j - 2]) <= mv.reach
            and h[i, j] == h[i - 2, j - 2] + mv.sub[k]
        ):
            pairs += [
                (i - 1, j - 1),
                (i - 2, j - 2),
            ]  # a wrong note: the first interval arrives at it, the second leaves it
            forgiven.append((i - 1, j - 1))
            i, j = i - 2, j - 2
        elif (
            i >= 2
            and j >= 1
            and 1 <= abs(a[k]) <= 2
            and a[k - 1] + a[k] == b[j - 1]
            and h[i, j] == h[i - 2, j - 1] + mv.extra[k]
        ):
            pairs.append(
                (i - 1, j - 1)
            )  # an extra note: its interval i - 2 is in no pair, a gap of the query
            forgiven.append((i - 1, j - 1))
            i, j = i - 2, j - 1
        elif (
            j >= 2
            and a[k] == b[j - 2] + b[j - 1]
            and h[i, j] == h[i - 1, j - 2] + mv.missing[k]
        ):
            pairs.append(
                (i - 1, j - 1)
            )  # a missing note: one interval of the query for two of the setting
            forgiven.append((i - 1, j - 1))
            i, j = i - 1, j - 2
        else:
            j -= 1
    return NoteAlignment(
        score, i, end_i, j, end_j, tuple(reversed(pairs)), tuple(reversed(forgiven))
    )
