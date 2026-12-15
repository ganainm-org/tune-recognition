"""
Recognise a played phrase: which tunes contain it, how well, and where.

The query is a few notes somebody plays, the answer is a ranked list of *tunes* (best setting of each, with how many of
its settings agree). Nothing is compared with everything:

1. **Reduce the query the way the store reduces a tune.**  The store keeps for every onset the interval to the previous
   onset, a repeated pitch is not an onset, so a played repeat is merged.
   What is left is a sequence of semitone intervals: independent of the key the phrase is played in and of the octave.
2. **Seeds.**  Every window of ``gram`` intervals of the query is looked up in the seed table of the index
   (``tunes.qindex``), a hit says "this setting has the same ``gram`` intervals at this position" and weighs what the
   window is worth (bits: its rarity). Hits of one setting that lie on the same *diagonal* (the same offset between the
   query and the setting, give or take a few notes for an inserted or missing one) support each other: that is
   order-aware voting. Windows found in very many places are generic (a scale run) and are not looked up.
3. **Alignment** of the query with the stretch of each of the best-voted settings (Smith-Waterman, ``tunes.align``),
   scored in bits of evidence: an exact interval is worth more the rarer it is (a leap more than a step), one semitone
   off is worth little (a tune in another mode), anything else costs, a missing or an extra note costs a gap. It says
   how much of the query matches, and where in the setting.
4. **Per tune**: the best setting, the number of settings of the tune that match about as well (the label of a setting
   is only a label: a tune several settings agree on is more credible) and the bars of the match.

What the answer says about the *user's* notes is a string with one character per input note (``Hit.ops``): ``m``
exact, ``n`` a semitone off, ``x`` wrong, ``g`` an extra note, ``.`` outside the match, ``=`` a repeat of the previous
pitch.

    python -m tunes.recognise build bars.npz tunes.csv index.npz --notice notthingham
    python -m tunes.recognise aliases index.npz aliases.csv index_with_aliases.npz
    python -m tunes.recognise query index.npz 62 64 66 67 69 67 66 64
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass

import numpy as np

from .abc.abc import abc_pitches
from .abc.abcbook import place_of
from .align import NoteMoves, best_local, best_local_notes
from .common.notes import pitches_from_names
from .notices import NOTICES, check
from .search.qindex import MAX_GRAM, QueryIndex, gram_keys
from .store import BarStore

MIN_NOTES = 6  # a phrase shorter than this (after merging repeats) has no answer: too many tunes contain it
MAX_NOTES = (
    64  # only the last notes of a longer phrase count (the service has to answer fast)
)
CLIP_INTERVAL = 15  # intervals larger than this count as the same leap
GRAM = 4  # intervals per seed
TOP_K = 150  # settings aligned per query
MIN_WEIGHT = 8.0  # bits of seeds in one diagonal band a setting needs to be aligned
BAND = 6  # width of a diagonal band: a few inserted or missing notes stay in one
PAD = 10  # notes of the setting aligned beyond the band on both sides
MIN_SCORE = 10.0  # bits: an alignment worth less is not a hit
SUPPORT_SHARE = (
    0.6  # a setting supports its tune's best one if it scores at least this share of it
)

# Rhythm as evidence - the played notes last about as long as the written ones, a whole number of eighths. For an
# aligned pair of notes the likelihood ratio of "this played length given the written duration" against "this played length given a
# duration drawn from the index" is added, in bits, with these knobs. The scale (the length of an eighth) is the pulse that the
# reduction of the performance assumed, so the lengths are in eighths.
RHYTHM_SIGMA = 0.30  # log2 of the ratio played / written: its spread (0.3 = a note up to a quarter too long or too short)
RHYTHM_FLOOR = 1.5  # bits: one note never costs more than this (an ornament, a held note, a slip of the tempo)
RHYTHM_WEIGHT = 1.0  # share of the rhythm bits that count (the lengths of neighbouring notes are not independent, the tempo is estimated)

# The alignment scores are log-odds in bits, so a score says how much more likely the played phrase is a performance of this
# stretch than a chance match: aligning an interval ``a`` with the same interval is worth ``log2(P_CORRECT / p(a))`` where
# ``p(a)`` is how common the interval is in the index (a leap is worth much more than a step), one semitone off is worth
# ``log2(P_NEAR / sqrt(p(a) p(b)))`` (a tune in another mode), anything else costs ``MISMATCH_BITS``, an extra or a missing
# note ``GAP_BITS``. The matrix is integer, in units of ``1 / UNIT`` bit.
P_CORRECT = 0.85
P_NEAR = 0.05
MISMATCH_BITS = 3.0
GAP_BITS = 4.0
UNIT = 4

# A wrong, an extra or a missing note is one event, not a run of wrong intervals (``tunes.align.NoteMoves``). The score of such a move is
# ``log2(P / chance)``: ``P`` the chance that a note is wrong *and* by exactly this much (a note is wrong in about 5 % of the cases, by 1 or 2
# semitones up or down, about a sixth for each), extra, or missing, ``chance`` the chance of the played intervals in the index.
P_WRONG_NOTE = 0.008
P_EXTRA_NOTE = 0.004
P_MISSING_NOTE = 0.0125
NOTE_REACH = 3  # semitones: how far a wrong note may be from the right one


def clipped_counts(
    values: np.ndarray, low: int, high: int, block: int = 1 << 20
) -> np.ndarray:
    """How often each value from ``low`` to ``high`` occurs, values beyond them counted at the ends: counts[0] is ``low``.
    A block at a time: ``np.bincount`` of the whole array would first make a copy of it as 64-bit integers
    (8 bytes per note, and as much again for the clipped one), which for the notes of a mapped index is the largest
    allocation of the start."""
    counts = np.zeros(high - low + 1, dtype=np.int64)
    for start in range(0, len(values), block):
        part = np.clip(values[start : start + block], low, high).astype(np.int64) - low
        counts += np.bincount(part, minlength=len(counts))
    return counts


def interval_probs(intervals: np.ndarray) -> np.ndarray:
    """How common each clipped interval is in an index (index = interval + ``CLIP_INTERVAL``)."""
    counts = clipped_counts(intervals, -CLIP_INTERVAL, CLIP_INTERVAL) + 1.0
    return counts / counts.sum()


def interval_table(intervals: np.ndarray) -> np.ndarray:
    """
    The substitution matrix for clipped intervals (index = interval + ``CLIP_INTERVAL``),
    from the intervals of an index.
    """
    k = np.arange(-CLIP_INTERVAL, CLIP_INTERVAL + 1)
    p = interval_probs(intervals)
    bits = np.where(
        np.abs(k[:, None] - k[None, :]) == 1,
        np.log2(P_NEAR / np.sqrt(p[:, None] * p[None, :])),
        -MISMATCH_BITS,
    )
    np.fill_diagonal(bits, np.log2(P_CORRECT / p))
    return np.round(bits * UNIT).astype(np.int32)


def symbols(intervals: np.ndarray) -> np.ndarray:
    return (
        np.clip(intervals, -CLIP_INTERVAL, CLIP_INTERVAL).astype(np.int64) + CLIP_INTERVAL
    )


@dataclass(frozen=True)
class Query:
    """
    A played phrase reduced to intervals, with the way back to the notes that were played.
    """

    intervals: np.ndarray  # semitones between consecutive different pitches
    arrives_at: np.ndarray  # for interval k: the index of the input note it arrives at
    first: int  # the index of the first note that counts
    repeats: (
        np.ndarray
    )  # the indices of input notes that repeat the previous pitch (merged into it)
    n_input: int

    @property
    def n_notes(self) -> int:
        """
        Notes that count: the input without repeats of the previous pitch (and without what was cut off).
        """
        return len(self.intervals) + 1 if self.n_input else 0


def untimed_query(pitches) -> Query:
    """
    Reduce a sequence of pitches (MIDI note numbers, no timing) to a query, only the last ``MAX_NOTES`` notes count.
    """
    p = np.asarray(pitches, dtype=np.int64).ravel()
    new = np.r_[True, p[1:] != p[:-1]] if len(p) else np.zeros(0, dtype=bool)
    keep = np.flatnonzero(new)[-MAX_NOTES:]
    if not len(keep):
        return Query(
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            0,
            np.empty(0, dtype=np.int64),
            len(p),
        )
    first = int(keep[0])
    repeats = np.flatnonzero(~new)
    return Query(
        np.diff(p[keep]).astype(np.int32),
        keep[1:],
        first,
        repeats[repeats > first],
        len(p),
    )


@dataclass(frozen=True)
class Rhythm:
    """
    How long the played notes lasted: ``durations`` in seconds,
    one per note of the query that counts (from its start to the next one's. The last - how long it sounded),
    and ``pulse``, the seconds one eighth note is taken to last.
    """

    durations: np.ndarray
    pulse: float
    # spread of log2(played / written) of this player, None - the recogniser's ``RHYTHM_SIGMA``
    sigma: float | None = None


RHYTHM_FIT = 0.4  # log2: how far the tempo of an alignment may be moved from the pulse that was assumed (0: not at all)
RHYTHM_FIT_COST = 1.0  # bits it costs to choose the tempo


def rhythm_bits(
    played: np.ndarray,
    written: np.ndarray,
    prior: np.ndarray,
    sigma: float = RHYTHM_SIGMA,
    floor: float = RHYTHM_FLOOR,
    fit: float = 0.0,
    fit_cost: float = 0.0,
) -> float:
    """
    Bits of evidence that notes played for ``played`` eighths are the notes written for ``written`` eighths (1..4): per note
    ``log2`` of how well the written duration explains the played length against how well a duration drawn with the frequencies
    ``prior`` (of the eighths 1..4) does, never below ``-floor``.
    """
    if not len(played):
        return 0.0
    x = np.log2(np.maximum(played, 1e-3))
    # the pulse is an estimate: the tempo at which these notes fit the written durations best
    # (median, to prevent moving from a note or two)
    if fit > 0:
        x = x - np.clip(np.median(x - np.log2(np.clip(written, 1, 4))), -fit, fit)
    density = np.exp(
        -0.5 * ((x[:, None] - np.log2(np.arange(1, 5))[None, :]) / sigma) ** 2
    )
    num = density[np.arange(len(played)), np.clip(written, 1, 4) - 1]
    den = density @ prior
    bits = np.log2(np.maximum(num, 1e-12) / np.maximum(den, 1e-12))
    return float(np.maximum(bits, -floor).sum()) - (fit_cost if fit > 0 else 0.0)


@dataclass(frozen=True)
class Hit:
    tune_id: int
    name: str
    setting_id: int  # the setting of the tune that matches best
    type: str
    meter: str
    score: float  # bits of evidence (see the table above)
    match: float  # share of the query's intervals that are exact in the alignment
    covered: float  # share of the query inside the aligned stretch
    bars: tuple[
        int, int
    ]  # first and last written bar of the match in that setting (from 1)
    support: int  # settings of the tune that match about as well (including that one)
    settings: int  # settings the tune has
    credit: str
    ops: str  # one character per input note, see the module text
    rhythm: float = (
        0.0  # bits of ``score`` that come from the rhythm (0 when the lengths of the notes were not given)
    )
    source: int = (
        0  # the collection of the setting, an index into ``QueryIndex.sources()``
    )
    place: str = (
        ""  # where the setting is on the site of its collection (``{place}`` in the link template), empty if it is not known
    )
    aliases: tuple[str, ...] = ()  # other names the tune is known by


@dataclass(frozen=True)
class Recognition:
    """
    The output order is arbitrary
    """

    hits: list[Hit]
    notes: int  # input notes
    distinct: int  # notes that count (no repeats of the previous pitch)
    enough: bool  # at least ``MIN_NOTES`` notes count
    candidates: int  # settings aligned
    tied: int = (
        0  # tunes (among those aligned) that score exactly as high as the best one: a lower bound, and when it is more than
    )


class Recogniser:
    def __init__(
        self,
        index: QueryIndex,
        gram: int = GRAM,
        top_k: int = TOP_K,
        min_weight: float = MIN_WEIGHT,
        min_score: float = MIN_SCORE,
        max_postings: int | None = None,
        rhythm_sigma: float = RHYTHM_SIGMA,
        rhythm_floor: float = RHYTHM_FLOOR,
        rhythm_weight: float = RHYTHM_WEIGHT,
        rhythm_fit: float = RHYTHM_FIT,
        note_moves: bool = True,
    ):
        if not 1 <= gram <= MAX_GRAM:
            raise ValueError(f"gram must be between 1 and {MAX_GRAM}")
        self.index, self.gram, self.top_k, self.min_weight, self.min_score = (
            index,
            gram,
            top_k,
            min_weight,
            min_score,
        )
        self.rhythm_sigma, self.rhythm_floor, self.rhythm_weight, self.rhythm_fit = (
            rhythm_sigma,
            rhythm_floor,
            rhythm_weight,
            rhythm_fit,
        )
        counts = (
            clipped_counts(index.duration, 1, 4) + 1.0 if index.n_notes else np.ones(4)
        )
        self.duration_prior = counts / counts.sum()
        self.seeds = index.seeds(gram)
        self.table = interval_table(index.interval)
        self.note_moves = note_moves
        self.p_interval = interval_probs(index.interval)
        self.max_postings = (
            max(1000, int(0.002 * len(self.seeds)))
            if max_postings is None
            else max_postings
        )

    def vote(
        self, intervals: np.ndarray, type_filter: str | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        ``(rows, diagonals, weights)``: the settings whose seeds in one diagonal band weigh the most.

        A seed is a window of ``gram`` intervals of the query that a setting has too. Its weight is how rare that window
        is in the index (bits), so one rare window outweighs a handful of scale-run windows. The diagonal is the
        position in the setting minus the position in the query. Seeds of one setting within a band of diagonals
        support each other (a few missing or extra notes shift the diagonal a little).
        """
        none = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0))
        seeds = self.seeds
        keys = gram_keys(intervals, self.gram)
        if not len(keys):
            return none
        lo = np.searchsorted(seeds.keys, keys, "left")
        counts = np.searchsorted(seeds.keys, keys, "right") - lo
        # a window found in too many places belongs to nobody
        counts[counts > self.max_postings] = 0
        total = int(counts.sum())
        if total == 0:
            return none
        at = np.arange(total) + np.repeat(lo - (np.cumsum(counts) - counts), counts)
        row, pos = seeds.row[at].astype(np.int64), seeds.pos[at].astype(np.int64)
        diag = pos - np.repeat(np.arange(len(keys)), counts)
        weight = np.repeat(np.log2(len(seeds) / np.maximum(counts, 1)), counts)
        if type_filter:
            keep = self.index.type_rows(type_filter)[row]
            row, diag, weight = row[keep], diag[keep], weight[keep]
            if not len(row):
                return none
        # two overlapping systems of diagonal bands, so that seeds that straddle a band edge still meet
        offset = 1 << 20
        found_row, found_diag, found_weight = [], [], []
        for shift in (0, BAND // 2):
            band = (diag + offset + shift) // BAND
            unique, inverse = np.unique((row << 32) | band, return_inverse=True)
            found_row.append(unique >> 32)
            found_diag.append((unique & 0xFFFFFFFF) * BAND - offset - shift + BAND // 2)
            found_weight.append(np.bincount(inverse, weights=weight))
        row, diag, weight = (
            np.concatenate(found_row),
            np.concatenate(found_diag),
            np.concatenate(found_weight),
        )
        best = np.lexsort((-weight, row))  # per row, the heaviest band first
        row, diag, weight = row[best], diag[best], weight[best]
        first = np.r_[True, row[1:] != row[:-1]]
        row, diag, weight = row[first], diag[first], weight[first]
        keep = weight >= self.min_weight
        row, diag, weight = row[keep], diag[keep], weight[keep]
        # heaviest first, the lower row on ties
        top = np.lexsort((row, -weight))[: self.top_k]
        return row[top], diag[top], weight[top]

    def move_scores(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The scores (units of ``1 / UNIT`` bit) of a wrong, an extra and a missing note
        that end at each interval of the query (symbols ``q``) - ``log2(prior / chance of the played intervals)``.
        """
        p = self.p_interval[q]
        pair = np.r_[
            1.0, p[:-1] * p[1:]
        ]  # the chance of the two intervals that end at k (entry 0: unused)
        bits = lambda prior, chance: np.round(UNIT * np.log2(prior / chance)).astype(
            np.int32
        )
        return (
            bits(P_WRONG_NOTE, pair),
            bits(P_EXTRA_NOTE, pair),
            bits(P_MISSING_NOTE, p),
        )

    def note_moves_of(
        self, raw: np.ndarray, q: np.ndarray, target: np.ndarray
    ) -> NoteMoves:
        """
        The moves of ``tunes.align.best_local_notes`` for the query
        (raw intervals ``raw``, symbols ``q``) and a window of a setting.
        """
        wrong, extra, missing = self.move_scores(q)
        return NoteMoves(
            raw.astype(np.int64),
            target.astype(np.int64),
            wrong,
            extra,
            missing,
            NOTE_REACH,
        )

    def align(
        self, q: np.ndarray, row: int, diagonal: int, raw: np.ndarray | None = None
    ):
        """
        Align the query symbols with the stretch of setting ``row`` around ``diagonal`` - ``(alignment, window start)``.
        With the raw intervals of the query (and ``note_moves``) a wrong, an extra or a missing note is one event.
        """
        target = self.index.intervals_of(row)
        lo = max(0, diagonal - PAD)
        hi = min(len(target), diagonal + len(q) + PAD)
        if hi - lo < 2:
            return None, lo
        sub = self.table[q[:, None], symbols(target[lo:hi])[None, :]]
        gap = round(GAP_BITS * UNIT)
        if self.note_moves and raw is not None:
            return (
                best_local_notes(sub, gap, self.note_moves_of(raw, q, target[lo:hi])),
                lo,
            )
        return best_local(sub, gap), lo

    def rhythm_of(self, rhythm: Rhythm, query: Query, row: int, al, lo: int) -> float:
        """
        Bits of rhythm for the alignment ``al`` of the query with the window of setting ``row`` that starts at ``lo``
        are the pairs of notes that arrive by an aligned interval, without the last played note as it says little.
        """
        if not al.pairs or rhythm.pulse <= 0:
            return 0.0
        i = np.fromiter((p[0] for p in al.pairs), dtype=np.int64, count=len(al.pairs))
        j = np.fromiter((p[1] for p in al.pairs), dtype=np.int64, count=len(al.pairs))
        usable = i + 1 < len(rhythm.durations) - 1  # interval i arrives at note i + 1
        if not usable.any():
            return 0.0
        start, _ = self.index.span(row)
        written = self.index.duration[start + lo + j[usable]].astype(np.int64)
        played = rhythm.durations[i[usable] + 1] / rhythm.pulse
        return self.rhythm_weight * rhythm_bits(
            played,
            written,
            self.duration_prior,
            rhythm.sigma or self.rhythm_sigma,
            self.rhythm_floor,
            self.rhythm_fit,
            RHYTHM_FIT_COST,
        )

    def recognise(
        self,
        query: Query,
        top: int = 10,
        type_filter: str | None = None,
        rhythm: Rhythm | None = None,
    ) -> Recognition:
        index = self.index
        m = len(query.intervals)
        distinct = query.n_notes
        if distinct < MIN_NOTES:
            return Recognition([], query.n_input, distinct, False, 0)
        q = symbols(query.intervals)
        rows, diagonals, weights = self.vote(query.intervals, type_filter)
        if rhythm is not None and len(rhythm.durations) != distinct:
            raise ValueError(
                f"rhythm has {len(rhythm.durations)} durations for {distinct} notes"
            )
        scored = []  # (score, weight, row, alignment, window start, bits of rhythm)
        for row, diagonal, v in zip(rows, diagonals, weights):
            al, lo = self.align(q, int(row), int(diagonal), query.intervals)
            # the pitches decide what is a candidate, the rhythm defines the quality of that
            if al is not None and al.score >= self.min_score * UNIT:
                bits = (
                    self.rhythm_of(rhythm, query, int(row), al, lo)
                    if rhythm is not None
                    else 0.0
                )
                scored.append((al.score / UNIT + bits, float(v), int(row), al, lo, bits))
        by_tune: dict[int, list] = {}
        for item in scored:
            by_tune.setdefault(int(index.tune_id[item[2]]), []).append(item)
        ranked = []
        for tune, items in by_tune.items():
            items.sort(key=lambda it: (-it[0], -it[1], it[2]))
            ranked.append((items[0][0], items[0][1], tune, items))
        ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
        hits = []
        for score, _votes, tune, items in ranked[:top]:
            _, _, row, al, lo, bits = items[0]
            support = sum(1 for it in items if it[0] >= SUPPORT_SHARE * score)
            hits.append(self._hit(query, q, tune, row, al, lo, support, bits))
        tied = sum(1 for r in ranked if r[0] >= ranked[0][0] - 1e-9) if ranked else 0
        return Recognition(hits, query.n_input, distinct, True, len(scored), tied)

    def reference_scores(self, query: Query, chunk: int = 2_000_000) -> np.ndarray:
        """
        The slow answer the seeds approximate - the score (bits) of the best local alignment of the query with *every*
        setting, the whole setting and no band, one value per setting of the index.

        All settings are aligned in one pass over their notes back to back (numpy, a query row at a time, ``chunk`` notes
        at a time). A setting never borrows from its neighbour: a separator column of score 0 ends every setting, and the
        running maximum that stands for a gap along a row restarts in every setting (each setting adds a large offset).
        """
        index = self.index
        scores = np.zeros(index.n_settings)
        q = symbols(query.intervals)
        if not len(q) or not index.n_settings:
            return scores
        sep = len(self.table)  # the symbol of the separator column
        ext = np.full((len(self.table), sep + 1), -(1 << 40), dtype=np.int64)
        ext[:, :sep] = self.table
        lengths = np.diff(index.note_offset)
        padded = np.full(index.n_notes + index.n_settings, sep, dtype=np.int8)
        place = np.arange(index.n_notes) + np.repeat(np.arange(index.n_settings), lengths)
        padded[place] = symbols(index.interval)
        raw_query = query.intervals.astype(np.int64)
        moves = self.note_moves
        if (
            moves
        ):  # a note move needs both of its intervals in one setting: the separators are far from every sum
            padded_raw = np.full(len(padded), 1 << 20, dtype=np.int64)
            padded_raw[place] = index.interval
            wrong, extra, missing = (w.astype(np.int64) for w in self.move_scores(q))
            neg = -(1 << 40)
        first = np.concatenate(
            [[0], np.cumsum(lengths + 1)]
        )  # the column where each setting starts (and one past the last)
        gap = round(GAP_BITS * UNIT)
        low = 0
        while low < index.n_settings:
            high = min(
                max(
                    int(np.searchsorted(first, first[low] + chunk, side="right")) - 1,
                    low + 1,
                ),
                index.n_settings,
            )
            target = padded[first[low] : first[high]]
            size = len(target)
            segment = np.repeat(
                np.arange(high - low, dtype=np.int64), lengths[low:high] + 1
            )
            offset = np.concatenate([[0], segment * (1 << 40)])
            ramp = np.arange(size + 1, dtype=np.int64) * gap
            is_sep = target == sep
            prev = np.zeros(size + 1, dtype=np.int64)
            prev2 = prev
            best = np.zeros(size, dtype=np.int64)
            if moves:
                here = padded_raw[first[low] : first[high]]
                pair_sum = (
                    here[:-1] + here[1:]
                )  # the two intervals that end at each column from the second one
            for i in range(len(q)):
                row = np.zeros(size + 1, dtype=np.int64)
                row[1:] = np.maximum(
                    np.maximum(prev[:-1] + ext[q[i]][target], prev[1:] - gap), 0
                )
                if moves and size >= 2:
                    ok = pair_sum == raw_query[i]  # a missing note
                    row[2:] = np.maximum(
                        row[2:], np.where(ok, prev[:-2] + missing[i], neg)
                    )
                    if i >= 1:
                        total = raw_query[i - 1] + raw_query[i]
                        ok = (pair_sum == total) & (
                            np.abs(raw_query[i - 1] - here[:-1]) <= NOTE_REACH
                        )  # a wrong note
                        row[2:] = np.maximum(
                            row[2:], np.where(ok, prev2[:-2] + wrong[i], neg)
                        )
                        if 1 <= abs(int(raw_query[i])) <= 2:  # an extra note
                            row[1:] = np.maximum(
                                row[1:],
                                np.where(here == total, prev2[:-1] + extra[i], neg),
                            )
                run = np.maximum.accumulate(row + ramp + offset)
                row[1:] = np.maximum(row[1:], run[:-1] - ramp[1:] - offset[1:])
                row[1:][is_sep] = 0
                prev2 = prev
                prev = row
                np.maximum(best, row[1:], out=best)
            scores[low:high] = (
                np.maximum.reduceat(best, first[low:high] - first[low]) / UNIT
            )
            low = high
        return scores

    def _hit(
        self,
        query: Query,
        q: np.ndarray,
        tune: int,
        row: int,
        al,
        lo: int,
        support: int,
        rhythm: float = 0.0,
    ) -> Hit:
        index = self.index
        m = len(q)
        target = symbols(index.intervals_of(row))
        status = ["."] * m
        for k in range(al.a_start, al.a_end):
            status[k] = "g"
        exact = 0
        forgiven = set(
            getattr(al, "forgiven", ())
        )  # arrived at by a note move: the note is right although the interval is not
        for i, j in al.pairs:
            d = 0 if (i, j) in forgiven else abs(int(q[i]) - int(target[lo + j]))
            status[i] = "m" if d == 0 else "n" if d == 1 else "x"
            exact += d == 0
        chars = ["."] * query.n_input
        for r in query.repeats:
            chars[int(r)] = "="
        chars[query.first] = status[0] if status[0] in "mnx" else "."
        for k in range(m):
            chars[int(query.arrives_at[k])] = status[k]
        bars = index.bars_of(row)
        return Hit(
            tune_id=tune,
            name=index.name_of(tune),
            setting_id=int(index.setting_id[row]),
            type=index.type_of(row),
            meter=index.meter_of(row),
            score=al.score / UNIT + rhythm,
            match=exact / m,
            covered=(al.a_end - al.a_start) / m,
            bars=(int(bars[lo + al.b_start]) + 1, int(bars[lo + al.b_end - 1]) + 1),
            support=support,
            settings=len(index.rows_of_tune(tune)),
            credit=str(index.credit[row]),
            ops="".join(chars),
            rhythm=rhythm,
            source=int(index.source[row]),
            place=str(index.place[row]),
            aliases=tuple(index.aliases_of(tune)),
        )


def read_names(path: str) -> dict[int, str]:
    """Tune id -> name from a ``tunes.csv``-style file (the first name of each tune)."""
    csv.field_size_limit(sys.maxsize)
    names: dict[int, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "tune_id" not in (reader.fieldnames or []) or "name" not in (
            reader.fieldnames or []
        ):
            raise SystemExit(f"{path}: needs the columns tune_id and name")
        for row in reader:
            names.setdefault(int(row["tune_id"]), row["name"])
    return names


_EMAIL = r"[^\s<>()\[\],;\"']+@[^\s<>()\[\],;\"']+"


def clean_credit(text: str) -> str:
    """
    The name to credit from what a transcriber wrote (``Z:``): without the e-mail address, the URL,
    the date and the "Transcribed by" / "1997 by" in front.
    If an address is all there is, its part before the ``@`` stays."""
    t = text.strip().strip("\"'").strip()
    emails = re.findall(_EMAIL, t)
    t = re.sub(r"[<(\[]\s*" + _EMAIL + r"\s*[>)\]]", " ", t)  # <a@b.c>, (a@b.c)
    t = re.sub(_EMAIL, " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", t)
    t = re.sub(
        r"^\s*(transcribed by|transcription by|\d{4} by)\b[:\s]*",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\s+", " ", t).strip(" \t,;:-\"'")
    if not t and emails:
        t = emails[0].split("@")[0]
    return t


def read_credits(path: str) -> dict[int, str]:
    """
    Setting id -> the transcriber to credit (:func:`clean_credit`) from a ``sources.csv`` (``tunes.abcbook``).
    """
    csv.field_size_limit(sys.maxsize)
    credits: dict[int, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            credit = clean_credit(row.get("transcriber") or "")
            if credit:
                credits[int(row["setting_id"])] = credit
    return credits


def read_places(path: str) -> dict[int, str]:
    """
    Setting id -> where it is on its collection's site, from a ``sources.csv`` (``tunes.abcbook``): the ``collection`` and ``file``
    of the row, as far as ``abcbook.place_of`` knows that site.
    """
    csv.field_size_limit(sys.maxsize)
    places: dict[int, str] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            place = place_of(row.get("collection") or "", row.get("file") or "")
            if place:
                places[int(row["setting_id"])] = place
    return places


def read_aliases(path: str) -> dict[int, list[str]]:
    """Tune id -> other names, from a CSV with the columns ``tune_id`` and ``alias`` (the dataset's ``aliases.csv`` has them, and
    ``name``, which is ignored)."""
    csv.field_size_limit(sys.maxsize)
    aliases: dict[int, list[str]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "tune_id" not in (reader.fieldnames or []) or "alias" not in (
            reader.fieldnames or []
        ):
            raise SystemExit(f"{path}: needs the columns tune_id and alias")
        for row in reader:
            aliases.setdefault(int(row["tune_id"]), []).append(row["alias"])
    return aliases


def add_aliases(
    index: QueryIndex, aliases: dict[int, list[str]], collection: str | None = None
) -> tuple[QueryIndex, dict[str, int]]:
    """``index`` with the aliases of one collection added (their tune ids are the ids the collection itself uses: an index that is
    a merge moves them up, ``collection`` names which one these are, by its label). Counts of what happened, nothing else.
    """
    sources = index.sources()
    if collection is None:
        if len(sources) > 1:
            raise SystemExit(
                "this index has several collections, say which the aliases belong to with --collection: "
                + ", ".join(repr(s["source"]) for s in sources)
            )
        offset = 0
    else:
        found = [s for s in sources if s["source"] == collection]
        if len(found) != 1:
            raise SystemExit(
                f"--collection {collection!r}: not exactly one collection of that label, the labels are "
                + ", ".join(repr(s["source"]) for s in sources)
            )
        offset = int(found[0]["tune_id_offset"])
    moved = {int(t) + offset: names for t, names in aliases.items()}
    own = {int(t) for t in index.tune_ids}
    result = index.with_aliases(moved)
    return result, {
        "read": sum(len(v) for v in aliases.values()),
        "tunes_not_in_index": sum(1 for t in moved if t not in own),
        "added": len(result.alias) - len(index.alias),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recognition index: build it, ask it")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build", help="bar store + tunes.csv (names) -> recognition index")
    p.add_argument("store", help="bars.npz")
    p.add_argument("tunes", help="tunes.csv with the columns tune_id and name")
    p.add_argument("output_file")
    p.add_argument(
        "--sources",
        help="sources.csv (tunes.abcbook): the transcriber of every setting becomes its credit",
    )
    p.add_argument(
        "--source-label",
        default="",
        help="where the tunes come from, shown on the page",
    )
    p.add_argument(
        "--attribution",
        default="",
        help="the notice the page shows (the licence of the data may require one), text, no placeholder",
    )
    p.add_argument(
        "--notice",
        choices=sorted(NOTICES),
        help="the notice of a known collection (tunes.notices) instead of --attribution",
    )
    p.add_argument(
        "--link-template",
        default="",
        help="link of a result, with {tune_id} in it (e.g. https://thesession.org/tunes/{tune_id})",
    )
    p = sub.add_parser(
        "aliases",
        help="add the other names of the tunes (a CSV with tune_id and alias, e.g. the dataset's aliases.csv) to an index",
    )
    p.add_argument("index")
    p.add_argument("aliases", help="a CSV with the columns tune_id and alias")
    p.add_argument("output_file")
    p.add_argument(
        "--collection",
        help="the label of the collection the tune ids belong to (needed when the index is a merge)",
    )
    p = sub.add_parser(
        "merge",
        help="several recognition indexes -> one (a phrase is looked up in all of them)",
    )
    p.add_argument("output_file")
    p.add_argument(
        "indexes",
        nargs="+",
        help="the indexes to merge, in this order (the first keeps its ids)",
    )
    p.add_argument(
        "--label",
        action="append",
        default=None,
        help="replace the label of the next index (give it once per index, or not at all)",
    )
    p.add_argument(
        "--type-map",
        action="append",
        default=[],
        metavar="FROM=TO",
        help="rename a tune type in every index (e.g. 'double jig=jig'), repeatable",
    )
    p.add_argument(
        "--meter-map",
        action="append",
        default=[],
        metavar="FROM=TO",
        help="rename a meter in every index (e.g. 'C|=4/4'), repeatable",
    )
    p = sub.add_parser("info", help="what an index holds (counts only)")
    p.add_argument("index")
    p = sub.add_parser(
        "query",
        help="ask an index: the notes of a played phrase, as names (D E F# G), MIDI numbers (62 64 66) or ABC (--abc)",
    )
    p.add_argument("index")
    p.add_argument(
        "notes",
        nargs="*",
        help="note names (D, F#, Bb, c5: a name with no octave goes to the octave nearest "
        "to the note before it) or MIDI numbers",
    )
    p.add_argument(
        "--abc",
        help="the phrase in ABC instead, e.g. --abc 'D2 E ^F G' (with --key: the key it is in)",
    )
    p.add_argument(
        "--key",
        default="Cmajor",
        help="with --abc: the key of the phrase, e.g. Gmajor, Edorian",
    )
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--type", default=None, help="only settings of this tune type")
    args = parser.parse_args(argv)
    if args.command == "build":
        if args.notice and args.attribution:
            raise SystemExit("--notice or --attribution, not both")
        try:
            attribution = check(NOTICES[args.notice] if args.notice else args.attribution)
        except ValueError as error:
            raise SystemExit(f"--attribution: {error}") from None
        store = BarStore.load(args.store)
        index = QueryIndex.from_store(
            store,
            read_names(args.tunes),
            read_credits(args.sources) if args.sources else None,
            {
                "source": args.source_label,
                "attribution": attribution,
                "link_template": args.link_template,
            },
            read_places(args.sources) if args.sources else None,
        )
        index.save(args.output_file)
        print(
            f"{index.n_tunes} tunes, {index.n_settings} settings, {index.n_notes} notes -> {args.output_file}"
        )
        return 0
    if args.command == "aliases":
        result, counts = add_aliases(
            QueryIndex.load(args.index), read_aliases(args.aliases), args.collection
        )
        result.save(args.output_file)
        print(
            f"{counts['read']} aliases read, {counts['added']} added, {counts['read'] - counts['added']} left out (the tune's own name, repeats, tunes that are not in the index: {counts['tunes_not_in_index']} of them) "
            f"-> {args.output_file}"
        )
        return 0
    if args.command == "merge":
        if args.label is not None and len(args.label) != len(args.indexes):
            raise SystemExit("--label: once for every index, or not at all")
        maps = []
        for pairs in (args.type_map, args.meter_map):
            if any("=" not in pair for pair in pairs):
                raise SystemExit("--type-map and --meter-map take FROM=TO")
            maps.append(dict(pair.split("=", 1) for pair in pairs))
        merged = QueryIndex.merge(
            [QueryIndex.load(path) for path in args.indexes], args.label, *maps
        )
        merged.save(args.output_file)
        print(
            f"{merged.n_tunes} tunes, {merged.n_settings} settings, {merged.n_notes} notes in {len(merged.sources())} collections -> {args.output_file}"
        )
        return 0
    if args.command == "info":
        index = QueryIndex.load(args.index)
        print(
            f"{index.n_tunes} tunes, {index.n_settings} settings, {index.n_notes} notes, types: {', '.join(index.types()) or '-'}, "
            f"{len(set(index.alias_tune.tolist()))} tunes have other names ({len(index.alias)} in all)"
        )
        for k, s in enumerate(index.sources()):
            rows = index.source == k
            print(
                f"  [{k}] {s['source'] or '(no label)'}: {len(set(index.tune_id[rows].tolist()))} tunes, {int(rows.sum())} settings, link: {'a file per setting' if '{place}' in s['link_template'] else 'yes' if s['link_template'] else 'no'}, notice: {'yes' if s['attribution'] else 'no'}"
            )
        return 0
    if bool(args.notes) == bool(args.abc):
        raise SystemExit(
            "query: the notes as words (D E F# G) or --abc 'D2 E ^F G', one of them"
        )
    try:
        pitches = (
            abc_pitches(args.abc, args.key)
            if args.abc
            else pitches_from_names(args.notes)
        )
    except ValueError as error:  # a word that is no note, a key that is none
        raise SystemExit(f"query: {error}") from None
    index = QueryIndex.load(args.index)
    result = Recogniser(index).recognise(
        untimed_query(pitches), top=args.top, type_filter=args.type
    )
    if not result.enough:
        print(f"{result.distinct} notes count, play at least {MIN_NOTES}")
        return 0
    for hit in result.hits:
        print(
            f"{hit.score:5.1f} {hit.match:5.0%} {hit.covered:5.0%}  bars {hit.bars[0]}-{hit.bars[1]}  {hit.support}/{hit.settings}  {hit.type} {hit.meter}  {hit.name}  [{hit.ops}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
