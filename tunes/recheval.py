"""How well does recognition work?  Simulated queries against an index, scored without a person or an instrument.

``bench/recognition.py`` is the command, this is the library behind it, so the numbers can be tested. Four questions:

1. **Is the tune found?**  A query is an excerpt of a setting of the index, played in another key with mistakes
   (:mod:`tunes.perform`), untimed (the pitches) or timed (events with the manner of a :class:`tunes.perform.Style`,
   reduced to the pitches of the note-ons, which is what the page sends today). The truth is the tune it is from:
   :class:`Trial` has its rank among the hits.
2. **What if the tune is not in the index?**  A query from a tune the index does not have should get no confident answer.
   The *outside* queries come from another index (:mod:`tunes.corpus` writes one), or from tunes held out of the index
   (:func:`hold_out`). The best score of an outside query says how high a score can be by chance (or by sharing a phrase
   with a tune that is in), :func:`alarm_table` puts a threshold where at most a given share of them score above it and
   says how many of the in-index queries are still found.
3. **Do the seeds lose anything?**  The recogniser aligns the query only with the settings the seeds point to
   (:class:`tunes.recognise.Recogniser`). :func:`compare_exhaustive` aligns it with every setting and compares.
4. **How long does it take, how big is the index?**  The time of a query, the settings aligned.

Read the numbers as what they are: the queries are simulated, the corpora made (:mod:`tunes.corpus`) or O'Neill's.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass

import numpy as np

from .search import query
from .sim.perform import (
    STYLES,
    Event,
    Noise,
    excerpt,
    excerpt_timed,
    played_pitches,
    timed_performance,
    untimed_performance,
)
from .search.qindex import QueryIndex
from .recognise import Query, Recogniser, untimed_query

TOP = 10  # hits asked for


@dataclass(frozen=True)
class Trial:
    rank: (
        int | None
    )  # place of the true tune among the hits (``None``: not among them, or an outside query)
    score: float  # bits of the best hit (0 if there is none)
    ms: float
    aligned: int  # settings aligned


def make_events(
    rng: random.Random, source: QueryIndex, notes: int, noise: float, style: str
) -> tuple[list[Event], int]:
    """The events of a simulated timed performance of ``notes`` notes of a random setting of ``source``: ``(events, row)``."""
    if not source.n_settings:
        raise ValueError("no settings to play from")
    for _ in range(100_000):
        row = rng.randrange(source.n_settings)
        lo, hi = source.span(row)
        got = excerpt_timed(rng, source.intervals_of(row), source.duration[lo:hi], notes)
        if got is not None:
            return (
                timed_performance(rng, got[0], got[1], Noise.level(noise), STYLES[style]),
                row,
            )
    raise ValueError(f"no setting has {notes} notes")


def make_query(
    rng: random.Random,
    source: QueryIndex,
    notes: int,
    noise: float,
    style: str | None = None,
) -> tuple[Query, int]:
    """A simulated query of ``notes`` notes from a random setting of ``source``: ``(query, row of the setting)``.
    ``style`` is a name of :data:`tunes.perform.STYLES`, or ``None`` for an untimed performance. A timed performance is
    reduced to its pitches, every note-on counting (what the page sent before :mod:`tunes.query`).
    """
    if style is not None:
        events, row = make_events(rng, source, notes, noise, style)
        return untimed_query(played_pitches(events)), row
    if not source.n_settings:
        raise ValueError("no settings to play from")
    for _ in range(100_000):
        row = rng.randrange(source.n_settings)
        part = excerpt(rng, source.intervals_of(row), notes)
        if part is not None:
            return (
                untimed_query(untimed_performance(rng, part, Noise.level(noise))),
                row,
            )
    raise ValueError(f"no setting has {notes} notes")


def run_trials(
    recogniser: Recogniser,
    source: QueryIndex,
    notes: int,
    noise: float,
    queries: int,
    rng: random.Random,
    style: str | None = None,
    outside: bool = False,
    reduce: bool = False,
    rhythm: bool = True,
) -> list[Trial]:
    """``queries`` simulated queries from ``source``, asked of ``recogniser``. With ``outside`` the truth is nobody
    (``source`` is another index than the recogniser's). With ``reduce`` a timed performance goes through
    :func:`tunes.query.recognise_events` (ornaments left out, the tempo read from the notes, the lengths of the notes count as
    evidence unless ``rhythm`` is false), without it every note-on counts."""
    trials = []
    for _ in range(queries):
        if reduce and style is not None:
            events, row = make_events(rng, source, notes, noise, style)
            started = time.perf_counter()
            result = query.recognise_events(
                recogniser, events, top=TOP, rhythm=rhythm
            ).recognition
        else:
            q, row = make_query(rng, source, notes, noise, style)
            started = time.perf_counter()
            result = recogniser.recognise(q, top=TOP)
        ms = (time.perf_counter() - started) * 1000
        rank = None
        if not outside:
            ids = [h.tune_id for h in result.hits]
            truth = int(source.tune_id[row])
            rank = ids.index(truth) + 1 if truth in ids else None
        trials.append(
            Trial(
                rank,
                result.hits[0].score if result.hits else 0.0,
                ms,
                result.candidates,
            )
        )
    return trials


def summarise(trials: list[Trial]) -> dict:
    n = len(trials)
    ranks = [t.rank for t in trials]
    return {
        "n": n,
        "top1": sum(r == 1 for r in ranks) / n,
        "top5": sum(r is not None and r <= 5 for r in ranks) / n,
        "top10": sum(r is not None for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "score": statistics.median(t.score for t in trials),
        "ms": statistics.median(t.ms for t in trials),
        "ms_max": max(t.ms for t in trials),
        "aligned": statistics.mean(t.aligned for t in trials),
    }


def alarm_table(
    inside: list[Trial], outside: list[Trial], rates=(0.05, 0.02, 0.01), top: int = 5
) -> list[dict]:
    """For each false-alarm rate: the score above which at most that share of the outside queries lie (the threshold,
    bits), the share that actually lie above it, and the share of the in-index queries that are found (the true tune in the
    top ``top`` places, 5 unless asked otherwise) *and* scored above it (what an abstaining page would show).

    The threshold is taken from outside queries of the same length and noise as the inside ones, just an estimate of what a
    calibration would give. ``n`` outside queries resolve rates down to ``1 / n``.
    """
    if not inside or not outside:
        raise ValueError("needs queries from the index and queries from outside it")
    if not 1 <= top <= TOP:
        raise ValueError(
            f"the true tune is looked for in the top 1 to {TOP} places (the hits asked for)"
        )
    scores = sorted((t.score for t in outside), reverse=True)
    rows = []
    for rate in rates:
        allowed = math.floor(rate * len(scores))
        threshold = scores[allowed] if allowed < len(scores) else -1.0
        alarms = sum(s > threshold for s in scores) / len(scores)
        found = sum(
            t.rank is not None and t.rank <= top and t.score > threshold for t in inside
        ) / len(inside)
        rows.append(
            {
                "rate": rate,
                "threshold": threshold,
                "alarms": alarms,
                "found": found,
                "n_outside": len(scores),
            }
        )
    return rows


def hold_out(
    index: QueryIndex, fraction: float, seed: int
) -> tuple[QueryIndex, QueryIndex]:
    """``(index without some tunes, an index of just those tunes)``: a random ``fraction`` of the tunes, all their settings.
    Tunes that share a phrase with a held-out one stay in the first: a query from the second finds *related* tunes, which
    is what an unknown tune does in a real index."""
    if not 0 < fraction < 1:
        raise ValueError("the share of tunes to hold out must be between 0 and 1")
    tunes = [int(t) for t in index.tune_ids]
    held = set(
        random.Random(f"{seed}:hold-out").sample(
            tunes, max(1, round(fraction * len(tunes)))
        )
    )
    mask = np.isin(index.tune_id, list(held))
    return index.subset(np.flatnonzero(~mask)), index.subset(np.flatnonzero(mask))


def compare_exhaustive(
    recogniser: Recogniser,
    notes: int,
    noise: float,
    queries: int,
    rng: random.Random,
    style: str | None = None,
) -> dict:
    """The seeded answer against aligning the query with every setting (slow: a pass over all the notes of the index).

    ``top5_all`` / ``top5_seeds``: the share of queries with the true tune in the top 5 of each, ``lost``: found by the
    exhaustive one, not by the seeds (what the shortcut costs), ``gained``: the other way round (a seed window avoids a
    chance alignment elsewhere in a setting), ``agree1``: the seeds' best tune scores as high in the full alignment as
    the best one there, ``ms_all``: the median time of the full alignment.

    **Ties.**  When tunes score exactly the same (a short phrase that several tunes have), nothing but chance puts the true
    one in the top 5. The full alignment is credited with the probability it would get under random tie-breaking
    (``5`` places shared among the tied tunes), not with the optimistic "fewer than 5 tunes score higher": counting that
    makes every tie look like a loss of the seeds, which break ties by an arbitrary order. So ``top5_all`` and ``lost``
    are expected shares, not counts."""
    index = recogniser.index
    lost = gained = agree = top_all = top_seeds = 0.0
    times = []
    for _ in range(queries):
        query, row = make_query(rng, index, notes, noise, style)
        started = time.perf_counter()
        per_tune = index.tune_max(recogniser.reference_scores(query))
        times.append((time.perf_counter() - started) * 1000)
        truth = int(index.tune_id[row])
        at = int(np.searchsorted(index.tune_ids, truth))
        better = int((per_tune > per_tune[at]).sum())
        tied = int((per_tune == per_tune[at]).sum())  # the true tune included
        in_all = min(
            1.0, max(0.0, (5 - better) / tied)
        )  # the chance of a place in the top 5 among the tied tunes
        hits = recogniser.recognise(query, top=5).hits
        in_seeds = truth in [h.tune_id for h in hits]
        top_all += in_all
        top_seeds += in_seeds
        lost += 0.0 if in_seeds else in_all
        gained += (1.0 - in_all) if in_seeds else 0.0
        if hits:
            best = per_tune[int(np.searchsorted(index.tune_ids, hits[0].tune_id))]
            agree += best >= per_tune.max() - 1e-9
        else:
            agree += per_tune.max() <= 0
    return {
        "n": queries,
        "top5_all": top_all / queries,
        "top5_seeds": top_seeds / queries,
        "lost": lost / queries,
        "gained": gained / queries,
        "agree1": agree / queries,
        "ms_all": statistics.median(times),
    }
