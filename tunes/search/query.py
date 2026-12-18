"""
Reduce a live performance to the written melody that the index stores.

Problem
-------
The index holds written tunes: notes on a grid of eighths,
without grace notes or rolls (:mod:`tunes.abc`).
A performance differs from this.
An instrument sends *events* (note-on, note-off).
The player adds to the tune:

* cuts (a very short note above) and taps (below), before or after a note
* rolls (note, cut, note, tap, note) on a long note
* notes that overlap or end early
* fingerings that pass through other notes
* flicker (a note that switches on and off)

The matcher compares notes with the written tunes.
Every ornament left in would count as a wrong note.
So the played notes are reduced in the same way as the written ones.

Pipeline
--------
    events --notes_from_events--> notes --main_melody(pulse)--> melody
        --> matcher (tunes.recognise)

Steps
-----
:func:`notes_from_events`
    Turns events into notes.

    * Pairs each note-on with its note-off.
      A note-on with velocity 0 is a note-off.
    * Ends a note that is struck again.
    * Merges a flicker (the same pitch again within a few milliseconds).
    * Closes a note that was never released.

:func:`estimate_pulse`
    Estimates the pulse (the length of an eighth) from the notes alone.
    No click track is needed.
    It takes the lower quartile of the times between note starts.
    Ornaments and passing notes are excluded.

    The estimate can be off by a factor of two
    (a slow air of quarters, a fast run of sixteenths).
    So :func:`hypotheses` tries the pulse, half of it and twice it.
    :func:`recognise_events` keeps the reading the matcher scores best.

:func:`main_melody`
    Reduces the notes to the written melody, for a given pulse.

    * A note is dropped if the time to the next note is much shorter
      than an eighth (``THETA``).
      It is an ornament, a passing note or a flicker.
      Its time goes to the note before.
    * Two quick notes of about half an eighth each (a pair of sixteenths)
      fill one slot of the written tune.
      The first one is kept (the store's rule).
    * Notes of the same pitch that become neighbours are merged.

Limits
------
The reduction is based on note timing.
It cannot tell a wrong note from a right one.
These stay in the melody and reach the matcher as ordinary notes:

* an ornament played slowly
* a wrong note that lasts as long as a right one
* a note that was left out

The matcher is built for this.
It tolerates a share of wrong notes (:mod:`tunes.align`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tunes.sim.perform import Event
from tunes.recognise import Query, Recognition, Recogniser, Rhythm, untimed_query

MERGE_GAP = 0.02  # s: the same pitch struck again this soon after its release is a flicker, one note
FLOOR = 0.04  # s: a note shorter than this never counts, however slow the tune
THETA = 0.55  # a note shorter than this share of an eighth (to the next note) is not part of the melody
PAIR_LOW = 0.35  # two quick notes each between this share of an eighth and THETA are a pair of sixteenths
UNKNOWN_PULSE_FLOOR = 0.06  # s: the shortest note that counts when there are too few notes to tell the tempo
MIN_FOR_PULSE = 4  # notes needed to estimate the tempo
PULSE_QUANTILE = 0.25
PULSE_FROM = 0.06  # s: times between notes shorter than this are ornaments, they do not tell the tempo
PULSE_TO = 1.5  # s: nor do pauses
SCALES = (
    1.0,
    0.5,
    2.0,
)  # the readings of the tempo that are tried, the likeliest first


@dataclass(frozen=True)
class Note:
    pitch: int
    onset: float  # seconds
    end: float  # seconds (when the instrument said the note ended)


@dataclass(frozen=True)
class Melody:
    """What counts of a performance, for one reading of the tempo."""

    pitches: list[int]  # the notes of the melody, in order
    durations: list[
        float
    ]  # seconds from each of these notes to the next (the last: how long it sounded)
    pulse: (
        float | None
    )  # seconds per eighth that was assumed (``None``: too few notes to tell)
    played: int  # notes played, before anything was left out
    ignored: list[bool] = field(
        default_factory=list
    )  # for each played note: left out as an ornament or a passing note

    @property
    def kept(self) -> int:
        return len(self.pitches)


def notes_from_events(events: list[Event]) -> list[Note]:
    """The notes of a stream of events, in the order they start. Monophonic is not assumed: every pitch has its own state."""
    ordered = sorted(events, key=lambda e: e.time)
    sounding: dict[int, float] = {}
    notes: list[Note] = []
    for e in ordered:
        if e.is_on:
            if (
                e.pitch in sounding
            ):  # struck again without being released: the first strike ends here
                notes.append(Note(e.pitch, sounding[e.pitch], e.time))
            sounding[e.pitch] = e.time
        else:
            start = sounding.pop(e.pitch, None)
            if (
                start is not None
            ):  # a note-off for a note that was never struck says nothing
                notes.append(Note(e.pitch, start, max(e.time, start)))
    if sounding:
        last = ordered[-1].time
        notes.extend(
            Note(pitch, start, max(last, start)) for pitch, start in sounding.items()
        )  # never released: sounds until the end
    notes.sort(key=lambda n: (n.onset, n.pitch))
    merged: list[Note] = []
    for n in notes:
        if (
            merged
            and merged[-1].pitch == n.pitch
            and n.onset - merged[-1].end <= MERGE_GAP
        ):
            merged[-1] = Note(
                n.pitch, merged[-1].onset, max(merged[-1].end, n.end)
            )  # a flicker
        else:
            merged.append(n)
    return merged


def _times_to_next(notes: list[Note]) -> list[float]:
    """For each note the time to the next note's start, for the last, how long it sounded."""
    return [notes[i + 1].onset - notes[i].onset for i in range(len(notes) - 1)] + (
        [notes[-1].end - notes[-1].onset] if notes else []
    )


def estimate_pulse(notes: list[Note]) -> float | None:
    """
    Seconds per eighth, or ``None`` if there are too few notes to tell.
    The lower quartile of the times between starts that are neither ornaments nor pauses,
    in a reel most notes are eighths, the longer ones are two, three, four of them.
    """
    times = [t for t in _times_to_next(notes)[:-1] if PULSE_FROM <= t <= PULSE_TO]
    if len(times) < MIN_FOR_PULSE - 1:
        return None
    pulse = float(np.quantile(times, PULSE_QUANTILE))
    for _ in range(4):  # the lower quartile is pulled down by ornaments: follow the main beats
        near = [t for t in times if 0.75 * pulse <= t <= 1.5 * pulse]
        if len(near) < 3:
            break
        new = float(np.median(near))
        done = abs(new - pulse) < 0.01 * pulse
        pulse = new
        if done:
            break
    return pulse


def main_melody(notes: list[Note], pulse: float | None, theta: float = THETA) -> Melody:
    """
    The melody of ``notes`` for a pulse (see the module text). ``pulse=None`` drops what is shorter than
    ``UNKNOWN_PULSE_FLOOR`` only.
    """
    n = len(notes)
    if not n:
        return Melody([], [], pulse, 0, [])
    times = _times_to_next(notes)
    limit = max(FLOOR, theta * pulse) if pulse else UNKNOWN_PULSE_FLOOR
    short = [t < limit for t in times]
    if (
        pulse
    ):  # two quick notes that fill one eighth between them: the written tune has one slot, its first note
        low = PAIR_LOW * pulse
        i = 0
        while i < n:
            if not short[i]:
                i += 1
                continue
            j = i
            while j < n and short[j]:
                j += 1
            if j - i == 2 and times[i] >= low and times[i + 1] >= low:
                short[i] = False  # the first of the pair counts
            i = j
    keep = [i for i in range(n) if not short[i]]
    if not keep:
        return Melody([], [], pulse, n, [True] * n)
    # a left-out note gives its time to the note before it, notes before the first kept one are not part of the melody
    durations = [
        notes[keep[k + 1]].onset - notes[keep[k]].onset for k in range(len(keep) - 1)
    ] + [notes[-1].end - notes[keep[-1]].onset]
    pitches = [notes[i].pitch for i in keep]
    return Melody(pitches, durations, pulse, n, short)


def hypotheses(events: list[Event]) -> list[Melody]:
    """The melodies of the readings of the tempo (the estimated pulse, half, double), without repeats of the same melody."""
    notes = notes_from_events(events)
    pulse = estimate_pulse(notes)
    out: list[Melody] = []
    for scale in SCALES if pulse else (1.0,):
        melody = main_melody(notes, pulse * scale if pulse else None)
        if all(melody.pitches != other.pitches for other in out):
            out.append(melody)
    return [m for m in out if m.kept >= 2] or out[
        :1
    ]  # a reading that leaves nothing (every note shorter than its eighths) says nothing


@dataclass(frozen=True)
class Performance:
    recognition: Recognition
    melody: Melody  # the reading that the matcher liked best
    tried: int  # readings of the tempo tried


SIGMA_MIN = 0.2  # a player this regular still has timing noise
SIGMA_MAX = 0.6  # a player this loose gives the rhythm little weight
SIGMA_SCALE = 2.0  # the spread allowed for the written durations, in spreads of the played ones from their nearest whole eighth


def player_sigma(played: np.ndarray) -> float:
    """How loosely this player keeps time, as the ``sigma`` of :func:`tunes.recognise.rhythm_bits`: the spread of the notes'
    lengths (in eighths) from the nearest whole number of eighths, from the notes alone: a metronome sits on them, a player
    who swings or rushes does not, and a rhythm that is not kept is worth less as evidence.
    """
    played = played[(played >= 0.5) & (played <= 4.5)]
    if len(played) < 4:
        return SIGMA_MAX
    x = np.log2(played)
    residual = np.abs(x[:, None] - np.log2(np.arange(1, 5))[None, :]).min(axis=1)
    spread = 1.4826 * float(np.median(residual))
    return float(np.clip(SIGMA_SCALE * spread, SIGMA_MIN, SIGMA_MAX))


def rhythm_of(melody: Melody, q: Query) -> Rhythm | None:
    """How long each note of the query lasted: the durations of the melody's notes, a repeated pitch (which the query merges into
    the note before) adding its time to that note. ``None`` when the tempo is not known.
    """
    if not melody.pulse or not len(q.intervals):
        return None
    start = np.r_[
        q.first, q.arrives_at
    ]  # the melody note that each note of the query starts at
    durations = np.add.reduceat(np.asarray(melody.durations, dtype=float), start)
    return Rhythm(
        durations,
        float(melody.pulse),
        player_sigma(durations[:-1] / float(melody.pulse)),
    )


def recognise_events(
    recogniser: Recogniser,
    events: list[Event],
    top: int = 10,
    type_filter: str | None = None,
    rhythm: bool = True,
) -> Performance:
    """Recognise a performance: every reading of the tempo is asked, the one with the best score wins (the first, the
    likeliest, on a tie). With ``rhythm`` the lengths of the notes count as evidence too (in eighths of that reading).
    """
    readings = hypotheses(events) or [Melody([], [], None, 0, [])]
    best: tuple[float, Melody, Recognition] | None = None
    for melody in readings:
        q = untimed_query(melody.pitches)
        result = recogniser.recognise(
            q,
            top=top,
            type_filter=type_filter,
            rhythm=rhythm_of(melody, q) if rhythm else None,
        )
        score = result.hits[0].score if result.hits else -1.0
        if best is None or score > best[0]:
            best = (score, melody, result)
    assert best is not None
    return Performance(best[2], best[1], len(readings))


def query_of(melody: Melody) -> Query:
    """The matcher's query of a melody."""
    return untimed_query(melody.pitches)
