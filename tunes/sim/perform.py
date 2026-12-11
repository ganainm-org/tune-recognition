"""Simulated queries: play an excerpt of a stored tune the way a person might, mistakes included.

The truth of a simulated query is the tune it was taken from, so recognition can be scored (``bench/recognition.py``)
without a person, a microphone or a MIDI controller. Two kinds of performance:

* **untimed** (:func:`untimed_performance`): the pitches in order, nothing else.
* **timed** (:func:`timed_performance`): MIDI-like events with times, the way an instrument delivers them, so that what
  a real player does to the notes can be put through the recogniser.

What the simulation does to the notes of an excerpt: it plays them in another key and octave, and with the given rates a
note is another pitch one or two semitones off (``substitute``), is left out (``drop``), is preceded by a stray
neighbouring note (``insert``) or is played twice (``repeat``, the store has no repeated onsets, so a repeat must not
matter). A timed performance adds a :class:`Style`: tempo (and its drift), timing jitter, dotted rhythm, how short the
notes are held (articulation gaps) or how long (overlapping notes), ornaments (cuts, taps and rolls: extra short notes),
the encoding of a note-off (``0x80``, or a note-on with velocity 0) and a start time that is not 0.

The simulation is *ours*: the numbers of the presets in :data:`STYLES` are guesses of what a session player does, to be
replaced by what the owner's WARBL recordings show (slice 4).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Noise:
    substitute: float = 0.0
    drop: float = 0.0
    insert: float = 0.0
    repeat: float = 0.0

    @classmethod
    def level(cls, n: float) -> "Noise":
        """One knob: a share ``n`` of the notes wrong, half as many left out or added, as many repeated."""
        return cls(substitute=n, drop=n / 2, insert=n / 2, repeat=n)


def excerpt_start(rng: random.Random, n_intervals: int, notes: int) -> int | None:
    """Where an excerpt of ``notes`` notes starts in a setting of ``n_intervals`` intervals (``None`` if it is too short)."""
    n = notes - 1
    if n_intervals < n:
        return None
    return rng.randrange(0, n_intervals - n + 1)


def excerpt(rng: random.Random, intervals: np.ndarray, notes: int) -> np.ndarray | None:
    """``notes - 1`` consecutive intervals of a setting from a random place (``None`` if the setting is too short)."""
    start = excerpt_start(rng, len(intervals), notes)
    return None if start is None else np.asarray(intervals[start : start + notes - 1])


def excerpt_timed(
    rng: random.Random, intervals: np.ndarray, durations: np.ndarray, notes: int
) -> tuple[np.ndarray, list[int]] | None:
    """:func:`excerpt` with the duration (eighths) of every note of it, ``notes`` values: the first note has the duration
    of the onset before the excerpt (2 if the excerpt starts the setting, the store has no first note).
    """
    start = excerpt_start(rng, len(intervals), notes)
    if start is None:
        return None
    first = int(durations[start - 1]) if start > 0 else 2
    return np.asarray(intervals[start : start + notes - 1]), [first] + [
        int(d) for d in durations[start : start + notes - 1]
    ]


def pitches(intervals: np.ndarray, start: int) -> list[int]:
    """The notes of a run of intervals, the first one at ``start``."""
    return [int(x) for x in start + np.concatenate([[0], np.cumsum(intervals)])]


def untimed_performance(
    rng: random.Random,
    intervals: np.ndarray,
    noise: Noise = Noise(),
    key: int | None = None,
) -> list[int]:
    """The pitches somebody would play for these intervals: in a random key and octave, with mistakes."""
    notes = pitches(intervals, 55 + (rng.randrange(0, 24) if key is None else key))
    played: list[int] = []
    for pitch in notes:
        if rng.random() < noise.drop:
            continue
        if rng.random() < noise.insert:
            played.append(pitch + rng.choice((-2, -1, 1, 2)))
        if rng.random() < noise.substitute:
            pitch += rng.choice((-2, -1, 1, 2))
        played.append(pitch)
        if rng.random() < noise.repeat:
            played.append(pitch)
    return played or [notes[0]]


# ---------------------------------------------------------------------------------------------------------------
# timed performances

NOTE_ON = 0x90
NOTE_OFF = 0x80


@dataclass(frozen=True)
class Event:
    """One MIDI message as an instrument delivers it: ``time`` in seconds, ``status`` ``0x90`` / ``0x80``, the note and
    the velocity. A note-on with velocity 0 *is* a note-off (many instruments and drivers send it that way).
    """

    time: float
    status: int
    pitch: int
    velocity: int

    @property
    def is_on(self) -> bool:
        return self.status == NOTE_ON and self.velocity > 0

    @property
    def is_off(self) -> bool:
        return not self.is_on


@dataclass(frozen=True)
class Style:
    """
    How a person plays (all rates are per note unless said otherwise).

    ``eighth``       seconds per eighth note, ``None`` = anywhere between 0.11 and 0.22 s, drawn per performance
    ``drift``        the tempo changes by a random factor ``exp(N(0, drift))`` at every note (0.01: about 4 % over 16 notes)
    ``jitter``       onset error, standard deviation as a share of an eighth
    ``dotted``       how much later the off-beat eighths fall, in eighths (0 straight, 1/3 triplet swing, 1/2 dotted)
    ``gap``          mean share of a note's length that is silence before the next note (articulation)
    ``overlap``      probability that a note is still held when the next one starts (by up to a quarter of an eighth)
    ``cut``          probability of a cut (a very short note above) on a note, ``tap`` one below
    ``roll``         probability of a roll (note, cut, note, tap, note) on a note of three eighths or more
    ``grace``        seconds one cut or tap lasts
    ``zero_velocity_off``  the note-offs are note-ons with velocity 0
    """

    eighth: float | None = None
    drift: float = 0.0
    jitter: float = 0.0
    dotted: float = 0.0
    gap: float = 0.1
    overlap: float = 0.0
    cut: float = 0.0
    tap: float = 0.0
    roll: float = 0.0
    grace: float = 0.03
    zero_velocity_off: bool = False


STYLES = {
    "steady": Style(),  # a metronome: exact onsets, a short gap between notes, no ornaments
    "session": Style(
        drift=0.01,
        jitter=0.05,
        dotted=0.15,
        gap=0.12,
        overlap=0.1,
        cut=0.12,
        tap=0.08,
        roll=0.3,
    ),
    "rough": Style(
        drift=0.03,
        jitter=0.12,
        dotted=0.3,
        gap=0.2,
        overlap=0.25,
        cut=0.25,
        tap=0.15,
        roll=0.6,
        zero_velocity_off=True,
    ),
}

_MIN_NOTE = 0.02  # seconds, no note is shorter than this
_FIRST_AT = 30.0  # the first event is somewhere in the first 30 s (an instrument's clock does not start with the phrase)


def _sounded(
    rng: random.Random, notes: list[int], durations: list[int], noise: Noise
) -> list[tuple[int | None, float]]:
    """``(pitch, eighths)`` of what is played, in time order: the notes with the mistakes of ``noise``, ``None`` is a rest
    (a left-out note keeps its time: the player goes on with the beat)."""
    items: list[tuple[int | None, float]] = []
    for pitch, d in zip(notes, durations):
        if rng.random() < noise.drop:
            items.append((None, float(d)))
            continue
        if rng.random() < noise.insert:
            items.append(
                (pitch + rng.choice((-2, -1, 1, 2)), 1.0)
            )  # a stumble: it takes time of its own
        if rng.random() < noise.substitute:
            pitch += rng.choice((-2, -1, 1, 2))
        if rng.random() < noise.repeat:
            items.append((pitch, d / 2))  # the note is struck twice, half as long each
            items.append((pitch, d / 2))
        else:
            items.append((pitch, float(d)))
    while items and items[0][0] is None:
        items.pop(0)  # nothing is heard before the first note
    return items


def timed_performance(
    rng: random.Random,
    intervals: np.ndarray,
    durations: list[int],
    noise: Noise = Noise(),
    style: Style = Style(),
    key: int | None = None,
) -> list[Event]:
    """The events of somebody playing these notes: ``intervals`` (semitones) and the duration of each of the
    ``len(intervals) + 1`` notes in eighths (:func:`excerpt_timed`), in a random key and octave, with the mistakes of
    ``noise`` and the manner of ``style``. Events are in time order (a note-off before a note-on at the same time).
    """
    notes = pitches(intervals, 55 + (rng.randrange(0, 24) if key is None else key))
    items = _sounded(rng, notes, list(durations), noise)
    eighth = style.eighth or math.exp(rng.uniform(math.log(0.11), math.log(0.22)))
    t0 = rng.uniform(0.0, _FIRST_AT)
    # onsets and nominal ends in seconds
    scale, now, position = 1.0, 0.0, 0.0
    onset, end = [], []
    for pitch, d in items:
        if style.drift:
            scale *= math.exp(rng.gauss(0.0, style.drift))
        late = (
            style.dotted
            if abs(position - round(position)) < 1e-9 and round(position) % 2 == 1
            else 0.0
        )
        jitter = rng.gauss(0.0, style.jitter) if style.jitter else 0.0
        at = now + (late + jitter) * eighth * scale
        if onset:
            at = max(at, onset[-1] + _MIN_NOTE)
        onset.append(at)
        now += d * eighth * scale
        end.append(now)
        position += d
    events: list[Event] = []

    def on(time: float, pitch: int) -> None:
        events.append(Event(t0 + time, NOTE_ON, pitch, rng.randint(50, 110)))

    def off(time: float, pitch: int) -> None:
        events.append(
            Event(t0 + time, NOTE_ON, pitch, 0)
            if style.zero_velocity_off
            else Event(t0 + time, NOTE_OFF, pitch, 64)
        )

    for k, (pitch, d) in enumerate(items):
        if pitch is None:
            continue
        start = onset[k]
        following = items[k + 1][0] is not None if k + 1 < len(items) else False
        length = max(end[k] - start, _MIN_NOTE)
        stop = end[k] - min(max(rng.gauss(style.gap, style.gap / 2), 0.0), 0.6) * length
        if following and rng.random() < style.overlap:
            stop = (
                onset[k + 1] + rng.uniform(0.0, 0.25) * eighth
            )  # still held when the next note starts
        stop = max(stop, start + _MIN_NOTE)
        if d >= 3 and rng.random() < style.roll:  # note, cut, note, tap, note
            g = min(style.grace, length / 8)
            a, b = start + 0.35 * (stop - start), start + 0.6 * (stop - start)
            on(start, pitch)
            off(a, pitch)
            on(a, pitch + rng.choice((1, 2, 2, 3)))
            off(a + g, events[-1].pitch)
            on(a + g, pitch)
            off(b, pitch)
            on(b, pitch - rng.choice((1, 2, 2)))
            off(b + g, events[-1].pitch)
            on(b + g, pitch)
            off(stop, pitch)
            continue
        grace = None
        if rng.random() < style.cut:
            grace = pitch + rng.choice((1, 2, 2, 3))
        elif rng.random() < style.tap:
            grace = pitch - rng.choice((1, 2, 2))
        if grace is not None and stop - start > 2 * style.grace:
            on(start, grace)
            off(start + style.grace, grace)
            start += style.grace
        on(start, pitch)
        off(stop, pitch)
    events.sort(key=lambda e: (e.time, e.is_on))
    return events


def played_pitches(events: list[Event]) -> list[int]:
    """The pitches of the note-ons in time order: what the page sends the service today (no timing, every note-on counts,
    a note-on with velocity 0 is a note-off)."""
    return [e.pitch for e in events if e.is_on]
