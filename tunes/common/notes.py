"""
Notes typed as text: ``D E F# G``, ``Bb3 c5``, or MIDI numbers (``62 64 66``) -> MIDI note numbers.

This is what the command line takes (``python -m tunes.recognise query INDEX D E F# G``).
A phrase written in ABC is read by :func:`tunes.abc.abc_pitches`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Generator

_NAME = re.compile(r"([A-Ga-g])([#b\u266f\u266d]?)(-?\d)?")
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
START_OCTAVE = 4  # a first note with no octave of its own: ``C`` is middle C (MIDI 60)


def pitches_from_names(words: Iterable[str]) -> list[int | Generator]:
    """
    MIDI note numbers from words that are note names (``D``, ``F#``, ``Bb``, ``c``, with an octave ``C4`` = 60, ``A3``)
    or numbers.

    ``#`` or ``b`` after the letter is a sharp or a flat, either case of the letter is the same note.
    A name with no octave is put in the octave nearest to the note before it (the first one in octave 4, a tie goes up),
    so ``D E F# G A B C D`` goes up the scale. You need to write the octave (``G3 D4``) when a leap means that
    the nearest note would turn around. A number is a MIDI note number. Commas between the words are blanks.
    Anything else is a ``ValueError``.
    """
    pitches: list[int | Generator] = []
    for word in " ".join(words).replace(",", " ").split():
        if word.isdigit():
            if int(word) > 127:
                raise ValueError(f"not a MIDI note: {word!r}")
            pitches.append(int(word))
            continue
        m = _NAME.fullmatch(word)
        if not m:
            raise ValueError(
                f"not a note: {word!r} (a note name such as D, F#, Bb or c5, or a MIDI number)"
            )
        letter, mark, octave = m.groups()
        shift = 1 if mark in ("#", "\u266f") else -1 if mark else 0
        base = _SEMITONE[letter.upper()] + shift
        if octave is not None:
            pitch = 12 * (int(octave) + 1) + base
        elif not pitches:
            pitch = 12 * (START_OCTAVE + 1) + base
        else:
            previous = pitches[-1]
            pitch = min(
                (12 * (o + 1) + base for o in range(-1, 10)),
                key=lambda c: (abs(c - previous), -c),
            )
        if not 0 <= pitch <= 127:
            raise ValueError(f"not a MIDI note: {word!r} is {pitch}")
        pitches.append(pitch)
    return pitches
