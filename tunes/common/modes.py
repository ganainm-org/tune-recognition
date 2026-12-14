"""Key signatures for "<tonic><mode>" names such as ``Gmajor``, ``F#minor``, ``Bbdorian``, ``Amixolydian``.

The legacy converter used a hand-written table with 44 entries, unknown modes silently fell back to "no
accidentals". Here the signature is computed from the circle of fifths, so every tonic/mode combination with at
most seven sharps or flats works, and anything else raises :class:`UnknownModeError` instead of guessing.
"""

from __future__ import annotations

import re
from functools import lru_cache

LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

_SHARP_ORDER = "FCGDAEB"
_FLAT_ORDER = "BEADGCF"

# Position of the major key with this tonic on the circle of fifths (sharps > 0, flats < 0).
_MAJOR_FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F": -1}
# Shift on the circle of fifths of a mode relative to the major key on the same tonic.
_MODE_FIFTHS = {
    "major": 0,
    "mixolydian": -1,
    "dorian": -2,
    "minor": -3,
    "phrygian": -4,
    "lydian": 1,
    "locrian": -5,
}
# Accepted spellings: prefix -> canonical name (checked in order, "mix" must precede the bare "m").
_ALIASES = (
    ("maj", "major"),
    ("ion", "major"),
    ("min", "minor"),
    ("aeo", "minor"),
    ("mix", "mixolydian"),
    ("dor", "dorian"),
    ("phr", "phrygian"),
    ("lyd", "lydian"),
    ("loc", "locrian"),
)

_NAME_RE = re.compile(r"^([A-Ga-g])([#b]?)\s*([A-Za-z]*)$")


class UnknownModeError(ValueError):
    """The mode string is not a supported "<tonic><mode>" name."""


def parse_mode(name: str) -> tuple[str, int, str]:
    """Split ``"F#minor"`` into ``("F", 1, "minor")``: tonic letter, accidental (+1/-1/0), canonical mode."""
    match = _NAME_RE.match(name.strip()) if isinstance(name, str) else None
    if not match:
        raise UnknownModeError(f"unrecognised mode {name!r}")
    letter, acc, rest = match.groups()
    rest = rest.lower()
    if rest == "":
        mode = "major"
    elif rest == "m":
        mode = "minor"
    else:
        for prefix, canonical in _ALIASES:
            if rest.startswith(prefix):
                mode = canonical
                break
        else:
            raise UnknownModeError(f"unrecognised mode {name!r}")
    return letter.upper(), {"#": 1, "b": -1, "": 0}[acc], mode


@lru_cache(maxsize=None)
def _alterations(name: str) -> tuple[tuple[str, int], ...]:
    letter, acc, mode = parse_mode(name)
    fifths = _MAJOR_FIFTHS[letter] + 7 * acc + _MODE_FIFTHS[mode]
    if abs(fifths) > 7:
        raise UnknownModeError(
            f"{name!r} needs {abs(fifths)} accidentals, theoretical keys are not supported"
        )
    if fifths >= 0:
        return tuple((note, 1) for note in _SHARP_ORDER[:fifths])
    return tuple((note, -1) for note in _FLAT_ORDER[:-fifths])


_KEY_RE = re.compile(
    r"^\s*([A-Ga-g][#b]?)\s*(m(?:in(?:or)?)?|maj(?:or)?|dor(?:ian)?|mix(?:olydian)?|lyd(?:ian)?|phr(?:ygian)?|loc(?:rian)?|aeo(?:lian)?|ion(?:ian)?)?\b",
    re.IGNORECASE,
)


def parse_key(value: str | None) -> str | None:
    """The value of a ``K:`` field as a ``"<tonic><mode>"`` name: ``"Em"`` -> ``"Em"``, ``"D Mix"`` -> ``"Dmix"``, ``"G exp ^f"`` -> ``"G"``
    (explicit accidentals are not read), None if there is no readable tonic or the key is not supported.
    """
    if not value:
        return None
    match = _KEY_RE.match(value)
    if not match:
        return None
    tonic, mode = match.group(1), (match.group(2) or "").lower()
    name = tonic[0].upper() + tonic[1:] + mode
    try:
        parse_mode(name)
    except UnknownModeError:
        return None
    return name


def key_alterations(name: str) -> dict[str, int]:
    """Accidentals implied by the key signature: ``{"F": 1}`` for G major, ``{"B": -1}`` for F major, …"""
    return dict(_alterations(name))
