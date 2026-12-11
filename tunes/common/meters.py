"""Meters: the eighth-note grid of a bar, and a "difference mark" for comparing bars of different meters/types.

Bars are stored on a fixed grid of eighth-note slots (``slots_per_bar``): 4/4 -> 8, 6/8 -> 6, 9/8 -> 9, 2/4 -> 4 …
A bar can only be compared slot-by-slot with a bar of the same grid, across grids it needs an alignment.

Rather than forbidding cross-meter or cross-type matches (a jig bar may well resemble a slip-jig bar, a reel bar a
hornpipe bar), every comparison carries a *difference mark* so downstream code can flag, weigh or filter it.
"""

from __future__ import annotations

import re
from fractions import Fraction

SAME = 0  # same meter, same tune type
TYPE = 1  # same meter, different tune type (reel vs hornpipe, jig vs slide, …)
GRID = 2  # different meter, same number of slots per bar (6/8 vs 3/4)
SHAPE = 3  # different number of slots per bar (6/8 jig vs 9/8 slip jig): no slot-by-slot comparison
UNKNOWN = 4  # a meter could not be read

NAMES = {
    SAME: "same",
    TYPE: "type differs",
    GRID: "meter differs, same grid",
    SHAPE: "grid differs",
    UNKNOWN: "unknown",
}

_METER_RE = re.compile(r"^(\d+)\s*/\s*(\d+)$")
_ALIASES = {"C": "4/4", "C|": "2/2"}


def parse_meter(meter: str) -> tuple[int, int] | None:
    """``"6/8"`` -> ``(6, 8)``, ``"C"`` -> ``(4, 4)``, None if it is not a plain fraction."""
    text = _ALIASES.get((meter or "").strip(), (meter or "").strip())
    match = _METER_RE.match(text)
    if not match or int(match[2]) == 0:
        return None
    return int(match[1]), int(match[2])


def slots_per_bar(meter: str) -> int | None:
    """Eighth-note slots in a full bar, None for meters that do not fit the eighth-note grid (e.g. 7/16)."""
    parsed = parse_meter(meter)
    if parsed is None:
        return None
    slots = Fraction(8 * parsed[0], parsed[1])
    return int(slots) if slots.denominator == 1 else None


def difference_mark(meter_a: str, type_a: str, meter_b: str, type_b: str) -> int:
    """How different two bars' *contexts* are: SAME < TYPE < GRID < SHAPE (UNKNOWN if a meter is unreadable).

    A missing tune type is treated as "same type".
    """
    slots_a, slots_b = slots_per_bar(meter_a), slots_per_bar(meter_b)
    if slots_a is None or slots_b is None:
        return UNKNOWN
    if slots_a != slots_b:
        return SHAPE
    if parse_meter(meter_a) != parse_meter(
        meter_b
    ):  # 6/8 and 3/4 are different meters on the same grid
        return GRID
    if (
        (type_a or "").strip().lower() != (type_b or "").strip().lower()
        and type_a
        and type_b
    ):
        return TYPE
    return SAME


__all__ = ["parse_meter", "slots_per_bar", "difference_mark"]
