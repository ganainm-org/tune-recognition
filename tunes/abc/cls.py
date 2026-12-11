from dataclasses import dataclass, field
from typing import List, NamedTuple


@dataclass(frozen=True)
class IntervalBar:
    """
    A self-contained bar on the eighth-note grid (see module docstring).
    """

    entry: int | None
    lead: int
    body: tuple[int, ...]

    @property
    def slots(self) -> int:
        return len(self.body) + 1

    def to_dict(self) -> dict:
        return {"entry": self.entry, "lead": self.lead, "body": list(self.body)}


@dataclass(frozen=True)
class ParsedTune:
    bars: List["IntervalBar"]  # in played order
    source: list  # source[i] = index of the written bar that played bar i came from


@dataclass
class StaticBar:
    """
    A written bar with absolute pitches, independent of its neighbours.
    """

    slots: int
    onsets: dict  # slot -> pitch in semitones


class BarLine(NamedTuple):
    """
    A bar line as the repeat rules need it: ``|:``  ``:|``  ``::``  ``|1``  ``[1,3``  ``:|2``  ``||``.
    """

    repeat_start: bool  # |:  ::
    repeat_end: bool  # :|  ::
    endings: (
        tuple[int, ...] | None
    )  # the passes of a numbered ending, None if it has none
    double: bool  # ||  |]  [|
    starts: int  # the repeats the colons after the bar start (|:: is two)
    ends: int  # the repeats the colons before the bar end
    passes: int  # the most passes it asks for


@dataclass
class Group:
    """
    What stands between two bar lines, with the bar line that opens it (None for what stands before the first one).
    """

    opening: BarLine | None
    bars: list[int] = field(
        default_factory=list
    )  # its written bars in ``static`` (a line break cuts a group into several)
    music: bool = False  # a note or a rest stands in it


class Note:
    """
    A note as far as the next note needs it: its letter and octave, the accidentals, the tie.
    """

    __slots__ = ("key", "accidental", "bar_accidental", "pitch", "units", "tie")

    def __init__(
        self,
        key: tuple[str, int],
        accidental: int | None,
        bar_accidental: int | None,
        pitch: int,
        units: float,
    ):
        self.key = key
        self.accidental = accidental  # written on this note
        self.bar_accidental = (
            bar_accidental  # in force from earlier in the bar, or handed over by a tie
        )
        self.pitch = pitch
        self.units = units  # in units of L:
        self.tie = False  # tied to the following note


@dataclass
class BookTune:
    collection: str
    file: str
    number: str
    titles: list[str]
    meter: str
    key: str  # raw K: value
    rhythm: str
    composer: str
    transcriber: str
    source_ref: str
    unit: str
    body: str
    errors: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.titles[0] if self.titles else ""


__all__ = [
    "IntervalBar",
    "ParsedTune",
    "StaticBar",
    "BarLine",
    "Group",
    "Note",
    "BookTune",
]
