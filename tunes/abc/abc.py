"""
ABC body -> interval bars.

:func:`parse_abc` reads a tune into self-contained bars in *played* order.
Each :class:`IntervalBar` is ``entry`` + ``lead`` + ``body``:

* the bar sits on a fixed grid of eighth-note slots (``slots == len(body) + 1``);
* ``lead`` is the slot of the bar's first onset (0 for almost every bar), ``-1`` (``NO_ONSET``) if the bar
  has no onset at all (rests / a held-over note);
* ``body`` holds slots ``1 .. slots-1``: an onset contributes the interval in semitones to the previous onset
  *inside the bar*, a held note or a rest contributes 0, and the first onset of the bar contributes 0 (its
  interval is the ``entry``);
* ``entry`` is the interval from the last onset of the previous *played* bar to the first onset of this bar;
  ``None`` for the first bar of the tune.

The ``body`` of a bar never depends on its neighbours, and the first bar of a tune is as long as any
other. Repeats and first/second endings are expanded to the order they are played, so a tune written with
repeat signs and the same tune written out give the same bars. ``ParsedTune.source[i]`` tells which written bar
played bar ``i`` came from. ``parse_abc(..., expand_repeats=False)`` gives the bars as they are written, and
:func:`read_written` the written bars with their absolute pitches.

"""

from __future__ import annotations

import argparse
import math
import re
import sys
from functools import lru_cache

from .cls import (
    IntervalBar,
    ParsedTune,
    StaticBar as _StaticBar,
    BarLine as _BarLine,
    Group as _Group,
    Note as _Note,
)
from tunes.common.modes import NATURAL, UnknownModeError, key_alterations, parse_key

NO_ONSET = -1

_EPS = 1e-9
_EIGHTHS = 8  # a whole note is eight eighths
_MAX_PASSES = 8  # an ending number or a run of colons beyond this is a typo, the tune is then played as written


def _length_groups(prefix: str) -> str:
    """
    The length after a note, a chord or a rest (4.3): ``2``, ``/``, ``//``, ``3/2``, ``/4``
    (groups ``<prefix>num`` ``slash`` ``den``).
    """
    return rf"(?P<{prefix}num>\d+)?(?P<{prefix}slash>/+)?(?P<{prefix}den>\d+)?"


_TOKEN_RE = re.compile(  # noqa
    r"""
    (?P<field>\[(?P<fkey>[IKLMNPQRUVmr]):(?P<fvalue>[^\]]+)\])             # 3.2   inline field: the fields the standard allows inside a line
  | (?P<space>\s+)                                                          # 4.7   white space (beaming only)
  | (?P<note>(?P<nacc>\^\^|\^|__|_|=)?(?P<nletter>[A-Ga-g])(?P<noct>[,']*)"""
    + _length_groups("n")
    + r""")                                                                  # 4.1-4.3 accidental, letter, octave marks, length
  | (?P<open>\[(?![|\d]))                                                   # 4.17  a chord opens (a bar line [| or an ending [1 does not)
  | (?P<close>\]"""
    + _length_groups("c")
    + r""")                                                                  # 4.17  a chord closes, its length multiplies the first note's
  | (?P<barline>(?P<bar>(?:\[\|\]|\|\]|\[\||[|:])+(?:\[(?=\d))?|\[(?=\d))   # 4.8   | || |] [| [|] |: :| :: |:: and the like, [1 | [2 start an ending
    (?P<ending>\d+(?:[-,]\d+)*)?)                                           # 4.9-4.10 an ending: a list of numbers and ranges, no spaces (|1 :|2 [1,3 [1-3)
  | (?P<rest>(?P<rsym>[XZxz])"""
    + _length_groups("r")
    + r""")                                                                  # 4.5   z x rests, Z X multi-measure rests (Z4: four bars)
  | (?P<tuplet>\((?P<tp>[1-9]\d+(?=:)|[2-9])(?::(?P<tq>\d*))?(?::(?P<tr>\d*))?)   # 4.13  (3  (3:2  (3:2:2  (3::2, p is any number in the general form
  | (?P<tie>-)                                                              # 4.11  tie (the dotted tie .- is a shorthand decoration, then a tie)
  | (?P<grace>\{/?|\})                                                      # 4.12  {grace notes}, {/acciaccatura}
  | (?P<text>"[^"]*")                                                       # 4.18-4.19 a chord symbol or an annotation
  | (?P<decoration>![^!\s\[\]|:]+!|\+[^+\s\[\]|:]+\+)                       # 4.14  !trill! (and the deprecated +trill+): no space [ ] | : in a name
  | (?P<broken>[<>]+)                                                       # 4.4   broken rhythm > >> >>> < << <<<
  | (?P<slur>[()])                                                          # 4.11  slurs (a tuplet is tried first)
  | (?P<shorthand>[.~HLMOPSTuv])                                            # 4.14  . ~ H L M O P S T u v (the dotted bar line .| is a . and a |)
  | (?P<spacer>y)                                                           # 6.1.2 spacer
  | (?P<overlay>&)                                                          # 7.4   voice overlay
  | (?P<continuation>\\(?=\s*$))                                            # 6.1.1 a backslash at the end of the line
  | (?P<ignored>[*#;?@`$])                                                  # 8.1 reserved characters, 4.7 back quote, 6.1.1 $ (a score line break)
  | (?P<other>.)                                                            # anything else (also a lone ! or +): no meaning in the music
    """,
    re.VERBOSE,
)
# tokens the reader treats like white space
_BLANK = frozenset({"space", "text", "decoration"})
_INFO_RE = re.compile(r"^\s*([A-Za-z]):(?![|:])(.*)$")
# a percent sign escaped as \% is not a comment
_COMMENT_RE = re.compile(r"(?<!\\)%")
_UNIT_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_METER_RE = re.compile(r"\(?(\d+(?:\+\d+)*)\)?/(\d+)$")
# clef=bass, transpose=-2, bare clef names, exp
_KEY_SPECIFIER_RE = re.compile(r"\s*\b(\w+=\S*|treble|alto|tenor|bass|perc|exp)\b")
_KEY_ACCIDENTAL_RE = re.compile(r"(\^\^|\^|__|_|=)([a-gA-G])")  # K:D ^g
_KEY_ACCIDENTAL_STRIP_RE = re.compile(r"\s*(\^\^|\^|__|_|=)[a-gA-G]")
_ACCIDENTAL = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}
# the time (q) of a tuplet of p notes when none is written,
# ABC 2.1 4.13, (5 (7 (9 are in the time of 3 in a compound meter, else 2
_TUPLET_TIME = {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}


def _length(num: str | None, slash: str | None, den: str | None) -> float:
    """
    The length of a note or rest in units of ``L:``: ``A2`` 2, ``A/`` ½, ``A//`` ¼, ``A3/2`` 1.5.
    """
    numerator = int(num) if num else 1
    denominator = int(den) if den else 2 ** len(slash) if slash else 1
    return (
        numerator / denominator if denominator else float(numerator)
    )  # ``A/0`` is malformed: read as the plain length


def _meter_of(text: str) -> tuple[int, int] | None:
    """
    ``6/8`` -> (6, 8), ``C`` -> (4, 4), ``C|`` -> (2, 2), ``(2+3)/8`` -> (5, 8),
    ``none`` / ``free`` -> None, ValueError if unreadable.
    """
    text = re.sub(r"\s+", "", text)
    if text in ("none", "free", ""):
        return None
    if text == "C":
        return 4, 4
    if text == "C|":
        return 2, 2
    match = _METER_RE.match(text)
    if match is None or int(match[2]) == 0:
        raise ValueError(f"invalid meter {text!r}")
    return sum(int(part) for part in match[1].split("+")), int(match[2])


@lru_cache(maxsize=None)
def _bar_line(bar: str, ending: str | None) -> _BarLine:
    text = bar + (ending or "")
    if text.strip(":") == "":  # ::
        starts = ends = 1
    else:
        starts, ends = len(text) - len(text.rstrip(":")), len(text) - len(
            text.lstrip(":")
        )
    passes: list[int] = []
    if ending and ending[0].isdigit():
        for item in ending.split(","):
            low, _, high = item.partition("-")
            first = int(low)
            # more than that is a typo anyway
            passes.extend(
                range(first, (int(high) if high else first) + 1)[: _MAX_PASSES + 1]
            )
    return _BarLine(
        repeat_start=bar.endswith(":"),
        repeat_end=bar.startswith(":"),
        endings=tuple(passes) if passes else None,
        double=any(sign in bar for sign in ("||", "|]", "[|")),
        starts=starts,
        ends=ends,
        passes=max(max(passes, default=1), text.count(":") + 1),
    )


def _static_bar(events: list[tuple]) -> tuple[int, dict]:
    """
    Slots and onsets (slot -> pitch) of one bar's events.
    """
    onsets: dict[int, int] = {}
    t = 0.0
    for event in events:
        if event[0] == "n":
            _, pitch, dur, continued = event
            # a note with no length (``A0``) is no note
            if not continued and dur > _EPS:
                # a second short note in the same slot is dropped
                onsets.setdefault(int(t + _EPS), pitch)
            t += dur
        else:
            t += event[1]
    slots = math.ceil(t - _EPS)
    return slots, {slot: pitch for slot, pitch in onsets.items() if slot < slots}


def _closes(line: str, start: int) -> bool:
    """
    Whether a ``]`` comes before the next bar line (or the end of the line),
    after a chord was opened just before ``start``.
    """
    for m in _TOKEN_RE.finditer(line, start):
        if m.lastgroup == "close":
            return True
        if m.lastgroup == "barline":
            return False
    return False


class _Converter:
    """
    Reads the lines of a tune into written bars (``static``) and the groups between bar lines (``groups``).
    """

    def __init__(self, mode: str, meter: str | None):
        self.key_name, self.explicit_only, self.extra = mode, False, {}
        self.alterations = key_alterations(mode)  # raises UnknownModeError
        self.unit = 1.0  # L: in eighths
        try:
            self.meter = _meter_of(meter or "none")
        except ValueError:
            self.meter = None
        self.static: list[_StaticBar] = []
        self.groups: list[_Group] = [_Group(None)]
        self.pickup = (
            False  # something stands before the first bar line (a lead-in, or a field)
        )
        self.events: list[tuple] = (
            []
        )  # of the bar being read: ("n", pitch, eighths, notes for the tie) and ("r", eighths)
        self.tied_pitch: int | None = (
            None  # the pitch of a note that is tied to the next one
        )
        self.previous: _Note | None = None
        self.accidentals: dict[tuple[str, int], int] = (
            {}
        )  # of the bar: (letter, octave) -> the accidental written on it
        self.tuplet: list | None = (
            None  # [time, notes, notes left] while a tuplet is open
        )
        self.chord: list[_Note] | None = None  # the notes of the chord being read
        self.in_grace = False
        self.last: _Note | list | None = None  # the note (or chord) a ``-`` would tie

    def set_field(self, letter: str, value: str) -> bool:
        """
        Apply a ``K:`` / ``L:`` / ``M:`` (own line or inline), False if it cannot be read and changes nothing.
        """
        value = value.strip()
        if letter == "K":
            return self._set_key(value)
        if letter == "L":
            unit = _UNIT_RE.match(value)
            if unit is None or int(unit[2]) == 0:
                return False
            self.unit = _EIGHTHS * int(unit[1]) / int(unit[2])
        elif letter == "M":
            try:
                self.meter = _meter_of(value)
            except ValueError:
                return False
        return True

    def _set_key(self, value: str) -> bool:
        explicit = re.search(r"\bexp\b", value) is not None
        rest = _KEY_SPECIFIER_RE.sub("", value).strip()
        extra = {
            letter.upper(): _ACCIDENTAL[acc]
            for acc, letter in _KEY_ACCIDENTAL_RE.findall(rest)
        }
        rest = _KEY_ACCIDENTAL_STRIP_RE.sub("", rest).strip()
        if (
            rest == ""
        ):  # only accidentals (or nothing): they join the key that is in force
            name, explicit, extra = (
                self.key_name,
                self.explicit_only,
                {**self.extra, **extra},
            )
        else:
            name = (
                "D"
                if rest in ("HP", "Hp")
                else "C" if rest == "none" else parse_key(rest)
            )
            if name is None:
                return False
        try:
            alterations = {**({} if explicit else key_alterations(name)), **extra}
        except UnknownModeError:  # a key with more than seven accidentals
            return False
        self.key_name, self.explicit_only, self.extra, self.alterations = (
            name,
            explicit,
            extra,
            alterations,
        )
        return True

    # notes
    def _note(
        self, accidental: str | None, letter: str, octave_marks: str, units: float
    ) -> _Note:
        octave = letter.islower() + octave_marks.count("'") - octave_marks.count(",")
        base = letter.upper()
        key = (base, octave)
        written = _ACCIDENTAL[accidental] if accidental else None
        carried = None
        if written is not None:
            self.accidentals[key] = written
        else:
            carried = self.accidentals.get(key)
            before = self.previous
            if (
                carried is None
                and before is not None
                and before.tie
                and before.key == key
            ):  # a tie keeps the accidental over the bar line
                carried = (
                    before.accidental
                    if before.accidental is not None
                    else before.bar_accidental
                )
        decided = written if written is not None else carried
        alteration = self.alterations.get(base, 0) if decided is None else decided
        note = _Note(
            key, written, carried, NATURAL[base] + alteration + 12 * octave, units
        )
        self.previous = note
        return note

    def _scaled(self, eighths: float) -> float:
        """
        The length once the tuplet that is open (if any) has had its say, it counts this note or rest.
        """
        if self.tuplet is None:
            return eighths
        time, notes, left = self.tuplet
        self.tuplet = [time, notes, left - 1] if left > 1 else None
        return eighths * time / notes

    def _open_tuplet(self, notes: int, time: str | None, count: str | None) -> None:
        compound = self.meter is not None and self.meter[0] % 3 == 0 and self.meter[0] > 3
        self.tuplet = [
            int(time) if time else _TUPLET_TIME.get(notes, 3 if compound else 2),
            notes,
            int(count) if count else notes,
        ]

    def _rest(self, symbol: str, units: float) -> None:
        whole = symbol in "XZ"  # rests of whole bars
        eighths = (
            units * _EIGHTHS * self.meter[0] / self.meter[1]
            if whole and self.meter is not None
            else units * self.unit
        )
        self.events.append(("r", self._scaled(eighths), whole))

    # bars
    def end_bar(self) -> None:
        marked = []
        events = self.events
        if any(
            event[0] == "n" for event in events
        ):  # a rest of whole bars next to notes is a stray mark (``|:X"Am"ed cB cd|``), not a bar
            events = [event for event in events if not (event[0] == "r" and event[2])]
        for event in events:
            if event[0] == "r":
                self.tied_pitch = None
                marked.append(event)
            else:
                _, pitch, length, notes = event
                marked.append(
                    (
                        "n",
                        pitch,
                        length,
                        self.tied_pitch is not None and self.tied_pitch == pitch,
                    )
                )  # the second of two tied notes is no onset
                self.tied_pitch = pitch if all(note.tie for note in notes) else None
        self.events = []
        if marked:
            slots, onsets = _static_bar(marked)
            if slots > 0:
                self.groups[-1].bars.append(len(self.static))
                self.static.append(_StaticBar(slots, onsets))

    def bar_line(self, bar: str, ending: str | None) -> None:
        self.end_bar()
        self.accidentals = {}
        self.chord = None
        self.groups.append(_Group(_bar_line(bar, ending)))

    def feed_line(self, line: str) -> None:
        """
        One line of music, a line break ends the bar.
        """
        self.chord = self.last = (
            None  # a tuplet is not ended by a line break (``(3AB`` and ``c`` on the next line)
        )
        self.in_grace = False
        for m in _TOKEN_RE.finditer(line):
            kind = m.lastgroup
            # the marks of a broken rhythm are skipped
            if kind == "broken":
                continue
            if len(self.groups) == 1 and kind != "barline":
                self.pickup = True
            if kind in _BLANK:
                continue
            if kind == "note":
                self.groups[-1].music = True
                note = self._note(
                    m["nacc"],
                    m["nletter"],
                    m["noct"],
                    _length(m["nnum"], m["nslash"], m["nden"]),
                )
                self.last = note
                if self.chord is not None:
                    self.chord.append(note)
                elif not self.in_grace:
                    self.events.append(
                        ("n", note.pitch, self._scaled(note.units * self.unit), (note,))
                    )
                continue
            if kind == "close":
                notes, self.chord = self.chord, None
                self.last = notes or []
                if notes and not self.in_grace:
                    units = notes[0].units * _length(m["cnum"], m["cslash"], m["cden"])
                    self.events.append(
                        (
                            "n",
                            max(note.pitch for note in notes),
                            self._scaled(units * self.unit),
                            tuple(notes),
                        )
                    )
                continue
            if kind == "tie":
                if isinstance(self.last, _Note):
                    self.last.tie = True
                elif self.last:
                    for note in self.last:
                        note.tie = True
            elif kind == "barline":
                if m["bar"].strip(":") or m["bar"] == "::":
                    self.bar_line(m["bar"], m["ending"])
                elif self.groups[
                    -1
                ].music:  # colons alone after music (``G2:``): the ``|`` of ``:|`` was left out
                    self.bar_line(":|", m["ending"])
                # colons alone at the start of a bar (``|1 :``, ``:|2 :``) are junk
            elif kind == "rest":
                self.groups[-1].music = True
                self._rest(m["rsym"], _length(m["rnum"], m["rslash"], m["rden"]))
            elif kind == "open":
                if _closes(line, m.end()):
                    self.chord = []
                # a ``[`` that no ``]`` closes before the next bar line is a typo (``|[D2B {d}BAB GFD|``): no chord, its notes are notes
            elif kind == "tuplet":
                self._open_tuplet(int(m["tp"]), m["tq"], m["tr"])
            elif kind == "grace":
                self.in_grace = m[0] != "}"
            elif kind == "field":
                self.set_field(m["fkey"], m["fvalue"])
            self.last = None
        self.end_bar()


def _convert(
    abc: str, mode: str, meter: str | None, converter: _Converter | None = None
) -> _Converter:
    converter = converter or _Converter(mode, meter)
    for raw in abc.split("\n"):
        line = _COMMENT_RE.split(raw)[0].strip()
        if not line:
            continue
        info = _INFO_RE.match(line)
        if info:
            if (
                info[1] in "KLM"
                and converter.set_field(info[1], info[2])
                and len(converter.groups) == 1
            ):
                converter.pickup = (
                    True  # a field that is read stands in the music like a note
                )
            continue  # every other information line is not music
        if line.startswith("+:"):  # the continuation of such a line
            continue
        converter.feed_line(line)
    converter.end_bar()
    # the first bar line opens the first group: ``:|1`` there is the start of a section, not the end of one
    if not converter.pickup:
        del converter.groups[0]
    return converter


MIDDLE_C = (
    60  # MIDI note number of ABC's ``C``; the pitches of the reader are semitones from it
)


class _Phrase(_Converter):
    """
    Reads a phrase for a query: every note in the order it is written, whatever its length
    (the grid of a bar drops a note shorter than a slot).
    """

    def __init__(self, mode: str):
        super().__init__(mode, None)
        self.pitches: list[int] = []

    def end_bar(self) -> None:
        self.pitches.extend(
            MIDDLE_C + event[1] for event in self.events if event[0] == "n"
        )  # the reader counts from middle C
        super().end_bar()


def abc_pitches(abc: str, mode: str = "Cmajor") -> list[int]:
    """
    The notes of a phrase written in ABC, in order, as MIDI note numbers: ``D2 E ^F G`` is 62 64 66 67.

    ``mode`` is the key the phrase is in (``Gmajor``: ``F`` is F sharp); a ``K:`` line or an inline ``[K:..]``
    changes it.
    Lengths, rests, ties, grace notes and repeat marks do not matter for the notes (a chord counts as its top note;
    a repeat is not played twice). Raises ``UnknownModeError`` for a key that is not one.
    """
    phrase = _Phrase(mode)
    _convert(abc, mode, None, phrase)
    return phrase.pitches


def _starts_ending(groups: list[_Group], i: int) -> bool:
    return (
        i < len(groups)
        and groups[i].opening is not None
        and groups[i].opening.endings is not None
    )


def _section(groups: list[_Group], start: int) -> tuple[int, int]:
    """
    For the repeated section that begins at ``groups[start]``,
    the index of the first group after it and the number of passes.

    A section ends at the next ``|:``, at a bare ``:|``, at the end of its last ending,
    or (if it has no ``|:`` of its own) at a double bar. What is ambiguous is read the most likely way.
    """
    first = groups[start].opening
    explicit = first is not None and first.repeat_start
    start_passes = first.starts + 1 if explicit else 0  # |:: repeats three times (4.8)
    passes = 1
    seen_end = False
    endings: list[tuple[int, ...]] = []
    after_last_ending: int | None = (
        None  # the first plain bar line after the last ending began
    )
    end = len(groups)
    for i in range(start, len(groups)):
        line = groups[i].opening
        if line is None:
            continue
        if i == start:
            if line.endings is not None:
                endings.append(line.endings)
            continue
        if line.repeat_start or (line.repeat_end and line.endings is None):
            if (
                line.repeat_end
                and endings
                and not groups[i].music
                and _starts_ending(groups, i + 1)
            ):
                seen_end = True  # |1 B :| [2 C : the next ending after a space
                passes = max(passes, 2, start_passes)
                continue
            if line.repeat_end and endings and seen_end and not line.repeat_start:
                # a :| after the last ending: the section ends after the first bar of that ending and the :| closes a new one
                end = after_last_ending if after_last_ending is not None else i
                break
            if line.repeat_end:
                seen_end = True
                passes = max(passes, line.ends + 1, start_passes)
            end = i
            break
        if line.endings is not None:
            if line.repeat_end:
                seen_end = True
                passes = max(passes, 2, start_passes)
            endings.append(line.endings)
            after_last_ending = None
            continue
        if line.double and (endings or not explicit):
            end = i  # an ending ends at a double bar (4.10), with no |: a repeat restarts from the latest double bar (4.8)
            break
        if endings and after_last_ending is None:
            after_last_ending = i
    if endings:
        passes = max(passes, max(n for numbers in endings for n in numbers))
    return end, passes


def _play_order(groups: list[_Group]) -> list[int]:
    """
    The groups in the order they are played: each repeated section once per pass, and on each pass only the ending
    whose numbers include that pass.
    """
    out: list[int] = []
    i = start = 0
    pass_no = 1
    skipped = (
        False  # the previous group was skipped (an ending that is not for this pass)
    )
    section_end, passes = _section(groups, 0) if groups else (0, 1)
    while True:
        if i == section_end:
            if pass_no < passes:
                i, pass_no, skipped = start, pass_no + 1, False
                continue
            if i == len(groups):
                break
            start, pass_no = i, 1
            section_end, passes = _section(groups, i)
        line = groups[i].opening
        if line is not None:
            # a :| ends the pass, unless we got here by skipping the ending it closes (:|[2 on a pass that does not play ending 1)
            if line.repeat_end and i != start and pass_no < passes and not skipped:
                i, pass_no, skipped = start, pass_no + 1, False
                continue
            if line.endings is not None and pass_no not in line.endings:
                i += 1  # not this pass: on to the next ending or the end of the section
                while i < section_end and not _starts_ending(groups, i):
                    i += 1
                skipped = True
                continue
        out.append(i)
        skipped = False
        i += 1
    return out


def _read_both(
    abc: str, mode: str, meter: str | None, expand_repeats: bool = True
) -> tuple[list[_StaticBar], list[int]]:
    converter = _convert(abc, mode, meter)
    groups = converter.groups
    if (
        not expand_repeats
        or max((g.opening.passes for g in groups if g.opening is not None), default=1)
        > _MAX_PASSES
    ):
        return converter.static, list(range(len(converter.static)))
    return converter.static, [bar for g in _play_order(groups) for bar in groups[g].bars]


def _interval_bar(bar: _StaticBar, previous_pitch: int | None) -> IntervalBar:
    if not bar.onsets:
        return IntervalBar(None, NO_ONSET, (0,) * (bar.slots - 1))
    ordered = sorted(bar.onsets.items())
    lead, first = ordered[0]
    grid = [0] * bar.slots
    for (_, before), (slot, after) in zip(ordered, ordered[1:]):
        grid[slot] = after - before
    entry = None if previous_pitch is None else first - previous_pitch
    return IntervalBar(entry, lead, tuple(grid[1:]))


def parse_abc(
    abc: str, mode: str, meter: str | None = None, expand_repeats: bool = True
) -> ParsedTune:
    """
    Parse an ABC body into self-contained bars (see module docstring).

    ``meter`` is the ``M:`` of the tune (a ``Z`` rest is one bar of it, a tuplet in a compound meter differs),
    bar length is whatever the ABC says, use :func:`tunes.meters.slots_per_bar` to check a bar against its meter's grid.
    """
    static, order = _read_both(abc, mode, meter, expand_repeats)
    bars: list[IntervalBar] = []
    previous: int | None = None
    for index in order:
        bar = static[index]
        bars.append(_interval_bar(bar, previous))
        if bar.onsets:
            previous = bar.onsets[max(bar.onsets)]
    return ParsedTune(bars, order)


def read_written(
    abc: str, mode: str, meter: str | None = None
) -> tuple[list[_StaticBar], list[int]]:
    """
    The *written* bars (slots and absolute pitches, ``onsets`` = slot -> semitones above middle C) and the order in
    which they are played. For tools that rebuild music from a tune (``tunes.realbase``), :func:`parse_abc` is the
    public view for comparing bars.
    """
    return _read_both(abc, mode, meter)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a tunes CSV (tune_id,setting_id,type,meter,mode,abc) to the bar store (see tunes.store): "
        "the bars of every setting as entry, lead and body, in played order."
    )
    parser.add_argument("input_file")
    parser.add_argument("output_file", help="the bar store, a .npz file")
    args = parser.parse_args(argv)
    if not args.output_file.endswith(".npz"):
        parser.error("OUTPUT must end in .npz (the bar store)")
    from tunes.store import convert_csv

    store, errors = convert_csv(args.input_file)
    store.save(args.output_file)
    print(
        f"Done. {store.n_settings} settings, {store.n_bars} bars written to {args.output_file}"
    )
    if errors:
        print("Settings written without bars because of errors:", file=sys.stderr)
        for reason, count in errors.most_common():
            print(f"  {count:6d}  {reason}", file=sys.stderr)
    return 0


__all__ = [
    "read_written",
    "parse_abc",
    "abc_pitches",
    "NO_ONSET",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
