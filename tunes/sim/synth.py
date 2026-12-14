"""Synthetic ABC corpus with ground truth, for testing the tools without real tune data.

Everything is generated from a seed. Melodies are random walks over scale degrees with a simple part structure
(A-part, B-part, repeated phrases), nothing is modeled on any real tune collection. Optionally the *tunes* can come
from a real ABC collection instead (``--base``, :mod:`tunes.realbase`): then only the settings, the noise and the truth
are generated, on top of real melodies.

What makes it useful for testing:

* **Oracle.**  The expected interval bars are computed straight from scale degrees (see :func:`oracle`),
  independently of :mod:`tunes.modes` and :mod:`tunes.abc`. ``convert(abc) == oracle`` is the converter test.
* **Planted similarity.**  Settings of one tune are produced by known operations (``transpose``, ``ornament``,
  ``mutate``, ``swap_bar``, ``drop_bar``, ``dup_bar``, ``new_ending``, ``split_note``). Every bar carries an
  *origin* label, mutated bars are ``<origin>~s<setting>``. Different tunes may share 2-4 bars verbatim
  (relation ``shared_phrase``). A few *generic* bars (scale runs, arpeggios, repeated notes) are sprinkled over
  many tunes to test rarity weighting.
* **Notation noise.**  Grace notes, rolls, ties, chords, triplets, sixteenth pairs, broken rhythm, rests, explicit
  accidentals, chord symbols, header lines … all rendered so that the oracle stays valid.
* **Bar-line phase.**  Two ops change where the bar lines fall without changing the melody: ``pickup`` (a short pickup
  bar at the start of a part and a shortened last bar, the full bars in between stay identical) and ``shift`` (the
  whole part re-barred at another beat offset, so no bar matches the original although the music is the same). Only
  parts without first/second endings are affected. Such settings contain bars that do not fill the meter's grid.
* **Label noise.**  With ``mislabel_rate`` > 0 some settings (never the first setting of a tune) are labelled with a
  tune but are really *another tune of the same type*, ``truth_settings.csv`` says which (``mislabelled``,
  ``true_tune_id``). Bar-level truth stays right: the bars of such a setting carry the origin labels of the tune it
  really is. The default is 0 (no noise), so published numbers stay reproducible.
* **Repeat structure.**  A part is played twice. It is either written once with repeat signs (``style="marked"``,
  some tunes with first/second endings) or written out in full (``style="written"``), both give the same *played*
  bars. The oracle works in played order (``Setting.played`` / ``Setting.source``), ``Setting.written`` is the number
  of bars the ABC writes.

Usage::

    python -m tunes.synth --out data/synthetic --families 200 --seed 1

Writes ``tunes.csv`` (same columns as the real ``tunes.csv``), ``oracle.npz`` (the expected bar store),
and ``truth_*.csv``.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace

from tunes.abc import NO_ONSET, IntervalBar, ParsedTune
from tunes.common.modes import LETTERS, NATURAL
from tunes.store import StoreBuilder

# Semitone patterns, written down independently of tunes.modes.
SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}
_MODE_SHORT = {"major": "maj", "minor": "min", "dorian": "dor", "mixolydian": "mix"}

# tune type -> (meter, eighth-note slots per bar, [(rhythm in eighths, weight)], type weight)
TYPES = {
    "reel": (
        "4/4",
        8,
        [([1] * 8, 6), ([2, 1, 1, 2, 1, 1], 2), ([1, 1, 2, 1, 1, 2], 2)],
        3,
    ),
    "jig": (
        "6/8",
        6,
        [([1] * 6, 5), ([2, 1, 1, 1, 1], 1), ([1, 2, 1, 2], 1), ([3, 3], 1)],
        3,
    ),
    "hornpipe": ("4/4", 8, [([1] * 8, 5), ([2, 1, 1, 2, 1, 1], 2)], 1),
    "slip jig": ("9/8", 9, [([1] * 9, 4), ([3, 3, 3], 1), ([2, 1, 2, 1, 2, 1], 1)], 1),
    "polka": ("2/4", 4, [([1] * 4, 4), ([2, 1, 1], 1)], 1),
    "waltz": ("3/4", 6, [([1] * 6, 3), ([2, 1, 1, 2], 1), ([2, 2, 2], 1)], 1),
}
BEAT = {"4/4": 2, "6/8": 3, "9/8": 3, "2/4": 2, "3/4": 2}

TUNE_ID_BASE = 9_000_000
SETTING_ID_BASE = 9_500_000

# ---------------------------------------------------------------------------------------------------------------
# keys


@dataclass(frozen=True)
class Key:
    tonic: str  # "G", "Bb", "F#"
    mode: str  # major | minor | dorian | mixolydian
    letter: str
    accidental: int
    tonic_pitch: int  # semitones above C, octave 0
    alt: tuple  # ((letter, alteration), ...) key signature derived from the scale pattern

    @property
    def name(self) -> str:
        return f"{self.tonic}{self.mode}"

    @property
    def short(self) -> str:
        return f"{self.tonic}{_MODE_SHORT[self.mode]}"

    def alteration(self, letter: str) -> int:
        return dict(self.alt).get(letter, 0)


def make_key(tonic: str, mode: str, max_accidentals: int = 7) -> Key | None:
    """Key for e.g. ``("Bb", "major")``, None if the scale needs double accidentals or too many accidentals."""
    if (
        not tonic
        or tonic[0] not in NATURAL
        or tonic[1:] not in ("", "#", "b")
        or mode not in SCALES
    ):
        raise ValueError(f"unsupported key {tonic + mode!r}")
    letter, acc = tonic[0], {"": 0, "#": 1, "b": -1}[tonic[1:]]
    tonic_pitch = NATURAL[letter] + acc
    alt = {}
    for degree in range(7):
        note = LETTERS[(LETTERS.index(letter) + degree) % 7]
        shift = (tonic_pitch + SCALES[mode][degree] - NATURAL[note]) % 12
        shift = shift - 12 if shift > 6 else shift
        if abs(shift) > 1:
            return None
        if shift:
            alt[note] = shift
    if len(alt) > max_accidentals:
        return None
    return Key(tonic, mode, letter, acc, tonic_pitch, tuple(sorted(alt.items())))


def key_choices(
    modes=("major", "minor", "dorian", "mixolydian"), max_accidentals: int = 5
) -> list[Key]:
    keys = []
    for letter in LETTERS:
        for symbol in ("", "#", "b"):
            for mode in modes:
                key = make_key(letter + symbol, mode, max_accidentals)
                if key:
                    keys.append(key)
    return keys


def degree_pitch(key: Key, degree: int, chromatic: int = 0) -> int:
    """Absolute semitone of a scale degree (0 = tonic in the octave of middle C), independent of any ABC."""
    return key.tonic_pitch + 12 * (degree // 7) + SCALES[key.mode][degree % 7] + chromatic


def spell(key: Key, degree: int) -> tuple[str, int]:
    """(letter, octave) used to write a scale degree, octave 0 = capital letters, 1 = lowercase, …"""
    n = LETTERS.index(key.letter) + degree
    return LETTERS[n % 7], n // 7


# ---------------------------------------------------------------------------------------------------------------
# tune model


@dataclass(frozen=True)
class Bar:
    events: (
        tuple  # ((degree | None for a rest, chromatic offset, duration in eighths), ...)
    )
    origin: (
        str  # identity of the source material, mutated copies are "<origin>~s<setting>"
    )

    @property
    def base_origin(self) -> str:
        return self.origin.partition("~")[0]


@dataclass
class Tune:
    family: int
    kind: str
    key: Key
    parts: list  # list[list[Bar]]
    voltas: tuple = ()  # per part: are the last two bars first/second ending?


@dataclass
class GenConfig:
    families: int = 50
    max_settings: int = 4
    seed: int = 0
    noise: float = 0.5  # 0 = clean notation only, 1 = a lot of ornaments/ties/chords/…
    parts: int = 2
    bars_per_part: int = 8
    rest_rate: float = 0.02
    chromatic_rate: float = 0.02
    generic_rate: float = 0.05
    shared_rate: float = 0.15
    volta_rate: float = 0.3  # share of parts whose last two bars are first/second endings
    written_out_rate: float = (
        0.25  # share of settings that write repeats out instead of using repeat signs
    )
    keys: tuple | None = (
        None  # restrict to these key names, e.g. ("Gmajor", "Dmajor"), default: all common keys
    )
    max_accidentals: int = 5
    ops: dict | None = None  # operation -> weight, default: OPS
    mislabel_rate: float = (
        0.0  # share of non-first settings that are really another tune of the same type
    )

    def validate(self) -> None:
        if self.bars_per_part < 4 or self.bars_per_part % 2:
            raise ValueError("bars_per_part must be an even number >= 4")
        if not 0 <= self.noise <= 1:
            raise ValueError("noise must be in [0, 1]")
        if not (0 <= self.volta_rate <= 1 and 0 <= self.written_out_rate <= 1):
            raise ValueError("volta_rate and written_out_rate must be in [0, 1]")
        if not 0 <= self.mislabel_rate <= 1:
            raise ValueError("mislabel_rate must be in [0, 1]")
        if self.ops is not None and (not self.ops or set(self.ops) - set(OPS)):
            raise ValueError(f"ops must be a non-empty subset of {sorted(OPS)}")
        if self.parts < 1 or self.families < 1 or self.max_settings < 1:
            raise ValueError("parts, families and max_settings must be >= 1")


# ---------------------------------------------------------------------------------------------------------------
# melody generation

_STEPS = (
    (-5, 0.3),
    (-4, 0.6),
    (-3, 1.2),
    (-2, 3),
    (-1, 6),
    (0, 3),
    (1, 6),
    (2, 3),
    (3, 1.2),
    (4, 0.6),
    (5, 0.3),
)
_LOW, _HIGH, _CENTRE = -2, 11, 4
_GENERIC = ("run_up", "run_down", "repeat", "arpeggio", "neighbour")


def _walk(rng: random.Random, degree: int) -> int:
    steps, weights = [], []
    for step, weight in _STEPS:
        target = degree + step
        if _LOW <= target <= _HIGH:
            pull = 1.0 + 0.15 * (
                abs(degree - _CENTRE) - abs(target - _CENTRE)
            )  # drift back towards the centre
            steps.append(step)
            weights.append(max(weight * pull, 0.05))
    return degree + rng.choices(steps, weights)[0]


def gen_bar(
    rng: random.Random, kind: str, start: int, cfg: GenConfig, origin: str
) -> Bar:
    rhythms = TYPES[kind][2]
    rhythm = rng.choices([r for r, _ in rhythms], [w for _, w in rhythms])[0]
    degree = start
    events = []
    for dur in rhythm:
        if (
            rng.random() < cfg.rest_rate
        ):  # a bar may start with a rest (lead > 0) or even consist of rests only
            events.append((None, 0, dur))
            continue
        degree = _walk(rng, degree)
        chromatic = rng.choice((-1, 1)) if rng.random() < cfg.chromatic_rate else 0
        events.append((degree, chromatic, dur))
    return Bar(tuple(events), origin)


def gen_generic_bar(rng: random.Random, kind: str) -> Bar:
    slots = TYPES[kind][1]
    shape = rng.choice(_GENERIC)
    start = rng.randint(0, 4)
    if shape == "run_up":
        degrees = [start + i for i in range(slots)]
    elif shape == "run_down":
        degrees = [start + 7 - i for i in range(slots)]
    elif shape == "repeat":
        degrees = [start] * slots
    elif shape == "arpeggio":
        degrees = [start + (0, 2, 4, 2)[i % 4] for i in range(slots)]
    else:
        degrees = [start + (0, 1, 0, -1)[i % 4] for i in range(slots)]
    return Bar(tuple((d, 0, 1) for d in degrees), f"generic.{shape}")


def _last_degree(bar: Bar, default: int) -> int:
    for degree, _, _ in reversed(bar.events):
        if degree is not None:
            return degree
    return default


def gen_part(
    rng: random.Random, kind: str, family: int, part: int, cfg: GenConfig
) -> list[Bar]:
    """A part is a phrase of n/2 bars followed by a variant that repeats the first half of the phrase."""
    n = cfg.bars_per_part
    half = n // 2
    bars: list[Bar] = []
    degree = rng.randint(2, 6)

    def fresh(index: int) -> Bar:
        nonlocal degree
        if rng.random() < cfg.generic_rate:
            bar = gen_generic_bar(rng, kind)
        else:
            bar = gen_bar(rng, kind, degree, cfg, f"f{family}.p{part}.b{index}")
        degree = _last_degree(bar, degree)
        return bar

    for i in range(half):
        bars.append(fresh(i))
    keep = max(1, half // 2)
    bars.extend(
        bars[:keep]
    )  # exact repeat of the start of the phrase (same origin labels)
    for i in range(half + keep, n):
        bars.append(fresh(i))
    return bars


def plant_shared(tunes: list[Tune], cfg: GenConfig) -> list[dict]:
    """Copy 2-4 bars of one tune into another tune of the same type (verbatim, same origin labels)."""
    rng = random.Random(f"{cfg.seed}:shared")
    by_kind = defaultdict(list)
    for tune in tunes:
        by_kind[tune.kind].append(tune)
    relations = []
    for tune in tunes:
        if rng.random() >= cfg.shared_rate:
            continue
        donors = [d for d in by_kind[tune.kind] if d.family != tune.family]
        if not donors:
            continue
        donor = rng.choice(donors)
        count = rng.randint(2, 4)
        half = len(donor.parts[0]) // 2
        if count > half:
            continue
        start = rng.randrange(0, half - count + 1)
        source = donor.parts[0][start : start + count]
        if any(
            b.base_origin.startswith("generic")
            or sum(e[2] for e in b.events) != TYPES[tune.kind][1]
            for b in source
        ):
            continue  # generic bars are not a phrase, a short (pickup) bar could not be matched anyway
        target = tune.parts[-1]
        at = rng.randrange(0, len(target) - count + 1)
        target[at : at + count] = source
        relations.append(
            {
                "kind": "shared_phrase",
                "tune_id_a": TUNE_ID_BASE + tune.family,
                "tune_id_b": TUNE_ID_BASE + donor.family,
                "n_bars": count,
                "origins": ";".join(b.origin for b in source),
            }
        )
    return relations


# ---------------------------------------------------------------------------------------------------------------
# setting operations

OPS = {
    "ornament": 3,
    "transpose": 3,
    "mutate": 3,
    "swap_bar": 1,
    "drop_bar": 1,
    "dup_bar": 1,
    "new_ending": 1,
    "split_note": 1,
    "pickup": 1,
    "shift": 1,
}
PHASE_OPS = ("pickup", "shift")  # applied last, at most one per setting


def _limits(parts) -> tuple[int, int]:
    """Lowest and highest degree a note may be moved to: the generator's range, widened to the tune's own range
    (a real tune can reach below ``_LOW``, and one mutated note must not jump into the range).
    """
    degrees = [
        e[0] for part in parts for bar in part for e in bar.events if e[0] is not None
    ]
    return min(_LOW, min(degrees, default=_LOW)), max(_HIGH, max(degrees, default=_HIGH))


def _mutated(bar: Bar, events, tag: str) -> Bar:
    origin = bar.origin if "~" in bar.origin else f"{bar.origin}~{tag}"
    return Bar(tuple(events), origin)


def apply_op(rng, op, parts, key, kind, cfg, tag, keys):
    """Apply one variation to ``parts`` (list of lists of Bar, modified in place), returns the (new) key."""
    parts_with = [p for p in range(len(parts))]
    low, high = _limits(parts)
    if op == "transpose":
        others = [k for k in keys if k.mode == key.mode and k.name != key.name]
        return rng.choice(others) if others else key
    if op == "mutate":
        for _ in range(rng.randint(1, 3)):
            p = rng.choice(parts_with)
            b = rng.randrange(len(parts[p]))
            bar = parts[p][b]
            idx = [i for i, e in enumerate(bar.events) if e[0] is not None]
            if not idx or bar.base_origin.startswith("generic"):
                continue
            i = rng.choice(idx)
            degree, chromatic, dur = bar.events[i]
            degree = min(high, max(low, degree + rng.choice((-2, -1, 1, 2))))
            events = list(bar.events)
            events[i] = (degree, chromatic, dur)
            parts[p][b] = _mutated(bar, events, tag)
    elif op == "split_note":
        for p in rng.sample(parts_with, len(parts_with)):
            for b in rng.sample(range(len(parts[p])), len(parts[p])):
                bar = parts[p][b]
                idx = [
                    i for i, e in enumerate(bar.events) if e[0] is not None and e[2] >= 2
                ]
                if idx and not bar.base_origin.startswith("generic"):
                    i = rng.choice(idx)
                    degree, chromatic, dur = bar.events[i]
                    second = min(high, max(low, degree + rng.choice((-1, 1))))
                    events = list(bar.events)
                    events[i : i + 1] = [(degree, chromatic, 1), (second, 0, dur - 1)]
                    parts[p][b] = _mutated(bar, events, tag)
                    return key
    elif op == "swap_bar":
        p = rng.choice(parts_with)
        i, j = rng.sample(range(len(parts[p])), 2)
        parts[p][i] = parts[p][j]
    elif op == "drop_bar":
        p = rng.choice(parts_with)
        if len(parts[p]) > 4:
            del parts[p][rng.randrange(1, len(parts[p]))]
    elif op == "dup_bar":
        p = rng.choice(parts_with)
        i = rng.randrange(len(parts[p]))
        parts[p].insert(i, parts[p][i])
    elif op == "new_ending":
        p = rng.choice(parts_with)
        previous = parts[p][-2]
        fresh = gen_bar(
            rng,
            kind,
            _last_degree(previous, 4),
            cfg,
            f"{parts[p][-1].base_origin}~{tag}",
        )
        parts[p][-1] = fresh
    return key


def _cut(events, at: int):
    """Split events at slot ``at`` into (head, tail), None if ``at`` falls inside an event."""
    head, t = [], 0
    for i, event in enumerate(events):
        if t == at:
            return head, list(events[i:])
        head.append(event)
        t += event[2]
    return (head, []) if t == at else None


def apply_phase_op(rng, op, parts, kind, tag, family, voltas) -> bool:
    """``pickup`` or ``shift`` (see module docstring), modifies ``parts`` in place, False if nothing could be done.

    Cuts are only made at event boundaries, so no note is ever split across a bar line.
    """
    slots = TYPES[kind][1]
    eligible = [p for p in range(len(parts)) if not (p < len(voltas) and voltas[p])]
    if op == "pickup":
        changed = False
        for p in eligible:
            last = parts[p][-1]
            options = []
            for pickup in (1, 2, 3):
                cut = _cut(last.events, slots - pickup) if pickup < slots else None
                if cut and cut[0] and cut[1]:
                    options.append((pickup, cut))
            if not options:
                continue
            pickup, (head, tail) = rng.choice(options)
            base, sep, mark = last.origin.partition("~")
            parts[p][-1] = Bar(tuple(head), f"{base}.head{pickup}{sep}{mark}")
            parts[p].insert(0, Bar(tuple(tail), f"{base}.pickup{pickup}{sep}{mark}"))
            changed = True
        return changed
    # shift: one offset that is an event boundary at every bar line of every eligible part
    valid = None
    for p in eligible:
        stream = [event for bar in parts[p] for event in bar.events]
        total = sum(event[2] for event in stream)
        marks, t = {0}, 0
        for event in stream:
            t += event[2]
            marks.add(t)
        ok = {
            s for s in range(1, slots) if all(c in marks for c in range(s, total, slots))
        }
        valid = ok if valid is None else valid & ok
    if not valid:
        return False
    offset = rng.choice(sorted(valid))
    for p in eligible:
        part = parts[p]
        items = [(event, i) for i, bar in enumerate(part) for event in bar.events]
        total = sum(event[2] for event, _ in items)
        cuts = iter(list(range(offset, total, slots)) + [total])
        next_cut = next(cuts)
        windows, events, members, t = [], [], set(), 0
        for event, i in items:
            events.append(event)
            members.add(i)
            t += event[2]
            if t == next_cut:
                mutated = any("~" in part[m].origin for m in members)
                label = f"f{family}.p{p}.shift{offset}.w{len(windows)}" + (
                    f"~{tag}" if mutated else ""
                )
                windows.append(Bar(tuple(events), label))
                events, members = [], set()
                next_cut = next(cuts, None)
        part[:] = windows
    return True


# ---------------------------------------------------------------------------------------------------------------
# oracle


def played_sequence(n: int, volta: bool) -> list[int]:
    """Order in which the bars of a repeated part are played (indices into the part)."""
    if volta:  # the last two bars are the first and the second ending
        return list(range(n - 1)) + list(range(n - 2)) + [n - 1]
    return list(range(n)) + list(range(n))


def written_bars(parts, voltas, style: str) -> list[Bar]:
    """Bars as they appear in the ABC text: ``marked`` = each part once, ``written`` = played order spelled out."""
    out: list[Bar] = []
    for part, volta in zip(parts, voltas):
        out.extend(
            part
            if style == "marked"
            else [part[i] for i in played_sequence(len(part), volta)]
        )
    return out


def played_bars(parts, voltas, style: str) -> tuple[list[Bar], list[int]]:
    """(bars in the order they are played, index of the written bar each one came from)."""
    bars: list[Bar] = []
    source: list[int] = []
    offset = 0
    for part, volta in zip(parts, voltas):
        indices = played_sequence(len(part), volta)
        bars.extend(part[i] for i in indices)
        if style == "marked":
            source.extend(offset + i for i in indices)
            offset += len(part)
        else:
            source.extend(range(offset, offset + len(indices)))
            offset += len(indices)
    return bars, source


def oracle_bars(bars, key: Key) -> list[IntervalBar]:
    """Expected ``parse_abc`` bars for bars in *played* order, computed from degrees and durations."""
    previous = None
    result: list[IntervalBar] = []
    for bar in bars:
        t = 0
        onsets = []  # (slot, pitch)
        for degree, chromatic, dur in bar.events:
            if degree is not None:
                onsets.append((t, degree_pitch(key, degree, chromatic)))
            t += dur
        if not onsets:
            result.append(IntervalBar(None, NO_ONSET, (0,) * (t - 1)))
            continue
        grid = [0] * t
        for (_, before), (slot, after) in zip(onsets, onsets[1:]):
            grid[slot] = after - before
        entry = None if previous is None else onsets[0][1] - previous
        result.append(IntervalBar(entry, onsets[0][0], tuple(grid[1:])))
        previous = onsets[-1][1]
    return result


# ---------------------------------------------------------------------------------------------------------------
# ABC rendering

_ACC = {2: "^^", 1: "^", 0: "=", -1: "_", -2: "__"}


def _letter(letter: str, octave: int) -> str:
    if octave <= 0:
        return letter + "," * (-octave)
    return letter.lower() + "'" * (octave - 1)


def _dur(d: float) -> str:
    return "" if d == 1 else str(d)


class _BarWriter:
    """Writes the events of one bar, tracking accidental persistence exactly like ABC readers do."""

    def __init__(self, rng, key: Key, kind: str, noise: float):
        self.rng, self.key = rng, key
        self.state: dict[tuple[str, int], int] = {}
        self.p = {
            "tie": 0.35 * noise,
            "chord": 0.06 * noise,
            "triplet": 0.08 * noise,
            "s16": 0.08 * noise,
            "broken": (0.30 if kind == "hornpipe" else 0.10) * noise,
            "grace": 0.15 * noise,
            "roll": 0.10 * noise,
            "xrest": 0.5 * noise,
            "symbol": 0.05 * noise,
        }

    def note(
        self, degree: int, chromatic: int, duration: str, accidentals: bool = True
    ) -> str:
        letter, octave = spell(self.key, degree)
        needed = degree_pitch(self.key, degree, chromatic) - (
            NATURAL[letter] + 12 * octave
        )
        assert -2 <= needed <= 2, (degree, chromatic, needed)
        current = self.state.get((letter, octave), self.key.alteration(letter))
        prefix = ""
        if accidentals and needed != current:
            prefix = _ACC[needed]
            self.state[(letter, octave)] = needed
        return prefix + _letter(letter, octave) + duration

    def _pick(self, roll: float, applicable: dict) -> str | None:
        """Choose at most one notation feature, each owns its own slice [lo, lo+p) of the unit interval."""
        low = 0.0
        for name in ("triplet", "broken", "s16", "tie", "chord"):
            high = low + self.p[name]
            if applicable[name] and low <= roll < high:
                return name
            low = high
        return None

    def extra(self, degree: int, duration: str = "") -> str:
        """A note that never matters to the oracle (grace, chord bottom, dropped sixteenth, triplet middle)."""
        letter, octave = spell(self.key, degree)
        return _letter(letter, octave) + duration

    def render(self, bar: Bar, beat: int) -> str:
        rng, p = self.rng, self.p
        events = list(bar.events)
        out, t, i = [], 0, 0
        if rng.random() < p["symbol"]:
            out.append('"%s"' % rng.choice(("G", "D", "Am", "Em", "C")))
        while i < len(events):
            degree, chromatic, dur = events[i]
            step = 1
            if degree is None:
                token = ("x" if rng.random() < p["xrest"] else "z") + _dur(dur)
            else:
                nxt = events[i + 1] if i + 1 < len(events) else None
                pair = nxt is not None and nxt[0] is not None and dur == 1 and nxt[2] == 1
                feature = self._pick(
                    rng.random(),
                    {
                        "triplet": pair,
                        "broken": pair,
                        "s16": dur == 1,
                        "tie": dur >= 2,
                        "chord": True,
                    },
                )
                if feature == "triplet":
                    token = (
                        "(3"
                        + self.note(degree, chromatic, "")
                        + self.extra(degree + 1)
                        + self.note(nxt[0], nxt[1], "")
                    )
                    step = 2
                elif feature == "broken":
                    token = (
                        self.note(degree, chromatic, "")
                        + rng.choice("><")
                        + self.note(nxt[0], nxt[1], "")
                    )
                    step = 2
                elif feature == "s16":
                    token = self.note(degree, chromatic, "/") + self.extra(
                        degree + rng.choice((-1, 1)), "/"
                    )
                elif feature == "tie":
                    first = rng.randint(1, dur - 1)
                    token = self.note(degree, chromatic, _dur(first) + "-") + self.note(
                        degree, chromatic, _dur(dur - first)
                    )
                elif feature == "chord":
                    low = self.extra(degree - 2)
                    if rng.random() < 0.5:
                        token = (
                            "[" + low + self.note(degree, chromatic, "") + "]" + _dur(dur)
                        )
                    else:
                        token = (
                            "["
                            + low
                            + _dur(dur)
                            + self.note(degree, chromatic, _dur(dur))
                            + "]"
                        )
                else:
                    token = self.note(degree, chromatic, _dur(dur))
                    decoration = rng.random()
                    if decoration < p["grace"]:
                        token = (
                            "{" + self.extra(degree + rng.choice((-1, 1))) + "}" + token
                        )
                    elif decoration < p["grace"] + p["roll"]:
                        token = "~" + token
            for _ in range(step):
                t += events[i][2]
                i += 1
            out.append(token + (" " if t % beat == 0 else ""))
        return "".join(out).strip()


def render_abc(
    rng: random.Random,
    parts,
    key: Key,
    kind: str,
    noise: float,
    voltas=None,
    style: str = "marked",
) -> str:
    """ABC text for a tune. ``style="marked"``: parts written once with repeat signs (and endings where
    ``voltas[i]``), ``style="written"``: every part written out in played order, no repeat signs.
    """
    meter = TYPES[kind][0]
    beat = BEAT[meter]
    voltas = voltas if voltas is not None else (False,) * len(parts)
    lines: list[str] = []
    if noise > 0 and rng.random() < 0.5 * noise + 0.1:
        header = [f"M:{meter}", "L:1/8", f"K:{key.short}", "T:Synthetic", "% generated"]
        lines.extend(rng.sample(header, rng.randint(1, 3)))
    writer = _BarWriter(rng, key, kind, noise)
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        volta = voltas[index]
        if style == "written":
            bars = [part[i] for i in played_sequence(len(part), volta)]
            pieces = []
            for i, bar in enumerate(bars):
                writer.state = {}
                pieces.append(
                    ("|\n" if i and i % 4 == 0 else "|") + writer.render(bar, beat)
                )
            lines.append("".join(pieces) + ("|]" if last else "|"))
            continue
        n = len(part)
        pieces = []
        for i, bar in enumerate(part):
            writer.state = {}
            if i == 0:
                sep = "|:"
            elif volta and i == n - 1:
                sep = ":|2 "
            elif volta and i == n - 2:
                sep = "|1 "
            else:
                sep = "|"
            if i and i % 4 == 0:
                sep += "\n"
            pieces.append(sep + writer.render(bar, beat))
        end = "|]" if last and volta else (":|]" if last else ("|" if volta else ":|"))
        lines.append("".join(pieces) + end)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# corpus


@dataclass
class Setting:
    tune_id: int
    setting_id: int
    family: int
    name: str
    kind: str
    meter: str
    mode: str
    abc: str
    ops: list
    written: (
        int  # the number of bars the ABC writes (``len(source)`` is the number it plays)
    )
    style: str = "marked"
    voltas: tuple = ()
    played: list = field(
        default_factory=list, repr=False
    )  # list[IntervalBar] in played order (the v2 oracle)
    source: list = field(
        default_factory=list, repr=False
    )  # written-bar index of each played bar
    played_origins: list = field(default_factory=list, repr=False)
    true_family: int = -1  # the tune the setting really is (== family unless mislabelled)
    mislabelled: bool = False


@dataclass
class Corpus:
    settings: list
    relations: list


def _keys(cfg: GenConfig) -> list[Key]:
    if cfg.keys:
        keys = []
        for name in cfg.keys:
            for mode in SCALES:
                if name.endswith(mode):
                    key = make_key(name[: -len(mode)], mode)
                    if key is None:
                        raise ValueError(f"unsupported key {name!r}")
                    keys.append(key)
                    break
            else:
                raise ValueError(f"unsupported key {name!r}")
        return keys
    return key_choices(max_accidentals=cfg.max_accidentals)


def generate_corpus(cfg: GenConfig, base: list[Tune] | None = None) -> Corpus:
    """With ``base`` (tunes from :func:`tunes.realbase.load_base_tunes`) the tunes are ``cfg.families`` of those, chosen
    by the seed, instead of random walks, ``parts``, ``bars_per_part``, ``generic_rate`` and ``volta_rate`` then do not
    apply (generic bars are still never planted: real tunes have their own)."""
    cfg.validate()
    keys = _keys(cfg)
    kinds = list(TYPES)
    weights = [TYPES[k][3] for k in kinds]
    tunes = []
    if base is not None:
        if cfg.families > len(base):
            raise ValueError(
                f"the base has {len(base)} usable tunes, {cfg.families} families were asked for"
            )
        chosen = random.Random(f"{cfg.seed}:base").sample(base, cfg.families)
        tunes = [
            replace(t, family=i, parts=[list(p) for p in t.parts])
            for i, t in enumerate(chosen)
        ]
    for family in range(cfg.families if base is None else 0):
        rng = random.Random(f"{cfg.seed}:tune:{family}")
        kind = rng.choices(kinds, weights)[0]
        key = rng.choice(keys)
        parts = [gen_part(rng, kind, family, p, cfg) for p in range(cfg.parts)]
        voltas = tuple(rng.random() < cfg.volta_rate for _ in parts)
        tunes.append(Tune(family, kind, key, parts, voltas))
    relations = plant_shared(tunes, cfg) if cfg.shared_rate > 0 else []

    by_kind = defaultdict(list)
    for t in tunes:
        by_kind[t.kind].append(t)
    settings = []
    next_setting = SETTING_ID_BASE
    for label in tunes:
        rng = random.Random(f"{cfg.seed}:settings:{label.family}")
        for index in range(rng.randint(1, cfg.max_settings)):
            setting_id = next_setting
            next_setting += 1
            tag = f"s{setting_id}"
            tune = label  # the tune whose music this setting contains
            if index and cfg.mislabel_rate and rng.random() < cfg.mislabel_rate:
                donors = [t for t in by_kind[label.kind] if t.family != label.family]
                if donors:
                    tune = rng.choice(donors)
            ops = []
            if index:
                names, op_weights = zip(*(cfg.ops or OPS).items())
                ops = rng.choices(names, op_weights, k=rng.randint(1, 3))
                ops = [o for o in ops if o not in PHASE_OPS] + [
                    o for o in ops if o in PHASE_OPS
                ][:1]
            parts = [list(p) for p in tune.parts]
            key = tune.key
            applied = []
            for op in ops:
                if op in PHASE_OPS:
                    if apply_phase_op(
                        rng, op, parts, tune.kind, tag, tune.family, tune.voltas
                    ):
                        applied.append(op)
                else:
                    key = apply_op(rng, op, parts, key, tune.kind, cfg, tag, keys)
                    applied.append(op)
            ops = applied
            noise = cfg.noise * (1.0 if "ornament" in ops else rng.uniform(0.2, 0.8))
            style = "written" if rng.random() < cfg.written_out_rate else "marked"
            abc = render_abc(
                rng,
                parts,
                key,
                tune.kind,
                min(1.0, noise * (1.5 if "ornament" in ops else 1.0)),
                tune.voltas,
                style,
            )
            written = len(written_bars(parts, tune.voltas, style))
            played, source = played_bars(parts, tune.voltas, style)
            settings.append(
                Setting(
                    tune_id=TUNE_ID_BASE + label.family,
                    setting_id=setting_id,
                    family=label.family,
                    name=f"Synthetic {label.family:04d}",
                    kind=tune.kind,
                    meter=TYPES[tune.kind][0],
                    mode=key.name,
                    abc=abc,
                    ops=ops,
                    written=written,
                    style=style,
                    voltas=tune.voltas,
                    played=oracle_bars(played, key),
                    source=source,
                    played_origins=[b.origin for b in played],
                    true_family=tune.family,
                    mislabelled=tune is not label,
                )
            )
    return Corpus(settings, relations)


def corpus_store(corpus: Corpus):
    """The bar store of a corpus: every setting's played bars, settings in order (bar ``b`` of setting ``s`` is row
    ``store.bar_offset[s] + b``, which is how :func:`planted_bar_pairs` and :func:`generic_bars` address bars).
    """
    builder = StoreBuilder()
    for s in corpus.settings:
        builder.add(
            s.tune_id,
            s.setting_id,
            s.meter,
            s.kind,
            s.mode,
            ParsedTune(s.played, s.source),
        )
    return builder.build()


def planted_bar_pairs(
    corpus: Corpus, data, exact_only: bool
) -> tuple[list[int], list[int]]:
    """Planted pairs as two lists of bar rows of ``data`` (:func:`corpus_store`): bars of different settings that were
    made from the same source bar. Generic bars are left out (they match by construction, not by descent), with
    ``exact_only`` so are mutated copies. The two bars may belong to one tune or to two (a shared phrase).
    """
    groups: dict[str, list[tuple[int, int]]] = {}
    for index, s in enumerate(corpus.settings):
        for bar, origin in enumerate(s.played_origins):
            base = origin.partition("~")[0]
            if base.startswith("generic") or (exact_only and "~" in origin):
                continue
            groups.setdefault(base, []).append((index, int(data.bar_offset[index]) + bar))
    left, right = [], []
    for members in groups.values():
        for k, (si, ri) in enumerate(members):
            for sj, rj in members[k + 1 :]:
                if si != sj:
                    left.append(ri)
                    right.append(rj)
    return left, right


def generic_bars(corpus: Corpus, data) -> list[bool]:
    """Per bar row of ``data``: was the bar planted as a generic one (scale run, arpeggio, repeated note)?"""
    mask = [False] * data.n_bars
    for index, s in enumerate(corpus.settings):
        for bar, origin in enumerate(s.played_origins):
            if origin.startswith("generic"):
                mask[int(data.bar_offset[index]) + bar] = True
    return mask


def write_corpus(corpus: Corpus, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    def writer(name, header):
        f = open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="")
        w = csv.writer(f)
        w.writerow(header)
        return f, w

    builder = StoreBuilder()
    files = []
    try:
        f, tunes = writer(
            "tunes.csv",
            [
                "tune_id",
                "setting_id",
                "name",
                "type",
                "meter",
                "mode",
                "abc",
                "date",
                "username",
                "composer",
            ],
        )
        files.append(f)
        f, truth_settings = writer(
            "truth_settings.csv",
            [
                "setting_id",
                "tune_id",
                "family",
                "type",
                "key",
                "ops",
                "style",
                "voltas",
                "true_tune_id",
                "mislabelled",
            ],
        )
        files.append(f)
        f, truth_bars = writer(
            "truth_bars.csv",
            [
                "setting_id",
                "bar_index",
                "source",
                "slots",
                "origin",
                "base_origin",
                "exact",
                "generic",
            ],
        )
        files.append(f)
        f, truth_relations = writer(
            "truth_relations.csv",
            ["kind", "tune_id_a", "tune_id_b", "n_bars", "origins"],
        )
        files.append(f)
        for s in corpus.settings:
            tunes.writerow(
                [
                    s.tune_id,
                    s.setting_id,
                    s.name,
                    s.kind,
                    s.meter,
                    s.mode,
                    s.abc,
                    "2000-01-01 00:00:00",
                    "synthetic",
                    "",
                ]
            )
            truth_settings.writerow(
                [
                    s.setting_id,
                    s.tune_id,
                    s.family,
                    s.kind,
                    s.mode,
                    ";".join(s.ops),
                    s.style,
                    sum(s.voltas),
                    TUNE_ID_BASE + s.true_family,
                    int(s.mislabelled),
                ]
            )
            builder.add(
                s.tune_id,
                s.setting_id,
                s.meter,
                s.kind,
                s.mode,
                ParsedTune(s.played, s.source),
            )
            for i, (origin, source, bar) in enumerate(
                zip(s.played_origins, s.source, s.played)
            ):
                base = origin.partition("~")[0]
                truth_bars.writerow(
                    [
                        s.setting_id,
                        i,
                        source,
                        bar.slots,
                        origin,
                        base,
                        int("~" not in origin),
                        int(base.startswith("generic")),
                    ]
                )
        for r in corpus.relations:
            truth_relations.writerow(
                [r["kind"], r["tune_id_a"], r["tune_id_b"], r["n_bars"], r["origins"]]
            )
    finally:
        for f in files:
            f.close()
    builder.build().save(os.path.join(out_dir, "oracle.npz"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic ABC corpus with ground truth"
    )
    parser.add_argument("--out", default="data/synthetic", help="output directory")
    parser.add_argument(
        "--families", type=int, default=50, help="number of distinct tunes"
    )
    parser.add_argument(
        "--max-settings", type=int, default=4, help="settings per tune: 1..N"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=0.5, help="notation noise 0..1")
    parser.add_argument("--parts", type=int, default=2)
    parser.add_argument("--bars-per-part", type=int, default=8)
    parser.add_argument(
        "--generic-rate",
        type=float,
        default=0.05,
        help="share of bars replaced by generic bars",
    )
    parser.add_argument(
        "--shared-rate",
        type=float,
        default=0.15,
        help="share of tunes that borrow a phrase from another tune",
    )
    parser.add_argument(
        "--volta-rate",
        type=float,
        default=0.3,
        help="share of parts written with first/second endings",
    )
    parser.add_argument(
        "--written-out-rate",
        type=float,
        default=0.25,
        help="share of settings that write repeats out",
    )
    parser.add_argument(
        "--mislabel-rate",
        type=float,
        default=0.0,
        help="share of non-first settings that are really another tune (label noise)",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="tunes.csv of a real ABC collection: use its melodies as the tunes (tunes.realbase, local use only)",
    )
    parser.add_argument(
        "--ops",
        default=None,
        help="comma-separated operations to draw from, e.g. pickup,shift (default: all)",
    )
    args = parser.parse_args(argv)
    cfg = GenConfig(
        families=args.families,
        max_settings=args.max_settings,
        seed=args.seed,
        noise=args.noise,
        parts=args.parts,
        bars_per_part=args.bars_per_part,
        generic_rate=args.generic_rate,
        shared_rate=args.shared_rate,
        volta_rate=args.volta_rate,
        written_out_rate=args.written_out_rate,
        mislabel_rate=args.mislabel_rate,
        ops={name: OPS[name] for name in args.ops.split(",")} if args.ops else None,
    )
    base = None
    if args.base:
        from .realbase import (
            load_base_tunes,
        )  # local import: realbase imports this module

        base, outcome = load_base_tunes(args.base)
        print(
            f"base {args.base}: {len(base):,} usable tunes, settings skipped: "
            + ", ".join(f"{k} {v:,}" for k, v in outcome.most_common() if k != "ok")
        )
    corpus = generate_corpus(cfg, base)
    write_corpus(corpus, args.out)
    bars = sum(len(s.played) for s in corpus.settings)
    noisy = sum(s.mislabelled for s in corpus.settings)
    print(
        f"{len(corpus.settings)} settings of {cfg.families} tunes, {bars} played bars, {len(corpus.relations)} shared-phrase relations"
        + (f", {noisy} mislabelled settings" if cfg.mislabel_rate else "")
        + f" -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
