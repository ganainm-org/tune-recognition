"""Real melodies as the base of the synthetic generator.

The generator (:mod:`tunes.synth`) makes a tune from random scale degrees and then derives its settings by known
operations. Here the *tune* comes from a real ABC collection instead, so the bars have real melodic statistics, real
rhythm and real near-misses between different tunes, while everything planted on top (settings, label noise, bar-line
phase) keeps its ground truth.

What is taken from a real tune: the written bars with their absolute pitches and the order they are played in
(:func:`tunes.abc.read_written`). What is kept of it:

* **notes as scale degrees** of the tune's key (``degree_of``, at most one semitone off a scale tone, so every pitch
  is reproduced exactly: ``degree_pitch(key, *degree_of(key, p)) == p``);
* **durations in eighth-note slots**, the grid of the comparison (sixteenths were already folded by the converter);
* **bar structure** as the generator knows it: parts of at least four written bars, each played twice, or twice with a
  first and a second ending on the last two bars (``derive_parts``). Pickup bars are ordinary short bars of a part.

What is not kept: tunes in another meter than 2/4, 3/4, 4/4 / 2/2, 6/8 or 9/8, in modes other than major, minor,
dorian and mixolydian, with a key signature of more than five accidentals, with more than ``max_chromatic`` of their
notes outside the scale, and tunes whose repeat structure is another one (a pickup written before the repeat sign, a
part played once, endings of other lengths). ``load_base_tunes`` counts every reason. Real names are not kept, only
the music: the synthetic corpus calls its tunes ``Synthetic 0001``.

The collections are third-party and local only, a corpus generated form them is derived from them and
stays local too.

    python -m tunes.synth --out OUT --base on_title/tunes.csv --families 600 --mislabel-rate 0.1
"""

from __future__ import annotations

import csv
import re
from collections import Counter

from tunes.abc.abc import read_written
from tunes.common.meters import parse_meter, slots_per_bar
from tunes.sim.synth import SCALES, Bar, Key, Tune, make_key, played_sequence

_MODE_RE = re.compile(r"([A-G][#b]?)(m|dor|mix)?")
_SUFFIX = {None: "major", "m": "minor", "dor": "dorian", "mix": "mixolydian"}


def key_of(mode: str, max_accidentals: int = 5) -> Key | None:
    """``"G"`` -> G major, ``"Em"`` -> E minor, ``"Ador"``, ``"Dmix"``, None for anything else (lydian, phrygian, …)."""
    m = _MODE_RE.fullmatch((mode or "").strip())
    if not m:
        return None
    return make_key(m[1], _SUFFIX[m[2]], max_accidentals)


def kind_of(meter: str, tune_type: str = "") -> str | None:
    """The generator's tune type for a meter (and the collection's type name for 4/4 reels and hornpipes)."""
    grid = slots_per_bar(meter)
    if grid == 4:
        return "polka"
    if grid == 9:
        return "slip jig"
    if grid == 6:
        return "waltz" if parse_meter(meter) == (3, 4) else "jig"
    if grid == 8:
        return "hornpipe" if "hornpipe" in (tune_type or "").lower() else "reel"
    return None


def degree_of(key: Key, pitch: int) -> tuple[int, int]:
    """``(degree, chromatic)`` of an absolute pitch: the nearest scale tone, a note between two scale tones as the
    sharpened lower one. Always within one semitone of the scale."""
    octave, step = divmod(pitch - key.tonic_pitch, 12)
    tones = SCALES[key.mode] + (12,)  # 12: the tonic of the next octave
    best = min(
        (
            (abs(step - tone), step - tone < 0, d)
            for d, tone in enumerate(tones)
            if abs(step - tone) <= 1
        ),
    )
    d = best[2]
    return 7 * octave + d, (step - tones[d])


def bar_events(slots: int, onsets: dict, key: Key) -> tuple:
    """Events ``(degree | None, chromatic, duration in slots)`` of one written bar, a leading gap is a rest."""
    if not onsets:
        return ((None, 0, slots),)
    ordered = sorted(onsets.items())
    events = []
    if ordered[0][0] > 0:
        events.append((None, 0, ordered[0][0]))
    ends = [slot for slot, _ in ordered[1:]] + [slots]
    for (slot, pitch), end in zip(ordered, ends):
        degree, chromatic = degree_of(key, pitch)
        events.append((degree, chromatic, end - slot))
    return tuple(events)


def derive_parts(
    order: list[int], min_bars: int = 4
) -> list[tuple[int, int, bool]] | None:
    """Split a play order into parts ``(first written bar, bars, volta)`` that the generator can play again.

    A part of ``n`` bars is played as ``0..n-1, 0..n-1`` or, with endings, ``0..n-2, 0..n-3, n-1``
    (:func:`tunes.synth.played_sequence`). None if the order is anything else.
    """
    if not order:
        return None
    total = max(order) + 1
    parts: list[tuple[int, int, bool]] = []
    i = w = 0
    while i < len(order):
        for n in range(min_bars, total - w + 1):
            for volta in (False, True):
                sequence = played_sequence(n, volta)
                if order[i : i + len(sequence)] == [w + k for k in sequence]:
                    parts.append((w, n, volta))
                    i, w = i + len(sequence), w + n
                    break
            else:
                continue
            break
        else:
            return None
    return parts if w == total else None


def tune_from_abc(
    abc: str,
    mode: str,
    meter: str,
    tune_type: str = "",
    label: str = "r0",
    max_chromatic: float = 0.1,
    max_accidentals: int = 5,
) -> tuple[Tune | None, str]:
    """``(Tune, "ok")`` or ``(None, reason)``, ``label`` prefixes the origin labels of the bars."""
    key = key_of(mode, max_accidentals)
    if key is None:
        return None, "mode or key not supported"
    kind = kind_of(meter, tune_type)
    if kind is None:
        return None, "meter not supported"
    try:
        static, order = read_written(abc, mode)
    except Exception:  # noqa: BLE001 - a collection is not trusted to be well formed
        return None, "unreadable"
    if not static or any(bar.slots < 1 for bar in static):
        return None, "no bars"
    parts_spec = derive_parts(order)
    if parts_spec is None:
        return None, "repeat structure not supported"
    notes = chromatic = 0
    origins: dict[tuple, str] = {}
    parts, voltas = [], []
    for p, (first, n, volta) in enumerate(parts_spec):
        bars = []
        for i in range(first, first + n):
            events = bar_events(static[i].slots, static[i].onsets, key)
            notes += sum(e[0] is not None for e in events)
            chromatic += sum(e[0] is not None and e[1] != 0 for e in events)
            origin = origins.setdefault(
                events, f"{label}.p{p}.b{len(origins)}"
            )  # equal bars of one tune: one origin
            bars.append(Bar(events, origin))
        parts.append(bars)
        voltas.append(volta)
    if not notes:
        return None, "no notes"
    if chromatic / notes > max_chromatic:
        return None, "too chromatic for its key"
    return Tune(-1, kind, key, parts, tuple(voltas)), "ok"


def load_base_tunes(
    path: str, max_chromatic: float = 0.1, max_accidentals: int = 5
) -> tuple[list[Tune], Counter]:
    """Tunes from a ``tunes.csv`` (columns ``tune_id, setting_id, type, meter, mode, abc``): the first usable setting of
    every ``tune_id``. The second value counts the outcome per setting (``ok`` and the reasons for skipping).
    """
    seen: set[str] = set()
    tunes: list[Tune] = []
    outcome: Counter = Counter()
    with open(path, encoding="utf-8", newline="") as f:
        rows = sorted(
            csv.DictReader(f),
            key=lambda r: (
                int(r["setting_id"]) if r["setting_id"].isdigit() else 0,
                r["setting_id"],
            ),
        )
    for row in rows:
        if row["tune_id"] in seen:
            outcome["another setting of a tune already taken"] += 1
            continue
        tune, why = tune_from_abc(
            row["abc"],
            row["mode"],
            row["meter"],
            row.get("type", ""),
            f"r{len(tunes)}",
            max_chromatic,
            max_accidentals,
        )
        outcome[why] += 1
        if tune is not None:
            seen.add(row["tune_id"])
            tunes.append(tune)
    return tunes, outcome
