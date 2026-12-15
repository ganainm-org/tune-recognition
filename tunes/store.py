"""Columnar store for converted tunes: one ``.npz`` file, numpy only.

Layout (CSR style, every array maps 1:1 to a column of a Parquet/DuckDB table if one is wanted later):

settings (one row per setting)
    ``setting_id`` ``tune_id`` (int64) · ``meter_code`` ``type_code`` ``mode_code`` (uint16, index into the
    ``meters`` / ``types`` / ``modes`` vocabularies) · ``bar_offset`` (int64, n_settings + 1)
bars (one row per *played* bar, settings back to back)
    ``entry`` (int16, ``ENTRY_NONE`` if the bar has no entry interval) · ``lead`` (int16, -1 = no onset) ·
    ``slots`` (uint16) · ``source`` (int32, index of the written bar) · ``body_offset`` (int64, n_bars + 1)
body
    ``body`` (int16): the bodies of all bars back to back, bar ``b`` owns ``body[body_offset[b]:body_offset[b+1]]``,
    its length is ``slots - 1``.

Meter and tune type are stored per setting and expanded per bar on demand (:meth:`BarStore.bar_table`), so every bar
"has" its meter without repeating it on disk. Mode/key is stored per setting only: pitch is secondary information.

CLI::

    python -m tunes.store convert tunes.csv bars.npz     # same as python -m tunes.abc tunes.csv bars.npz
    python -m tunes.store info bars.npz                   # aggregate numbers only (no tune content)
"""

from __future__ import annotations

import argparse
import csv
import sys
from array import array
from collections import Counter

import numpy as np

from tunes.abc.cls import IntervalBar, ParsedTune
from tunes.common.meters import slots_per_bar
from tunes.common.modes import UnknownModeError

FORMAT = "tunes-bars"
FORMAT_VERSION = 1
ENTRY_NONE = -32768  # int16 sentinel for "no entry interval"

_DTYPES = {
    "setting_id": np.int64,
    "tune_id": np.int64,
    "meter_code": np.uint16,
    "type_code": np.uint16,
    "mode_code": np.uint16,
    "bar_offset": np.int64,
    "entry": np.int16,
    "lead": np.int16,
    "slots": np.uint16,
    "source": np.int32,
    "body_offset": np.int64,
    "body": np.int16,
}
_VOCABS = ("meters", "types", "modes")


class StoreBuilder:
    """Collects settings one by one (compact ``array`` buffers) and builds a :class:`BarStore`."""

    def __init__(self) -> None:
        self._setting_id = array("q")
        self._tune_id = array("q")
        self._meter: list[str] = []
        self._type: list[str] = []
        self._mode: list[str] = []
        self._bar_offset = array("q", [0])
        self._entry = array("h")
        self._lead = array("h")
        self._slots = array("H")
        self._source = array("i")
        self._body_offset = array("q", [0])
        self._body = array("h")

    @staticmethod
    def _check(bars) -> None:
        for bar in bars:
            if bar.entry is not None and not -32767 <= bar.entry <= 32767:
                raise ValueError(f"entry interval {bar.entry} does not fit the store")
            if bar.body and not (-32768 <= min(bar.body) and max(bar.body) <= 32767):
                raise ValueError("body interval does not fit the store")
            if bar.slots > 65535 or bar.lead > 32767:
                raise ValueError("bar too long for the store")

    def add(
        self,
        tune_id: int,
        setting_id: int,
        meter: str,
        type_: str,
        mode: str,
        parsed: ParsedTune,
    ) -> None:
        self._check(parsed.bars)
        self._setting_id.append(int(setting_id))
        self._tune_id.append(int(tune_id))
        self._meter.append(meter or "")
        self._type.append(type_ or "")
        self._mode.append(mode or "")
        for bar, source in zip(parsed.bars, parsed.source):
            self._entry.append(ENTRY_NONE if bar.entry is None else bar.entry)
            self._lead.append(bar.lead)
            self._slots.append(bar.slots)
            self._source.append(source)
            self._body.extend(bar.body)
            self._body_offset.append(len(self._body))
        self._bar_offset.append(len(self._entry))

    def build(self) -> "BarStore":
        arrays = {
            "setting_id": np.array(self._setting_id, dtype=np.int64),
            "tune_id": np.array(self._tune_id, dtype=np.int64),
            "bar_offset": np.array(self._bar_offset, dtype=np.int64),
            "entry": np.array(self._entry, dtype=np.int16),
            "lead": np.array(self._lead, dtype=np.int16),
            "slots": np.array(self._slots, dtype=np.uint16),
            "source": np.array(self._source, dtype=np.int32),
            "body_offset": np.array(self._body_offset, dtype=np.int64),
            "body": np.array(self._body, dtype=np.int16),
        }
        for vocab, values, code in (
            ("meters", self._meter, "meter_code"),
            ("types", self._type, "type_code"),
            ("modes", self._mode, "mode_code"),
        ):
            names, inverse = np.unique(np.array(values, dtype=str), return_inverse=True)
            arrays[vocab] = names
            arrays[code] = inverse.astype(np.uint16)
        return BarStore(arrays)


class BarStore:
    def __init__(self, arrays: dict[str, np.ndarray]):
        missing = [name for name in (*_DTYPES, *_VOCABS) if name not in arrays]
        if missing:
            raise ValueError(f"not a bar store: missing {missing}")
        self.a = {name: np.asarray(arrays[name], dtype=_DTYPES[name]) for name in _DTYPES}
        for vocab in _VOCABS:
            self.a[vocab] = np.asarray(arrays[vocab], dtype=str)
        self._row_of: dict[int, int] | None = None

    # -- sizes ---------------------------------------------------------------------------------------------
    @property
    def n_settings(self) -> int:
        return len(self.a["setting_id"])

    @property
    def n_bars(self) -> int:
        return len(self.a["entry"])

    def __getattr__(self, name: str):  # store.slots, store.body, store.meters, ...
        try:
            return self.__dict__["a"][name]
        except KeyError:
            raise AttributeError(name) from None

    # -- persistence ---------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        with open(
            path, "wb"
        ) as f:  # a file object: numpy must not append ".npz" to the name
            np.savez_compressed(
                f,
                format=np.array(FORMAT),
                format_version=np.array(FORMAT_VERSION),
                **self.a,
            )

    @classmethod
    def load(cls, path: str) -> "BarStore":
        with np.load(path, allow_pickle=False) as z:
            if "format" not in z or str(z["format"]) != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            if int(z["format_version"]) > FORMAT_VERSION:
                raise ValueError(f"{path} was written by a newer version of this tool")
            return cls(
                {
                    name: z[name]
                    for name in z.files
                    if name not in ("format", "format_version")
                }
            )

    def equals(self, other: "BarStore") -> bool:
        return self.a.keys() == other.a.keys() and all(
            np.array_equal(self.a[k], other.a[k]) for k in self.a
        )

    # -- access --------------------------------------------------------------------------------------------
    def setting_row(self, setting_id: int) -> int:
        if self._row_of is None:
            self._row_of = {int(s): i for i, s in enumerate(self.a["setting_id"])}
        return self._row_of[int(setting_id)]

    def meter_of(self, row: int) -> str:
        return str(self.a["meters"][self.a["meter_code"][row]])

    def type_of(self, row: int) -> str:
        return str(self.a["types"][self.a["type_code"][row]])

    def mode_of(self, row: int) -> str:
        return str(self.a["modes"][self.a["mode_code"][row]])

    def bars_of(self, row: int) -> list[IntervalBar]:
        lo, hi = self.a["bar_offset"][row], self.a["bar_offset"][row + 1]
        bars = []
        for b in range(lo, hi):
            entry = int(self.a["entry"][b])
            body = self.a["body"][self.a["body_offset"][b] : self.a["body_offset"][b + 1]]
            bars.append(
                IntervalBar(
                    None if entry == ENTRY_NONE else entry,
                    int(self.a["lead"][b]),
                    tuple(int(v) for v in body),
                )
            )
        return bars

    def sources_of(self, row: int) -> list[int]:
        lo, hi = self.a["bar_offset"][row], self.a["bar_offset"][row + 1]
        return [int(v) for v in self.a["source"][lo:hi]]

    def bar_setting(self) -> np.ndarray:
        """Row of the owning setting for every bar."""
        return np.repeat(
            np.arange(self.n_settings, dtype=np.int32), np.diff(self.a["bar_offset"])
        )

    def bar_table(self) -> dict[str, np.ndarray]:
        """Flat per-bar columns, including the meter and tune type of every bar (as codes into ``meters``/``types``)."""
        owner = self.bar_setting()
        return {
            "setting_id": self.a["setting_id"][owner],
            "tune_id": self.a["tune_id"][owner],
            "bar_index": (np.arange(self.n_bars) - self.a["bar_offset"][owner]).astype(
                np.int32
            ),
            "source": self.a["source"],
            "has_entry": self.a["entry"] != ENTRY_NONE,
            "entry": self.a["entry"],
            "lead": self.a["lead"],
            "slots": self.a["slots"],
            "meter_code": self.a["meter_code"][owner],
            "type_code": self.a["type_code"][owner],
        }

    def nominal_slots(self) -> np.ndarray:
        """Slots a full bar has in the meter of each bar (-1 where the meter is not on the eighth-note grid)."""
        per_meter = np.array(
            [
                (-1 if (s := slots_per_bar(str(m))) is None else s)
                for m in self.a["meters"]
            ],
            dtype=np.int32,
        )
        if len(per_meter) == 0:
            return np.empty(0, dtype=np.int32)
        return per_meter[self.a["meter_code"]][self.bar_setting()]

    def full_mask(self) -> np.ndarray:
        """True for bars that fill their meter's grid exactly (pickup/overfull bars are False)."""
        return self.a["slots"].astype(np.int32) == self.nominal_slots()

    def bodies(self, slots: int) -> tuple[np.ndarray, np.ndarray]:
        """(bar rows, matrix) of all bars with exactly ``slots`` slots: a fixed-width ``(n, slots-1)`` int16 array."""
        rows = np.flatnonzero(self.a["slots"] == slots)
        width = slots - 1
        if width <= 0:
            return rows, np.empty((len(rows), 0), dtype=np.int16)
        starts = self.a["body_offset"][rows]
        return rows, self.a["body"][starts[:, None] + np.arange(width)[None, :]]

    # -- reporting -----------------------------------------------------------------------------------------
    def summary(self) -> dict:
        """Aggregate numbers only - nothing that reproduces tune content."""
        slots = self.a["slots"].astype(np.int32)
        per_setting = np.diff(self.a["bar_offset"])
        nominal = self.nominal_slots()
        owner = self.bar_setting()
        distinct = len(
            {
                (int(s), self.a["body"][lo:hi].tobytes())
                for s, lo, hi in zip(
                    slots, self.a["body_offset"][:-1], self.a["body_offset"][1:]
                )
            }
        )
        by_meter = {}
        for code, meter in enumerate(self.a["meters"]):
            settings = self.a["meter_code"] == code
            bars = settings[owner]
            by_meter[str(meter)] = {
                "settings": int(settings.sum()),
                "bars": int(bars.sum()),
                "full_bar_share": (
                    float((slots[bars] == nominal[bars]).mean())
                    if bars.any()
                    else float("nan")
                ),
            }
        return {
            "settings": self.n_settings,
            "settings_without_bars": int((per_setting == 0).sum()),
            "tunes": int(len(np.unique(self.a["tune_id"]))),
            "bars": self.n_bars,
            "bars_per_setting": {
                "min": int(per_setting.min()) if self.n_settings else 0,
                "mean": float(per_setting.mean()) if self.n_settings else 0.0,
                "max": int(per_setting.max()) if self.n_settings else 0,
            },
            "distinct_bars": distinct,
            "distinct_share": distinct / self.n_bars if self.n_bars else float("nan"),
            "bars_without_entry": int((self.a["entry"] == ENTRY_NONE).sum()),
            "bars_with_lead": int((self.a["lead"] > 0).sum()),
            "bars_without_onset": int((self.a["lead"] < 0).sum()),
            "full_bar_share": (
                float((slots == nominal).mean()) if self.n_bars else float("nan")
            ),
            "slots_histogram": dict(sorted(Counter(slots.tolist()).items())),
            "meters": by_meter,
            "types": dict(Counter(self.a["types"][self.a["type_code"]].tolist())),
            "modes": len(self.a["modes"]),
        }


MAX_DURATION = 4  # eighths, longer notes count as 4


def written_onsets(
    store: BarStore, row: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(intervals, durations, bars)`` of the onsets of a setting in written order.

    Every written bar counts once (the played order repeats parts and endings, matching a repeat again proves nothing).
    ``intervals`` are the semitones from the previous onset (never 0: a repeated pitch is not an onset of the store),
    ``durations`` the slots until the next onset or the end of the bar (1..4), ``bars`` the written bar (``source``) of
    every onset.
    """
    seen: set[int] = set()
    intervals, durations, bars = [], [], []
    for b in range(store.bar_offset[row], store.bar_offset[row + 1]):
        src = int(store.source[b])
        if src in seen:
            continue
        seen.add(src)
        slots = int(store.slots[b])
        values = np.zeros(slots, dtype=np.int32)
        values[1:] = store.body[store.body_offset[b] : store.body_offset[b + 1]]
        lead, entry = int(store.lead[b]), int(store.entry[b])
        if lead >= 0:
            values[lead] = 0 if entry == ENTRY_NONE else entry
        at = np.flatnonzero(values != 0)
        if len(at):
            intervals.append(values[at])
            durations.append(np.minimum(np.diff(np.append(at, slots)), MAX_DURATION))
            bars.append(np.full(len(at), src, dtype=np.int32))
    if not intervals:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, empty
    return np.concatenate(intervals), np.concatenate(durations), np.concatenate(bars)


def convert_csv(input_file: str) -> tuple[BarStore, Counter]:
    """Convert a ``tunes.csv``-style file (columns ``tune_id, setting_id, meter, mode, abc`` and optionally ``type``).

    Settings that cannot be converted are kept without bars, the counter says why.
    """
    from tunes.abc import parse_abc

    csv.field_size_limit(sys.maxsize)
    errors: Counter = Counter()
    builder = StoreBuilder()
    with open(input_file, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                parsed = parse_abc(row["abc"], row["mode"], row.get("meter"))
            except UnknownModeError as exc:
                errors[f"unknown mode: {row['mode']}"] += 1
                print(
                    f"tune {row['tune_id']}/{row['setting_id']}: {exc}", file=sys.stderr
                )
                parsed = ParsedTune([], [])
            except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                errors[type(exc).__name__] += 1
                print(
                    f"tune {row['tune_id']}/{row['setting_id']}: {exc!r}",
                    file=sys.stderr,
                )
                parsed = ParsedTune([], [])
            builder.add(
                row["tune_id"],
                row["setting_id"],
                row.get("meter", ""),
                row.get("type", ""),
                row["mode"],
                parsed,
            )
    return builder.build(), errors


def format_summary(s: dict) -> str:
    """
    Provides output for the bars storage
    """
    lines = [  # pylint: C0301
        f"settings {s['settings']:,} (without bars: {s['settings_without_bars']:,}), tunes {s['tunes']:,}, bars {s['bars']:,}",
        f"bars per setting: min {s['bars_per_setting']['min']}, mean {s['bars_per_setting']['mean']:.1f}, max {s['bars_per_setting']['max']}",
        f"distinct bars {s['distinct_bars']:,} ({s['distinct_share']:.1%} of all bars)",
        f"full bars (fill the meter's grid) {s['full_bar_share']:.1%}, with lead>0: {s['bars_with_lead']:,}, without onset: {s['bars_without_onset']:,}",
        "slots per bar: "
        + ", ".join(f"{k}: {v:,}" for k, v in s["slots_histogram"].items()),
        "by meter: "
        + ", ".join(
            f"{m}: {v['settings']:,} settings / {v['bars']:,} bars / {v['full_bar_share']:.1%} full"
            for m, v in s["meters"].items()
        ),
        "by type: "
        + ", ".join(
            f"{t or '(none)'}: {n:,}"
            for t, n in sorted(s["types"].items(), key=lambda kv: -kv[1])
        ),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bar store tools")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("convert", help="tunes.csv -> bars.npz")
    p.add_argument("input_file")
    p.add_argument("output_file")
    p = sub.add_parser("info", help="aggregate numbers of a store")
    p.add_argument("store")
    args = parser.parse_args(argv)
    if args.command == "convert":
        store, errors = convert_csv(args.input_file)
        store.save(args.output_file)
        print(f"{store.n_settings} settings, {store.n_bars} bars -> {args.output_file}")
        for reason, count in errors.most_common():
            print(f"  {count:6d}  {reason}", file=sys.stderr)
    elif args.command == "info":
        print(format_summary(BarStore.load(args.store).summary()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
