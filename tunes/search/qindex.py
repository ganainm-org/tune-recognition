"""
The recognition index: every setting of the bar store as notes, with what a result needs to name a tune.

A *query* (a phrase somebody plays) is looked up in this index (``tunes.recognise``).

per setting   ``setting_id`` ``tune_id`` ``type_code`` ``meter_code`` ``note_offset`` (CSR into the note arrays)
per note      ``interval`` (semitones from the previous onset, never 0), ``duration`` (eighths, 1..4), ``bar`` (the written bar)
names         ``name_tune`` / ``name`` (tune id -> name), ``credit`` per setting (e.g. the transcriber of a collection)
optional      ``place`` per setting (where the setting is on its collection's site: the ``{place}`` of the link template),
              ``alias_tune`` / ``alias`` (a tune id and another name it is known by, a tune may have several)
``source``    per setting (optional, 0 if absent): which collection it comes from, an index into ``info["sources"]``
``info``      a JSON text: where the data comes from, the attribution notice, a link template, in an index made of several
              collections (:meth:`QueryIndex.merge`) ``sources``: for each of them its label, notice, link template and the
              offsets that were added to its tune and setting ids

The notes are the ones ``tunes.store.written_onsets`` reads from the bars, every written bar once,
excluded repeated pitches, rests, grace notes. The first note of a tune has no interval and is not there.
A query has to be reduced the same way (``tunes.recognise``).

The seed table (gram -> where it occurs) is built from the notes when the index is loaded, it can change
(gram length) without rebuilding the index.

An index is one ``.npz`` file (compressed: loading inflates all of it into memory, and the seed table is built from it,
with about as much again in temporary arrays: 542 MB at the peak for 8 million notes), or a **folder** of plain ``.npy``
files that :meth:`QueryIndex.load` maps. So the same 8 million notes need about 65 MB of the process's own memory, and the seed
table is in the folder, built once.  A folder holds

    manifest.json        ``format`` ``tune-recognition index folder``, ``version``, ``gram`` (the seed table's), ``notes``,
                         ``settings``, ``seeds`` (its length), ``mapped`` (the names of the arrays that are ``.npy`` files),
                         ``files`` (for each file below its size in bytes, and the sha256 of ``rest.npz``)
    rest.npz             the arrays of the ``.npz`` index that are not in ``mapped`` (and ``format``, ``format_version``, ``info``)
    NAME.npy             each array in ``mapped``: the ``interval``, ``duration`` and ``bar`` arrays always, any other of 1 MB or more
    seeds.keys.npy       the seed table (:class:`Seeds`) of ``gram`` intervals: ``keys``, ``row`` and ``pos``
    seeds.row.npy
    seeds.pos.npy

``QueryIndex.load`` checks the sizes, the hash and the lengths and says what is wrong; the answers are the ones of the ``.npz``
the folder was made from.  The service takes either; a request for a gram the folder does not hold builds it in memory.

    python -m tunes.recognise build bars.npz tunes.csv index.npz
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

from tunes.store import BarStore, written_onsets

FORMAT = "tunes-qindex"
FORMAT_VERSION = 1
FOLDER_FORMAT = "tune-recognition index folder"
FOLDER_VERSION = 1
FOLDER_MANIFEST = "manifest.json"
FOLDER_REST = "rest.npz"
CLIP = 63  # intervals are hashed within +-63 semitones (beyond that is not a melody)
BASE = 131  # > 2 * CLIP + 1, so the hash of a window is injective for windows of up to 8 values
MAX_GRAM = 8

_DTYPES = {
    "setting_id": np.int64,
    "tune_id": np.int64,
    "type_code": np.uint16,
    "meter_code": np.uint16,
    "note_offset": np.int64,
    "interval": np.int16,
    "duration": np.uint8,
    "bar": np.int32,
}
_TEXTS = ("types", "meters", "name", "credit")
_OTHER = {"name_tune": np.int64}
_OPTIONAL = {
    "source": np.uint16
}  # absent in files written before collections could be merged: all 0
# ``place``, ``alias_tune`` and ``alias`` are optional too
SOURCE_KEYS = (
    "source",
    "attribution",
    "link_template",
)  # what ``info`` says about a collection


def gram_keys(values: np.ndarray, n: int) -> np.ndarray:
    """
    The hash of every window of ``n`` consecutive values (``n`` <= 8),
    in order - injective, so equal keys are equal windows.
    """
    if not 1 <= n <= MAX_GRAM:
        raise ValueError(f"gram length must be between 1 and {MAX_GRAM}")
    v = np.clip(np.asarray(values, dtype=np.int64), -CLIP, CLIP) + CLIP + 1  # 1..127
    count = len(v) - n + 1
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    key = np.zeros(count, dtype=np.int64)
    for k in range(n):
        key += v[k : k + count] * BASE**k
    return key


@dataclass
class Seeds:
    """
    ``keys`` sorted, and for each entry the setting row and the position of the gram in it.
    """

    n: int
    keys: np.ndarray
    row: np.ndarray
    pos: np.ndarray

    def __len__(self) -> int:
        return int(len(self.keys))


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_folder(folder: str) -> tuple[dict[str, np.ndarray], dict, Seeds]:
    """
    The arrays, the info and the seed table of an index folder; the big arrays are mapped (read-only) from their files.
    """
    try:
        with open(os.path.join(folder, FOLDER_MANIFEST)) as f:
            manifest = json.load(f)
    except FileNotFoundError:
        raise ValueError(
            f"{folder} is not an index folder: no {FOLDER_MANIFEST} (a folder is finished only when it has one)"
        ) from None
    if not isinstance(manifest, dict) or manifest.get("format") != FOLDER_FORMAT:
        raise ValueError(f"{folder} is not an index folder")
    if manifest.get("version") != FOLDER_VERSION:
        raise ValueError(
            f"{folder} is version {manifest.get('version')} of the folder format; this tool reads version {FOLDER_VERSION}"
        )
    files = manifest["files"]
    for name, spec in files.items():  # a half-sent folder, or a mix of two
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            raise ValueError(f"{folder} has no {name}")
        if os.path.getsize(path) != spec["bytes"]:
            raise ValueError(
                f"{name} in {folder} is {os.path.getsize(path)} bytes, the manifest says {spec['bytes']}"
            )
    rest_path = os.path.join(folder, FOLDER_REST)
    if _sha256(rest_path) != files[FOLDER_REST]["sha256"]:
        raise ValueError(
            f"{FOLDER_REST} in {folder} is not the one the manifest was written for"
        )

    def mapped(name: str) -> np.ndarray:
        return np.load(os.path.join(folder, name), mmap_mode="r", allow_pickle=False)

    with np.load(rest_path, allow_pickle=False) as z:
        if "format" not in z or str(z["format"]) != FORMAT:
            raise ValueError(f"{rest_path} is not a {FORMAT} file")
        if int(z["format_version"]) > FORMAT_VERSION:
            raise ValueError(f"{folder} was written by a newer version of this tool")
        info = json.loads(str(z["info"])) if "info" in z else {}
        arrays = {
            name: z[name]
            for name in z.files
            if name not in ("format", "format_version", "info")
        }
    for name in manifest["mapped"]:
        arrays[name] = mapped(f"{name}.npy")
    seeds = Seeds(
        manifest["gram"],
        *(mapped(f"seeds.{part}.npy") for part in ("keys", "row", "pos")),
    )
    for name in ("interval", "duration", "bar"):
        if len(arrays[name]) != manifest["notes"]:
            raise ValueError(
                f"{name} in {folder} has {len(arrays[name])} notes, the manifest says {manifest['notes']}"
            )
    if not len(seeds.keys) == len(seeds.row) == len(seeds.pos) == manifest["seeds"]:
        raise ValueError(
            f"the seed table in {folder} is not {manifest['seeds']} long in all three files"
        )
    if len(arrays["setting_id"]) != manifest["settings"]:
        raise ValueError(
            f"{folder} has {len(arrays['setting_id'])} settings, the manifest says {manifest['settings']}"
        )
    return arrays, info, seeds


class QueryIndex:
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        info: dict | None = None,
        seeds: dict[int, "Seeds"] | None = None,
    ):
        missing = [name for name in (*_DTYPES, *_TEXTS, *_OTHER) if name not in arrays]
        if missing:
            raise ValueError(f"not a recognition index: missing {missing}")
        self.a = {
            name: np.asarray(arrays[name], dtype=dtype)
            for name, dtype in {**_DTYPES, **_OTHER}.items()
        }
        for name in _TEXTS:
            self.a[name] = np.asarray(arrays[name], dtype=str)
        n = self.n_settings
        self.a["source"] = (
            np.asarray(arrays["source"], dtype=np.uint16)
            if "source" in arrays
            else np.zeros(n, dtype=np.uint16)
        )
        self.a["place"] = (
            np.asarray(arrays["place"], dtype=str)
            if "place" in arrays
            else np.full(n, "", dtype=str)
        )
        self.a["alias_tune"] = (
            np.asarray(arrays["alias_tune"], dtype=np.int64)
            if "alias_tune" in arrays
            else np.empty(0, dtype=np.int64)
        )
        self.a["alias"] = (
            np.asarray(arrays["alias"], dtype=str)
            if "alias" in arrays
            else np.empty(0, dtype=str)
        )
        if len(self.a["source"]) != n or len(self.a["place"]) != n:
            raise ValueError(
                "inconsistent recognition index: per-setting arrays differ in length"
            )
        if len(self.a["alias_tune"]) != len(self.a["alias"]):
            raise ValueError(
                "inconsistent recognition index: aliases and the tunes they belong to differ in length"
            )
        if (
            len(self.a["note_offset"]) != n + 1
            or len(self.a["type_code"]) != n
            or len(self.a["credit"]) != n
        ):
            raise ValueError(
                "inconsistent recognition index: per-setting arrays differ in length"
            )
        if int(self.a["note_offset"][-1]) != len(self.a["interval"]):
            raise ValueError(
                "inconsistent recognition index: note offsets do not match the notes"
            )
        self.info: dict = dict(info or {})
        if len(self.a["source"]) and int(self.a["source"].max()) >= len(self.sources()):
            raise ValueError(
                "inconsistent recognition index: a setting names a collection that info does not describe"
            )
        order = np.argsort(self.a["tune_id"], kind="stable")
        tunes, first = np.unique(self.a["tune_id"][order], return_index=True)
        self.tune_ids = tunes
        self._order, self._first = order, first
        self._rows_of = np.split(order, first[1:]) if len(order) else []
        self._tune_position = {int(t): i for i, t in enumerate(tunes)}
        self._name_of = {
            int(t): str(s) for t, s in zip(self.a["name_tune"], self.a["name"])
        }
        self._aliases_of: dict[int, list[str]] = {}
        for t, alias in zip(self.a["alias_tune"], self.a["alias"]):
            self._aliases_of.setdefault(int(t), []).append(str(alias))
        self._seeds: dict[int, Seeds] = dict(
            seeds or {}
        )  # made earlier (a folder holds one): not built again

    @property
    def n_settings(self) -> int:
        return len(self.a["setting_id"])

    @property
    def n_tunes(self) -> int:
        return len(self.tune_ids)

    @property
    def n_notes(self) -> int:
        return len(self.a["interval"])

    def __getattr__(self, name: str):  # index.interval, index.bar, ...
        try:
            return self.__dict__["a"][name]
        except KeyError:
            raise AttributeError(name) from None

    @classmethod
    def from_store(
        cls,
        store: BarStore,
        names: dict[int, str] | None = None,
        _credits: dict[int, str] | None = None,
        info: dict | None = None,
        places: dict[int, str] | None = None,
    ) -> "QueryIndex":
        """
        Index every setting of ``store``. ``names`` maps tune id -> name, ``_credits`` setting id -> credit text,
        ``places`` setting id -> where the setting is on its collection's site
        (what ``{place}`` in the link template becomes).
        """
        intervals, durations, bars, counts = [], [], [], []
        for row in range(store.n_settings):
            i, d, b = written_onsets(store, row)
            intervals.append(i)
            durations.append(d)
            bars.append(b)
            counts.append(len(i))
        names = names or {}
        _credits = _credits or {}
        places = places or {}
        name_tune = np.array(sorted(names), dtype=np.int64)
        arrays = {
            "setting_id": store.setting_id,
            "tune_id": store.tune_id,
            "type_code": store.type_code,
            "meter_code": store.meter_code,
            "note_offset": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "interval": np.concatenate(intervals) if intervals else np.empty(0),
            "duration": np.concatenate(durations) if durations else np.empty(0),
            "bar": np.concatenate(bars) if bars else np.empty(0),
            "types": store.types,
            "meters": store.meters,
            "name_tune": name_tune,
            "name": np.array([names[int(t)] for t in name_tune], dtype=str),
            "credit": np.array(
                [_credits.get(int(s), "") for s in store.setting_id], dtype=str
            ),
            "place": np.array(
                [places.get(int(s), "") for s in store.setting_id], dtype=str
            ),
        }
        for name in (
            "interval",
            "duration",
            "bar",
        ):  # refuse what does not fit, never truncate
            wide = np.asarray(arrays[name], dtype=np.int64)
            info_ = np.iinfo(_DTYPES[name])
            if len(wide) and (wide.min() < info_.min or wide.max() > info_.max):
                raise ValueError(f"{name} does not fit {np.dtype(_DTYPES[name])}")
        return cls(arrays, info)

    def sources(self) -> list[dict]:
        """
        The collections this index is made of, in the order of the ``source`` array.
        Each ``{"source": label, "attribution", "link_template", "tune_id_offset", "setting_id_offset"}``
        (an index of one collection: its own info, offsets 0).
        """
        listed = self.info.get("sources")
        if listed:
            return [
                {
                    **{key: "" for key in SOURCE_KEYS},
                    "tune_id_offset": 0,
                    "setting_id_offset": 0,
                    **s,
                }
                for s in listed
            ]
        return [
            {
                **{key: str(self.info.get(key, "")) for key in SOURCE_KEYS},
                "tune_id_offset": 0,
                "setting_id_offset": 0,
            }
        ]

    @classmethod
    def merge(
        cls,
        parts: list["QueryIndex"],
        labels: list[str | None] | None = None,
        type_map: dict[str, str] | None = None,
        meter_map: dict[str, str] | None = None,
    ) -> "QueryIndex":
        """
        One index built from several parts.
        It joins the settings of all parts,
        so a played phrase is looked up in all of them at once.

        A tune that appears in two collections stays two separate tunes.
        So an answer can name the same tune twice.

        The first part keeps its tune and setting ids.
        Each later part has its ids moved up by the largest id so far, plus one.
        ``tune_id_offset`` and ``setting_id_offset`` in ``info["sources"]`` give the shift.
        With them, a link template can still get the id the collection itself uses.

        Types and meters are united.
        Each collection keeps its own label, notice and link template.
        ``labels`` replaces the labels. ``None`` keeps a part's own label.

        If a part is itself a merged index, its collections stay apart.
        ``info["source"]`` is the line the page shows.
        It names such a part once, by its own ``source``
        (or by its ``labels`` entry), not by each collection inside it.

        Collections name the same kind of tune differently
        (``double jig`` / ``jig``, ``slipjig`` / ``slip jig``).
        They also write the meter in their own way (``C|`` / ``4/4``).
        ``type_map`` and ``meter_map`` rename these labels in every part, before the parts are united.
        A label that is not in the map stays as it is.
        The empty type stays empty.
        The page's type filter does not find settings with an empty type.
        """
        if not parts:
            raise ValueError("nothing to merge")
        if labels is not None and len(labels) != len(parts):
            raise ValueError("one label per index")
        tune_top = setting_top = -1
        renamed = {"types": type_map or {}, "meters": meter_map or {}}
        sources: list[dict] = []
        groups: list[str] = (
            []
        )  # what the header of the page says for each part (a merge of many names itself once)
        arrays: dict[str, list[np.ndarray]] = {
            k: []
            for k in (
                "setting_id",
                "tune_id",
                "type_code",
                "meter_code",
                "interval",
                "duration",
                "bar",
                "credit",
                "place",
                "source",
                "name_tune",
                "name",
                "alias_tune",
                "alias",
            )
        }
        lengths: list[np.ndarray] = []
        types: list[str] = []
        meters: list[str] = []
        for k, part in enumerate(parts):
            tune_offset = tune_top + 1 if k else 0
            setting_offset = setting_top + 1 if k else 0
            base = len(sources)
            own = part.sources()
            groups.append(
                (labels[k] if labels and labels[k] else None)
                or (str(part.info.get("source") or "") if len(own) > 1 else "")
                or ", ".join(s["source"] for s in own if s["source"])
            )
            for j, s in enumerate(own):
                label = (
                    labels[k]
                    if labels and labels[k] is not None and len(own) == 1
                    else None
                ) or s["source"]
                sources.append(
                    {
                        **s,
                        "source": label,
                        "tune_id_offset": s["tune_id_offset"] + tune_offset,
                        "setting_id_offset": s["setting_id_offset"] + setting_offset,
                    }
                )
            for table, codes, name in (
                (types, "type_code", "types"),
                (meters, "meter_code", "meters"),
            ):
                position = {t: i for i, t in enumerate(table)}
                labels_of_part = [renamed[name].get(str(t), str(t)) for t in part.a[name]]
                for t in labels_of_part:
                    if t not in position:
                        position[t] = len(table)
                        table.append(t)
                arrays[codes].append(
                    np.array([position[t] for t in labels_of_part], dtype=np.int64)[
                        part.a[codes]
                    ]
                    if len(part.a[codes])
                    else np.empty(0, dtype=np.int64)
                )
            arrays["setting_id"].append(part.a["setting_id"] + setting_offset)
            arrays["tune_id"].append(part.a["tune_id"] + tune_offset)
            arrays["name_tune"].append(part.a["name_tune"] + tune_offset)
            arrays["name"].append(part.a["name"])
            arrays["alias_tune"].append(part.a["alias_tune"] + tune_offset)
            arrays["alias"].append(part.a["alias"])
            for name in ("interval", "duration", "bar", "credit", "place"):
                arrays[name].append(part.a[name])
            arrays["source"].append(part.a["source"].astype(np.int64) + base)
            lengths.append(np.diff(part.a["note_offset"]))
            if part.n_settings:
                tune_top = max(tune_top, int(arrays["tune_id"][-1].max()))
                setting_top = max(setting_top, int(arrays["setting_id"][-1].max()))
            if len(part.a["name_tune"]):
                tune_top = max(tune_top, int(arrays["name_tune"][-1].max()))

        def joined(name: str, empty) -> np.ndarray:
            return np.concatenate(arrays[name]) if arrays[name] else empty

        if len(sources) > np.iinfo(np.uint16).max:
            raise ValueError("too many collections")
        merged = {
            "setting_id": joined("setting_id", np.empty(0)),
            "tune_id": joined("tune_id", np.empty(0)),
            "type_code": joined("type_code", np.empty(0)),
            "meter_code": joined("meter_code", np.empty(0)),
            "note_offset": np.concatenate(
                [[0], np.cumsum(np.concatenate(lengths))]
            ).astype(np.int64),
            "interval": joined("interval", np.empty(0)),
            "duration": joined("duration", np.empty(0)),
            "bar": joined("bar", np.empty(0)),
            "types": np.array(types, dtype=str),
            "meters": np.array(meters, dtype=str),
            "name_tune": joined("name_tune", np.empty(0)),
            "name": joined("name", np.empty(0)),
            "credit": joined("credit", np.empty(0)),
            "place": joined("place", np.empty(0)),
            "alias_tune": joined("alias_tune", np.empty(0)),
            "alias": joined("alias", np.empty(0)),
            "source": joined("source", np.empty(0)),
        }
        notices = []
        for s in sources:
            if s["attribution"] and s["attribution"] not in notices:
                notices.append(s["attribution"])
        info = {
            "source": ", ".join(g for g in groups if g),
            "attribution": " ".join(notices),
            "link_template": "",  # a link depends on the collection: see ``sources``
            "sources": sources,
        }
        return cls(merged, info)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(
                f,
                format=np.array(FORMAT),
                format_version=np.array(FORMAT_VERSION),
                info=np.array(json.dumps(self.info, sort_keys=True)),
                **self.a,
            )

    @classmethod
    def load(cls, path: str) -> "QueryIndex":
        """The index in an ``.npz`` file (read into memory) or in a folder (mapped, see the top of this file)."""
        if os.path.isdir(path):
            arrays, info, seeds = _read_folder(path)
            return cls(arrays, info, {seeds.n: seeds})
        with np.load(path, allow_pickle=False) as z:
            if "format" not in z or str(z["format"]) != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file")
            if int(z["format_version"]) > FORMAT_VERSION:
                raise ValueError(f"{path} was written by a newer version of this tool")
            info = json.loads(str(z["info"])) if "info" in z else {}
            return cls(
                {
                    name: z[name]
                    for name in z.files
                    if name not in ("format", "format_version", "info")
                },
                info,
            )

    def equals(self, other: "QueryIndex") -> bool:
        return (
            self.a.keys() == other.a.keys()
            and all(np.array_equal(self.a[k], other.a[k]) for k in self.a)
            and self.info == other.info
        )

    def subset(self, rows) -> "QueryIndex":
        """
        The index of some settings only (``rows`` of this index, they stay in this index's order),
        with the names of the tunes that remain.
        For holding tunes out of an index to ask it about tunes it does not have.
        """
        rows = np.unique(np.asarray(rows, dtype=np.int64))
        if len(rows) and (rows[0] < 0 or rows[-1] >= self.n_settings):
            raise ValueError("rows outside the index")
        offset = self.a["note_offset"]
        lengths = (offset[1:] - offset[:-1])[rows]
        total = int(lengths.sum())
        starts = np.cumsum(lengths) - lengths
        notes = np.repeat(offset[rows] - starts, lengths) + np.arange(
            total, dtype=np.int64
        )
        arrays = {
            name: self.a[name][rows]
            for name in (
                "setting_id",
                "tune_id",
                "type_code",
                "meter_code",
                "credit",
                "place",
                "source",
            )
        }
        arrays.update(
            {name: self.a[name][notes] for name in ("interval", "duration", "bar")}
        )
        arrays["note_offset"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        arrays["types"], arrays["meters"] = self.a["types"], self.a["meters"]
        keep = np.isin(self.a["name_tune"], arrays["tune_id"])
        arrays["name_tune"], arrays["name"] = (
            self.a["name_tune"][keep],
            self.a["name"][keep],
        )
        keep = np.isin(self.a["alias_tune"], arrays["tune_id"])
        arrays["alias_tune"], arrays["alias"] = (
            self.a["alias_tune"][keep],
            self.a["alias"][keep],
        )
        return QueryIndex(arrays, self.info)

    def span(self, row: int) -> tuple[int, int]:
        return int(self.a["note_offset"][row]), int(self.a["note_offset"][row + 1])

    def intervals_of(self, row: int) -> np.ndarray:
        lo, hi = self.span(row)
        return self.a["interval"][lo:hi]

    def bars_of(self, row: int) -> np.ndarray:
        lo, hi = self.span(row)
        return self.a["bar"][lo:hi]

    def tune_max(self, per_setting: np.ndarray) -> np.ndarray:
        """
        The largest of a value per setting, for each tune (in the order of ``tune_ids``).
        """
        values = np.asarray(per_setting)
        return (
            np.maximum.reduceat(values[self._order], self._first)
            if len(self._order)
            else np.empty(0, dtype=values.dtype)
        )

    def rows_of_tune(self, tune_id: int) -> np.ndarray:
        return self._rows_of[self._tune_position[int(tune_id)]]

    def name_of(self, tune_id: int) -> str:
        return self._name_of.get(int(tune_id), "")

    def aliases_of(self, tune_id: int) -> list[str]:
        """
        The other names the tune is known by, in the order they were given (empty if there are none).
        """
        return list(self._aliases_of.get(int(tune_id), ()))

    def with_aliases(self, aliases: dict[int, list[str]]) -> "QueryIndex":
        """
        This index with ``aliases`` (tune id -> other names) added to the ones it has.
        An alias that is the tune's own name (ignoring case and spacing), one it has already
        and an empty one are left out, so adding twice changes nothing.
        Tunes the index does not have are skipped.
        """

        def key(text: str) -> str:
            return " ".join(text.lower().split())

        known = {int(t) for t in self.tune_ids}
        merged = {t: list(names) for t, names in self._aliases_of.items()}
        for tune in sorted(aliases):
            if int(tune) not in known:
                continue
            have = merged.setdefault(int(tune), [])
            seen = {key(self.name_of(tune)), *(key(a) for a in have)}
            for alias in aliases[tune]:
                alias = " ".join(str(alias).split())
                if alias and key(alias) not in seen:
                    seen.add(key(alias))
                    have.append(alias)
        tunes = [t for t in sorted(merged) for _ in merged[t]]
        arrays = dict(self.a)
        arrays["alias_tune"] = np.array(tunes, dtype=np.int64)
        arrays["alias"] = np.array(
            [a for t in sorted(merged) for a in merged[t]], dtype=str
        )
        return QueryIndex(arrays, self.info)

    def type_of(self, row: int) -> str:
        return str(self.a["types"][self.a["type_code"][row]])

    def meter_of(self, row: int) -> str:
        return str(self.a["meters"][self.a["meter_code"][row]])

    def type_rows(self, type_: str) -> np.ndarray:
        """B
        oolean mask of the settings of a tune type (all False if no setting has it).
        """
        codes = np.flatnonzero(self.a["types"] == type_)
        return np.isin(self.a["type_code"], codes)

    def types(self) -> list[str]:
        """
        The tune types that occur, most common first (empty names left out).
        """
        codes, counts = np.unique(self.a["type_code"], return_counts=True)
        order = np.argsort(-counts, kind="stable")
        return [str(self.a["types"][c]) for c in codes[order] if str(self.a["types"][c])]

    def seeds(self, n: int) -> Seeds:
        """
        The seed table for grams of ``n`` intervals (built once per gram length, then kept).
        """
        if n not in self._seeds:
            self._seeds[n] = self._build_seeds(n)
        return self._seeds[n]

    def _build_seeds(self, n: int) -> Seeds:
        offset = self.a["note_offset"]
        # windows over the notes of all settings back to back
        keys = gram_keys(self.a["interval"], n)
        if not len(keys):
            empty = np.empty(0, dtype=np.int32)
            return Seeds(n, np.empty(0, dtype=np.int64), empty, empty)
        start = np.arange(len(keys), dtype=np.int64)
        row = np.repeat(np.arange(self.n_settings, dtype=np.int32), np.diff(offset))[
            start
        ]
        # a window must not run into the next setting
        valid = start + n <= offset[row + 1]
        keys, row, start = keys[valid], row[valid], start[valid]
        order = np.argsort(keys, kind="stable")
        keys, row, start = keys[order], row[order], start[order]
        return Seeds(n, keys, row, (start - offset[row]).astype(np.int32))
