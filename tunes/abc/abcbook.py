"""Multi-tune ABC books -> the CSV the pipeline reads (``tunes.csv`` columns).

Written for the O'Neill's collections, but any ABC tune book with ``X:`` / ``T:`` / ``M:`` / ``K:`` headers works.

* A tune starts at an ``X:`` line, its header runs to the ``K:`` line, **only the lines after ``K:`` are passed on as
  music** (a wrapped header field such as ``F: http(s)://…\\n000 1.abc`` must not be read as notes).
The unit note length ``L:`` is put in front of the music because the converter honours it, **without an ``L:`` field the ABC standard's
  default is used** (1/16 if the meter is below 0.75, as in 2/4 and 3/8, else 1/8).
* ``K:`` is reduced to tonic + mode (``Em``, ``Ador``, ``D Mix`` -> ``Dmix``), tunes without a readable key are skipped.
* Ornament macros (``m:`` lines) are not expanded: the converter ignores ornaments anyway.
* Labels: ``title`` gives tunes with the same normalized title one ``tune_id`` (cross-collection, noisy by nature),
  ``number`` gives one ``tune_id`` per number *in the printed book* (taken from ``B:``, the ``X:`` numbers restart in
  every batch of the 1001), so only genuine double transcriptions of the same printed tune share an id (a clean ground
  truth).

    python -m tunes.abcbook corpora/oneills_1001 corpora/oneills_1850 --out data/oneills --label title
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter
from urllib.parse import quote
from dataclasses import dataclass, field

from tunes.common import parse_meter
from tunes.common import parse_key
from .cls import BookTune


def normalise_title(title: str) -> str:
    """Lower case, no punctuation, no leading article: ``"The Kerry Cobbler"`` -> ``"kerry cobbler"``."""
    t = re.sub(r"[^a-z0-9 ]", "", (title or "").lower())
    t = re.sub(r"^(the|a|an) ", "", t).strip()
    return re.sub(r"\s+", " ", t)


ONEILLS_SITE = "https://trillian.mit.edu/~jc/music/book/ONeills/"
_ONEILLS_DIRECTORIES = {
    "oneills_1001": "_1001",
    "oneills_1850": "_1850",
}  # the local directory of a collection -> its directory on the site


def place_of(collection: str, file: str) -> str:
    """Where a batch file is on the site it was copied from, below ``ONEILLS_SITE`` (``_1850/F/0101-0200_hn.abc``): the ``{place}`` of a
    link template. Empty for a collection or a file this does not know (every other book).
    """
    directory = _ONEILLS_DIRECTORIES.get(collection)
    if not directory or not file or "/" in file or file.startswith("."):
        return ""
    return f"{directory}/F/{quote(file)}"


_REF_RE = re.compile(r"(?:\bno\.?\s*|O'Neill's\s+)(\d+)", re.IGNORECASE)


def reference_number(source_ref: str | None, fallback: str = "") -> str:
    """The number of a tune in its printed book, from the ``B:`` field (``... (1907) no. 12`` / ``O'Neill's 732``).

    The ``X:`` numbers cannot be trusted for this: they restart in every batch file of some collections.
    """
    match = _REF_RE.search(source_ref or "")
    return match.group(1) if match else fallback


def default_unit(meter: str | None) -> str:
    """The unit note length ABC assumes when there is no ``L:``: 1/16 for meters below 0.75 (2/4, 3/8), else 1/8."""
    parsed = parse_meter(meter or "")
    return "1/16" if parsed and parsed[0] / parsed[1] < 0.75 else "1/8"


def _field(lines: list[str], name: str) -> str:
    for line in lines:
        if line.startswith(f"{name}:"):
            return line[len(name) + 1 :].strip()
    return ""


_FIELD_LETTERS = "ABCDFGHIKLMmNOPQRrSsTUVWwXZ"  # the information fields of ABC 2.1


def _is_header_line(line: str) -> bool:
    """
    An information field (``M:6/8``) or a stylesheet directive (``%%MIDI program 22``): what a file header consists of.
    """
    return line.startswith("%%") or (
        len(line) > 1 and line[1] == ":" and line[0] in _FIELD_LETTERS
    )


def split_tunes(text: str) -> list[str]:
    """
    The text of an ABC file cut into one string per tune (ABC 2.1 2.2).

    A tune starts at its ``X:`` line (3.1.1) and lasts until the next one.  The standard ends a tune at an empty line,
    but the collections this reads have empty lines inside tunes, and free text between them; the next ``X:`` is the
    sure mark.

    The information fields and ``%%`` directives of the file header (what stands before the first ``X:``) are put in
    front of every tune: they set the defaults of all of them (2.2.2).
    """
    header: list[str] = []
    tunes: list[list[str]] = []
    for line in text.split("\n"):
        if line.startswith("X:"):
            tunes.append([])
        if tunes:
            tunes[-1].append(line)
        elif _is_header_line(line):
            header.append(line)
    return ["\n".join(header + tune) for tune in tunes]


def parse_book(text: str, collection: str = "", file: str = "") -> list[BookTune]:
    """Split an ABC book into tunes (header fields + the music after ``K:``).

    The fields of the file header are inherited by every tune (:func:`split_tunes`), a field the tune has itself wins.
    """
    tunes: list[BookTune] = []
    for block in split_tunes(text):
        lines = block.splitlines()
        first = next(i for i, line in enumerate(lines) if line.startswith("X:"))
        inherited, lines = lines[:first], lines[first:]
        k_index = next((i for i, line in enumerate(lines) if line.startswith("K:")), None)
        header = lines[: k_index if k_index is not None else len(lines)]
        body_lines = lines[k_index + 1 :] if k_index is not None else []
        titles = [line[2:].strip() for line in header if line.startswith("T:")]
        unit = _field(header, "L") or _field(inherited, "L")
        tune = BookTune(
            collection=collection,
            file=file,
            number=_field(header, "X"),
            titles=[t for t in titles if t],
            meter=_field(header, "M") or _field(inherited, "M"),
            key=lines[k_index][2:].strip() if k_index is not None else "",
            rhythm=_field(header, "R") or _field(inherited, "R"),
            composer=_field(header, "C") or _field(inherited, "C"),
            transcriber=_field(header, "Z") or _field(inherited, "Z"),
            source_ref=_field(header, "B") or _field(inherited, "B"),
            unit=unit,
            body="\n".join(body_lines).strip("\n"),
        )
        if k_index is None:
            tune.errors.append("no K: field")
        elif parse_key(tune.key) is None:
            tune.errors.append(f"unreadable key {tune.key!r}")
        if not any(
            line.strip() and not re.match(r"^[A-Za-z]:", line) for line in body_lines
        ):
            tune.errors.append("no music")
        tunes.append(tune)
    return tunes


def read_text(path: str) -> str:
    """
    The text of an ABC file: UTF-8 if it is (with or without a byte order mark), else Latin-1 (the old collections are).
    """
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def load_collections(paths: list[str]) -> list[BookTune]:
    """
    The tunes of directories of ``.abc`` files (one collection each, named like the directory) or
    of single ``.abc`` files (a collection each, named like the file).
    A path that is none of them, or a directory without a ``.abc`` file, is a ``FileNotFoundError``.
    """
    tunes: list[BookTune] = []
    for path in paths:
        if os.path.isfile(path):
            files, collection = [path], os.path.splitext(os.path.basename(path))[0]
        elif os.path.isdir(path):
            files, collection = sorted(
                glob.glob(os.path.join(path, "*.abc"))
            ), os.path.basename(os.path.normpath(path))
        else:
            raise FileNotFoundError(f"{path}: not a file or a directory")
        if not files:
            raise FileNotFoundError(f"{path}: no .abc file in it")
        for file in files:
            tunes.extend(parse_book(read_text(file), collection, os.path.basename(file)))
    return tunes


TUNES_COLUMNS = [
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
]
SOURCE_COLUMNS = [
    "setting_id",
    "tune_id",
    "collection",
    "file",
    "number",
    "title",
    "normalised_title",
    "transcriber",
    "source_ref",
]  # number = X:, see reference_number


def build_rows(
    tunes: list[BookTune], label: str = "title"
) -> tuple[list[list], list[list], Counter]:
    """(tunes.csv rows, sources.csv rows, why tunes were skipped). ``label`` = ``title`` or ``number``."""
    if label not in ("title", "number"):
        raise ValueError("label must be 'title' or 'number'")
    ids: dict[str, int] = {}
    rows, sources, skipped = [], [], Counter()
    for tune in tunes:
        if tune.errors:
            skipped[
                tune.errors[0].split(" '")[0].split(" ")[0]
                + " "
                + " ".join(tune.errors[0].split(" ")[1:2])
            ] += 1
            continue
        number = reference_number(tune.source_ref, tune.number)
        key = (
            f"{tune.collection}#{number}"
            if label == "number"
            else normalise_title(tune.title) or f"{tune.collection}#{number}"
        )
        tune_id = ids.setdefault(key, len(ids) + 1)
        setting_id = len(rows) + 1
        abc = f"L:{tune.unit or default_unit(tune.meter)}\n" + tune.body
        rows.append(
            [
                tune_id,
                setting_id,
                tune.title,
                tune.rhythm.lower(),
                tune.meter,
                parse_key(tune.key),
                abc,
                "",
                tune.transcriber,
                tune.composer,
            ]
        )
        sources.append(
            [
                setting_id,
                tune_id,
                tune.collection,
                tune.file,
                tune.number,
                tune.title,
                normalise_title(tune.title),
                tune.transcriber,
                tune.source_ref,
            ]
        )
    return rows, sources, skipped


def write_csvs(out_dir: str, rows: list[list], sources: list[list]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, header, data in (
        ("tunes.csv", TUNES_COLUMNS, rows),
        ("sources.csv", SOURCE_COLUMNS, sources),
    ):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ABC tune books -> tunes.csv for the pipeline"
    )
    parser.add_argument(
        "directories",
        nargs="+",
        metavar="PATH",
        help="directories of .abc batch files (one collection each) or single .abc files",
    )
    parser.add_argument(
        "--out", required=True, help="output directory (tunes.csv, sources.csv)"
    )
    parser.add_argument(
        "--label",
        choices=("title", "number"),
        default="title",
        help="what makes two settings the same tune_id",
    )
    args = parser.parse_args(argv)
    try:
        tunes = load_collections(args.directories)
    except FileNotFoundError as error:
        raise SystemExit(f"abcbook: {error}") from None
    rows, sources, skipped = build_rows(tunes, args.label)
    write_csvs(args.out, rows, sources)
    per_tune = Counter(r[0] for r in rows)
    print(
        f"{len(tunes)} tunes read, {len(rows)} written ({len(per_tune)} tune ids, {sum(1 for v in per_tune.values() if v > 1)} with >= 2 settings) -> {args.out}"
    )
    for reason, count in skipped.most_common():
        print(f"  skipped {count}: {reason}", file=sys.stderr)
    return 0


__all__ = ["parse_book", "parse_key", "parse_meter", "place_of", "split_tunes"]


if __name__ == "__main__":
    raise SystemExit(main())
