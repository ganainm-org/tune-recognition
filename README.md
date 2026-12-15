# tune-recognition

Finds a tune from a few notes. You give it a phrase, as note names, MIDI numbers or a line of ABC, and it returns the tunes of an index that contain that phrase, each with a score.

It contains of three parts:

- **Reading ABC.** Tunes become bars of intervals on a grid of eighth-note slots. Key signatures, accidentals, repeats and numbered endings, tuplets, chords and mid-tune `K:`/`L:`/`M:` changes are read. Malformed ABC is read as well as it can be, and fuzzing with random text found nothing that raises.
- **An index.** `build` makes a recognition index from ABC books, `merge` joins several collections into one (each keeps its label and its attribution), and `info` says what an index holds.
- **A matcher.** Seed votes weighted by the rarity of a phrase, a local alignment, and a score in bits. The phrase is reduced to the intervals between its notes, so the key and the octave it is played in do not matter, and the alignment allows a missing note, an extra one and a note a semitone off.

**It ships no tunes and no index.** You build the index from ABC you have the right to use, and the index carries the terms of those collections (see [Data](#data)).

## Install

From PyPI:

```
uv pip install tune-recognition
```

Or from the local directory:

```
uv pip install .
```

Python 3.13 or later.

## Try it

`examples/sample.abc` has three invented tunes.

```
uv run tune-abcbook examples/sample.abc --out build            # ABC -> build/tunes.csv
uv run tune-store convert build/tunes.csv build/bars.npz       # -> the bars
uv run tune-recognition build build/bars.npz build/tunes.csv index.npz --attribution "Invented sample tunes."
uv run tune-recognition info index.npz
```

Then ask the index. Three ways to write the same phrase:

```
uv run tune-recognition query index.npz D E F# G A G F# E                      # note names
uv run tune-recognition query index.npz 62 64 66 67 69 67 66 64               # MIDI note numbers
uv run tune-recognition query index.npz --abc 'g a b a g f e d' --key Gmajor   # ABC, in its key
```

Output:

```
 18.0  100%  100%  bars 1-2  1/1   4/4  Test Reel One  [mmmmmmmm]
```

The columns are the score in bits of evidence; the share of the phrase's intervals that match exactly; the share of the phrase inside the matched stretch; the bars of the match; how many of the tune's settings match about as well (`1/1`); the type and the meter; the name; and, in brackets, one character per note you gave: `m` exact, `n` a semitone off, `x` wrong, `g` an extra note, `.` outside the match, `=` a repeat of the previous pitch.

- **Names.** A name with no octave goes to the octave nearest to the note before it, so `D E F# G A` goes up. Write the octave (`G3 D4`) when you mean a leap the nearest note would turn around. `C4` is middle C, MIDI 60.
- **ABC.** Lengths, rests, bar lines and repeat marks do not matter, only the notes in the order they are written. `--key` is the key of the phrase; a `K:` line or an inline `[K:D]` changes it.
- **At least six notes.** A repeated pitch counts once; a phrase with fewer notes says so instead of guessing, because too many tunes contain it.


## From Python

`tune-recognition` is `python -m tunes.recognise`, `tune-abcbook` is `python -m tunes.abc.abcbook` and `tune-store` is
`python -m tunes.store`.

```python
from tunes.abc.abc import abc_pitches
from tunes.common.notes import pitches_from_names
from tunes.search.qindex import QueryIndex
from tunes.recognise import Recogniser, untimed_query

recogniser = Recogniser(QueryIndex.load("index.npz"))
notes = pitches_from_names("D E F# G A G F# E".split())  # or abc_pitches("g a b a g f e d", "Gmajor")
result = recogniser.recognise(untimed_query(notes), top=3)
if result.enough:
    for hit in result.hits:
        print(hit.name, hit.type, hit.meter, round(hit.score, 1), hit.bars)
```

`tunes.abc.parse_abc` gives the bars of a whole tune (`ParsedTune`), `tunes.synth` makes synthetic corpora with an independent oracle for tests, and `bench/recognition.py` measures the matcher on one.

## Data

The package contains no ABC from any collection and no index. Every index you build from a collection is a derived database of it, so the collection's own terms apply to the index.
`build` makes you say which: `--attribution TEXT` or `--notice NAME` (a notice for a collection known to `tunes.notices`) is part of the index and
every result carries it. Read the terms of a collection before you share an index built from it.

**An index on a small machine.** An index is an `.npz` or a **folder** of plain files (the format is at the top of `tunes/search/qindex.py`). The latter reduces memory consumption.

## Tests

```
uv run python -m unittest discover -s tests -t .
```

## Credits and license

License: Apache-2.0
