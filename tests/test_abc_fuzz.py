"""
Random ABC text - whatever is thrown at the reader, it reads something, and what it reads is a well-formed tune.

The ABC of real collections is full of typos (a lost ``]``, a colon in the wrong place, ``A0``, ``L:a/8``),
and a reader that raises on one setting stops the build of a whole index.
"""

import random
import unittest

from tunes.abc import parse_abc, read_written

NOTES = [
    "C",
    "D",
    "E",
    "F",
    "G",
    "A",
    "B",
    "c",
    "d",
    "e",
    "f",
    "g",
    "a",
    "b",
    "C,",
    "c'",
    "^F",
    "_B",
    "=c",
    "^^G",
    "__e",
    "^c'",
    "_E,",
]
LENGTHS = ["", "", "", "2", "/", "//", "3/2", "/2", "3", "4", "/4", "1/3", "0"]
BAR_MARKS = [
    "|",
    "||",
    "|]",
    "[|",
    "|:",
    ":|",
    "::",
    "|::",
    "::|",
    ":|:",
    "|1",
    "|2",
    "[1",
    "[2",
    "[3",
    ":|2",
    ":|[2",
    "|[1",
    "[1,3",
    "[2,4",
    "|1-3",
    "[1-3",
    ":|3",
    ":",
    "[|]",
    "|:|",
]
TUPLETS = [
    "(3",
    "(2",
    "(4",
    "(5",
    "(6",
    "(7",
    "(3:2:2",
    "(5:3:2",
    "(3::",
    "(9",
    "(3:2",
    "(2:3:2",
]
FIELDS = [
    "[K:D]",
    "[K:Gm]",
    "[K:^f]",
    "[K:none]",
    "[K:Edor]",
    "[K:Bb exp _b _e]",
    "[L:1/16]",
    "[L:1/4]",
    "[M:6/8]",
    "[M:9/8]",
    "[M:C]",
    "[M:(2+3)/8]",
    "[P:A]",
    "[r:foo]",
    "[K:Gm7]",
    "[L:a/8]",
    "[K:G#major]",
    "[M:x]",
]
LINES = [
    "K:D",
    "K:Gm",
    "K:Edor",
    "K:Amix",
    "K:F#m",
    "K:none",
    "K:HP",
    "K:D ^c",
    "K:C exp ^f _b",
    "K:^f",
    "K:Gmaj clef=bass",
    "K:",
    "K:Eb loc",
    "L:1/16",
    "L:1/4",
    "L:a/8",
    "L:1",
    "L:0/0",
    "M:6/8",
    "M:C|",
    "M:none",
    "M:2+3/8",
    "M:0/0",
    "M:(2+3+)/8",
    "w:la la",
    "T:x",
    "T:|c",
    "P:A",
    "V:1",
    "+:more",
    "N:note",
    "Q:1/4=120",
    "%%score",
]
ODD = [
    "]",
    "[",
    ",",
    "'",
    "{",
    "}",
    "{g}",
    "{[ce]}",
    "(3{a}bc",
    "\x00",
    "é",
    "\t",
    "\r\n",
    "[]",
    "[[",
    "]]",
    "|]|",
    "[|]|[",
    "::::",
    ":|:|:",
    "(3(3(3",
    "Z0",
    "A0",
    "A/0",
    "[A]/0",
    "(3:0:0",
    "(0",
    "~",
    ".",
    "H",
    "&",
    "$",
    "+trill+",
    '"G"',
    '"Am7"',
    "!trill!",
    " % comment",
    "<",
    ">",
]

MODES = [
    "Gmajor",
    "Dmajor",
    "Eminor",
    "Edorian",
    "Amixolydian",
    "Clocrian",
    "F#minor",
    "Bbmajor",
]
METERS = [
    "4/4",
    "6/8",
    "3/4",
    "9/8",
    "C|",
    None,
    "2/4",
    "12/8",
    "5/8",
    "5/0",
    "x",
    "",
    "0/4",
]


def fragment(rng: random.Random) -> str:
    pick = rng.random()
    if pick < 0.45:
        return (
            rng.choice(NOTES) + rng.choice(LENGTHS) + rng.choice(["", "", "", "-", " - "])
        )
    if pick < 0.55:
        return rng.choice(["z", "x", "Z", "X", "Z2", "Z/"]) + rng.choice(LENGTHS)
    if pick < 0.67:
        return rng.choice(BAR_MARKS)
    if pick < 0.71:
        return rng.choice(TUPLETS)
    if pick < 0.79:
        return rng.choice([" ", " ", " ", "\n", "\n", " \\\n"])
    if pick < 0.82:
        return rng.choice(FIELDS)
    if pick < 0.85:
        return "\n" + rng.choice(LINES) + "\n"
    if pick < 0.88:
        return (
            "["
            + "".join(rng.choice(NOTES) for _ in range(rng.randint(1, 3)))
            + "]"
            + rng.choice(["", "", "2", "/"])
        )
    return rng.choice(ODD)


def random_text(rng: random.Random) -> str:
    if rng.random() < 0.1:  # characters with no structure at all
        return "".join(
            rng.choice("ABCDEFGabcdefg^_=,'/0123456789|:[](){}-<>!\"%\\ \n+zZxX~.")
            for _ in range(rng.randint(1, 80))
        )
    return "".join(fragment(rng) for _ in range(rng.randint(1, 40)))


REPEAT_BAR_LINES = [
    "|", "|", "|", "||", "|]", "[|", "|:", "|:", ":|", ":|", "::", ":||:", "|::", "::|",
    "|1", "|2", "|3", ":|2", ":|1", "[1", "[2", "[3", "[1,3", "[2,4", "[1-3", ":|[2",
    "|[1", "|[2", ":|]", "||:", ":|:", "|1,2",
]  # fmt: skip
REPEAT_BARS = ["A", "B", "c d", "e f g", "A B c", "z"]


def random_repeats(rng: random.Random) -> str:
    parts = [rng.choice(REPEAT_BAR_LINES)] if rng.random() < 0.5 else []
    for _ in range(rng.randint(1, 9)):
        parts.append(rng.choice(REPEAT_BARS))
        if rng.random() < 0.12:
            parts.append("\n")
        parts.append(rng.choice(REPEAT_BAR_LINES))
    return " ".join(parts)


class RandomRepeatTests(unittest.TestCase):
    """
    Bar lines, colons and ending marks in any order: the repeats are worked out, and no written bar is lost.
    """

    N = 3000

    def test_every_written_bar_is_played_at_least_once_and_at_most_eight_times(self):
        rng = random.Random(20261211)
        for _ in range(self.N):
            text = random_repeats(rng)
            with self.subTest(text=text):
                written = parse_abc(text, "Gmajor", "4/4", expand_repeats=False)
                self.assertEqual(written.source, list(range(len(written.source))))
                played = parse_abc(text, "Gmajor", "4/4").source
                self.assertEqual(set(played), set(written.source))
                for index in set(played):
                    self.assertLessEqual(played.count(index), 8)


class RandomTextTests(unittest.TestCase):
    N = 3000

    def test_whatever_it_is_given_the_reader_reads_a_tune_and_raises_nothing(self):
        rng = random.Random(20261209)
        for _ in range(self.N):
            text, mode, meter = random_text(rng), rng.choice(MODES), rng.choice(METERS)
            with self.subTest(text=text[:80], mode=mode, meter=meter):
                tune = parse_abc(text, mode, meter)
                self.assertEqual(len(tune.bars), len(tune.source))
                written, order = read_written(text, mode, meter)
                self.assertEqual(len(order), len(tune.bars))
                for index in order:
                    self.assertTrue(0 <= index < len(written))
                parse_abc(
                    text, mode, meter, expand_repeats=False
                )  # the bars as they are written

    def test_a_written_bar_has_a_length_and_its_onsets_are_inside_it(self):
        rng = random.Random(7)
        for _ in range(self.N):
            text, mode, meter = random_text(rng), rng.choice(MODES), rng.choice(METERS)
            written, _ = read_written(text, mode, meter)
            for bar in written:
                with self.subTest(text=text[:80]):
                    self.assertGreater(bar.slots, 0)
                    self.assertTrue(all(0 <= slot < bar.slots for slot in bar.onsets))


if __name__ == "__main__":
    unittest.main()
