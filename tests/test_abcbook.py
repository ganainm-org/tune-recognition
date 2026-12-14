import contextlib
import io
import os
import tempfile
import unittest

from tunes.abc import parse_abc, abcbook

SAMPLE = """X: 1
T: The Something Some
R: Jig
Z: Transcribed by Some Person
F: http://example.invalid/abc/tunes/book-000
1.abc
M: 6/8
L: 1/8
K: D Mix
A|dfa gec|dfa g2 e|
W: some words

X: 2
T: Something some
M: C|
K: Em
EBBA B2 EB|B2 AB dBAG|

X: 3
T: No Key
M: 6/8
ABc def|
"""


class BookTests(unittest.TestCase):
    def setUp(self):
        self.tunes = abcbook.parse_book(SAMPLE, "book", "00.abc")

    def test_only_the_music_after_k_is_the_body(self):
        first = self.tunes[0]
        self.assertNotIn(
            "1.abc", first.body
        )  # a wrapped header field must not become notes
        self.assertTrue(first.body.startswith("A|dfa"))
        self.assertEqual(
            (first.title, first.meter, first.unit, first.transcriber, first.rhythm),
            ("The Something Some", "6/8", "1/8", "Transcribed by Some Person", "Jig"),
        )

    def test_split_tunes_puts_the_file_header_fields_in_front_of_every_tune(self):
        text = "%abc-2.1\nM:6/8\nL:1/8\n%%MIDI program 22\nsome words\n\nX:1\nT:A\nK:G\nabc|\n\nX:2\nT:B\nK:D\ndef|\n"
        first, second = abcbook.split_tunes(text)
        self.assertEqual(
            first.split("\n")[:5], ["M:6/8", "L:1/8", "%%MIDI program 22", "X:1", "T:A"]
        )
        self.assertTrue(second.startswith("M:6/8\nL:1/8\n%%MIDI program 22\nX:2\nT:B"))
        self.assertNotIn("some words", first)
        self.assertNotIn("X:2", first)
        self.assertEqual(abcbook.split_tunes("no tune here\nT:x"), [])

    def test_a_tune_lasts_until_the_next_x_line_even_across_empty_lines(self):
        text = "X:1\nT:A\nK:G\nabc|\n\ncd|\n\nsome words\nX:2\nT:B\nK:D\ndef|\n"
        first, second = abcbook.split_tunes(text)
        self.assertIn("cd|", first)
        self.assertIn("some words", first)
        self.assertTrue(second.startswith("X:2"))
        crlf = "X:1\r\nK:G\r\nabc|\r\n"
        self.assertEqual(abcbook.split_tunes(crlf), [crlf])

    def test_only_fields_and_directives_before_the_first_x_line_are_a_file_header(self):
        text = (
            "%abc-2.1\nM:4/4\nfree text\n%%MIDI program 22\nT:a title\nX:1\nK:G\nabc|\n"
        )
        self.assertEqual(
            abcbook.split_tunes(text),
            ["M:4/4\n%%MIDI program 22\nT:a title\nX:1\nK:G\nabc|\n"],
        )

    def test_the_fields_of_the_file_header_apply_to_every_tune_but_the_tunes_own_win(
        self,
    ):
        text = "%abc-2.1\nC: Anon\nZ: File transcriber\nR: reel\n\nX:1\nT:One\nM:4/4\nZ: Own transcriber\nK:G\nABc d|\n\nX:2\nT:Two\nM:6/8\nR: jig\nK:D\nABc def|\n"
        one, two = abcbook.parse_book(text, "c", "f.abc")
        self.assertEqual(
            (one.composer, one.transcriber, one.rhythm),
            ("Anon", "Own transcriber", "reel"),
        )
        self.assertEqual(
            (two.composer, two.transcriber, two.rhythm),
            ("Anon", "File transcriber", "jig"),
        )
        self.assertEqual(
            (one.body, two.body), ("ABc d|", "ABc def|")
        )  # the header is not music

    def test_keys(self):
        for raw, want in {
            "Em": "Em",
            "D Mix": "Dmix",
            "Ador": "Ador",
            "Bb": "Bb",
            "F#m": "F#m",
            "G exp ^f": "G",
            "": None,
            "HP": None,
            None: None,
        }.items():
            self.assertEqual(abcbook.parse_key(raw), want, raw)

    def test_the_printed_number_comes_from_the_b_field(self):
        self.assertEqual(
            abcbook.reference_number(
                'Francis O\'Neill: "The Dance Music of Ireland" (1907) no. 12'
            ),
            "12",
        )
        self.assertEqual(abcbook.reference_number("O'Neill's 732"), "732")
        self.assertEqual(
            abcbook.reference_number("", "7"), "7"
        )  # no B: field: the X: number is the fallback
        self.assertEqual(abcbook.reference_number("something else", "7"), "7")

    def test_x_numbers_that_restart_do_not_merge_different_tunes(self):
        text = (
            'X: 1\nT: First\nB: Book "Dance" (1907) no. 1\nM: 6/8\nK: D\nABc def|\n\n'
            'X: 1\nT: Other\nB: Book "Dance" (1907) no. 101\nM: 6/8\nK: D\nGGG ABc|\n'  # X: restarted in the next batch file
        )
        rows, _, _ = abcbook.build_rows(
            abcbook.parse_book(text, "book", "01.abc"), "number"
        )
        self.assertNotEqual(rows[0][0], rows[1][0])

    def test_the_default_note_length_follows_the_meter(self):
        for meter, want in {
            "2/4": "1/16",
            "3/8": "1/16",
            "3/4": "1/8",
            "6/8": "1/8",
            "9/8": "1/8",
            "C": "1/8",
            "C|": "1/8",
            "4/4": "1/8",
            "": "1/8",
            None: "1/8",
        }.items():
            self.assertEqual(abcbook.default_unit(meter), want, meter)

    def test_a_missing_l_field_gets_the_standard_default_and_an_explicit_one_is_kept(
        self,
    ):
        text = "X: 1\nT: A\nM: 2/4\nK: G\nB>c d>d|\n\nX: 2\nT: B\nM: 2/4\nL: 1/8\nK: G\nBc dd|\n"
        rows, _, _ = abcbook.build_rows(abcbook.parse_book(text, "b", "f.abc"))
        self.assertTrue(rows[0][6].startswith("L:1/16\n"))
        self.assertTrue(rows[1][6].startswith("L:1/8\n"))
        # the same notes written with and without L: read to the same bars once the default is applied
        self.assertEqual(
            parse_abc(rows[0][6], "G", "2/4").bars,
            parse_abc("L:1/16\nB>c d>d|", "G", "2/4").bars,
        )

    def test_titles(self):
        self.assertEqual(
            abcbook.normalise_title("The Something Some"),
            abcbook.normalise_title("Something  some!"),
        )

    def test_tunes_without_a_key_are_skipped(self):
        rows, sources, skipped = abcbook.build_rows(self.tunes)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sum(skipped.values()), 1)

    def test_labels(self):
        by_title, _, _ = abcbook.build_rows(self.tunes, "title")
        self.assertEqual(
            by_title[0][0], by_title[1][0]
        )  # same normalised title -> one tune_id
        by_number, _, _ = abcbook.build_rows(self.tunes, "number")
        self.assertNotEqual(by_number[0][0], by_number[1][0])
        with self.assertRaises(ValueError):
            abcbook.build_rows(self.tunes, "nonsense")

    def test_rows_feed_the_converter(self):
        rows, sources, _ = abcbook.build_rows(self.tunes)
        tune_id, setting_id, name, kind, meter, mode, abc, *_ = rows[0]
        self.assertEqual((meter, mode, kind), ("6/8", "Dmix", "jig"))
        self.assertTrue(abc.startswith("L:1/8\n"))
        self.assertTrue(parse_abc(abc, mode, meter).bars)
        self.assertEqual(sources[0][2:5], ["book", "00.abc", "1"])


TWO_TUNES = "X:1\nT:Sé Test One\nM:4/4\nL:1/8\nK:D\n|:DEFG ABcd|edcB A2 AF:|\n\nX:2\nT:Test Two\nM:6/8\nL:1/8\nK:G\n|:GAB dBG|AGE G3:|\n"


class FilesAndEncodingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, text, encoding="utf-8"):
        path = os.path.join(self.tmp.name, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(text.encode(encoding))
        return path

    def test_a_file_is_a_collection_named_like_the_file(self):
        path = self.write("book.abc", TWO_TUNES)
        tunes = abcbook.load_collections([path])
        self.assertEqual([t.collection for t in tunes], ["book", "book"])
        self.assertEqual(len(tunes), 2)

    def test_a_directory_is_a_collection_named_like_the_directory(self):
        self.write("batch/a.abc", TWO_TUNES)
        self.write("batch/b.abc", TWO_TUNES)
        tunes = abcbook.load_collections([os.path.join(self.tmp.name, "batch")])
        self.assertEqual({t.collection for t in tunes}, {"batch"})
        self.assertEqual(len(tunes), 4)

    def test_utf8_is_read_as_utf8_and_latin1_as_latin1(self):
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            with self.subTest(encoding):
                path = self.write(f"{encoding}.abc", TWO_TUNES, encoding)
                self.assertEqual(abcbook.load_collections([path])[0].title, "Sé Test One")

    def test_nothing_to_read_is_said_not_silently_zero_tunes(self):
        empty = os.path.join(self.tmp.name, "empty")
        os.makedirs(empty)
        for path in (empty, os.path.join(self.tmp.name, "missing.abc")):
            with self.subTest(path):
                with self.assertRaises(FileNotFoundError):
                    abcbook.load_collections([path])
                with self.assertRaises(SystemExit) as caught:
                    abcbook.main([path, "--out", os.path.join(self.tmp.name, "out")])
                self.assertIn("abcbook:", str(caught.exception))

    def test_the_command_writes_the_csvs_for_a_file(self):
        path = self.write("book.abc", TWO_TUNES)
        out = os.path.join(self.tmp.name, "out")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(abcbook.main([path, "--out", out]), 0)
        self.assertIn("2 tunes read", printed.getvalue())
        self.assertTrue(os.path.exists(os.path.join(out, "tunes.csv")))


if __name__ == "__main__":
    unittest.main()
