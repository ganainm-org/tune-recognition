import contextlib
import csv
import io
import os
import tempfile
import unittest

from tunes.sim import realbase
from tunes.sim import synth
from tunes.abc import parse_abc, read_written

# Two hand-written tunes in 4/4 (eight slots a bar): a jig-free reel with two repeated parts of four bars, and a tune
# whose parts have first and second endings, the third is written out without repeat signs (not usable).
REEL = "L:1/8\n|:D2F2A2d2|f2e2d2A2|B2d2F2A2|E4D4:|\n|:A2d2f2a2|g2f2e2d2|c2e2A2c2|d4d4:|\n"
ENDINGS = "L:1/8\n|:D2F2A2d2|f2e2d2A2|B2d2F2A2|E4D4|1 F2A2d2f2:|2 e4d4|]\n"  # one bar for each ending
WRITTEN_OUT = "L:1/8\nD2F2A2d2|f2e2d2A2|B2d2F2A2|E4D4|D2F2A2d2|f2e2d2A2|B2d2F2A2|E4D4|\n"


def csv_of(tmp, rows):
    path = os.path.join(tmp, "tunes.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tune_id", "setting_id", "name", "type", "meter", "mode", "abc"])
        for row in rows:
            w.writerow(row)
    return path


class PitchTests(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(realbase.key_of("G").name, "Gmajor")
        self.assertEqual(realbase.key_of("Em").name, "Eminor")
        self.assertEqual(realbase.key_of("Ador").name, "Adorian")
        self.assertEqual(realbase.key_of("Dmix").name, "Dmixolydian")
        self.assertEqual(realbase.key_of("Bb").name, "Bbmajor")
        self.assertEqual(realbase.key_of("F#m").name, "F#minor")
        for unsupported in ("Glyd", "Bphr", "", "H"):
            self.assertIsNone(realbase.key_of(unsupported), unsupported)
        self.assertIsNone(realbase.key_of("C#", max_accidentals=5))  # seven sharps

    def test_kinds(self):
        self.assertEqual(
            [
                realbase.kind_of(m)
                for m in ("6/8", "9/8", "2/4", "3/4", "4/4", "C|", "C", "12/8", "3/8")
            ],
            ["jig", "slip jig", "polka", "waltz", "reel", "reel", "reel", None, None],
        )
        self.assertEqual(realbase.kind_of("C|", "Hornpipe"), "hornpipe")
        self.assertEqual(
            realbase.kind_of("6/8", "hornpipe"), "jig"
        )  # the type only decides between 8-slot kinds

    def test_degrees_in_g_major(self):
        key = realbase.key_of("G")  # tonic G = 7 semitones above middle C
        self.assertEqual(realbase.degree_of(key, 7), (0, 0))  # G
        self.assertEqual(realbase.degree_of(key, 9), (1, 0))  # A
        self.assertEqual(
            realbase.degree_of(key, 12), (3, 0)
        )  # c: the fourth degree, an octave and a bit up
        self.assertEqual(
            realbase.degree_of(key, 6), (-1, 0)
        )  # F# below the tonic: the leading tone
        self.assertEqual(
            realbase.degree_of(key, 8), (0, 1)
        )  # G#: sharpened tonic, not a flat second
        self.assertEqual(realbase.degree_of(key, 19), (7, 0))  # g: the tonic an octave up

    def test_every_pitch_is_reproduced_exactly_in_every_mode(self):
        for name in ("G", "Em", "Ador", "Dmix", "Bb", "F#m", "Eb"):
            key = realbase.key_of(name)
            for pitch in range(-10, 40):
                degree, chromatic = realbase.degree_of(key, pitch)
                self.assertIn(chromatic, (-1, 0, 1), (name, pitch))
                self.assertEqual(
                    synth.degree_pitch(key, degree, chromatic), pitch, (name, pitch)
                )

    def test_minor_seventh_between_two_scale_tones_is_raised(self):
        key = realbase.key_of(
            "Am"
        )  # tonic A = 9, G# = 8 is the leading tone, not a lowered A
        self.assertEqual(realbase.degree_of(key, 8), (-1, 1))


class EventTests(unittest.TestCase):
    def test_events_of_a_bar(self):
        key = realbase.key_of("D")
        # slots 0, 2, 4, 6: D F# A d with durations of two slots, pitches above middle C: D = 2, F# = 6, A = 9, d = 14
        events = realbase.bar_events(8, {0: 2, 2: 6, 4: 9, 6: 14}, key)
        self.assertEqual(events, ((0, 0, 2), (2, 0, 2), (4, 0, 2), (7, 0, 2)))
        self.assertEqual(realbase.bar_events(4, {}, key), ((None, 0, 4),))
        self.assertEqual(
            realbase.bar_events(4, {2: 2}, key), ((None, 0, 2), (0, 0, 2))
        )  # a leading gap is a rest

    def test_parts(self):
        simple = list(range(4)) * 2
        self.assertEqual(realbase.derive_parts(simple), [(0, 4, False)])
        volta = list(range(5)) + list(range(4)) + [5]  # n = 6: 0..4, 0..3, 5
        self.assertEqual(realbase.derive_parts(volta), [(0, 6, True)])
        two = list(range(4)) * 2 + [4, 5, 6, 7] * 2
        self.assertEqual(realbase.derive_parts(two), [(0, 4, False), (4, 4, False)])
        self.assertIsNone(
            realbase.derive_parts(list(range(8))),
            "written out in full: no repeat structure to recover",
        )
        self.assertIsNone(
            realbase.derive_parts([0] + [1, 2, 3, 4] * 2),
            "a pickup bar before the repeat sign",
        )
        self.assertIsNone(realbase.derive_parts([]))
        self.assertIsNone(
            realbase.derive_parts(list(range(4)) * 2 + [4, 5]), "a tail that is no part"
        )

    def test_the_play_order_of_the_hand_written_tunes(self):
        self.assertEqual(read_written(REEL, "D")[1], [0, 1, 2, 3] * 2 + [4, 5, 6, 7] * 2)
        self.assertEqual(
            realbase.derive_parts(read_written(REEL, "D")[1]),
            [(0, 4, False), (4, 4, False)],
        )
        self.assertEqual(
            realbase.derive_parts(read_written(ENDINGS, "D")[1]), [(0, 6, True)]
        )


class TuneTests(unittest.TestCase):
    def test_a_tune_keeps_its_bars_and_equal_bars_share_an_origin(self):
        tune, why = realbase.tune_from_abc(REEL, "D", "4/4", label="r7")
        self.assertEqual(why, "ok")
        self.assertEqual(
            (
                tune.kind,
                tune.key.name,
                len(tune.parts),
                [len(p) for p in tune.parts],
                tune.voltas,
            ),
            ("reel", "Dmajor", 2, [4, 4], (False, False)),
        )
        self.assertEqual(
            tune.parts[0][0].events, ((0, 0, 2), (2, 0, 2), (4, 0, 2), (7, 0, 2))
        )
        origins = [b.origin for part in tune.parts for b in part]
        self.assertEqual(len(set(origins)), 8)
        self.assertTrue(all(o.startswith("r7.") for o in origins))
        twin, _ = realbase.tune_from_abc(
            "L:1/8\n|:D2F2A2d2|D2F2A2d2|B2d2F2A2|E4D4:|\n|:A2d2f2a2|g2f2e2d2|c2e2A2c2|d4d4:|\n",
            "D",
            "4/4",
            label="r1",
        )
        self.assertEqual(
            twin.parts[0][0].origin, twin.parts[0][1].origin
        )  # the same bar twice

    def test_reasons_for_skipping(self):
        self.assertEqual(
            realbase.tune_from_abc(WRITTEN_OUT, "D", "4/4")[1],
            "repeat structure not supported",
        )
        self.assertEqual(
            realbase.tune_from_abc(REEL, "Dlyd", "4/4")[1], "mode or key not supported"
        )
        self.assertEqual(
            realbase.tune_from_abc(REEL, "D", "12/8")[1], "meter not supported"
        )
        self.assertEqual(
            realbase.tune_from_abc("L:1/8\n|:z8|z8|z8|z8:|\n", "D", "4/4")[1],
            "no notes",
        )
        chromatic = (
            "L:1/8\n|:D^D=E^F^G^A^c^d|D^D=E^F^G^A^c^d|D^D=E^F^G^A^c^d|D^D=E^F^G^A^c^d:|\n"
        )
        self.assertEqual(
            realbase.tune_from_abc(chromatic, "C", "4/4")[1],
            "too chromatic for its key",
        )

    def test_loading_takes_one_usable_setting_per_tune(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = csv_of(
                tmp,
                [
                    (1, 11, "A", "reel", "4/4", "D", WRITTEN_OUT),  # not usable
                    (
                        1,
                        12,
                        "A",
                        "reel",
                        "4/4",
                        "D",
                        REEL,
                    ),  # the first usable one of tune 1
                    (
                        1,
                        13,
                        "A",
                        "reel",
                        "4/4",
                        "D",
                        ENDINGS,
                    ),  # a second setting of tune 1: left out
                    (2, 21, "B", "hornpipe", "C|", "D", ENDINGS),
                ],
            )
            tunes, outcome = realbase.load_base_tunes(path)
        self.assertEqual([t.kind for t in tunes], ["reel", "hornpipe"])
        self.assertEqual(outcome["ok"], 2)
        self.assertEqual(outcome["repeat structure not supported"], 1)
        self.assertEqual(outcome["another setting of a tune already taken"], 1)


class CorpusTests(unittest.TestCase):
    """A corpus made from real melodies: the converter must still reproduce the oracle, and nothing is shared with the base."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rows = []
        for i in range(
            8
        ):  # eight different tunes: the reel with one bar of the second part changed each time
            part_b = f"|:A2d2f2a2|g2f2e2d2|c2e2A2c2|{'d4d4' if i % 2 else 'd2f2a4'}:|"
            abc = f"L:1/8\n|:D2F2A2d2|f2e2d2A2|B2d2F2{'A2' if i < 4 else 'B2'}|{'E4D4' if i % 3 else 'E2F2D4'}:|\n{part_b}\n"
            rows.append((i, 100 + i, f"T{i}", "reel", "4/4", "D" if i % 2 else "G", abc))
        cls.path = csv_of(cls.tmp.name, rows)
        cls.base, _ = realbase.load_base_tunes(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def corpus(self, **kwargs):
        defaults = dict(
            families=6,
            max_settings=5,
            seed=2,
            mislabel_rate=0.3,
            shared_rate=0.3,
            noise=0.7,
        )
        return synth.generate_corpus(synth.GenConfig(**{**defaults, **kwargs}), self.base)

    def test_the_converter_reproduces_the_oracle_on_real_based_settings(self):
        for seed in range(6):
            for s in self.corpus(seed=seed).settings:
                got = parse_abc(s.abc, s.mode, s.meter)
                self.assertEqual(
                    (got.bars, got.source),
                    (s.played, s.source),
                    f"seed {seed} setting {s.setting_id} {s.ops}\n{s.abc}",
                )

    def test_the_first_setting_of_a_tune_is_the_unmodified_base_melody(self):
        corpus = self.corpus(mislabel_rate=0)
        first = {}
        for s in corpus.settings:
            first.setdefault(s.family, s)
        for s in first.values():
            self.assertEqual(s.ops, [])
            # the bars of a base tune that were played twice are played twice: eight bars written, sixteen played
            self.assertEqual(len(s.played), 16)

    def test_the_base_is_not_modified_by_planting(self):
        before = [[list(p) for p in t.parts] for t in self.base]
        self.corpus(shared_rate=1.0)
        self.assertEqual([[list(p) for p in t.parts] for t in self.base], before)

    def test_it_is_deterministic_and_asks_for_no_more_tunes_than_there_are(self):
        a, b = self.corpus(seed=5), self.corpus(seed=5)
        self.assertEqual([s.abc for s in a.settings], [s.abc for s in b.settings])
        with self.assertRaises(ValueError):
            self.corpus(families=len(self.base) + 1)

    def test_label_noise_still_has_truth(self):
        corpus = self.corpus(mislabel_rate=0.8, families=8)
        bad = [s for s in corpus.settings if s.mislabelled]
        self.assertTrue(bad)
        for s in bad:
            self.assertNotEqual(s.true_family, s.family)

    def test_the_cli_reads_a_base_file(self):
        with (
            tempfile.TemporaryDirectory() as out,
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            self.assertEqual(
                synth.main(
                    [
                        "--out",
                        out,
                        "--base",
                        self.path,
                        "--families",
                        "5",
                        "--max-settings",
                        "3",
                    ]
                ),
                0,
            )
            self.assertTrue(os.path.exists(os.path.join(out, "oracle.npz")))
        self.assertIn("8 usable tunes", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
