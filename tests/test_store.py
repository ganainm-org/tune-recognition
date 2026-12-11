import ast
import contextlib
import csv
import io
import os
import tempfile
import unittest

import numpy as np

from tunes import store
from tunes.abc import IntervalBar, ParsedTune, parse_abc

ROWS = [
    # tune_id, setting_id, type, meter, mode, abc
    ("1", "10", "reel", "4/4", "Gmajor", "A B c d e f g a|A B c d e f g a|"),
    ("1", "11", "reel", "4/4", "Gmajor", "A B c d e f g a|G2 A2|"),
    ("2", "20", "jig", "6/8", "Dmajor", "d e f g a b|"),
]


def write_tunes_csv(
    path, rows=ROWS, header=("tune_id", "setting_id", "type", "meter", "mode", "abc")
):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def convert(rows=ROWS):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tunes.csv")
        write_tunes_csv(path, rows)
        with contextlib.redirect_stderr(io.StringIO()):
            return store.convert_csv(path)


class ConvertTests(unittest.TestCase):
    def test_contents_match_the_parser(self):
        bars, errors = convert()
        self.assertFalse(errors)
        self.assertEqual((bars.n_settings, bars.n_bars), (3, 5))
        for row, (_, _, _, meter, mode, abc) in enumerate(ROWS):
            expected = parse_abc(abc, mode, meter)
            self.assertEqual(bars.bars_of(row), expected.bars)
            self.assertEqual(bars.sources_of(row), expected.source)
        self.assertEqual(bars.bars_of(0)[1], IntervalBar(-12, 0, (2, 1, 2, 2, 2, 1, 2)))

    def test_setting_attributes_and_lookup(self):
        bars, _ = convert()
        row = bars.setting_row(20)
        self.assertEqual(
            (bars.meter_of(row), bars.type_of(row), bars.mode_of(row)),
            ("6/8", "jig", "Dmajor"),
        )
        self.assertEqual(int(bars.tune_id[row]), 2)
        with self.assertRaises(KeyError):
            bars.setting_row(999)

    def test_unknown_mode_keeps_the_setting_without_bars(self):
        bars, errors = convert(ROWS + [("3", "30", "reel", "4/4", "Gblues", "A B c d|")])
        self.assertEqual(bars.n_settings, 4)
        self.assertEqual(bars.bars_of(bars.setting_row(30)), [])
        self.assertEqual(errors, {"unknown mode: Gblues": 1})

    def test_missing_type_column_is_fine(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.csv")
            write_tunes_csv(
                path,
                [(r[0], r[1], r[3], r[4], r[5]) for r in ROWS],
                ("tune_id", "setting_id", "meter", "mode", "abc"),
            )
            bars, _ = store.convert_csv(path)
        self.assertEqual(bars.type_of(0), "")


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.bars, _ = convert()

    def test_bar_table_carries_meter_and_type_for_every_bar(self):
        t = self.bars.bar_table()
        self.assertEqual(len(t["setting_id"]), 5)
        self.assertEqual(t["setting_id"].tolist(), [10, 10, 11, 11, 20])
        self.assertEqual(t["bar_index"].tolist(), [0, 1, 0, 1, 0])
        meters = [str(self.bars.meters[c]) for c in t["meter_code"]]
        types = [str(self.bars.types[c]) for c in t["type_code"]]
        self.assertEqual(meters, ["4/4"] * 4 + ["6/8"])
        self.assertEqual(types, ["reel"] * 4 + ["jig"])
        self.assertEqual(t["has_entry"].tolist(), [False, True, False, True, False])

    def test_full_mask_marks_irregular_bars(self):
        self.assertEqual(
            self.bars.full_mask().tolist(), [True, True, True, False, True]
        )  # G2 A2 has 4 slots in 4/4

    def test_fixed_width_bodies(self):
        rows, matrix = self.bars.bodies(8)
        self.assertEqual(rows.tolist(), [0, 1, 2])
        self.assertEqual(matrix.shape, (3, 7))
        self.assertTrue((matrix == [2, 1, 2, 2, 2, 1, 2]).all())
        rows, matrix = self.bars.bodies(4)
        self.assertEqual((rows.tolist(), matrix.tolist()), ([3], [[0, 2, 0]]))
        rows, matrix = self.bars.bodies(5)
        self.assertEqual(matrix.shape, (0, 4))
        self.assertEqual(
            self.bars.bodies(1)[1].shape, (0, 0)
        )  # no bar has a single slot here

    def test_summary_numbers(self):
        s = self.bars.summary()
        self.assertEqual(
            (s["settings"], s["tunes"], s["bars"], s["settings_without_bars"]),
            (3, 2, 5, 0),
        )
        self.assertEqual(s["bars_per_setting"], {"min": 1, "mean": 5 / 3, "max": 2})
        self.assertEqual(
            s["distinct_bars"], 3
        )  # three copies of the 8-slot bar, one 4-slot bar, one 6-slot bar
        self.assertEqual(s["bars_without_entry"], 3)
        self.assertEqual(s["full_bar_share"], 0.8)
        self.assertEqual(
            s["meters"]["4/4"], {"settings": 2, "bars": 4, "full_bar_share": 0.75}
        )
        self.assertEqual(
            s["meters"]["6/8"], {"settings": 1, "bars": 1, "full_bar_share": 1.0}
        )
        self.assertEqual(s["types"], {"reel": 2, "jig": 1})
        self.assertEqual(s["slots_histogram"], {4: 1, 6: 1, 8: 3})
        self.assertIn("distinct bars 3", store.format_summary(s))


class PersistenceTests(unittest.TestCase):
    def test_roundtrip(self):
        bars, _ = convert()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bars.bin")  # the name is kept as given
            bars.save(path)
            self.assertTrue(os.path.exists(path))
            loaded = store.BarStore.load(path)
        self.assertTrue(bars.equals(loaded))
        self.assertEqual(loaded.bars_of(1), bars.bars_of(1))
        self.assertEqual(loaded.a["body"].dtype, np.int16)

    def test_rejects_foreign_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.npz")
            with open(path, "wb") as f:
                np.savez(f, a=np.arange(3))
            with self.assertRaises(ValueError):
                store.BarStore.load(path)

    def test_empty_store(self):
        empty = store.StoreBuilder().build()
        self.assertEqual((empty.n_settings, empty.n_bars), (0, 0))
        self.assertEqual(empty.summary()["bars"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            empty.save(os.path.join(tmp, "e.npz"))
            self.assertTrue(empty.equals(store.BarStore.load(os.path.join(tmp, "e.npz"))))

    def test_values_that_do_not_fit_are_rejected_without_corrupting_the_builder(self):
        builder = store.StoreBuilder()
        bad = ParsedTune([IntervalBar(40000, 0, (1,))], [0])
        with self.assertRaises(ValueError):
            builder.add(1, 1, "4/4", "reel", "Gmajor", bad)
        builder.add(
            1,
            2,
            "4/4",
            "reel",
            "Gmajor",
            ParsedTune([IntervalBar(None, 0, (1, 2))], [0]),
        )
        self.assertEqual((builder.build().n_settings, builder.build().n_bars), (1, 1))


class CliTests(unittest.TestCase):
    def test_convert_and_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, npz = (os.path.join(tmp, n) for n in ("tunes.csv", "bars.npz"))
            write_tunes_csv(src)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(store.main(["convert", src, npz]), 0)
                self.assertEqual(store.main(["info", npz]), 0)
            self.assertIn("3 settings, 5 bars", out.getvalue())
            self.assertIn("distinct bars 3", out.getvalue())

    def test_the_flat_export_is_gone(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            store.main(["flat", "bars.npz", "bodies.csv"])

    def test_abc_cli_writes_the_bar_store_and_refuses_any_other_output(self):
        from tunes import abc

        with tempfile.TemporaryDirectory() as tmp:
            src, npz, flat = (
                os.path.join(tmp, n) for n in ("tunes.csv", "bars.npz", "flat.csv")
            )
            write_tunes_csv(src)
            with contextlib.redirect_stdout(io.StringIO()):
                abc.main([src, npz])
            self.assertEqual(store.BarStore.load(npz).n_bars, 5)
            with (
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as refused,
            ):
                abc.main(
                    [src, flat]
                )  # the flat CSV of chained bars is gone (decisions 30 and 31)
            self.assertEqual(refused.exception.code, 2)
            self.assertIn(".npz", err.getvalue())
            self.assertFalse(os.path.exists(flat))


if __name__ == "__main__":
    unittest.main()
