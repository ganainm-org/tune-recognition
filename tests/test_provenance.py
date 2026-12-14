# Where a result comes from: the notice of its collection, the link to its file, the other names of its tune.

import contextlib
import io
import os
import random
import tempfile
import unittest

import numpy as np

from tests.helpers import melody
from tests.test_recognise import build
from tunes import notices, recognise, store
from tunes.search import qindex
from tunes.abc import abcbook, parse_abc
from tunes.sim.perform import excerpt, pitches


def quiet(*argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        recognise.main(list(argv))
    return out.getvalue()


class NoticeTests(unittest.TestCase):

    def test_the_notice_of_the_nottingham_database_names_the_people_the_sources_and_the_licence(
        self,
    ):
        text = notices.NOTTINGHAM
        for needed in (
            "Eric Foxley",
            "Jay Glanville",
            "Seymour Shlien",
            "James Allwright",
            "Jukedeck",
            "http://abc.sourceforge.net/NMD/",
            "https://github.com/jukedeck/nottingham-dataset",
            "GNU General Public License v3",
            "https://www.gnu.org/licenses/gpl-3.0.html",
        ):
            self.assertIn(needed, text)
        self.assertIs(notices.NOTICES["nottingham"], text)
        self.assertEqual(notices.check(text), text)

    def test_every_notice_is_plain_text_without_a_placeholder(self):
        for name, text in notices.NOTICES.items():
            self.assertEqual(notices.check(text), text, name)
            self.assertNotRegex(text, r"<|>")

    def test_a_placeholder_is_refused(self):
        for bad in (
            "<the ODbL notice>",
            "Data from <name of the database>, under the ODbL",
        ):
            with self.assertRaises(ValueError):
                notices.check(bad)
        self.assertEqual(
            notices.check("Tunes by a < b and c > d"), "Tunes by a < b and c > d"
        )  # a comparison is not a placeholder

    def test_a_build_with_a_placeholder_is_refused_and_a_named_notice_is_kept_in_the_index(
        self,
    ):
        bars_store, names, credits = build()
        with tempfile.TemporaryDirectory() as d:
            bars, tunes, out = (
                os.path.join(d, n) for n in ("bars.npz", "tunes.csv", "index.npz")
            )
            bars_store.save(bars)
            with open(tunes, "w", encoding="utf-8") as f:
                f.write(
                    "tune_id,setting_id,name\n"
                    + "".join(f"{100 + t},{t + 1},Tune {t}\n" for t in range(3))
                )
            with self.assertRaises(SystemExit) as refused:
                recognise.main(
                    ["build", bars, tunes, out, "--attribution", "<the ODbL notice>"]
                )
            self.assertIn("placeholder", str(refused.exception))
            self.assertFalse(os.path.exists(out))
            with self.assertRaises(SystemExit):
                recognise.main(
                    [
                        "build",
                        bars,
                        tunes,
                        out,
                        "--attribution",
                        "x",
                        "--notice",
                        "nottingham",
                    ]
                )
            quiet("build", bars, tunes, out, "--notice", "nottingham")
            self.assertEqual(
                qindex.QueryIndex.load(out).info["attribution"], notices.NOTTINGHAM
            )

    def test_the_command_prints_a_notice_or_lists_them(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(notices.main(["nottingham"]), 0)
            self.assertEqual(notices.main([]), 0)
        self.assertTrue(out.getvalue().startswith(notices.NOTTINGHAM + "\n"))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(notices.main(["nothing"]), 2)


class PlaceTests(unittest.TestCase):
    def test_a_batch_file_is_where_the_site_has_it(self):
        self.assertEqual(
            abcbook.place_of("oneills_1850", "0101-0200_hn.abc"),
            "_1850/F/0101-0200_hn.abc",
        )
        self.assertEqual(abcbook.place_of("oneills_1001", "03.abc"), "_1001/F/03.abc")
        self.assertEqual(abcbook.place_of("oneills_1850", "a b.abc"), "_1850/F/a%20b.abc")

    def test_what_it_does_not_know_has_no_place(self):
        self.assertEqual(abcbook.place_of("somebook", "a.abc"), "")
        self.assertEqual(abcbook.place_of("oneills_1850", ""), "")
        self.assertEqual(abcbook.place_of("oneills_1850", "../x.abc"), "")
        self.assertEqual(abcbook.place_of("oneills_1850", ".hidden"), "")

    def test_the_places_of_a_sources_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sources.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    "setting_id,tune_id,collection,file\n1,10,oneills_1001,00.abc\n2,11,oneills_1850,0001-0050_np.abc\n3,12,somebook,x.abc\n"
                )
            self.assertEqual(
                recognise.read_places(path),
                {1: "_1001/F/00.abc", 2: "_1850/F/0001-0050_np.abc"},
            )

    def test_an_index_knows_the_place_of_a_setting_and_keeps_it_through_merge_subset_and_files(
        self,
    ):
        bars_store, names, credits = build(6)
        ids = [int(s) for s in bars_store.setting_id]
        places = {s: f"dir/{s}.abc" for s in ids if s != ids[1]}
        index = qindex.QueryIndex.from_store(
            bars_store,
            names,
            credits,
            {"source": "A", "link_template": "https://x.example/{place}"},
            places,
        )
        self.assertEqual(
            [str(p) for p in index.place[:3]],
            [f"dir/{ids[0]}.abc", "", f"dir/{ids[2]}.abc"],
        )
        merged = qindex.QueryIndex.merge([index, index])
        self.assertEqual(merged.place.tolist(), index.place.tolist() * 2)
        self.assertEqual(merged.subset([0, 1]).place.tolist(), index.place[:2].tolist())
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "i.npz")
            merged.save(path)
            self.assertTrue(merged.equals(qindex.QueryIndex.load(path)))

    def test_an_index_written_before_places_and_aliases_loads_without_them(self):
        bars_store, names, credits = build(6)
        index = qindex.QueryIndex.from_store(bars_store, names, credits)
        old = {
            k: v for k, v in index.a.items() if k not in ("place", "alias_tune", "alias")
        }
        loaded = qindex.QueryIndex(old, index.info)
        self.assertEqual(set(loaded.place.tolist()), {""})
        self.assertEqual((len(loaded.alias), loaded.aliases_of(100)), (0, []))
        self.assertTrue(loaded.equals(index))

    def test_the_build_command_reads_the_places_from_the_sources_file_and_info_says_a_file_per_setting(
        self,
    ):
        bars_store, names, credits = build(6)
        with tempfile.TemporaryDirectory() as d:
            bars, tunes, sources, out = (
                os.path.join(d, n)
                for n in ("bars.npz", "tunes.csv", "sources.csv", "index.npz")
            )
            bars_store.save(bars)
            with open(tunes, "w", encoding="utf-8") as f:
                f.write(
                    "tune_id,setting_id,name\n"
                    + "".join(f"{100 + t},{t + 1},Tune {t}\n" for t in range(6))
                )
            with open(sources, "w", encoding="utf-8") as f:
                f.write(
                    "setting_id,tune_id,collection,file,transcriber\n1,100,oneills_1850,0001-0050_np.abc,NP\n2,100,oneills_1001,00.abc,FN\n"
                )
            quiet(
                "build",
                bars,
                tunes,
                out,
                "--sources",
                sources,
                "--link-template",
                abcbook.ONEILLS_SITE + "{place}",
                "--source-label",
                "O'Neill's",
            )
            index = qindex.QueryIndex.load(out)
            self.assertEqual(
                index.place[:3].tolist(),
                ["_1850/F/0001-0050_np.abc", "_1001/F/00.abc", ""],
            )
            self.assertIn("link: a file per setting", quiet("info", out))


class AliasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, cls.names, cls.credits = build(6)
        cls.index = qindex.QueryIndex.from_store(
            cls.store, cls.names, cls.credits, {"source": "A"}
        )

    def test_other_names_are_kept_in_order_without_the_tunes_own_name_repeats_and_empty_ones(
        self,
    ):
        index = self.index.with_aliases(
            {
                100: ["Second  Name", "tune 0", "  ", "Third", "second name", "Third"],
                101: ["Other"],
                9999: ["Nobody"],
            }
        )
        self.assertEqual(
            index.aliases_of(100), ["Second Name", "Third"]
        )  # "Tune 0" is the name, spacing and case do not make a new one
        self.assertEqual(index.aliases_of(101), ["Other"])
        self.assertEqual(index.aliases_of(102), [])
        self.assertEqual(index.aliases_of(9999), [])  # not a tune of this index
        self.assertEqual(
            self.index.aliases_of(100), []
        )  # the index it started from is unchanged

    def test_adding_twice_changes_nothing_and_adding_more_appends(self):
        once = self.index.with_aliases({100: ["A", "B"]})
        self.assertTrue(once.equals(once.with_aliases({100: ["A", "B"]})))
        self.assertEqual(
            once.with_aliases({100: ["B", "C"], 102: ["D"]}).aliases_of(100),
            ["A", "B", "C"],
        )

    def test_aliases_survive_merge_with_the_ids_of_their_tunes_moved_and_subset_and_files(
        self,
    ):
        a = self.index.with_aliases({100: ["Alpha"], 103: ["Gamma"]})
        b = self.index.with_aliases({100: ["Beta"]})
        merged = qindex.QueryIndex.merge([a, b])
        offset = merged.sources()[1]["tune_id_offset"]
        self.assertEqual(merged.aliases_of(100), ["Alpha"])
        self.assertEqual(merged.aliases_of(100 + offset), ["Beta"])
        self.assertEqual(merged.aliases_of(103), ["Gamma"])
        rows = np.flatnonzero(np.isin(merged.tune_id, [100, 100 + offset]))
        sub = merged.subset(rows)
        self.assertEqual(
            (sub.aliases_of(100), sub.aliases_of(100 + offset), sub.aliases_of(103)),
            (["Alpha"], ["Beta"], []),
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "i.npz")
            merged.save(path)
            self.assertTrue(merged.equals(qindex.QueryIndex.load(path)))

    def test_inconsistent_aliases_are_refused(self):
        arrays = dict(self.index.with_aliases({100: ["A"]}).a)
        arrays["alias"] = arrays["alias"][:0]
        with self.assertRaises(ValueError):
            qindex.QueryIndex(arrays)

    def test_a_hit_carries_the_other_names_of_its_tune(self):
        index = self.index.with_aliases({101: ["Other Name"]})
        played = pitches(
            excerpt(random.Random(1), index.intervals_of(3), 12), 60
        )  # rows 0 to 2 are the three settings of tune 100
        hit = (
            recognise.Recogniser(index).recognise(recognise.untimed_query(played)).hits[0]
        )
        self.assertEqual((hit.tune_id, hit.aliases), (101, ("Other Name",)))

    def test_the_dataset_file_is_read_by_its_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "aliases.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write(
                    'tune_id,alias,name\n1,"Reel, Of Many",The Reel\n1,Second,The Reel\n2,Other,Another\n'
                )
            self.assertEqual(
                recognise.read_aliases(path),
                {1: ["Reel, Of Many", "Second"], 2: ["Other"]},
            )
            bad = os.path.join(d, "bad.csv")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("tune,name\n1,x\n")
            with self.assertRaises(SystemExit):
                recognise.read_aliases(bad)

    def test_the_command_adds_aliases_and_prints_counts_only(self):
        with tempfile.TemporaryDirectory() as d:
            src, aliases, out = (
                os.path.join(d, n) for n in ("index.npz", "aliases.csv", "out.npz")
            )
            self.index.save(src)
            with open(aliases, "w", encoding="utf-8") as f:
                f.write(
                    "tune_id,alias,name\n100,Secret Alias,Tune 0\n100,tune 0,Tune 0\n101,Other,Tune 1\n7777,Gone,x\n"
                )
            printed = quiet("aliases", src, aliases, out)
            self.assertEqual(
                printed.strip().split(" -> ")[0],
                "4 aliases read, 2 added, 2 left out (the tune's own name, repeats, tunes that are not in the index: 1 of them)",
            )
            self.assertNotIn(
                "Secret", printed
            )  # what is printed is about the numbers, not the names
            self.assertEqual(
                qindex.QueryIndex.load(out).aliases_of(100), ["Secret Alias"]
            )
            self.assertIn("2 tunes have other names (2 in all)", quiet("info", out))

    def test_in_a_merged_index_the_collection_says_which_ids_the_aliases_use(self):
        def part(label):
            builder = store.StoreBuilder()
            builder.add(
                1,
                1,
                "4/4",
                "reel",
                "Gmajor",
                parse_abc("|".join(melody(5)) + "|", "Gmajor", "4/4"),
            )
            return qindex.QueryIndex.from_store(
                builder.build(), {1: f"{label} tune"}, None, {"source": label}
            )

        merged = qindex.QueryIndex.merge([part("First"), part("Second")])
        with self.assertRaises(SystemExit):
            recognise.add_aliases(merged, {1: ["x"]})  # which of the two?
        with self.assertRaises(SystemExit):
            recognise.add_aliases(merged, {1: ["x"]}, "Third")
        result, counts = recognise.add_aliases(
            merged, {1: ["Known As"], 2: ["No Such Tune"]}, "Second"
        )
        offset = merged.sources()[1]["tune_id_offset"]
        self.assertEqual(
            (result.aliases_of(1), result.aliases_of(1 + offset)), ([], ["Known As"])
        )
        self.assertEqual(counts, {"read": 2, "tunes_not_in_index": 1, "added": 1})


if __name__ == "__main__":
    unittest.main()
