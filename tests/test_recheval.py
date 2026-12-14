import contextlib
import dataclasses
import io
import os
import random
import tempfile
import unittest

import numpy as np

from bench import recognition as bench
from tunes import recheval
from tunes.sim import corpus
from tunes.sim.perform import STYLES
from tunes.recheval import Trial
from tunes.recognise import Recogniser


def trials(scores, ranks=None):
    ranks = ranks or [None] * len(scores)
    return [Trial(r, float(s), 1.0, 10) for s, r in zip(scores, ranks)]


class MakeQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = corpus.build_index(corpus.random_walk_tunes(60, 3), 1, 2)

    def test_an_untimed_query_has_the_notes_asked_for(self):
        rng = random.Random(1)
        for _ in range(20):
            query, row = recheval.make_query(rng, self.index, 12, 0.0)
            self.assertEqual(query.n_notes, 12)
            self.assertTrue(0 <= row < self.index.n_settings)

    def test_queries_are_reproducible(self):
        a = recheval.make_query(random.Random(5), self.index, 10, 0.1)
        b = recheval.make_query(random.Random(5), self.index, 10, 0.1)
        self.assertEqual(a[1], b[1])
        self.assertTrue(np.array_equal(a[0].intervals, b[0].intervals))

    def test_a_timed_query_has_the_ornaments_of_its_style(self):
        extra = {}
        for style in ("steady", "rough"):
            rng = random.Random(2)
            extra[style] = [
                recheval.make_query(rng, self.index, 12, 0.0, style)[0].n_input - 12
                for _ in range(40)
            ]
        self.assertTrue(all(x == 0 for x in extra["steady"]))
        self.assertGreater(sum(extra["rough"]), 20)  # cuts, taps and rolls add notes

    def test_a_steady_timed_query_is_the_untimed_one(self):
        # both draw the same numbers up to the performance: the same setting, the same excerpt, the same key, a steady
        # performance without mistakes adds nothing to the notes
        for seed in range(10):
            untimed, row_a = recheval.make_query(random.Random(seed), self.index, 12, 0.0)
            timed, row_b = recheval.make_query(
                random.Random(seed), self.index, 12, 0.0, "steady"
            )
            self.assertEqual(row_a, row_b)
            self.assertTrue(np.array_equal(untimed.intervals, timed.intervals), seed)

    def test_an_index_without_settings_or_notes_enough_says_so(self):
        with self.assertRaises(ValueError):
            recheval.make_query(random.Random(0), self.index.subset([]), 8, 0.0)
        with self.assertRaises(ValueError):
            recheval.make_query(random.Random(0), self.index, 5000, 0.0)


class TrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = corpus.build_index(corpus.random_walk_tunes(120, 4), 1, 2)
        cls.recogniser = Recogniser(cls.index)
        cls.outside = corpus.build_index(
            corpus.random_walk_tunes(40, 99), 1, 1, corpus.OUTSIDE_ID_BASE, "Outside"
        )

    def test_clean_phrases_of_the_index_are_found(self):
        for style in (None, "steady"):
            t = recheval.run_trials(
                self.recogniser, self.index, 16, 0.0, 40, random.Random(1), style
            )
            r = recheval.summarise(t)
            self.assertGreaterEqual(r["top5"], 0.95, style)
            self.assertLessEqual(r["top1"], r["top5"])
            self.assertLessEqual(r["top5"], r["top10"])
            self.assertGreater(r["score"], 20)

    def test_outside_queries_have_no_rank_and_score_lower(self):
        inside = recheval.run_trials(
            self.recogniser, self.index, 16, 0.0, 40, random.Random(1)
        )
        out = recheval.run_trials(
            self.recogniser, self.outside, 16, 0.0, 40, random.Random(2), outside=True
        )
        self.assertTrue(all(t.rank is None for t in out))
        self.assertLess(
            recheval.summarise(out)["score"], recheval.summarise(inside)["score"] - 10
        )

    def test_summarise(self):
        t = [
            Trial(1, 30.0, 2.0, 100),
            Trial(4, 20.0, 4.0, 50),
            Trial(None, 0.0, 6.0, 0),
            Trial(8, 10.0, 8.0, 30),
        ]
        r = recheval.summarise(t)
        self.assertEqual((r["n"], r["top1"], r["top5"], r["top10"]), (4, 0.25, 0.5, 0.75))
        self.assertAlmostEqual(r["mrr"], (1 + 0.25 + 0.125) / 4)
        self.assertEqual(
            (r["score"], r["ms"], r["ms_max"], r["aligned"]), (15.0, 5.0, 8.0, 45.0)
        )


class AlarmTests(unittest.TestCase):
    def test_the_threshold_lets_the_stated_share_of_outside_queries_through(self):
        outside = trials(range(1, 101))  # scores 1..100
        inside = trials([96, 94, 99, 50, 97, 100], ranks=[1, 2, 5, 1, 6, None])
        row5, row2, row1 = recheval.alarm_table(inside, outside, (0.05, 0.02, 0.01))
        # 5 of 100 may score above the threshold: it is the 6th best score, 95
        self.assertEqual(
            (row5["threshold"], row5["alarms"], row5["n_outside"]), (95.0, 0.05, 100)
        )
        self.assertAlmostEqual(
            row5["found"], 2 / 6
        )  # 96 (rank 1) and 99 (rank 5): 94 is too low, rank 6 and none do not count
        self.assertEqual((row2["threshold"], row2["alarms"]), (98.0, 0.02))
        self.assertAlmostEqual(row2["found"], 1 / 6)  # 99
        self.assertEqual((row1["threshold"], row1["alarms"]), (99.0, 0.01))
        self.assertAlmostEqual(row1["found"], 0.0)

    def test_found_can_be_asked_in_more_places(self):
        outside = trials(range(1, 101))
        inside = trials([96, 94, 99, 50, 97, 100, 98], ranks=[1, 2, 5, 1, 6, None, 10])
        row5, row10 = (
            recheval.alarm_table(inside, outside, (0.05,), top=t)[0] for t in (5, 10)
        )
        self.assertAlmostEqual(row5["found"], 2 / 7)  # 96 and 99
        self.assertAlmostEqual(
            row10["found"], 4 / 7
        )  # and 97 (rank 6) and 98 (rank 10), 100 is not among the hits
        self.assertEqual(
            row5["threshold"], row10["threshold"]
        )  # the threshold depends on the outside queries alone
        for bad in (0, recheval.TOP + 1):
            with self.assertRaises(ValueError):
                recheval.alarm_table(inside, outside, (0.05,), top=bad)

    def test_ties_make_the_threshold_stricter_never_looser(self):
        outside = trials([10] * 50 + [5] * 50)
        row = recheval.alarm_table(trials([11, 10, 9], [1, 1, 1]), outside, (0.05,))[0]
        self.assertEqual(row["threshold"], 10.0)
        self.assertEqual(row["alarms"], 0.0)  # nothing is *above* 10
        self.assertAlmostEqual(row["found"], 1 / 3)

    def test_too_few_outside_queries_for_the_rate_alarm_on_everything_below_the_top(
        self,
    ):
        outside = trials(
            [3, 2, 1]
        )  # 1 / 3 per query: a rate of 2 % cannot be resolved, nothing is allowed through
        row = recheval.alarm_table(trials([3.5, 2.5], [1, 1]), outside, (0.02,))[0]
        self.assertEqual((row["threshold"], row["alarms"], row["found"]), (3.0, 0.0, 0.5))
        row = recheval.alarm_table(trials([3.5], [1]), trials([1.0]), (0.5,))[0]
        self.assertEqual(row["alarms"], 0.0)

    def test_it_needs_both_kinds_of_queries(self):
        with self.assertRaises(ValueError):
            recheval.alarm_table([], trials([1, 2]))
        with self.assertRaises(ValueError):
            recheval.alarm_table(trials([1, 2]), [])


class HoldOutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = corpus.build_index(corpus.random_walk_tunes(100, 6), 1, 3)

    def test_the_two_parts_are_a_partition_of_the_tunes_with_their_settings_together(
        self,
    ):
        rest, held = recheval.hold_out(self.index, 0.2, 1)
        self.assertEqual(held.n_tunes, 20)
        self.assertEqual(rest.n_tunes, 80)
        self.assertFalse(
            set(int(t) for t in rest.tune_ids) & set(int(t) for t in held.tune_ids)
        )
        self.assertEqual(rest.n_settings + held.n_settings, self.index.n_settings)
        self.assertEqual(rest.n_notes + held.n_notes, self.index.n_notes)
        for tune in held.tune_ids:
            self.assertEqual(
                len(held.rows_of_tune(int(tune))),
                len(self.index.rows_of_tune(int(tune))),
            )

    def test_it_is_reproducible_and_varies_with_the_seed(self):
        a, b, c = (recheval.hold_out(self.index, 0.2, s)[1] for s in (1, 1, 2))
        self.assertTrue(a.equals(b))
        self.assertFalse(
            set(int(t) for t in a.tune_ids) == set(int(t) for t in c.tune_ids)
        )

    def test_a_fraction_that_leaves_nothing_to_ask_or_nothing_to_ask_of_is_refused(
        self,
    ):
        for fraction in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                recheval.hold_out(self.index, fraction, 1)

    def test_the_held_out_tunes_are_not_found(self):
        rest, held = recheval.hold_out(self.index, 0.2, 1)
        recogniser = Recogniser(rest)
        inside = recheval.run_trials(recogniser, rest, 16, 0.0, 40, random.Random(1))
        out = recheval.run_trials(
            recogniser, held, 16, 0.0, 40, random.Random(1), outside=True
        )
        self.assertLess(
            recheval.summarise(out)["score"], recheval.summarise(inside)["score"] - 10
        )


class ExhaustiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = corpus.build_index(corpus.random_walk_tunes(80, 8), 1, 2)
        cls.recogniser = Recogniser(cls.index)

    def test_the_numbers_add_up(self):
        for noise in (0.0, 0.2):
            r = recheval.compare_exhaustive(
                self.recogniser, 10, noise, 25, random.Random(3)
            )
            self.assertAlmostEqual(
                r["top5_seeds"], r["top5_all"] - r["lost"] + r["gained"]
            )
            for key in ("top5_all", "top5_seeds", "lost", "gained", "agree1"):
                self.assertTrue(0.0 <= r[key] <= 1.0, key)
            self.assertGreater(r["ms_all"], 0)

    def test_aligning_everything_finds_a_clean_phrase_and_the_seeds_agree(self):
        r = recheval.compare_exhaustive(self.recogniser, 16, 0.0, 25, random.Random(3))
        self.assertEqual(r["top5_all"], 1.0)
        self.assertGreaterEqual(r["top5_seeds"], 0.95)
        self.assertGreaterEqual(r["agree1"], 0.9)

    def test_a_tie_is_not_a_loss_of_the_seeds(self):
        # ten copies of one tune: every query matches all ten alike, only chance puts the true one in the top 5. The
        # full alignment is credited with 5 / 10 of a find, and the seeds, which break the tie by an arbitrary order, with
        # about the same: the two must not differ by what the tie-break happens to do.
        tune = corpus.random_walk_tunes(1, 8)[0]
        twins = [dataclasses.replace(tune, family=i) for i in range(10)]
        recogniser = Recogniser(corpus.build_index(twins, 1, 1))
        r = recheval.compare_exhaustive(recogniser, 16, 0.0, 60, random.Random(3))
        self.assertAlmostEqual(r["top5_all"], 0.5)
        self.assertAlmostEqual(r["top5_seeds"], 0.5, delta=0.25)
        self.assertAlmostEqual(r["top5_seeds"], r["top5_all"] - r["lost"] + r["gained"])
        self.assertEqual(r["agree1"], 1.0)

    def test_seeds_that_see_nothing_lose_against_the_full_alignment(self):
        # a recogniser that may not use any window: everything the full alignment finds is lost
        blind = Recogniser(self.index, max_postings=0)
        r = recheval.compare_exhaustive(blind, 16, 0.0, 15, random.Random(3))
        self.assertEqual(r["top5_all"], 1.0)
        self.assertEqual(r["top5_seeds"], 0.0)
        self.assertEqual(r["lost"], 1.0)


class CommandTests(unittest.TestCase):
    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(bench.main(list(args)), 0)
        return out.getvalue()

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "index.npz")
        cls.outside = os.path.join(cls.dir.name, "outside.npz")
        corpus.build_index(corpus.random_walk_tunes(60, 3), 1, 2).save(cls.path)
        corpus.build_index(
            corpus.random_walk_tunes(20, 77), 1, 1, corpus.OUTSIDE_ID_BASE, "Outside"
        ).save(cls.outside)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_plain_table_is_the_old_one(self):
        text = self.run_main(
            self.path, "--lengths", "8,12", "--noise", "0,0.1", "--queries", "20"
        )
        self.assertIn("60 tunes", text)
        self.assertEqual(
            sum(
                line.split()[:2]
                in (["8", "0.00"], ["12", "0.00"], ["8", "0.10"], ["12", "0.10"])
                for line in text.splitlines()
            ),
            4,
        )
        self.assertNotIn("does not have", text)
        self.assertNotIn("every setting", text)

    def test_timed_styles(self):
        for style in STYLES:
            text = self.run_main(
                self.path,
                "--lengths",
                "10",
                "--noise",
                "0",
                "--queries",
                "15",
                "--style",
                style,
            )
            self.assertIn(f"queries: {style}", text)

    def test_outside_queries_from_another_index_or_from_held_out_tunes(self):
        text = self.run_main(
            self.path,
            "--lengths",
            "12",
            "--noise",
            "0",
            "--queries",
            "60",
            "--outside-index",
            self.outside,
            "--fa-rates",
            "0.05",
        )
        self.assertIn("20 tunes outside the index", text)
        self.assertIn("at 5% alarms", text)
        text = self.run_main(
            self.path,
            "--lengths",
            "12",
            "--noise",
            "0",
            "--queries",
            "60",
            "--hold-out",
            "0.2",
        )
        self.assertIn("48 tunes, ", text)  # 60 less the 12 held out
        self.assertIn("12 tunes outside the index", text)

    def test_the_exhaustive_comparison(self):
        text = self.run_main(
            self.path,
            "--lengths",
            "12",
            "--noise",
            "0",
            "--queries",
            "10",
            "--exhaustive",
            "6",
        )
        self.assertIn("seeds against aligning every setting (6 queries per cell)", text)

    def test_hold_out_and_an_outside_index_exclude_each_other(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            bench.main([self.path, "--hold-out", "0.1", "--outside-index", self.outside])


if __name__ == "__main__":
    unittest.main()
