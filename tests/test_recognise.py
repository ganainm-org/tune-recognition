import contextlib
import dataclasses
import io
import os
import random
import tempfile
import unittest

import numpy as np

from tests.helpers import melody
from tunes import recognise, store
from tunes.sim import corpus
from tunes.search import qindex
from tunes.abc import abc_pitches, parse_abc
from tunes.sim.perform import Noise, excerpt, pitches, untimed_performance
from tunes.store import written_onsets


def build(tunes: int = 30, seed: int = 0):
    """A store of random tunes, tune ``100`` has three settings (the same melody), every other tune one, the types
    alternate (reel / jig, as labels only)."""
    builder = store.StoreBuilder()
    sid = iter(range(1, 10_000))
    names, credits = {}, {}
    for t in range(tunes):
        melodies = [melody(seed * 1000 + t)] * (3 if t == 0 else 1)
        for bars in melodies:
            s = next(sid)
            builder.add(
                100 + t,
                s,
                "4/4",
                "reel" if t % 2 == 0 else "jig",
                "Gmajor",
                parse_abc("|".join(bars) + "|", "Gmajor", "4/4"),
            )
            credits[s] = f"T{t}"
        names[100 + t] = f"Tune {t}"
    return builder.build(), names, credits


class GramTests(unittest.TestCase):
    def test_equal_windows_have_equal_keys_and_different_windows_different_keys(self):
        values = np.array([2, -2, 1, 2, -2, 1, 5])
        keys = qindex.gram_keys(values, 3)
        self.assertEqual(len(keys), 5)
        self.assertEqual(keys[0], keys[3])  # (2, -2, 1) twice
        self.assertEqual(len(set(keys.tolist())), 4)

    def test_too_short_and_bad_lengths(self):
        self.assertEqual(len(qindex.gram_keys(np.array([1, 2]), 3)), 0)
        with self.assertRaises(ValueError):
            qindex.gram_keys(np.array([1, 2]), 0)
        with self.assertRaises(ValueError):
            qindex.gram_keys(np.array([1, 2]), 9)


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, cls.names, cls.credits = build()
        cls.index = qindex.QueryIndex.from_store(
            cls.store,
            cls.names,
            cls.credits,
            {"source": "test", "link_template": "https://example.org/{tune_id}"},
        )

    def test_notes_are_the_onsets_of_the_store(self):
        for row in range(self.store.n_settings):
            intervals, durations, bars = written_onsets(self.store, row)
            self.assertTrue(np.array_equal(self.index.intervals_of(row), intervals))
            self.assertTrue(np.array_equal(self.index.bars_of(row), bars))
            self.assertTrue(
                np.array_equal(
                    self.index.duration[slice(*self.index.span(row))], durations
                )
            )

    def test_names_credits_types_and_sizes(self):
        self.assertEqual(self.index.n_tunes, 30)
        self.assertEqual(self.index.n_settings, 32)
        self.assertEqual(self.index.name_of(103), "Tune 3")
        self.assertEqual(self.index.name_of(99999), "")
        self.assertEqual(len(self.index.rows_of_tune(100)), 3)
        self.assertEqual(str(self.index.credit[0]), "T0")
        self.assertEqual(self.index.type_of(0), "reel")
        self.assertEqual(self.index.meter_of(0), "4/4")
        self.assertEqual(set(self.index.types()), {"reel", "jig"})
        self.assertEqual(int(self.index.type_rows("jig").sum()), 15)
        self.assertEqual(int(self.index.type_rows("hornpipe").sum()), 0)

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "index.npz")
            self.index.save(path)
            self.assertTrue(self.index.equals(qindex.QueryIndex.load(path)))
            self.assertEqual(qindex.QueryIndex.load(path).info["source"], "test")

    def test_a_file_that_is_not_an_index_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bars.npz")
            self.store.save(path)
            with self.assertRaises(ValueError):
                qindex.QueryIndex.load(path)

    def test_inconsistent_arrays_are_refused(self):
        arrays = dict(self.index.a)
        arrays["credit"] = arrays["credit"][:-1]
        with self.assertRaises(ValueError):
            qindex.QueryIndex(arrays)

    def test_seeds_are_the_windows_of_each_setting_and_never_cross_settings(self):
        for n in (3, 4):
            seeds = self.index.seeds(n)
            expected = sum(
                max(0, len(self.index.intervals_of(r)) - n + 1)
                for r in range(self.index.n_settings)
            )
            self.assertEqual(len(seeds), expected)
            self.assertTrue(np.all(np.diff(seeds.keys) >= 0))
            for k in range(0, len(seeds), max(1, len(seeds) // 200)):
                row, pos = int(seeds.row[k]), int(seeds.pos[k])
                window = self.index.intervals_of(row)[pos : pos + n]
                self.assertEqual(len(window), n)
                self.assertEqual(qindex.gram_keys(window, n)[0], seeds.keys[k])


class SubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        store, names, credits = build()
        cls.index = qindex.QueryIndex.from_store(
            store, names, credits, {"source": "test"}
        )

    def test_a_subset_has_the_rows_asked_for_in_index_order(self):
        rows = [5, 0, 1, 31]  # tune 100 has the settings 0-2
        sub = self.index.subset(rows)
        self.assertEqual(sub.n_settings, 4)
        self.assertEqual(
            [int(x) for x in sub.setting_id],
            [int(self.index.setting_id[r]) for r in (0, 1, 5, 31)],
        )
        for new, old in enumerate((0, 1, 5, 31)):
            self.assertTrue(
                np.array_equal(sub.intervals_of(new), self.index.intervals_of(old))
            )
            self.assertTrue(np.array_equal(sub.bars_of(new), self.index.bars_of(old)))
            self.assertEqual(sub.type_of(new), self.index.type_of(old))
            self.assertEqual(str(sub.credit[new]), str(self.index.credit[old]))
        self.assertEqual(sub.n_notes, sum(len(self.index.intervals_of(r)) for r in rows))
        self.assertEqual(sub.info, self.index.info)

    def test_names_follow_the_tunes_that_remain(self):
        sub = self.index.subset(
            [0, 1, 2, 5]
        )  # the three settings of tune 100 and the one of tune 103
        self.assertEqual(sub.n_tunes, 2)
        self.assertEqual(sub.name_of(100), "Tune 0")
        self.assertEqual(sub.name_of(103), "Tune 3")
        self.assertEqual(sub.name_of(101), "")  # not in the subset any more
        self.assertEqual(len(sub.rows_of_tune(100)), 3)

    def test_everything_and_nothing(self):
        everything = self.index.subset(range(self.index.n_settings))
        self.assertTrue(everything.equals(self.index))
        nothing = self.index.subset([])
        self.assertEqual(
            (nothing.n_settings, nothing.n_notes, nothing.n_tunes), (0, 0, 0)
        )
        with self.assertRaises(ValueError):
            self.index.subset([self.index.n_settings])
        with self.assertRaises(ValueError):
            self.index.subset([-1])

    def test_a_subset_can_be_saved_and_asked(self):
        sub = self.index.subset(range(0, 20))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub.npz")
            sub.save(path)
            self.assertTrue(sub.equals(qindex.QueryIndex.load(path)))
        recogniser = recognise.Recogniser(sub)
        part = self.index.intervals_of(3)[:14]
        hits = recogniser.recognise(
            recognise.untimed_query(pitches(part, 60)), top=3
        ).hits
        self.assertEqual(hits[0].tune_id, int(self.index.tune_id[3]))


class QueryTests(unittest.TestCase):
    def test_repeated_pitches_are_merged_like_the_store_merges_them(self):
        q = recognise.untimed_query([60, 60, 62, 62, 64])
        self.assertEqual(q.intervals.tolist(), [2, 2])
        self.assertEqual(
            (q.first, q.arrives_at.tolist(), q.repeats.tolist(), q.n_input, q.n_notes),
            (0, [2, 4], [1, 3], 5, 3),
        )

    def test_only_the_last_notes_count(self):
        q = recognise.untimed_query(list(range(40, 120)))  # 80 different notes
        self.assertEqual(len(q.intervals), recognise.MAX_NOTES - 1)
        self.assertEqual(q.first, 80 - recognise.MAX_NOTES)
        self.assertEqual(q.arrives_at[-1], 79)

    def test_empty_input(self):
        q = recognise.untimed_query([])
        self.assertEqual((len(q.intervals), q.n_notes, q.n_input), (0, 0, 0))


class CreditTests(unittest.TestCase):
    def test_a_credit_names_the_transcriber_and_publishes_no_address(self):
        cases = {
            "Transcribed by Frank Nordberg - http://www.musicaviva.com": "Frank Nordberg",
            "Transcribed by henrik.norbeck@mailbox.swipnet.se": "henrik.norbeck",
            '"Transcribed by Bob Safranek, rjs@gsp.org"': "Bob Safranek",
            "Transcribed by Trish O'Neil": "Trish O'Neil",
            "1997 by John Chambers <jc@trillian.mit.edu>": "John Chambers",
            "Transcribed by Stephen Foy (shf@access.digex.net)": "Stephen Foy",
            "transcribed by John B. Walsh, walsh@math.ubc.ca 8/23/96": "John B. Walsh",
            "": "",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(recognise.clean_credit(raw), expected)

    def test_no_credit_keeps_an_at_sign(self):
        for raw in ("a@b.c", "x <y@z.org> w", "Ann (ann@x.y), Bo bo@q.r"):
            self.assertNotIn("@", recognise.clean_credit(raw))


class RecogniseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store, cls.names, cls.credits = build()
        cls.index = qindex.QueryIndex.from_store(cls.store, cls.names, cls.credits)
        cls.recogniser = recognise.Recogniser(cls.index)

    def phrase(self, row: int, notes: int = 12, seed: int = 1) -> np.ndarray:
        part = excerpt(random.Random(seed), self.index.intervals_of(row), notes)
        self.assertIsNotNone(part)
        return part

    def test_tunes_that_score_exactly_alike_are_counted_so_that_a_tie_is_not_taken_for_a_ranking(
        self,
    ):
        # six copies of one tune among five others: a phrase of the copied tune is in six tunes, all scoring alike
        walks = corpus.random_walk_tunes(6, 11)
        twins = [dataclasses.replace(walks[0], family=i) for i in range(6)]
        others = [
            dataclasses.replace(w, family=100 + i) for i, w in enumerate(walks[1:])
        ]  # families are tune ids: no clashes
        index = corpus.build_index(twins + others, 1, 1)
        self.assertEqual(index.n_tunes, 11)
        recogniser = recognise.Recogniser(index)
        part = excerpt(random.Random(1), index.intervals_of(0), 16)
        result = recogniser.recognise(recognise.untimed_query(pitches(part, 60)), top=10)
        self.assertEqual(result.tied, 6)
        self.assertEqual(len({h.score for h in result.hits[:6]}), 1)
        # and a phrase only one tune has: no tie
        row = int(np.flatnonzero(index.tune_id == index.tune_ids[-1])[0])
        part = excerpt(random.Random(2), index.intervals_of(row), 16)
        result = recogniser.recognise(recognise.untimed_query(pitches(part, 60)), top=10)
        self.assertEqual(
            (result.tied, result.hits[0].tune_id), (1, int(index.tune_ids[-1]))
        )

    def test_no_answer_no_tie(self):
        result = self.recogniser.recognise(recognise.untimed_query([60, 62]))
        self.assertEqual((result.enough, result.tied), (False, 0))
        blind = recognise.Recogniser(self.index, max_postings=0)
        result = blind.recognise(recognise.untimed_query(pitches(self.phrase(3), 55)))
        self.assertEqual((result.hits, result.tied), ([], 0))

    def test_an_exact_phrase_in_another_key_finds_its_tune_with_every_note_matching(
        self,
    ):
        for row in (3, 8, 15, 21):
            part = self.phrase(row)
            result = self.recogniser.recognise(
                recognise.untimed_query(pitches(part, 50 + row))
            )
            self.assertTrue(result.enough)
            top = result.hits[0]
            self.assertEqual(top.tune_id, int(self.index.tune_id[row]))
            self.assertEqual(top.ops, "m" * 12)
            self.assertEqual(top.match, 1.0)
            self.assertEqual(top.covered, 1.0)
            self.assertEqual(top.name, self.names[top.tune_id])
            self.assertEqual(top.credit, self.credits[top.setting_id])

    def test_the_match_position_holds_the_phrase(self):
        row = 10
        intervals = self.index.intervals_of(row)
        start = 20
        part = intervals[start : start + 11]
        top = self.recogniser.recognise(recognise.untimed_query(pitches(part, 60))).hits[
            0
        ]
        bars = self.index.bars_of(row)
        self.assertEqual(top.bars, (int(bars[start]) + 1, int(bars[start + 10]) + 1))

    def test_a_wrong_note_is_shown_and_the_tune_is_still_found(self):
        row = 12
        played = pitches(self.phrase(row, 14), 60)
        played[6] += 1  # a semitone off
        result = self.recogniser.recognise(recognise.untimed_query(played))
        self.assertEqual(result.hits[0].tune_id, int(self.index.tune_id[row]))
        self.assertEqual(len(result.hits[0].ops), 14)
        self.assertNotEqual(result.hits[0].ops, "m" * 14)
        self.assertLess(result.hits[0].match, 1.0)

    def test_a_wrong_note_costs_one_note_not_two_intervals(self):
        row = 12
        clean = pitches(self.phrase(row, 14), 60)
        plain = recognise.Recogniser(self.index, note_moves=False)
        perfect = self.recogniser.recognise(recognise.untimed_query(clean)).hits[0]
        for wrong, mark in ((2, "x"), (-2, "x"), (1, "n")):
            played = list(clean)
            played[6] += wrong
            with_moves = self.recogniser.recognise(recognise.untimed_query(played)).hits[
                0
            ]
            without = plain.recognise(recognise.untimed_query(played)).hits[0]
            self.assertGreaterEqual(with_moves.score, without.score, wrong)
            self.assertLess(with_moves.score, perfect.score, wrong)
            self.assertEqual(
                with_moves.ops[6], mark, wrong
            )  # the note that was played wrong
            if (
                mark == "x"
            ):  # a semitone off was already cheap (a tune in another mode), two off was two wrong intervals
                self.assertGreater(with_moves.score, without.score + 3, wrong)
                self.assertEqual(
                    with_moves.ops.count("x") + with_moves.ops.count("n"), 1, wrong
                )  # one wrong note, and only one

    def test_an_extra_note_is_shown_and_the_tune_is_still_found(self):
        row = 14
        played = pitches(self.phrase(row, 14), 60)
        played.insert(7, played[6] + 1)  # a stray neighbour
        result = self.recogniser.recognise(recognise.untimed_query(played))
        self.assertEqual(result.hits[0].tune_id, int(self.index.tune_id[row]))
        self.assertEqual(len(result.hits[0].ops), 15)

    def test_a_repeated_pitch_does_not_matter_and_is_marked(self):
        row = 16
        clean = pitches(self.phrase(row), 60)
        played = clean[:5] + [clean[4]] + clean[5:]
        a = self.recogniser.recognise(recognise.untimed_query(clean)).hits[0]
        b = self.recogniser.recognise(recognise.untimed_query(played)).hits[0]
        self.assertEqual((a.tune_id, a.score), (b.tune_id, b.score))
        self.assertEqual(b.ops[5], "=")
        self.assertEqual(b.ops.replace("=", ""), a.ops)

    def test_a_short_phrase_has_no_answer(self):
        result = self.recogniser.recognise(recognise.untimed_query([60, 62, 64, 65, 67]))
        self.assertEqual((result.enough, result.hits, result.distinct), (False, [], 5))

    def test_a_phrase_that_is_in_no_tune_has_no_hit(self):
        result = self.recogniser.recognise(
            recognise.untimed_query([40, 80, 41, 82, 43, 84, 45, 86, 47])
        )  # leaps no tune has
        self.assertEqual(result.hits, [])

    def test_the_tune_type_filter(self):
        row = 8  # tune 4: a reel
        part = pitches(self.phrase(row), 60)
        self.assertEqual(self.index.type_of(row), "reel")
        reel = self.recogniser.recognise(
            recognise.untimed_query(part), type_filter="reel"
        )
        jig = self.recogniser.recognise(recognise.untimed_query(part), type_filter="jig")
        self.assertEqual(reel.hits[0].tune_id, int(self.index.tune_id[row]))
        self.assertNotIn(int(self.index.tune_id[row]), [h.tune_id for h in jig.hits])
        self.assertTrue(all(h.type == "jig" for h in jig.hits))

    def test_settings_that_agree_are_counted_and_the_best_one_is_named(self):
        row = int(self.index.rows_of_tune(100)[0])
        top = self.recogniser.recognise(
            recognise.untimed_query(pitches(self.phrase(row), 62))
        ).hits[0]
        self.assertEqual((top.tune_id, top.support, top.settings), (100, 3, 3))

    def test_hits_are_ranked_by_score_one_per_tune(self):
        result = self.recogniser.recognise(
            recognise.untimed_query(pitches(self.phrase(5, 8), 60)), top=10
        )
        scores = [h.score for h in result.hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({h.tune_id for h in result.hits}), len(result.hits))

    def test_simulated_clean_and_lightly_wrong_performances_are_found(self):
        rng = random.Random(7)
        found = total = 0
        for _ in range(60):
            row = rng.randrange(self.index.n_settings)
            part = excerpt(rng, self.index.intervals_of(row), 16)
            if part is None:
                continue
            total += 1
            played = untimed_performance(rng, part, Noise.level(0.03))
            hits = self.recogniser.recognise(recognise.untimed_query(played), top=5).hits
            found += int(self.index.tune_id[row]) in [h.tune_id for h in hits]
        self.assertGreaterEqual(found / total, 0.9)

    def test_reference_scores_are_the_best_alignment_with_every_whole_setting(self):
        from tunes.align import best_local, best_local_notes

        rng = random.Random(4)
        plain = recognise.Recogniser(self.index, note_moves=False)
        for chunk in (50, 400, 2_000_000):  # many chunks, a few, one
            for _ in range(4):
                row = rng.randrange(self.index.n_settings)
                part = excerpt(rng, self.index.intervals_of(row), 14)
                played = untimed_performance(rng, part, Noise.level(0.1))
                query = recognise.untimed_query(played)
                scores = self.recogniser.reference_scores(query, chunk=chunk)
                plain_scores = plain.reference_scores(query, chunk=chunk)
                self.assertEqual(len(scores), self.index.n_settings)
                q = recognise.symbols(query.intervals)
                for r in range(self.index.n_settings):
                    intervals = self.index.intervals_of(r)
                    sub = self.recogniser.table[
                        q[:, None], recognise.symbols(intervals)[None, :]
                    ]
                    gap = round(recognise.GAP_BITS * recognise.UNIT)
                    self.assertEqual(
                        plain_scores[r],
                        best_local(sub, gap).score / recognise.UNIT,
                        (chunk, r),
                    )
                    moves = self.recogniser.note_moves_of(query.intervals, q, intervals)
                    self.assertEqual(
                        scores[r],
                        best_local_notes(sub, gap, moves).score / recognise.UNIT,
                        (chunk, r),
                    )
                self.assertTrue(
                    np.all(scores >= plain_scores)
                )  # more ways to align can only score higher

    def test_the_best_reference_score_is_the_setting_the_phrase_came_from(self):
        rng = random.Random(9)
        for _ in range(10):
            row = rng.randrange(self.index.n_settings)
            part = excerpt(rng, self.index.intervals_of(row), 12)
            scores = self.recogniser.reference_scores(
                recognise.untimed_query(pitches(part, 60))
            )
            self.assertEqual(
                int(self.index.tune_id[int(scores.argmax())]),
                int(self.index.tune_id[row]),
            )

    def test_reference_scores_of_an_empty_query_or_index_are_zero(self):
        self.assertEqual(
            float(self.recogniser.reference_scores(recognise.untimed_query([])).sum()),
            0.0,
        )
        empty = recognise.Recogniser(self.index.subset([]))
        self.assertEqual(
            len(
                empty.reference_scores(
                    recognise.untimed_query([60, 62, 64, 65, 67, 69, 71])
                )
            ),
            0,
        )

    def test_the_scoring_table_is_symmetric_and_rewards_rare_intervals_more(self):
        table = recognise.interval_table(self.index.interval)
        self.assertTrue(np.array_equal(table, table.T))
        c = recognise.CLIP_INTERVAL
        step, leap = table[c + 2, c + 2], table[c + 9, c + 9]
        self.assertGreater(step, 0)
        self.assertGreater(leap, step)
        self.assertLess(table[c + 2, c + 9], 0)

    def test_the_build_command_makes_an_index_from_csv_files(self):
        with tempfile.TemporaryDirectory() as d:
            bars, tunes, sources = (
                os.path.join(d, n) for n in ("bars.npz", "tunes.csv", "sources.csv")
            )
            self.store.save(bars)
            with open(tunes, "w", encoding="utf-8") as f:
                f.write(
                    "tune_id,setting_id,name\n"
                    + "".join(f"{100 + t},{t + 1},Tune {t}\n" for t in range(3))
                )
            with open(sources, "w", encoding="utf-8") as f:
                f.write(
                    "setting_id,tune_id,transcriber\n1,100,Transcribed by AB <ab@example.org>\n"
                )
            out = os.path.join(d, "index.npz")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    recognise.main(
                        [
                            "build",
                            bars,
                            tunes,
                            out,
                            "--sources",
                            sources,
                            "--attribution",
                            "thanks",
                        ]
                    ),
                    0,
                )
            index = qindex.QueryIndex.load(out)
            self.assertEqual(
                (index.name_of(101), str(index.credit[0]), index.info["attribution"]),
                ("Tune 1", "AB", "thanks"),
            )


class QueryCommandTests(unittest.TestCase):
    """``tune-recognition query INDEX ...``: the notes of a phrase typed as text."""

    NAMES = "C C# D D# E F F# G G# A A# B".split()

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        data, names, credits = build(tunes=30, seed=3)
        cls.index_path = os.path.join(cls.tmp.name, "index.npz")
        qindex.QueryIndex.from_store(data, names, credits, {"source": "test tunes"}).save(
            cls.index_path
        )
        # the first three bars of "Tune 5"
        cls.phrase = "|".join(melody(3000 + 5)[:3])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ask(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(recognise.main(["query", self.index_path, *args]), 0)
        return out.getvalue()

    def test_a_phrase_in_abc_finds_its_tune(self):
        top = self.ask("--abc", self.phrase, "--top", "3").splitlines()[0]
        self.assertIn("Tune 5", top)

    def test_the_same_phrase_as_names_or_as_numbers_gives_the_same_answer(self):
        pitches = abc_pitches(self.phrase)
        names = [self.NAMES[p % 12] + str(p // 12 - 1) for p in pitches]
        by_abc = self.ask("--abc", self.phrase)
        self.assertEqual(self.ask(*names), by_abc)
        self.assertEqual(self.ask(*[str(p) for p in pitches]), by_abc)

    def test_too_few_notes_are_said_so(self):
        self.assertIn("play at least", self.ask("D", "E"))

    def test_the_key_of_an_abc_phrase_counts(self):
        in_g = self.ask("--abc", "F G A B c d e f", "--key", "Gmajor")
        in_c = self.ask("--abc", "^F G A B c d e ^f")
        self.assertEqual(in_g, in_c)

    def test_a_query_needs_notes_or_abc_and_says_what_is_wrong_with_a_word(self):
        for args, message in (
            ((), "one of them"),
            (("D", "--abc", "D E"), "one of them"),
            (("D", "Hm"), "not a note"),
            (("--abc", "D E", "--key", "Hmajor"), "Hmajor"),
        ):
            with self.subTest(args):
                with self.assertRaises(SystemExit) as caught:
                    recognise.main(["query", self.index_path, *args])
                self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()


class RhythmBitsTests(unittest.TestCase):
    prior = np.array([0.6, 0.3, 0.05, 0.05])

    def bits(self, played, written, **kw):
        return recognise.rhythm_bits(
            np.asarray(played, dtype=float), np.asarray(written), self.prior, **kw
        )

    def test_notes_that_last_what_they_are_written_for_are_evidence_and_the_rare_ones_more_so(
        self,
    ):
        self.assertGreater(self.bits([1, 1, 1, 1], [1, 1, 1, 1]), 0)
        self.assertGreater(
            self.bits([4, 4], [4, 4]), self.bits([1, 1], [1, 1])
        )  # a long note is rarer than an eighth
        self.assertGreater(self.bits([2, 2], [2, 2]), self.bits([1, 1], [1, 1]))

    def test_notes_that_last_something_else_cost_but_never_more_than_the_floor_each(
        self,
    ):
        wrong = self.bits([1, 1, 1], [2, 2, 2], floor=1.5)
        self.assertLess(wrong, 0)
        self.assertGreaterEqual(wrong, -3 * 1.5 - 1e-9)
        self.assertGreater(self.bits([1, 1, 1], [4, 4, 4], floor=0.5), -3 * 0.5 - 1e-9)

    def test_a_slightly_off_length_is_worth_less_than_an_exact_one_and_a_wider_sigma_forgives_more(
        self,
    ):
        self.assertLess(self.bits([1.2] * 4, [1] * 4), self.bits([1.0] * 4, [1] * 4))
        self.assertGreater(
            self.bits([1.5] * 4, [1] * 4, sigma=0.6),
            self.bits([1.5] * 4, [1] * 4, sigma=0.15),
        )  # nearer a two than a one

    def test_the_tempo_may_be_fitted_within_limits_for_a_fee(self):
        slow = [1.45] * 6  # the pulse was taken too short: every eighth looks 1.45
        self.assertGreater(
            self.bits(slow, [1] * 6, fit=0.6, fit_cost=1.0), self.bits(slow, [1] * 6)
        )
        exact = self.bits([1.0] * 6, [1] * 6)
        self.assertAlmostEqual(
            self.bits([1.0] * 6, [1] * 6, fit=0.6, fit_cost=1.0), exact - 1.0
        )  # the fee, and nothing moved
        self.assertLess(
            self.bits([4.0] * 6, [1] * 6, fit=0.2),
            self.bits([4.0] * 6, [1] * 6, fit=1.5),
        )  # a small limit cannot explain a factor of four

    def test_nothing_played_nothing_said(self):
        self.assertEqual(self.bits([], []), 0.0)


class RhythmTests(unittest.TestCase):
    """Three tunes with the same pitches in the same order and different rhythms: only the rhythm tells them apart."""

    patterns = {1: (2, 1, 1, 1, 1, 2), 2: (1, 1, 1, 1, 2, 2), 3: (1, 2, 1, 2, 1, 1)}

    @classmethod
    def setUpClass(cls):
        rng = random.Random(11)
        notes = []
        while len(notes) < 24:  # 4 bars of 6 notes, no pitch twice in a row
            n = rng.choice("GABcdefga")
            if not notes or notes[-1] != n:
                notes.append(n)
        cls.pitch_names = notes
        builder = store.StoreBuilder()
        for tune, pattern in cls.patterns.items():
            bars = []
            for b in range(4):
                bars.append(
                    "".join(
                        n + ("" if d == 1 else str(d))
                        for n, d in zip(notes[6 * b : 6 * b + 6], pattern)
                    )
                )
            builder.add(
                tune,
                tune,
                "4/4",
                "reel",
                "Gmajor",
                parse_abc("|".join(bars) + "|", "Gmajor", "4/4"),
            )
        cls.index = qindex.QueryIndex.from_store(
            builder.build(),
            {t: f"Tune {t}" for t in cls.patterns},
            {t: "" for t in cls.patterns},
        )
        cls.recogniser = recognise.Recogniser(cls.index)
        row = int(np.flatnonzero(cls.index.tune_id == 1)[0])
        cls.played = pitches(cls.index.intervals_of(row)[:15], 60)  # 16 notes of the tune

    def query_and_rhythm(self, tune: int, pulse: float = 0.16, scale: float = 1.0):
        pattern = self.patterns[tune]
        eighths = np.array([pattern[k % 6] for k in range(len(self.played))], dtype=float)
        q = recognise.untimed_query(self.played)
        return q, recognise.Rhythm(eighths * pulse * scale, pulse, 0.25)

    def test_without_rhythm_the_three_tunes_tie_and_with_it_the_tune_whose_rhythm_was_played_wins(
        self,
    ):
        q, _ = self.query_and_rhythm(1)
        plain = self.recogniser.recognise(q, top=3)
        self.assertEqual(len({h.score for h in plain.hits}), 1)
        self.assertEqual(plain.tied, 3)
        for tune in (1, 2, 3):
            q, rhythm = self.query_and_rhythm(tune)
            result = self.recogniser.recognise(q, top=3, rhythm=rhythm)
            self.assertEqual(result.hits[0].tune_id, tune)
            self.assertGreater(result.hits[0].rhythm, 0)
            self.assertGreater(result.hits[0].score, result.hits[1].score + 5)
            self.assertEqual(result.tied, 1)
            self.assertAlmostEqual(
                result.hits[0].score - result.hits[0].rhythm, plain.hits[0].score
            )  # the pitches' share is the same

    def test_the_tempo_is_not_the_rhythm(self):
        _, fast = self.query_and_rhythm(2, pulse=0.12)
        _, slow = self.query_and_rhythm(2, pulse=0.25)
        q = recognise.untimed_query(self.played)
        for rhythm in (
            fast,
            slow,
        ):  # the pulse says what an eighth lasts: the same playing, another speed
            self.assertEqual(
                self.recogniser.recognise(q, top=3, rhythm=rhythm).hits[0].tune_id, 2
            )

    def test_a_pulse_that_is_off_is_fitted_but_a_wrong_rhythm_is_not_forgiven(self):
        q, off = self.query_and_rhythm(
            2, pulse=0.16, scale=1.35
        )  # the tempo was read 35 % too slow
        result = self.recogniser.recognise(q, top=3, rhythm=off)
        self.assertEqual(result.hits[0].tune_id, 2)
        self.assertGreater(result.hits[0].rhythm, 0)

    def test_rhythm_changes_the_score_and_the_ranking_but_not_what_is_a_candidate(self):
        q, rhythm = self.query_and_rhythm(3)
        plain = self.recogniser.recognise(q, top=10)
        timed = self.recogniser.recognise(q, top=10, rhythm=rhythm)
        self.assertEqual({h.tune_id for h in plain.hits}, {h.tune_id for h in timed.hits})
        self.assertEqual(plain.candidates, timed.candidates)

    def test_the_lengths_must_be_those_of_the_notes_that_count(self):
        q, rhythm = self.query_and_rhythm(1)
        with self.assertRaises(ValueError):
            self.recogniser.recognise(
                q, rhythm=recognise.Rhythm(rhythm.durations[:-1], rhythm.pulse)
            )

    def test_no_rhythm_no_bits(self):
        q, _ = self.query_and_rhythm(1)
        self.assertTrue(all(h.rhythm == 0.0 for h in self.recogniser.recognise(q).hits))


class MergeTests(unittest.TestCase):
    """
    Two collections whose tune ids and setting ids collide, with different tune types and their own link and notice.
    """

    @classmethod
    def setUpClass(cls):
        def part(seed, types, label, link, notice):
            builder = store.StoreBuilder()
            names, credits = {}, {}
            for t in range(6):  # the same ids in both: tune 1..6, setting 1..6
                builder.add(
                    1 + t,
                    1 + t,
                    "4/4",
                    types[t % len(types)],
                    "Gmajor",
                    parse_abc("|".join(melody(seed * 100 + t)) + "|", "Gmajor", "4/4"),
                )
                names[1 + t] = f"{label} tune {t}"
                credits[1 + t] = f"{label} transcriber {t}"
            return qindex.QueryIndex.from_store(
                builder.build(),
                names,
                credits,
                {"source": label, "attribution": notice, "link_template": link},
            )

        cls.a = part(
            1,
            ("reel", "jig"),
            "Alpha",
            "https://alpha.example/tunes/{tune_id}",
            "Alpha data (licence A).",
        )
        cls.b = part(
            2,
            ("hornpipe", "reel"),
            "Beta",
            "https://beta.example/{tune_id}",
            "Beta data (licence B).",
        )
        cls.merged = qindex.QueryIndex.merge([cls.a, cls.b])

    def test_every_setting_and_note_is_there_and_the_ids_do_not_collide(self):
        m = self.merged
        self.assertEqual(
            (m.n_settings, m.n_notes),
            (self.a.n_settings + self.b.n_settings, self.a.n_notes + self.b.n_notes),
        )
        self.assertEqual(m.n_tunes, self.a.n_tunes + self.b.n_tunes)
        self.assertEqual(len(set(m.setting_id.tolist())), m.n_settings)
        self.assertTrue(
            np.array_equal(m.tune_id[: self.a.n_settings], self.a.tune_id)
        )  # the first part keeps its ids
        self.assertTrue(
            np.array_equal(m.setting_id[: self.a.n_settings], self.a.setting_id)
        )
        self.assertEqual(m.sources()[1]["tune_id_offset"], int(self.a.tune_id.max()) + 1)
        self.assertEqual(
            m.sources()[1]["setting_id_offset"], int(self.a.setting_id.max()) + 1
        )

    def test_the_notes_of_every_setting_are_unchanged(self):
        for k, part in enumerate((self.a, self.b)):
            base = 0 if k == 0 else self.a.n_settings
            for r in range(part.n_settings):
                self.assertTrue(
                    np.array_equal(
                        self.merged.intervals_of(base + r), part.intervals_of(r)
                    )
                )
                self.assertTrue(
                    np.array_equal(self.merged.bars_of(base + r), part.bars_of(r))
                )
                self.assertEqual(self.merged.a["credit"][base + r], part.a["credit"][r])
                self.assertEqual(self.merged.type_of(base + r), part.type_of(r))
                self.assertEqual(self.merged.meter_of(base + r), part.meter_of(r))

    def test_names_follow_the_tunes_and_types_are_united(self):
        offset = self.merged.sources()[1]["tune_id_offset"]
        self.assertEqual(self.merged.name_of(1), "Alpha tune 0")
        self.assertEqual(self.merged.name_of(1 + offset), "Beta tune 0")
        self.assertEqual(set(self.merged.types()), {"reel", "jig", "hornpipe"})
        self.assertTrue(self.merged.type_rows("hornpipe")[self.a.n_settings :].any())
        self.assertFalse(self.merged.type_rows("hornpipe")[: self.a.n_settings].any())

    def test_collections_keep_their_labels_notices_and_link_templates(self):
        m = self.merged
        self.assertEqual([s["source"] for s in m.sources()], ["Alpha", "Beta"])
        self.assertEqual(m.info["source"], "Alpha, Beta")
        self.assertEqual(
            m.info["attribution"], "Alpha data (licence A). Beta data (licence B)."
        )
        self.assertEqual(
            m.source.tolist(), [0] * self.a.n_settings + [1] * self.b.n_settings
        )

    def test_labels_can_be_replaced_and_must_fit(self):
        m = qindex.QueryIndex.merge([self.a, self.b], ["First", None])
        self.assertEqual([s["source"] for s in m.sources()], ["First", "Beta"])
        with self.assertRaises(ValueError):
            qindex.QueryIndex.merge([self.a, self.b], ["only one"])
        with self.assertRaises(ValueError):
            qindex.QueryIndex.merge([])

    def test_a_phrase_finds_its_tune_in_either_collection_and_says_which(self):
        recogniser = recognise.Recogniser(self.merged)
        for part, base, tune_offset, label in (
            (self.a, 0, 0, "Alpha"),
            (
                self.b,
                self.a.n_settings,
                self.merged.sources()[1]["tune_id_offset"],
                "Beta",
            ),
        ):
            row = 3
            played = pitches(excerpt(random.Random(5), part.intervals_of(row), 14), 62)
            hit = recogniser.recognise(recognise.untimed_query(played)).hits[0]
            self.assertEqual(hit.tune_id, int(part.tune_id[row]) + tune_offset)
            self.assertEqual(self.merged.sources()[hit.source]["source"], label)
            self.assertEqual(hit.ops, "m" * 14)

    def test_a_merge_can_be_merged_again_and_the_offsets_add_up(self):
        c = qindex.QueryIndex.merge(
            [self.merged, self.a], [None, "Gamma"]
        )  # a merged index + another collection
        self.assertEqual([s["source"] for s in c.sources()], ["Alpha", "Beta", "Gamma"])
        self.assertEqual(
            c.sources()[1]["tune_id_offset"], self.merged.sources()[1]["tune_id_offset"]
        )
        self.assertEqual(
            c.sources()[2]["tune_id_offset"], int(self.merged.tune_id.max()) + 1
        )
        self.assertEqual(len(set(c.tune_id.tolist())), c.n_tunes)
        self.assertEqual(c.source.tolist(), [0] * 6 + [1] * 6 + [2] * 6)

    def test_a_part_that_is_a_merge_is_named_once_in_the_header_line(self):
        library = qindex.QueryIndex.merge([self.a, self.b])
        library.info["source"] = (
            "The Library (2 sources)"  # what a builder of many collections says about its index
        )
        c = qindex.QueryIndex.merge([self.a, library], [None, ""])
        self.assertEqual(c.info["source"], "Alpha, The Library (2 sources)")
        self.assertEqual(
            [s["source"] for s in c.sources()], ["Alpha", "Alpha", "Beta"]
        )  # every collection keeps its own label
        d = qindex.QueryIndex.merge(
            [self.a, library], [None, "Library"]
        )  # or the label asked for names the group
        self.assertEqual(d.info["source"], "Alpha, Library")
        self.assertEqual(
            [s["source"] for s in d.sources()], ["Alpha", "Alpha", "Beta"]
        )  # a label does not rename the collections of a merge

    def test_save_load_subset_keep_the_collections(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "merged.npz")
            self.merged.save(path)
            loaded = qindex.QueryIndex.load(path)
            self.assertTrue(loaded.equals(self.merged))
            self.assertEqual(loaded.sources(), self.merged.sources())
        sub = self.merged.subset([1, 8])
        self.assertEqual(sub.source.tolist(), [0, 1])
        self.assertEqual(len(sub.sources()), 2)

    def test_an_index_of_one_collection_is_its_own_source_and_old_files_have_none_listed(
        self,
    ):
        self.assertEqual(self.a.sources()[0]["source"], "Alpha")
        self.assertEqual(self.a.sources()[0]["tune_id_offset"], 0)
        self.assertEqual(set(self.a.source.tolist()), {0})
        single = qindex.QueryIndex.merge([self.a])
        self.assertEqual(single.n_settings, self.a.n_settings)
        self.assertTrue(np.array_equal(single.tune_id, self.a.tune_id))

    def test_a_setting_that_names_a_collection_the_info_does_not_describe_is_refused(
        self,
    ):
        arrays = {**self.a.a, "source": np.full(self.a.n_settings, 3, dtype=np.uint16)}
        with self.assertRaises(ValueError):
            qindex.QueryIndex(arrays, self.a.info)

    def test_the_merge_command_and_the_info_command(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, out = (os.path.join(d, n) for n in ("a.npz", "b.npz", "both.npz"))
            self.a.save(a)
            self.b.save(b)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(
                    recognise.main(
                        ["merge", out, a, b, "--label", "One", "--label", "Two"]
                    ),
                    0,
                )
            self.assertIn("12 tunes, 12 settings", printed.getvalue())
            merged = qindex.QueryIndex.load(out)
            self.assertEqual([s["source"] for s in merged.sources()], ["One", "Two"])
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                recognise.main(["info", out])
            text = printed.getvalue()
            self.assertIn("[0] One: 6 tunes, 6 settings", text)
            self.assertIn("[1] Two: 6 tunes, 6 settings", text)
            with self.assertRaises(SystemExit):
                recognise.main(["merge", out, a, b, "--label", "only one"])


class MergeLabelTests(unittest.TestCase):
    def setUp(self):
        def part(types, meters):
            builder = store.StoreBuilder()
            for t, (kind, meter) in enumerate(zip(types, meters)):
                builder.add(
                    1 + t,
                    1 + t,
                    meter,
                    kind,
                    "Gmajor",
                    parse_abc("|".join(melody(50 + t)) + "|", "Gmajor", "4/4"),
                )
            return qindex.QueryIndex.from_store(
                builder.build(),
                {1 + t: f"T{t}" for t in range(len(types))},
                None,
                {"source": "x"},
            )

        self.a = part(("reel", "jig", "slip jig"), ("4/4", "6/8", "9/8"))
        self.b = part(("double jig", "slipjig", "reel", ""), ("6/8", "9/8", "C|", "C"))

    def test_types_and_meters_can_be_renamed_before_they_are_united(self):
        m = qindex.QueryIndex.merge(
            [self.a, self.b],
            None,
            {"double jig": "jig", "slipjig": "slip jig"},
            {"C|": "4/4", "C": "4/4"},
        )
        self.assertEqual(
            [m.type_of(r) for r in range(m.n_settings)],
            ["reel", "jig", "slip jig", "jig", "slip jig", "reel", ""],
        )
        self.assertEqual(
            [m.meter_of(r) for r in range(m.n_settings)],
            ["4/4", "6/8", "9/8", "6/8", "9/8", "4/4", "4/4"],
        )
        self.assertEqual(
            sorted(m.a["types"].tolist()), sorted(set(m.a["types"].tolist()))
        )  # each label once
        self.assertEqual(set(m.types()), {"reel", "jig", "slip jig"})
        self.assertEqual(int(m.type_rows("jig").sum()), 2)

    def test_without_a_map_the_labels_stay_apart(self):
        m = qindex.QueryIndex.merge([self.a, self.b])
        self.assertEqual(
            {"jig", "double jig", "slipjig", "slip jig"} <= set(m.types()), True
        )

    def test_the_command_takes_maps(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, out = (os.path.join(d, n) for n in ("a.npz", "b.npz", "both.npz"))
            self.a.save(a)
            self.b.save(b)
            with contextlib.redirect_stdout(io.StringIO()):
                recognise.main(
                    [
                        "merge",
                        out,
                        a,
                        b,
                        "--type-map",
                        "double jig=jig",
                        "--meter-map",
                        "C|=4/4",
                    ]
                )
            m = qindex.QueryIndex.load(out)
            self.assertIn("jig", m.types())
            self.assertNotIn("double jig", m.types())
            self.assertIn("C", m.a["meters"].tolist())  # not mapped
            with self.assertRaises(SystemExit):
                recognise.main(["merge", out, a, b, "--type-map", "no equals sign"])
