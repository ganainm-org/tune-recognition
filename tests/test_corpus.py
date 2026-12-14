import contextlib
import csv
import io
import os
import random
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from tunes import recognise
from tunes.sim import corpus
from tunes.search import qindex
from tunes.sim import synth
from tunes.sim.perform import excerpt, pitches
from tunes.sim.synth import TUNE_ID_BASE, TYPES, GenConfig, key_choices

KEYS = key_choices()


def base_tunes(n=300, seed=5):
    return corpus.random_walk_tunes(n, seed)


def bar_slots(bar):
    return sum(e[2] for e in bar.events)


class RandomWalkTests(unittest.TestCase):
    def test_tunes_are_deterministic_and_well_formed(self):
        a, b = base_tunes(40), base_tunes(40)
        self.assertEqual([t.parts for t in a], [t.parts for t in b])
        self.assertNotEqual(base_tunes(40, seed=6)[0].parts, a[0].parts)
        for tune in a:
            self.assertEqual(len(tune.parts), 2)
            for part in tune.parts:
                self.assertEqual(len(part), 8)
                self.assertTrue(
                    all(bar_slots(bar) == TYPES[tune.kind][1] for bar in part)
                )
        self.assertGreater(len({t.kind for t in a}), 2)
        self.assertEqual([t.family for t in a], list(range(40)))

    def test_a_tune_does_not_depend_on_how_many_are_made(self):
        self.assertEqual(base_tunes(10)[7].parts, base_tunes(30)[7].parts)
        self.assertEqual(
            corpus.random_walk_tunes(5, 5, first=7)[0].parts, base_tunes(30)[7].parts
        )


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = base_tunes(400)
        cls.model = corpus.MelodyModel.fit(cls.train, min_count=2, order=3)

    def test_the_model_knows_the_types_with_enough_tunes(self):
        kinds = self.model.kinds()
        self.assertIn("reel", kinds)
        self.assertIn("jig", kinds)
        self.assertEqual(
            self.model.trained["reel"], sum(t.kind == "reel" for t in self.train)
        )
        for kind in kinds:
            low, high = self.model.ranges[kind]
            self.assertLess(low, high)

    def test_written_tunes_have_full_bars_in_the_range_of_the_training_tunes(self):
        tunes = self.model.tunes(60, 1, KEYS)
        self.assertEqual([t.family for t in tunes], list(range(60)))
        for tune in tunes:
            low, high = self.model.ranges[tune.kind]
            self.assertIn(tune.kind, self.model.kinds())
            self.assertEqual(len(tune.parts), 2)
            for part in tune.parts:
                self.assertEqual(len(part), 8)
                self.assertEqual(
                    part[4], part[0]
                )  # the first half of the phrase again, as the generator does
                for bar in part:
                    self.assertEqual(bar_slots(bar), TYPES[tune.kind][1])
                    for degree, chromatic, _ in bar.events:
                        self.assertEqual(chromatic, 0)
                        if degree is not None:
                            self.assertTrue(
                                low <= degree <= high, (tune.kind, degree, low, high)
                            )

    def test_tunes_are_deterministic_and_independent_of_their_number(self):
        a, b = self.model.tunes(30, 4, KEYS), self.model.tunes(30, 4, KEYS)
        self.assertEqual([t.parts for t in a], [t.parts for t in b])
        self.assertNotEqual(self.model.tunes(30, 5, KEYS)[0].parts, a[0].parts)
        self.assertEqual(self.model.tunes(5, 4, KEYS)[3].parts, a[3].parts)

    def test_a_higher_order_brings_back_more_of_the_training_tunes(self):
        train_index = corpus.build_index(base_tunes(400), 1, 1)
        low = corpus.MelodyModel.fit(self.train, 2, 1)
        high = corpus.MelodyModel.fit(self.train, 2, 6)
        overlaps = []
        for model in (low, high):
            index = corpus.build_index(model.tunes(300, 2, KEYS), 1, 1)
            overlaps.append(corpus.phrase_overlap(index, train_index, 8))
        self.assertLess(overlaps[0], overlaps[1])

    def test_a_model_without_enough_tunes_cannot_write(self):
        few = corpus.MelodyModel.fit(base_tunes(10), 2, 2)
        self.assertEqual(few.kinds(), [])
        with self.assertRaises(ValueError):
            few.tunes(3, 1, KEYS)


class SharingTests(unittest.TestCase):
    def test_shared_phrases_are_copied_verbatim_from_another_tune_of_the_type(self):
        tunes = base_tunes(150)
        before = [[list(p) for p in t.parts] for t in tunes]
        done = corpus.share_phrases(tunes, 0.5, 3)
        self.assertGreater(done, 20)
        self.assertLessEqual(done, 80)
        changed = 0
        for tune, old in zip(tunes, before):
            if tune.parts[-1] != old[-1]:
                changed += 1
                pieces = [b for b, o in zip(tune.parts[-1], old[-1]) if b != o]
                donors = [d for d in tunes if d is not tune and d.kind == tune.kind]
                self.assertTrue(any(all(b in d.parts[0] for b in pieces) for d in donors))
            self.assertEqual(tune.parts[0], old[0])
            self.assertEqual(len(tune.parts[-1]), 8)
        self.assertEqual(changed, done)
        self.assertEqual(corpus.share_phrases(base_tunes(50), 0.0, 3), 0)

    def test_variants_are_mutated_copies_of_an_earlier_tune(self):
        tunes = base_tunes(150)
        originals = [t.parts for t in tunes]
        cfg = GenConfig(families=150, seed=5)
        done = corpus.make_variants(tunes, 0.4, 7, cfg, KEYS)
        self.assertGreater(done, 30)
        self.assertEqual(
            tunes[0].parts, originals[0]
        )  # the first tune has nothing to be a variant of
        self.assertEqual([t.family for t in tunes], list(range(150)))
        variants = [i for i, t in enumerate(tunes) if t.parts != originals[i]]
        self.assertEqual(len(variants), done)
        for i in variants:
            bars = [b for part in tunes[i].parts for b in part]
            best = max(
                sum(b in {x for part in tunes[j].parts for x in part} for b in bars)
                for j in range(i)
                if tunes[j].kind == tunes[i].kind
            )
            self.assertGreaterEqual(best / len(bars), 0.5)
        self.assertEqual(corpus.make_variants(base_tunes(50), 0.0, 7, cfg, KEYS), 0)


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tunes = base_tunes(60)
        cls.index = corpus.build_index(cls.tunes, 2, 3)

    def test_every_tune_has_one_to_three_settings_and_a_name(self):
        index = self.index
        self.assertEqual(index.n_tunes, 60)
        counts = [len(index.rows_of_tune(t)) for t in index.tune_ids]
        self.assertTrue(1 <= min(counts) and max(counts) <= 3)
        self.assertGreater(max(counts), 1)
        self.assertEqual(
            sorted(int(t) for t in index.tune_ids),
            [TUNE_ID_BASE + i for i in range(60)],
        )
        self.assertEqual(index.name_of(TUNE_ID_BASE + 7), "Corpus 00007")
        self.assertEqual(len(set(int(s) for s in index.setting_id)), index.n_settings)
        self.assertIn("not real", index.info["source"])

    def test_the_first_setting_is_the_tune_as_written(self):
        # every written bar once, rests skipped, a repeated pitch is not an onset: the intervals the store keeps.
        # (A second ending is entered from the last note as *played*, the first ending's neighbour is not that: only
        # tunes without endings follow the written order note by note.)
        plain = [n for n, t in enumerate(self.tunes) if not any(t.voltas)]
        self.assertGreaterEqual(len(plain), 10)
        for number in plain[:12]:
            tune = self.tunes[number]
            row = int(self.index.rows_of_tune(TUNE_ID_BASE + number)[0])
            written = [
                synth.degree_pitch(tune.key, e[0], e[1])
                for part in tune.parts
                for bar in part
                for e in bar.events
                if e[0] is not None
            ]
            onsets = [p for k, p in enumerate(written) if k == 0 or p != written[k - 1]]
            self.assertEqual(
                [int(x) for x in self.index.intervals_of(row)],
                [int(x) for x in np.diff(onsets)],
                number,
            )

    def test_the_index_is_deterministic_and_ids_of_two_corpora_do_not_meet(self):
        again = corpus.build_index(base_tunes(60), 2, 3)
        self.assertTrue(again.equals(self.index))
        outside = corpus.build_index(
            base_tunes(20, seed=99), 2, 1, corpus.OUTSIDE_ID_BASE, "Outside"
        )
        self.assertFalse(
            set(int(t) for t in outside.tune_id) & set(int(t) for t in self.index.tune_id)
        )
        self.assertFalse(
            set(int(s) for s in outside.setting_id)
            & set(int(s) for s in self.index.setting_id)
        )
        self.assertEqual(outside.n_settings, 20)

    def test_a_phrase_of_a_corpus_tune_is_recognised(self):
        recogniser = recognise.Recogniser(self.index)
        rng = random.Random(8)
        found = 0
        for _ in range(30):
            row = rng.randrange(self.index.n_settings)
            part = excerpt(rng, self.index.intervals_of(row), 14)
            hits = recogniser.recognise(
                recognise.untimed_query(pitches(part, 62)), top=5
            ).hits
            found += int(self.index.tune_id[row]) in [h.tune_id for h in hits]
        self.assertGreaterEqual(found, 27)


class WindowStatsTests(unittest.TestCase):
    def test_a_window_in_two_tunes_counts_but_a_repeat_within_one_tune_does_not(self):
        tune = base_tunes(1)[0]
        alone = corpus.build_index([tune], 1, 3)
        self.assertEqual(
            corpus.shared_windows(alone, 6), 0.0
        )  # its settings and its repeated phrases are one tune
        twin = corpus.build_index([tune, replace(tune, family=1)], 1, 1)
        self.assertEqual(corpus.shared_windows(twin, 6), 1.0)
        strangers = corpus.build_index(base_tunes(2, seed=11), 1, 1)
        self.assertLess(corpus.shared_windows(strangers, 8), 0.2)

    def test_shared_windows_grow_with_the_size_of_the_index(self):
        small = corpus.shared_windows(corpus.build_index(base_tunes(30), 1, 1), 6)
        large = corpus.shared_windows(corpus.build_index(base_tunes(300), 1, 1), 6)
        self.assertLess(small, large)

    def test_phrase_overlap(self):
        index = corpus.build_index(base_tunes(40), 1, 1)
        other = corpus.build_index(base_tunes(40, seed=77), 1, 1)
        self.assertEqual(corpus.phrase_overlap(index, index, 7), 1.0)
        self.assertLess(corpus.phrase_overlap(index, other, 8), 0.2)
        empty = index.subset([])
        self.assertEqual(corpus.phrase_overlap(empty, index, 7), 0.0)
        self.assertEqual(corpus.shared_windows(empty, 7), 0.0)


def as_collection(directory):
    """The ``tunes.csv`` of a synthetic corpus as ``--base`` reads it: modes the way a collection writes them (G, Em, Ador)."""
    short = {"major": "", "minor": "m", "dorian": "dor", "mixolydian": "mix"}
    path = os.path.join(directory, "collection.csv")
    with open(os.path.join(directory, "tunes.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for long, abbreviation in short.items():
            if row["mode"].endswith(long):
                row["mode"] = row["mode"][: -len(long)] + abbreviation
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


class CommandTests(unittest.TestCase):
    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(corpus.main(list(args)), 0)
        return out.getvalue()

    def test_walk_writes_a_corpus_and_an_outside_set(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.npz")
            text = self.run_main(
                "walk", path, "--tunes", "40", "--outside", "10", "--seed", "3"
            )
            index, outside = qindex.QueryIndex.load(path), qindex.QueryIndex.load(
                os.path.join(d, "c.outside.npz")
            )
            self.assertEqual((index.n_tunes, outside.n_tunes), (40, 10))
            self.assertFalse(
                set(int(t) for t in index.tune_ids)
                & set(int(t) for t in outside.tune_ids)
            )
            self.assertEqual(index.info["corpus"]["kind"], "walk")
            self.assertIn("40 tunes", text)
            # the outside tunes are not the corpus tunes: none of their phrases is a whole tune of the corpus
            self.assertLess(corpus.phrase_overlap(outside, index, 8), 0.5)
            stats = self.run_main(
                "stats", path, "--reference", os.path.join(d, "c.outside.npz")
            )
            self.assertIn("windows of 8 intervals", stats)
            self.assertIn("reference", stats)
            self.run_main(
                "walk", os.path.join(d, "none.npz"), "--tunes", "10", "--outside", "0"
            )
            self.assertFalse(os.path.exists(os.path.join(d, "none.outside.npz")))

    def test_model_learns_from_a_collection_and_holds_tunes_out(self):
        with tempfile.TemporaryDirectory() as d:
            made = synth.generate_corpus(
                GenConfig(
                    families=300,
                    max_settings=1,
                    seed=2,
                    noise=0.2,
                    written_out_rate=0.0,
                )
            )
            synth.write_corpus(made, d)
            path = os.path.join(d, "m.npz")
            self.run_main(
                "model",
                path,
                "--base",
                as_collection(d),
                "--tunes",
                "50",
                "--outside",
                "12",
                "--order",
                "3",
            )
            index, outside = qindex.QueryIndex.load(path), qindex.QueryIndex.load(
                os.path.join(d, "m.outside.npz")
            )
            self.assertEqual((index.n_tunes, outside.n_tunes), (50, 12))
            self.assertEqual(index.info["corpus"]["kind"], "model")
            self.assertTrue(all(t >= TUNE_ID_BASE for t in index.tune_ids))
            self.assertTrue(
                all(corpus.OUTSIDE_ID_BASE <= t < TUNE_ID_BASE for t in outside.tune_ids)
            )

    def test_a_base_that_is_too_small_is_explained_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            synth.write_corpus(
                synth.generate_corpus(GenConfig(families=10, max_settings=1, seed=2)), d
            )
            with self.assertRaises(SystemExit) as caught:
                self.run_main(
                    "model",
                    os.path.join(d, "m.npz"),
                    "--base",
                    as_collection(d),
                    "--tunes",
                    "10",
                    "--outside",
                    "2",
                )
            self.assertIn("at least 20 of one tune type", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
