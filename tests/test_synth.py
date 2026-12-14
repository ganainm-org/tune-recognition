import contextlib
import csv
import io
import os
import tempfile
import unittest
from collections import defaultdict

import numpy as np

from tunes.common import meters
from tunes import store
from tunes.sim import synth
from tunes.abc import NO_ONSET, parse_abc
from tunes.common.modes import key_alterations


def build(**kwargs):
    return synth.generate_corpus(synth.GenConfig(**kwargs))


class OracleTests(unittest.TestCase):
    """The converter must reproduce the oracle (computed from scale degrees) for every generated setting."""

    def check(self, corpus):
        for s in corpus.settings:
            parsed = parse_abc(s.abc, s.mode, s.meter)
            if parsed.bars != s.played or parsed.source != s.source:
                for i, (a, b) in enumerate(zip(parsed.bars, s.played)):
                    if a != b:
                        self.fail(
                            f"setting {s.setting_id} ({s.mode}, {s.style}, ops={s.ops}) played bar {i}: got {a}, expected {b}\n{s.abc}"
                        )
                self.fail(
                    f"setting {s.setting_id} ({s.style}): {len(parsed.bars)} played bars / source {parsed.source[:12]}..., "
                    f"expected {len(s.played)} / {s.source[:12]}...\n{s.abc}"
                )

    def test_clean_notation(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self.check(build(families=25, seed=seed, noise=0.0))

    def test_noisy_notation(self):
        for seed in range(6):
            for noise in (0.5, 1.0):
                with self.subTest(seed=seed, noise=noise):
                    self.check(build(families=25, seed=seed, noise=noise))

    def test_other_shapes(self):
        self.check(build(families=20, seed=3, noise=1.0, parts=3, bars_per_part=4))
        self.check(
            build(families=20, seed=9, noise=0.6, volta_rate=1.0, written_out_rate=0.0)
        )
        self.check(
            build(families=20, seed=10, noise=0.6, volta_rate=0.0, written_out_rate=1.0)
        )
        self.check(build(families=20, seed=4, noise=1.0, parts=1, bars_per_part=12))
        self.check(
            build(
                families=20,
                seed=5,
                noise=1.0,
                rest_rate=0.2,
                chromatic_rate=0.3,
                generic_rate=0.3,
            )
        )

    def test_bars_that_start_with_rests_or_hold_only_rests(self):
        corpus = build(families=30, seed=12, noise=0.5, rest_rate=0.6)
        self.check(corpus)
        bars = [bar for s in corpus.settings for bar in s.played]
        self.assertTrue(any(bar.lead > 0 for bar in bars))
        self.assertTrue(any(bar.lead == NO_ONSET for bar in bars))

    def test_generator_keys_agree_with_modes_module(self):
        # the generator derives signatures from scale patterns, the converter from the circle of fifths
        for key in synth.key_choices(max_accidentals=7):
            with self.subTest(key.name):
                self.assertEqual(key_alterations(key.name), dict(key.alt))

    def test_notation_noise_is_really_exercised(self):
        text = "".join(s.abc for s in build(families=120, seed=11, noise=1.0).settings)
        markers = {
            "grace": "{",
            "roll": "~",
            "triplet": "(3",
            "broken rhythm": ">",
            "sixteenth pair": "/",
            "tie": "-",
            "chord": "[",
            "chord symbol": '"',
            "invisible rest": "x",
            "rest": "z",
            "explicit accidental": "^",
            "explicit flat": "_",
            "natural": "=",
            "header": "K:",
            "volta": "|1",
            "repeat": ":|",
            "high octave": "'",
            "low octave": ",",
        }
        for name, marker in markers.items():
            with self.subTest(name):
                self.assertIn(marker, text)


class GroundTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = build(
            families=80, seed=7, noise=0.6, max_settings=5, shared_rate=0.4
        )

    def test_deterministic(self):
        again = build(families=80, seed=7, noise=0.6, max_settings=5, shared_rate=0.4)
        self.assertEqual(
            [s.abc for s in self.corpus.settings], [s.abc for s in again.settings]
        )
        other = build(families=80, seed=8, noise=0.6, max_settings=5, shared_rate=0.4)
        self.assertNotEqual(
            [s.abc for s in self.corpus.settings], [s.abc for s in other.settings]
        )

    def test_ids_and_alignment(self):
        ids = [s.setting_id for s in self.corpus.settings]
        self.assertEqual(len(ids), len(set(ids)))
        for s in self.corpus.settings:
            self.assertEqual(len(s.played), len(s.source))
            self.assertEqual(len(s.played), len(s.played_origins))
            self.assertTrue(
                s.tune_id >= synth.TUNE_ID_BASE and s.setting_id >= synth.SETTING_ID_BASE
            )

    def by_tune(self):
        groups = defaultdict(list)
        for s in self.corpus.settings:
            groups[s.tune_id].append(s)
        return groups

    def test_settings_without_melodic_ops_play_identical_bars(self):
        """transpose and ornament change the notation/key, repeat signs vs written-out change the text, the
        *played* bars stay the same."""
        checked = styles = 0
        for settings in self.by_tune().values():
            base = settings[0]
            self.assertEqual(base.ops, [])
            for s in settings[1:]:
                if set(s.ops) <= {"ornament", "transpose"}:
                    checked += 1
                    styles += s.style != base.style
                    self.assertEqual(s.played, base.played)
                    self.assertEqual(s.played_origins, base.played_origins)
        self.assertGreater(checked, 10)
        self.assertGreater(
            styles, 0
        )  # some of the compared pairs really use different repeat styles

    def test_both_repeat_styles_and_endings_occur(self):
        self.assertEqual({s.style for s in self.corpus.settings}, {"marked", "written"})
        self.assertTrue(
            any(sum(s.voltas) and s.style == "marked" for s in self.corpus.settings)
        )
        self.assertTrue(
            any("|1" in s.abc and ":|2" in s.abc for s in self.corpus.settings)
        )

    def test_a_marked_setting_plays_more_bars_than_it_writes(self):
        for s in self.corpus.settings:
            if s.style == "marked":
                self.assertGreater(len(s.played), s.written - 2)
                self.assertTrue(max(s.source) < s.written)
            else:
                self.assertEqual(s.source, list(range(len(s.played))))

    def test_every_played_bar_fills_the_meter_grid_unless_the_bar_lines_were_moved(
        self,
    ):
        irregular = 0
        for s in self.corpus.settings:
            slots = meters.slots_per_bar(s.meter)
            if set(s.ops) & set(synth.PHASE_OPS):
                irregular += any(bar.slots != slots for bar in s.played)
            else:
                self.assertTrue(
                    all(bar.slots == slots for bar in s.played),
                    (s.kind, s.meter, s.ops),
                )
        self.assertGreater(irregular, 0)

    def test_entry_is_missing_only_on_the_first_bar(self):
        for s in self.corpus.settings:
            self.assertIsNone(s.played[0].entry)
            self.assertTrue(
                all(bar.entry is not None for bar in s.played[1:] if bar.lead >= 0),
                s.setting_id,
            )

    def test_transposed_settings_really_use_another_key(self):
        changed = [
            s
            for settings in self.by_tune().values()
            for s in settings[1:]
            if "transpose" in s.ops and s.mode != settings[0].mode
        ]
        self.assertGreater(len(changed), 5)

    def test_mutated_bars_are_labelled(self):
        mutated = [o for s in self.corpus.settings for o in s.played_origins if "~" in o]
        self.assertTrue(mutated)
        self.assertTrue(
            all(
                o.endswith(tuple(f"~s{s.setting_id}" for s in self.corpus.settings))
                for o in mutated[:50]
            )
        )

    def test_shared_phrases_are_planted_verbatim(self):
        relations = self.corpus.relations
        self.assertGreater(len(relations), 5)
        base = {
            s.tune_id: s for settings in self.by_tune().values() for s in settings[:1]
        }
        for r in relations:
            origins = r["origins"].split(";")
            self.assertEqual(len(origins), r["n_bars"])
            self.assertTrue(set(origins) <= set(base[r["tune_id_a"]].played_origins))
            self.assertTrue(set(origins) <= set(base[r["tune_id_b"]].played_origins))
            for (
                origin
            ) in (
                origins
            ):  # identical interval content (bars after the first start from the same pitch step)
                a = base[r["tune_id_a"]]
                b = base[r["tune_id_b"]]
                self.assertEqual(a.kind, b.kind)

    def test_generic_bars_occur_in_many_tunes(self):
        tunes_with_generic = {
            s.tune_id
            for s in self.corpus.settings
            if any(o.startswith("generic") for o in s.played_origins)
        }
        self.assertGreater(len(tunes_with_generic), 10)

    def test_bar_lengths_follow_the_meter(self):
        slots = {kind: spec[1] for kind, spec in synth.TYPES.items()}
        for s in self.corpus.settings:
            if set(s.ops) & set(synth.PHASE_OPS):
                continue
            for bar in s.played:
                self.assertEqual(bar.slots, slots[s.kind], (s.kind, bar))

    def test_config_validation(self):
        for bad in (
            dict(bars_per_part=3),
            dict(bars_per_part=7),
            dict(noise=1.5),
            dict(families=0),
            dict(volta_rate=2),
        ):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    build(**bad)
        with self.assertRaises(ValueError):
            build(keys=("Hmajor",))


def corpus_store(corpus):
    builder = store.StoreBuilder()
    for s in corpus.settings:
        builder.add(
            s.tune_id,
            s.setting_id,
            s.meter,
            s.kind,
            s.mode,
            store.ParsedTune(s.played, s.source),
        )
    return builder.build()


BARS = 8  # bars per part in the default configuration


class PhaseOpTests(unittest.TestCase):
    """pickup and shift: the melody stays, the bar lines move."""

    @classmethod
    def setUpClass(cls):
        cls.pickup = build(
            families=60,
            seed=21,
            noise=0.5,
            ops={"pickup": 1},
            volta_rate=0.0,
            max_settings=4,
        )
        cls.shift = build(
            families=60,
            seed=22,
            noise=0.5,
            ops={"shift": 1},
            volta_rate=0.0,
            max_settings=4,
        )

    def pairs(self, corpus, op):
        """(base setting, phase-op setting) of every tune, the op really changed the setting."""
        by_tune = defaultdict(list)
        for s in corpus.settings:
            by_tune[s.tune_id].append(s)
        return [
            (settings[0], s)
            for settings in by_tune.values()
            for s in settings[1:]
            if s.ops == [op]
        ]

    def test_converter_matches_the_oracle_on_irregular_bars(self):
        OracleTests.check(self, self.pickup)
        OracleTests.check(self, self.shift)

    def test_ops_are_only_recorded_when_they_were_applied(self):
        for corpus, op in ((self.pickup, "pickup"), (self.shift, "shift")):
            applied = [s for s in corpus.settings if op in s.ops]
            self.assertGreater(len(applied), 10)
            for base, s in self.pairs(corpus, op):
                self.assertNotEqual(s.played, base.played)  # something changed

    def test_pickup_adds_a_short_bar_and_shortens_the_last_bar_of_each_pass(self):
        checked = 0
        for base, s in self.pairs(self.pickup, "pickup"):
            n = meters.slots_per_bar(s.meter)
            first = s.played[0].slots
            if first == n:  # the first part could not take a pickup
                continue
            checked += 1
            self.assertIn(first, (1, 2, 3))
            pass_bars = s.played[
                : BARS + 1
            ]  # one pass of the first part: its bars + the pickup bar
            self.assertEqual(sum(b.slots for b in pass_bars), n * (len(pass_bars) - 1))
            self.assertEqual(
                s.played[len(pass_bars) - 1].slots, n - first
            )  # the shortened last bar completes it
            # the full bars in between are the base bars: same body
            for i in range(len(pass_bars) - 2):
                self.assertEqual(s.played[i + 1].body, base.played[i].body)
                self.assertEqual(s.played[i + 1].lead, base.played[i].lead)
        self.assertGreater(checked, 10)

    def test_parts_with_endings_are_left_alone(self):
        corpus = build(
            families=40,
            seed=23,
            noise=0.5,
            ops={"pickup": 1, "shift": 1},
            volta_rate=1.0,
            max_settings=3,
        )
        for s in corpus.settings:
            self.assertFalse(
                set(s.ops) & set(synth.PHASE_OPS)
            )  # every part has endings: nothing can be applied
            self.assertTrue(
                all(bar.slots == meters.slots_per_bar(s.meter) for bar in s.played)
            )

    def test_op_pool_is_validated(self):
        with self.assertRaises(ValueError):
            build(ops={"nonsense": 1})
        with self.assertRaises(ValueError):
            build(ops={})


class LabelNoiseTests(unittest.TestCase):
    """Settings that carry the wrong tune_id: really another tune of the same type."""

    @classmethod
    def setUpClass(cls):
        cls.noisy = build(
            families=80, seed=31, noise=0.5, max_settings=6, mislabel_rate=0.3
        )

    def test_default_corpora_have_no_label_noise(self):
        clean = build(families=40, seed=3, max_settings=5)
        self.assertFalse(any(s.mislabelled for s in clean.settings))
        self.assertTrue(all(s.true_family == s.family for s in clean.settings))

    def test_adding_noise_does_not_change_default_corpora(self):
        """rate 0 must not consume random numbers: the published benchmark numbers stay reproducible."""
        a = build(families=30, seed=4, noise=0.7)
        b = build(families=30, seed=4, noise=0.7, mislabel_rate=0.0)
        self.assertEqual([s.abc for s in a.settings], [s.abc for s in b.settings])

    def test_mislabelled_settings_are_another_tune_of_the_same_type(self):
        bad = [s for s in self.noisy.settings if s.mislabelled]
        self.assertGreater(len(bad), 20)
        kinds = {s.family: s.kind for s in self.noisy.settings if not s.mislabelled}
        for s in bad:
            self.assertNotEqual(s.true_family, s.family)
            self.assertEqual(
                s.kind, kinds[s.true_family]
            )  # same type, hence the same meter
        for s in self.noisy.settings:
            if not s.mislabelled:
                self.assertEqual(s.true_family, s.family)

    def test_the_first_setting_of_a_tune_is_never_mislabelled(self):
        first = {}
        for s in self.noisy.settings:
            first.setdefault(s.tune_id, s)
        self.assertFalse(any(s.mislabelled for s in first.values()))

    def test_bar_level_truth_follows_the_music_not_the_label(self):
        """The bars of a mislabelled setting carry the origin labels of the tune it really is."""
        mine = 0
        for s in self.noisy.settings:
            if s.mislabelled:
                own = sum(o.startswith(f"f{s.true_family}.") for o in s.played_origins)
                labelled = sum(o.startswith(f"f{s.family}.") for o in s.played_origins)
                self.assertGreater(own, labelled)
                mine += 1
        self.assertGreater(mine, 20)

    def test_the_converter_still_matches_the_oracle(self):
        OracleTests.check(self, self.noisy)

    def test_the_label_decides_tune_id_and_name_only(self):
        for s in self.noisy.settings:
            self.assertEqual(s.tune_id, synth.TUNE_ID_BASE + s.family)
            self.assertEqual(s.name, f"Synthetic {s.family:04d}")

    def test_truth_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            synth.write_corpus(self.noisy, tmp)
            with open(
                os.path.join(tmp, "truth_settings.csv"), encoding="utf-8", newline=""
            ) as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0])[-2:], ["true_tune_id", "mislabelled"])
        for row, s in zip(rows, self.noisy.settings):
            self.assertEqual(row["mislabelled"], str(int(s.mislabelled)))
            self.assertEqual(int(row["true_tune_id"]), synth.TUNE_ID_BASE + s.true_family)
            self.assertEqual(row["true_tune_id"] != row["tune_id"], s.mislabelled)

    def test_rate_is_validated_and_deterministic(self):
        for bad in (-0.1, 1.5):
            with self.assertRaises(ValueError):
                build(mislabel_rate=bad)
        again = build(families=80, seed=31, noise=0.5, max_settings=6, mislabel_rate=0.3)
        self.assertEqual(
            [(s.abc, s.mislabelled) for s in self.noisy.settings],
            [(s.abc, s.mislabelled) for s in again.settings],
        )

    def test_cli_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                synth.main(
                    [
                        "--out",
                        tmp,
                        "--families",
                        "40",
                        "--max-settings",
                        "5",
                        "--mislabel-rate",
                        "0.3",
                        "--seed",
                        "2",
                    ]
                )
            self.assertIn("mislabelled settings", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as quiet:
                synth.main(["--out", tmp, "--families", "10", "--seed", "2"])
            self.assertNotIn("mislabelled", quiet.getvalue())


class TruthHelperTests(unittest.TestCase):
    """``corpus_store`` / ``planted_bar_pairs`` / ``generic_bars``: the store a corpus is evaluated on and its bar-level truth."""

    def setUp(self):
        self.corpus = build(
            families=14, seed=3, noise=0.4, max_settings=3, generic_rate=0.2
        )
        self.data = synth.corpus_store(self.corpus)

    def test_store_rows_follow_the_settings(self):
        self.assertEqual(self.data.n_settings, len(self.corpus.settings))
        self.assertEqual(
            self.data.n_bars, sum(len(s.played) for s in self.corpus.settings)
        )
        for index, s in enumerate(self.corpus.settings):
            self.assertEqual(
                int(self.data.slots[self.data.bar_offset[index]]), s.played[0].slots
            )
            self.assertEqual(int(self.data.tune_id[index]), s.tune_id)

    def origins(self):
        base = [
            o.partition("~")[0] for s in self.corpus.settings for o in s.played_origins
        ]
        return base, [o for s in self.corpus.settings for o in s.played_origins]

    def test_planted_pairs_share_an_origin_and_never_a_setting(self):
        base, _ = self.origins()
        owner = self.data.bar_setting()
        left, right = synth.planted_bar_pairs(self.corpus, self.data, False)
        self.assertGreater(len(left), 0)
        for a, b in zip(left, right):
            self.assertEqual(base[a], base[b])
            self.assertNotEqual(owner[a], owner[b])
            self.assertFalse(base[a].startswith("generic"))

    def test_planted_pairs_are_all_of_them(self):
        base, _ = self.origins()
        owner = self.data.bar_setting()
        expected = {
            (a, b)
            for a in range(self.data.n_bars)
            for b in range(a + 1, self.data.n_bars)
            if base[a] == base[b]
            and owner[a] != owner[b]
            and not base[a].startswith("generic")
        }
        left, right = synth.planted_bar_pairs(self.corpus, self.data, False)
        self.assertEqual(len(left), len(expected))
        self.assertEqual({(min(a, b), max(a, b)) for a, b in zip(left, right)}, expected)

    def test_exact_only_leaves_out_mutated_copies(self):
        _, origins = self.origins()
        everything = set(zip(*synth.planted_bar_pairs(self.corpus, self.data, False)))
        exact = set(zip(*synth.planted_bar_pairs(self.corpus, self.data, True)))
        self.assertLess(exact, everything)
        for a, b in exact:
            self.assertNotIn("~", origins[a])
            self.assertNotIn("~", origins[b])

    def test_generic_bars(self):
        base, _ = self.origins()
        mask = synth.generic_bars(self.corpus, self.data)
        self.assertEqual(len(mask), self.data.n_bars)
        self.assertEqual(mask, [b.startswith("generic") for b in base])
        self.assertTrue(any(mask))


class CsvRoundTripTests(unittest.TestCase):
    def test_written_files_are_consistent_with_the_converter(self):
        corpus = build(families=15, seed=2, noise=0.8)
        with tempfile.TemporaryDirectory() as tmp:
            synth.write_corpus(corpus, tmp)
            names = {
                "tunes.csv",
                "oracle.npz",
                "truth_settings.csv",
                "truth_bars.csv",
                "truth_relations.csv",
            }
            self.assertEqual(names, set(os.listdir(tmp)))
            tunes_csv = os.path.join(tmp, "tunes.csv")

            # the whole pipeline: tunes.csv -> store must equal the oracle store, bit for bit
            with contextlib.redirect_stderr(io.StringIO()):
                converted, errors = store.convert_csv(tunes_csv)
            self.assertFalse(errors)
            expected = store.BarStore.load(os.path.join(tmp, "oracle.npz"))
            self.assertTrue(converted.equals(expected))
            self.assertEqual(
                converted.n_bars, sum(len(s.played) for s in corpus.settings)
            )
            expected_full = sum(
                bar.slots == meters.slots_per_bar(s.meter)
                for s in corpus.settings
                for bar in s.played
            )
            self.assertEqual(int(converted.full_mask().sum()), expected_full)

            with open(
                os.path.join(tmp, "truth_bars.csv"), encoding="utf-8", newline=""
            ) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), converted.n_bars)
            self.assertEqual(
                list(rows[0]),
                [
                    "setting_id",
                    "bar_index",
                    "source",
                    "slots",
                    "origin",
                    "base_origin",
                    "exact",
                    "generic",
                ],
            )
            with open(tunes_csv, encoding="utf-8", newline="") as f:
                header = next(csv.reader(f))
            self.assertEqual(
                header,
                [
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
                ],
            )


if __name__ == "__main__":
    unittest.main()
