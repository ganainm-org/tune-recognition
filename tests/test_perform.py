import random
import unittest

import numpy as np

from tunes.sim.perform import (
    NOTE_OFF,
    NOTE_ON,
    STYLES,
    Event,
    Noise,
    Style,
    excerpt,
    excerpt_start,
    excerpt_timed,
    pitches,
    played_pitches,
    timed_performance,
    untimed_performance,
)

INTERVALS = np.array([2, 2, -4, 5, -1, -2, 3, 2, -7, 4, 2, -2])  # 13 notes
DURATIONS = [2, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 3, 1]


def perform(
    seed=0,
    style=Style(),
    noise=Noise(),
    key=0,
    intervals=INTERVALS,
    durations=DURATIONS,
):
    return timed_performance(random.Random(seed), intervals, durations, noise, style, key)


class ExcerptTests(unittest.TestCase):
    def test_excerpt_is_the_same_window_with_or_without_durations(self):
        durations = np.arange(1, 41) % 4 + 1
        intervals = np.arange(40) - 20
        for seed in range(20):
            a = excerpt(random.Random(seed), intervals, 9)
            b, notes = excerpt_timed(random.Random(seed), intervals, durations, 9)
            self.assertTrue(np.array_equal(a, b))
            self.assertEqual(len(notes), 9)
            start = excerpt_start(random.Random(seed), 40, 9)
            self.assertEqual(notes[1:], [int(d) for d in durations[start : start + 8]])
            self.assertEqual(notes[0], int(durations[start - 1]) if start else 2)

    def test_too_short_settings_have_no_excerpt(self):
        self.assertIsNone(excerpt(random.Random(0), np.arange(5), 8))
        self.assertIsNone(excerpt_timed(random.Random(0), np.arange(5), np.ones(5), 8))
        self.assertEqual(len(excerpt(random.Random(0), np.arange(7), 8)), 7)

    def test_untimed_performance_is_unchanged(self):
        played = untimed_performance(random.Random(3), INTERVALS, Noise.level(0.1))
        self.assertEqual(
            played, untimed_performance(random.Random(3), INTERVALS, Noise.level(0.1))
        )
        clean = untimed_performance(random.Random(3), INTERVALS, key=7)
        self.assertEqual(clean, pitches(INTERVALS, 62))


class SteadyPerformanceTests(unittest.TestCase):
    def test_a_steady_performance_plays_the_notes(self):
        events = perform(style=Style(eighth=0.15))
        self.assertEqual(played_pitches(events), pitches(INTERVALS, 55))
        ons = [e for e in events if e.is_on]
        offs = [e for e in events if e.is_off]
        self.assertEqual(len(ons), 13)
        self.assertEqual(len(offs), 13)
        self.assertTrue(all(e.status == NOTE_OFF for e in offs))
        self.assertEqual(sorted(e.pitch for e in ons), sorted(e.pitch for e in offs))

    def test_onsets_are_in_proportion_to_the_durations(self):
        ons = [e.time for e in perform(style=Style(eighth=0.2)) if e.is_on]
        gaps = np.diff(ons)
        self.assertTrue(np.allclose(gaps, 0.2 * np.array(DURATIONS[:-1])))

    def test_every_note_is_released_before_the_next_in_a_steady_performance(self):
        events = perform(style=Style(eighth=0.15, gap=0.2))
        sounding = 0
        for e in events:
            sounding += 1 if e.is_on else -1
            self.assertIn(sounding, (0, 1))

    def test_events_are_in_time_order_and_start_anywhere(self):
        starts = set()
        for seed in range(30):
            events = perform(seed, STYLES["rough"], Noise.level(0.1))
            self.assertEqual([e.time for e in events], sorted(e.time for e in events))
            starts.add(round(events[0].time, 3))
        self.assertGreater(len(starts), 20)
        self.assertGreater(min(starts), 0.0)

    def test_same_seed_same_performance_other_seed_other_performance(self):
        a, b, c = (
            perform(1, STYLES["session"]),
            perform(1, STYLES["session"]),
            perform(2, STYLES["session"]),
        )
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_tempo_is_drawn_when_not_given(self):
        speeds = {
            round(np.min(np.diff([e.time for e in perform(s) if e.is_on])), 3)
            for s in range(20)
        }  # the shortest note: one eighth
        self.assertGreater(len(speeds), 10)
        for speed in speeds:
            self.assertTrue(0.11 <= speed <= 0.22, speed)


class StyleTests(unittest.TestCase):
    def test_velocity_zero_note_offs(self):
        events = perform(style=Style(eighth=0.15, zero_velocity_off=True))
        self.assertTrue(all(e.status == NOTE_ON for e in events))
        self.assertEqual(sum(e.is_on for e in events), 13)
        self.assertEqual(sum(e.is_off for e in events), 13)
        self.assertTrue(all(e.velocity == 0 for e in events if e.is_off))
        self.assertEqual(played_pitches(events), pitches(INTERVALS, 55))

    def test_overlapping_notes_are_still_in_order(self):
        events = perform(style=Style(eighth=0.15, overlap=1.0))
        deepest = 0
        sounding = 0
        for e in events:
            sounding += 1 if e.is_on else -1
            deepest = max(deepest, sounding)
        self.assertEqual(deepest, 2)  # a note is held while the next one starts
        self.assertEqual(played_pitches(events), pitches(INTERVALS, 55))

    def test_dotted_rhythm_delays_the_off_beat_eighths(self):
        straight = [e.time for e in perform(style=Style(eighth=0.2)) if e.is_on]
        dotted = [e.time for e in perform(style=Style(eighth=0.2, dotted=0.4)) if e.is_on]
        positions = np.concatenate([[0], np.cumsum(DURATIONS[:-1])])
        for k, p in enumerate(positions):
            self.assertAlmostEqual(
                dotted[k] - straight[k], 0.2 * 0.4 if p % 2 == 1 else 0.0, places=9
            )

    def test_drift_and_jitter_move_the_onsets_but_keep_the_order(self):
        for seed in range(20):
            events = perform(seed, Style(eighth=0.15, drift=0.05, jitter=0.2))
            self.assertEqual(played_pitches(events), pitches(INTERVALS, 55))
        straight = [e.time for e in perform(0, Style(eighth=0.15)) if e.is_on]
        moved = [e.time for e in perform(0, Style(eighth=0.15, jitter=0.1)) if e.is_on]
        self.assertGreater(np.abs(np.diff(straight) - np.diff(moved)).max(), 0.001)

    def test_cuts_and_taps_add_short_notes_next_to_the_melody(self):
        events = perform(style=Style(eighth=0.15, cut=1.0, grace=0.03))
        played = played_pitches(events)
        self.assertGreater(len(played), 13)
        ons = [e for e in events if e.is_on]
        short = [e for e, nxt in zip(ons, ons[1:]) if nxt.time - e.time < 0.05]
        self.assertGreater(len(short), 5)
        notes = pitches(INTERVALS, 55)
        stripped = [p for p in played if p in notes]
        self.assertEqual(sorted(set(notes) - set(stripped)), [])
        taps = played_pitches(perform(style=Style(eighth=0.15, tap=1.0)))
        self.assertGreater(len(taps), 13)

    def test_a_roll_has_five_notes_on_a_long_note(self):
        events = perform(
            style=Style(eighth=0.15, roll=1.0),
            intervals=np.array([2]),
            durations=[3, 3],
        )
        self.assertEqual(
            len(played_pitches(events)), 10
        )  # two notes of three eighths, five notes each
        first = played_pitches(events)[:5]
        self.assertEqual(first[0], first[2])
        self.assertEqual(first[2], first[4])
        self.assertGreater(first[1], first[0])
        self.assertLess(first[3], first[0])
        # a roll needs a note of three eighths: none of these has one
        self.assertEqual(
            len(
                played_pitches(
                    perform(
                        style=Style(eighth=0.15, roll=1.0),
                        intervals=np.array([2]),
                        durations=[2, 2],
                    )
                )
            ),
            2,
        )

    def test_mistakes_of_noise_show_in_the_events(self):
        events = perform(3, Style(eighth=0.15), Noise(drop=1.0))
        self.assertEqual(events, [])  # everything left out: nothing is heard
        events = perform(3, Style(eighth=0.15), Noise(repeat=1.0))
        self.assertEqual(len(played_pitches(events)), 26)
        events = perform(3, Style(eighth=0.15), Noise(insert=1.0))
        self.assertEqual(len(played_pitches(events)), 26)

    def test_a_left_out_note_keeps_its_time(self):
        # steady tempo, no jitter: every note that is heard falls on the grid of the written notes
        positions = [
            float(p) for p in np.concatenate([[0], np.cumsum(DURATIONS[:-1])])
        ]  # eighths
        some_left_out = False
        for seed in range(20):
            ons = [
                e.time
                for e in perform(seed, Style(eighth=0.15), Noise(drop=0.3))
                if e.is_on
            ]
            some_left_out |= len(ons) < 13
            if len(ons) < 2:
                continue
            relative = [(t - ons[0]) / 0.15 for t in ons]
            fits = [
                all(any(abs(p + r - q) < 1e-6 for q in positions) for r in relative)
                for p in positions
            ]
            self.assertTrue(any(fits), (seed, relative))
        self.assertTrue(some_left_out)

    def test_presets_are_playable(self):
        for name, style in STYLES.items():
            for seed in range(10):
                events = perform(seed, style, Noise.level(0.1))
                self.assertTrue(events, name)
                ons = sum(e.is_on for e in events)
                offs = sum(e.is_off for e in events)
                self.assertEqual(ons, offs, name)

    def test_event_encoding(self):
        on = Event(1.0, NOTE_ON, 60, 80)
        off = Event(1.5, NOTE_OFF, 60, 64)
        zero = Event(1.5, NOTE_ON, 60, 0)
        self.assertTrue(on.is_on and not on.is_off)
        self.assertTrue(off.is_off and zero.is_off)
        self.assertEqual(
            played_pitches([on, off, zero, Event(2.0, NOTE_ON, 62, 40)]), [60, 62]
        )


if __name__ == "__main__":
    unittest.main()
