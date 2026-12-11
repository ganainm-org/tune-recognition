import random
import unittest

import numpy as np

from tunes.sim import corpus
from tunes.search import query
from tunes.sim.perform import (
    NOTE_OFF,
    NOTE_ON,
    STYLES,
    Event,
    Noise,
    excerpt_timed,
    timed_performance,
)
from tunes.recognise import Recogniser, untimed_query


def on(t, pitch, velocity=90):
    return Event(t, NOTE_ON, pitch, velocity)


def off(t, pitch):
    return Event(t, NOTE_OFF, pitch, 64)


def played(rows, off_as_zero=False):
    """``[(start, end, pitch)]`` as events."""
    events = []
    for start, end, pitch in rows:
        events.append(on(start, pitch))
        events.append(Event(end, NOTE_ON, pitch, 0) if off_as_zero else off(end, pitch))
    return events


def melody_of(rows, pulse=None):
    notes = query.notes_from_events(played(rows))
    return query.main_melody(notes, pulse)


class NotesFromEventsTests(unittest.TestCase):
    def test_note_ons_and_note_offs_make_notes_in_the_order_they_start(self):
        notes = query.notes_from_events(played([(0.0, 0.4, 62), (0.5, 0.9, 64)]))
        self.assertEqual(
            [(n.pitch, n.onset, n.end) for n in notes], [(62, 0.0, 0.4), (64, 0.5, 0.9)]
        )

    def test_a_note_on_with_velocity_zero_is_a_note_off(self):
        notes = query.notes_from_events(
            played([(0.0, 0.4, 62), (0.5, 0.9, 64)], off_as_zero=True)
        )
        self.assertEqual(
            [(n.pitch, n.onset, n.end) for n in notes], [(62, 0.0, 0.4), (64, 0.5, 0.9)]
        )

    def test_events_out_of_order_and_off_before_on_at_the_same_time(self):
        events = [
            off(0.5, 62),
            on(0.5, 64),
            off(0.9, 64),
            on(0.0, 62),
        ]  # legato: the next starts as the last ends
        notes = query.notes_from_events(events)
        self.assertEqual(
            [(n.pitch, n.onset, n.end) for n in notes], [(62, 0.0, 0.5), (64, 0.5, 0.9)]
        )

    def test_a_note_struck_over_a_held_one_overlaps_it(self):
        notes = query.notes_from_events(
            [on(0.0, 62), on(0.3, 64), off(0.4, 62), off(0.8, 64)]
        )
        self.assertEqual(
            [(n.pitch, n.onset, n.end) for n in notes], [(62, 0.0, 0.4), (64, 0.3, 0.8)]
        )

    def test_a_note_struck_again_without_a_release_is_one_note_like_a_flicker(self):
        # the first strike ends where the second starts: no silence between them, so it cannot be told from a flicker (and the
        # matcher counts a repeated pitch once anyway)
        notes = query.notes_from_events([on(0.0, 62), on(0.5, 62), off(0.9, 62)])
        self.assertEqual([(n.pitch, n.onset, n.end) for n in notes], [(62, 0.0, 0.9)])

    def test_a_note_that_is_never_released_sounds_until_the_last_event(self):
        notes = query.notes_from_events(
            [on(0.0, 62), on(0.5, 64), off(0.9, 64), on(1.0, 66)]
        )
        self.assertEqual(
            [(n.pitch, n.onset, n.end) for n in notes],
            [(62, 0.0, 1.0), (64, 0.5, 0.9), (66, 1.0, 1.0)],
        )

    def test_a_note_off_for_a_note_never_struck_says_nothing(self):
        self.assertEqual(
            query.notes_from_events([off(0.2, 70), on(0.5, 62), off(0.9, 62)]),
            [query.Note(62, 0.5, 0.9)],
        )

    def test_a_flicker_is_one_note_and_a_real_repeat_is_two(self):
        flicker = query.notes_from_events(
            played([(0.0, 0.3, 62), (0.31, 0.6, 62)])
        )  # 10 ms of silence
        self.assertEqual([(n.onset, n.end) for n in flicker], [(0.0, 0.6)])
        repeat = query.notes_from_events(
            played([(0.0, 0.3, 62), (0.34, 0.6, 62)])
        )  # 40 ms: the player tongued it
        self.assertEqual([(n.onset, n.end) for n in repeat], [(0.0, 0.3), (0.34, 0.6)])

    def test_nothing_happened(self):
        self.assertEqual(query.notes_from_events([]), [])
        self.assertEqual([m.pitches for m in query.hypotheses([])], [[]])


class PulseTests(unittest.TestCase):
    def reel(self, ornaments=False, eighth=0.16):
        rows, t = [], 0.0
        for pitch in (62, 64, 66, 64, 62, 59, 62, 64, 66, 69):
            if ornaments:
                rows.append((t, t + 0.03, pitch + 2))  # a cut
                t += 0.03
            rows.append((t, t + eighth * 0.85, pitch))
            t += eighth
        return rows

    def test_too_few_notes_tell_nothing(self):
        self.assertIsNone(
            query.estimate_pulse(
                query.notes_from_events(
                    played([(0.0, 0.2, 62), (0.2, 0.4, 64), (0.4, 0.6, 66)])
                )
            )
        )

    def test_the_pulse_of_a_steady_run_is_its_note_length(self):
        pulse = query.estimate_pulse(query.notes_from_events(played(self.reel())))
        self.assertAlmostEqual(pulse, 0.16, places=6)

    def test_ornaments_and_pauses_do_not_move_it(self):
        clean = query.estimate_pulse(query.notes_from_events(played(self.reel())))
        ornate = query.estimate_pulse(
            query.notes_from_events(played(self.reel(ornaments=True)))
        )
        self.assertAlmostEqual(ornate, clean, delta=0.01)
        rows = self.reel() + [
            (5.0, 5.2, 62),
            (7.0, 7.2, 64),
        ]  # a pause of seconds and then two more notes
        self.assertAlmostEqual(
            query.estimate_pulse(query.notes_from_events(played(rows))),
            clean,
            delta=0.01,
        )


class RhythmOfTests(unittest.TestCase):
    def test_the_lengths_of_the_notes_that_count_and_the_time_of_a_repeat_goes_to_the_note_before(
        self,
    ):
        # 62 64 64 66: the repeat of 64 is merged into the first 64 by the matcher's query, so that note lasts for both
        melody = query.Melody(
            [62, 64, 64, 66], [0.16, 0.16, 0.32, 0.16], 0.16, 4, [False] * 4
        )
        q = untimed_query(melody.pitches)
        rhythm = query.rhythm_of(melody, q)
        self.assertEqual(list(rhythm.durations), [0.16, 0.48, 0.16])
        self.assertEqual(rhythm.pulse, 0.16)
        self.assertEqual(len(rhythm.durations), q.n_notes)

    def test_notes_left_out_before_the_first_that_counts_are_not_counted(self):
        notes = [
            query.Note(p, 0.16 * i, 0.16 * i + 0.14)
            for i, p in enumerate([62, 64, 66, 67, 69, 71, 72, 74])
        ]
        melody = query.main_melody(notes, 0.16)
        rhythm = query.rhythm_of(melody, untimed_query(melody.pitches))
        self.assertEqual(len(rhythm.durations), len(melody.pitches))

    def test_nothing_without_a_tempo_or_with_too_few_notes(self):
        melody = query.Melody([62, 64], [0.5, 0.5], None, 2, [False, False])
        self.assertIsNone(query.rhythm_of(melody, untimed_query(melody.pitches)))
        single = query.Melody([62], [0.5], 0.16, 1, [False])
        self.assertIsNone(query.rhythm_of(single, untimed_query(single.pitches)))


class PlayerSigmaTests(unittest.TestCase):
    def test_a_metronome_is_trusted_and_a_loose_player_is_not(self):
        tight = query.player_sigma(np.array([1, 1, 2, 1, 1, 1, 3, 1, 2, 1], dtype=float))
        mild = query.player_sigma(
            np.array([1.1, 0.92, 1.08, 0.95, 1.12, 0.9, 1.07, 0.96])
        )  # about 10 % off
        loose = query.player_sigma(
            np.array([1.4, 0.7, 1.6, 2.6, 1.45, 0.65, 2.55, 1.4, 0.7, 1.55])
        )  # about 40 % off
        self.assertEqual(tight, query.SIGMA_MIN)
        self.assertGreater(mild, tight)
        self.assertGreater(loose, mild)
        self.assertEqual(loose, query.SIGMA_MAX)

    def test_too_few_notes_say_little(self):
        self.assertEqual(query.player_sigma(np.array([1.0, 1.0, 1.0])), query.SIGMA_MAX)
        self.assertEqual(query.player_sigma(np.array([])), query.SIGMA_MAX)

    def test_notes_far_from_any_length_of_a_written_note_do_not_count_in_the_spread(
        self,
    ):
        self.assertEqual(
            query.player_sigma(np.array([1.0] * 8 + [9.0, 0.1])), query.SIGMA_MIN
        )


class MainMelodyTests(unittest.TestCase):
    def test_a_clean_run_is_all_melody(self):
        m = melody_of(
            [(0.0, 0.14, 62), (0.16, 0.30, 64), (0.32, 0.46, 66), (0.48, 0.62, 67)],
            pulse=0.16,
        )
        self.assertEqual((m.pitches, m.played, m.kept), ([62, 64, 66, 67], 4, 4))
        self.assertEqual(m.ignored, [False] * 4)

    def test_a_cut_before_a_note_is_left_out_and_its_time_goes_to_the_note_before(self):
        # 62, then a cut 69 of 30 ms, then 64
        m = melody_of(
            [(0.0, 0.14, 62), (0.16, 0.19, 69), (0.19, 0.33, 64), (0.35, 0.50, 66)],
            pulse=0.16,
        )
        self.assertEqual(m.pitches, [62, 64, 66])
        self.assertEqual(m.ignored, [False, True, False, False])
        self.assertAlmostEqual(
            m.durations[0], 0.19
        )  # the cut's 30 ms is not lost: 62 now lasts until 64 starts
        self.assertAlmostEqual(m.durations[1], 0.16)

    def test_a_tap_is_left_out_and_the_note_is_still_one_note(self):
        # 64, a tap 62 of 30 ms, 64 again: one note of the written tune
        m = melody_of(
            [(0.0, 0.10, 64), (0.12, 0.15, 62), (0.15, 0.30, 64), (0.32, 0.46, 66)],
            pulse=0.16,
        )
        self.assertEqual(m.pitches, [64, 64, 66])
        self.assertEqual(
            list(untimed_query(m.pitches).intervals), [2]
        )  # the matcher counts a repeated pitch once

    def test_a_roll_on_a_long_note_is_that_note(self):
        # note, cut, note, tap, note on one dotted quarter (three eighths)
        rows = [
            (0.00, 0.14, 62),
            (0.16, 0.48, 69),
            (0.48, 0.51, 71),
            (0.51, 0.60, 69),
            (0.60, 0.63, 68),
            (0.63, 0.80, 69),
            (0.80, 0.95, 66),
        ]
        m = melody_of(rows, pulse=0.16)
        self.assertEqual(list(untimed_query(m.pitches).intervals), [7, -3])  # 62 69 66

    def test_two_quick_notes_that_fill_an_eighth_are_one_slot_and_the_first_counts(
        self,
    ):
        # a pair of sixteenths, 80 ms each, in an eighth of 160 ms
        m = melody_of(
            [(0.0, 0.14, 62), (0.16, 0.23, 64), (0.24, 0.31, 66), (0.32, 0.46, 67)],
            pulse=0.16,
        )
        self.assertEqual(m.pitches, [62, 64, 67])

    def test_three_quick_notes_are_ornaments_not_sixteenths(self):
        m = melody_of(
            [
                (0.0, 0.14, 62),
                (0.16, 0.19, 64),
                (0.19, 0.24, 66),
                (0.24, 0.27, 64),
                (0.27, 0.42, 62),
                (0.45, 0.60, 59),
            ],
            pulse=0.16,
        )
        self.assertEqual(m.pitches, [62, 62, 59])

    def test_a_blip_at_the_end_does_not_count_and_the_last_note_keeps_its_length(self):
        m = melody_of([(0.0, 0.14, 62), (0.16, 0.50, 64), (0.50, 0.52, 66)], pulse=0.16)
        self.assertEqual(m.pitches, [62, 64])
        self.assertAlmostEqual(m.durations[-1], 0.52 - 0.16)

    def test_without_a_pulse_only_the_very_short_notes_go(self):
        m = melody_of(
            [(0.0, 0.40, 62), (0.5, 0.53, 69), (0.55, 0.9, 64), (1.0, 1.4, 66)],
            pulse=None,
        )
        self.assertEqual(m.pitches, [62, 64, 66])
        slow = melody_of(
            [(0.0, 0.40, 62), (0.5, 0.58, 69), (0.60, 0.9, 64)], pulse=None
        )  # 80 ms is a note
        self.assertEqual(slow.pitches, [62, 69, 64])

    def test_a_slower_tune_has_a_longer_limit(self):
        rows = [
            (0.0, 0.4, 62),
            (0.5, 0.6, 64),
            (0.6, 1.0, 66),
        ]  # the second note lasts 100 ms
        self.assertEqual(
            melody_of(rows, pulse=0.15).pitches, [62, 64, 66]
        )  # an eighth of 150 ms: 100 ms is a note
        self.assertEqual(
            melody_of(rows, pulse=0.5).pitches, [62, 66]
        )  # an eighth of 500 ms: it is not

    def test_nothing_is_left_when_nothing_is_long_enough(self):
        m = melody_of([(0.0, 0.02, 62), (0.03, 0.05, 64)], pulse=0.3)
        self.assertEqual(
            (m.pitches, m.durations, m.played, m.ignored), ([], [], 2, [True, True])
        )

    def test_nothing_played(self):
        self.assertEqual(query.main_melody([], 0.16).pitches, [])


class HypothesesTests(unittest.TestCase):
    def test_the_readings_of_the_tempo_are_tried_and_the_same_melody_is_not_repeated(
        self,
    ):
        rows, t = [], 0.0
        for pitch in (62, 64, 66, 64, 62, 59, 62, 64):
            rows.append((t, t + 0.14, pitch))
            t += 0.16
        readings = query.hypotheses(played(rows))
        self.assertEqual(
            len(readings), 1
        )  # half and double the eighth give the same melody: every note is long enough, none is double
        self.assertEqual(readings[0].pitches, [62, 64, 66, 64, 62, 59, 62, 64])

    def test_a_slower_reading_can_leave_out_what_a_faster_one_keeps(self):
        # eight notes of 160 ms and one of 80 ms in the middle: with the pulse at 160 it is half an eighth (and alone, not a pair)
        rows, t = [], 0.0
        for pitch, length in (
            (62, 0.16),
            (64, 0.16),
            (66, 0.16),
            (67, 0.08),
            (69, 0.16),
            (71, 0.16),
            (72, 0.16),
            (74, 0.16),
        ):
            rows.append((t, t + length * 0.9, pitch))
            t += length
        readings = query.hypotheses(played(rows))
        self.assertGreaterEqual(len(readings), 2)
        self.assertEqual(
            readings[0].pitches, [62, 64, 66, 69, 71, 72, 74]
        )  # the likeliest reading: the 80 ms note is not melody
        self.assertIn(
            67, [p for r in readings[1:] for p in r.pitches]
        )  # the half-pulse reading keeps it


class RecogniseEventsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = corpus.build_index(corpus.random_walk_tunes(60, 5), 3, 3)
        cls.recogniser = Recogniser(cls.index)

    def performance(self, seed, style, notes=16, noise=Noise()):
        rng = random.Random(seed)
        while True:
            row = rng.randrange(self.index.n_settings)
            lo, hi = self.index.span(row)
            got = excerpt_timed(
                rng, self.index.intervals_of(row), self.index.duration[lo:hi], notes
            )
            if got is not None:
                return (
                    timed_performance(rng, got[0], got[1], noise, STYLES[style]),
                    got[0],
                    row,
                )

    def test_a_steady_performance_gives_the_written_melody(self):
        for seed in range(40):
            events, written, _ = self.performance(seed, "steady")
            self.assertEqual(
                list(untimed_query(query.hypotheses(events)[0].pitches).intervals),
                list(written),
                seed,
            )

    def test_the_ornaments_of_a_session_player_do_not_change_the_melody(self):
        exact = 0
        for seed in range(150):
            events, written, _ = self.performance(seed, "session")
            exact += any(
                list(untimed_query(m.pitches).intervals) == list(written)
                for m in query.hypotheses(events)
            )
        self.assertGreaterEqual(exact / 150, 0.95)

    def test_the_session_player_is_found_at_least_as_often_as_when_every_note_on_counts(
        self,
    ):
        # (a small index: even every note-on finds most of them, the benchmark on 8,000 tunes has the real comparison)
        reduced = counted = 0
        for seed in range(60):
            events, _, row = self.performance(seed, "session")
            truth = int(self.index.tune_id[row])
            result = query.recognise_events(self.recogniser, events).recognition
            reduced += truth in [h.tune_id for h in result.hits[:5]]
            plain = self.recogniser.recognise(
                untimed_query([e.pitch for e in events if e.is_on])
            )
            counted += truth in [h.tune_id for h in plain.hits[:5]]
        self.assertGreaterEqual(reduced, 57)
        self.assertGreaterEqual(reduced, counted)

    def test_the_reading_with_the_best_score_wins_and_the_answer_says_which(self):
        events, _, row = self.performance(3, "session")
        answer = query.recognise_events(self.recogniser, events)
        self.assertEqual(answer.recognition.hits[0].tune_id, int(self.index.tune_id[row]))
        self.assertGreaterEqual(answer.tried, 1)
        self.assertEqual(answer.melody.played, len(query.notes_from_events(events)))

    def test_too_few_notes_are_not_enough_and_nothing_is_not_an_error(self):
        short = query.recognise_events(
            self.recogniser, played([(0.0, 0.2, 62), (0.3, 0.5, 64), (0.6, 0.8, 66)])
        )
        self.assertFalse(short.recognition.enough)
        nothing = query.recognise_events(self.recogniser, [])
        self.assertEqual(
            (
                nothing.recognition.enough,
                nothing.recognition.hits,
                nothing.melody.played,
            ),
            (False, [], 0),
        )


if __name__ == "__main__":
    unittest.main()
