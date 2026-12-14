"""
Golden tests for tunes.abc.

Pitches (G major, so F is F#): C=0 D=2 E=4 F=6 G=7 A=9 B=11, lowercase = +12.
"""

import itertools
import unittest

from tunes.abc.abc import (
    _TOKEN_RE,
    NO_ONSET,
    IntervalBar,
    abc_pitches,
    parse_abc,
    read_written,
)
from tunes.common.modes import NATURAL, UnknownModeError, key_alterations


def parse(abc, mode="Gmajor", **kwargs):
    return parse_abc(abc, mode, "4/4", **kwargs)


def bar(entry, lead, *body):
    return IntervalBar(entry, lead, tuple(body))


def written(abc, mode="Gmajor"):
    """The bars a snippet is written in (4/4, repeats and endings not expanded)."""
    return parse(abc, mode, expand_repeats=False).bars


def bodies(abc, mode="Gmajor"):
    """Only the bodies of those bars: what a bar holds whatever stands before it."""
    return [list(b.body) for b in written(abc, mode)]


class BasicTests(unittest.TestCase):
    def test_simple_run(self):
        # G(7) A(9) B(11) c(12) d(14): first note has no interval
        self.assertEqual(bodies("GABc d|"), [[2, 2, 1, 2]])

    def test_held_notes_add_zeros(self):
        self.assertEqual(bodies("G2 A B2|"), [[0, 2, 2, 0]])

    def test_empty_and_whitespace(self):
        for text in ("", "   ", "\n\n", "|", "||", "K:Gmajor\n"):
            with self.subTest(text):
                self.assertEqual(bodies(text), [])

    def test_octave_marks(self):
        self.assertEqual(bodies("C c c' C,|"), [[12, 12, -36]])

    def test_line_break_ends_bar(self):
        self.assertEqual(written("ABc\nd e f|"), [bar(None, 0, 2, 1), bar(2, 0, 2, 2)])

    def test_a_backslash_does_not_join_the_bars(self):
        self.assertEqual(written("A B \\\nc d|"), [bar(None, 0, 2), bar(1, 0, 2)])

    def test_the_entry_is_the_interval_from_the_last_note_of_the_bar_before(self):
        self.assertEqual(written("GA|Bc|"), [bar(None, 0, 2), bar(2, 0, 1)])


class KeySignatureTests(unittest.TestCase):
    def test_key_signature_applied(self):
        self.assertEqual(bodies("FGA|", "Gmajor"), [[1, 2]])  # F# G A
        self.assertEqual(bodies("FGA|", "Cmajor"), [[2, 2]])  # F  G A

    def test_unknown_mode_raises(self):
        with self.assertRaises(UnknownModeError):
            bodies("ABc|", "Gblues")

    def test_modes_other_than_major_and_minor(self):
        # E mixolydian = A major (F# C# G#), G# = 8, A = 9
        self.assertEqual(bodies("G A|", "Emixolydian"), [[1]])
        self.assertEqual(bodies("G A|", "Gmajor"), [[2]])

    def test_transposition_invariance(self):
        # the same melodic shape (degrees 0 1 2 3) written in G major and D major
        self.assertEqual(bodies("GABc|", "Gmajor"), bodies("DEFG|", "Dmajor"))


class KeyFieldTests(unittest.TestCase):
    def test_a_key_change_in_the_tune_applies_from_there_on(self):
        # C major has no F#, after K:G the F is F# (6), one below the G (7) before it
        self.assertEqual(
            written("F G|\nK:G\nF G|", "Cmajor"), [bar(None, 0, 2), bar(-1, 0, 1)]
        )
        self.assertEqual(
            written("F G|[K:G]F G|", "Cmajor"), [bar(None, 0, 2), bar(-1, 0, 1)]
        )

    def test_a_key_field_at_the_start_changes_the_key_of_the_argument(self):
        self.assertEqual(bodies("K:D\nF G|", "Cmajor"), [[1]])

    def test_unreadable_fields_are_dropped_not_fatal(self):
        for text in (
            "L:a/8\nA B|",
            "L:1/0\nA B|",
            "M:fast\nA B|",
            "K:G#major\nA B|",
            "A B [L:x/y]|",
        ):
            with self.subTest(text):
                self.assertEqual(bodies(text), [[2]])

    def test_none_and_the_highland_pipe_keys(self):
        self.assertEqual(
            bodies("K:none\nF G|", "Gmajor"), [[2]]
        )  # no signature: F natural (5) to G (7)
        for field in ("K:HP", "K:Hp"):
            self.assertEqual(
                bodies(f"{field}\nF G|", "Cmajor"), [[1]]
            )  # the D signature: F# (6) to G (7)

    def test_accidentals_after_the_tonic_and_exp(self):
        self.assertEqual(
            bodies("K:D =f\nF G|", "Cmajor"), [[2]]
        )  # D major, but F natural
        self.assertEqual(
            bodies("K:D exp ^g\nF G|", "Cmajor"), [[3]]
        )  # only G sharp: F natural (5) to G# (8)
        self.assertEqual(bodies("K:C exp ^f\nC F|", "Gmajor"), [[6]])

    def test_a_field_of_accidentals_only_adds_them_to_the_key_in_force(self):
        # G major (F#), then C sharp as well
        self.assertEqual(
            written("F c|[K:^c]F c|", "Gmajor"), [bar(None, 0, 6), bar(-6, 0, 7)]
        )

    def test_clef_and_transposition_words_are_dropped_from_a_key(self):
        self.assertEqual(bodies("K:G clef=bass transpose=-2\nF G|", "Cmajor"), [[1]])
        self.assertEqual(bodies("K:D treble\nF G|", "Cmajor"), [[1]])

    def test_a_key_with_more_than_seven_accidentals_is_dropped(self):
        self.assertEqual(bodies("K:G#major\nF G|", "Gmajor"), [[1]])  # stays G major

    def test_other_information_lines_are_not_music(self):
        self.assertEqual(
            written("A B|\nW: From Z: Y\nF: http://x.org/a b.abc\nN:A B C\nc d|"),
            [bar(None, 0, 2), bar(1, 0, 2)],
        )

    def test_every_mode_gives_the_signature_of_tunes_modes(self):
        # locrian is the mode a hand-made table gets wrong (C locrian has five flats, not seven sharps)
        for letter, accidental, spelling in itertools.product(
            "ABCDEFG",
            ("", "#", "b"),
            (
                "",
                "m",
                "maj",
                "ion",
                "min",
                "aeo",
                "mix",
                "dor",
                "phr",
                "lyd",
                "loc",
                "major",
                "minor",
                "dorian",
                "locrian",
            ),
        ):
            name = letter + accidental + spelling
            try:
                alterations = key_alterations(name)
            except UnknownModeError:
                continue
            with self.subTest(name):
                pitches = [NATURAL[note] + alterations.get(note, 0) for note in "CDEFGAB"]
                self.assertEqual(
                    bodies("C D E F G A B|", name),
                    [[b - a for a, b in zip(pitches, pitches[1:])]],
                )

    def test_c_locrian_has_five_flats(self):
        self.assertEqual(bodies("B c|", "Clocrian"), [[2]])  # Bb, c


class AccidentalTests(unittest.TestCase):
    def test_explicit_accidentals_and_persistence(self):
        # F#(key) ^F(F#) F(persists F#) =F(F natural) F(persists natural)
        self.assertEqual(bodies("F ^F F =F F|"), [[0, 0, -1, 0]])

    def test_persistence_ends_at_the_bar_line(self):
        self.assertEqual(
            written("G =F F|F|"), [bar(None, 0, -2, 0), bar(1, 0)]
        )  # F is F# again (6), one above the natural F (5) before

    def test_persistence_is_per_octave(self):
        # =F is natural in the low octave only, f is still f# from the key signature
        self.assertEqual(bodies("=F f|"), [[13]])

    def test_double_accidentals(self):
        self.assertEqual(bodies("C ^^C _C|"), [[2, -3]])


class SpellingTests(unittest.TestCase):
    def test_an_accidental_holds_for_the_same_pitch_however_the_octave_is_written(self):
        self.assertEqual(
            bodies("^G g,|", "Cmajor"), [[0]]
        )  # g, is the G below middle C, as G is
        self.assertEqual(bodies("^g G'|", "Cmajor"), [[0]])


class IgnoredMarkupTests(unittest.TestCase):
    PLAIN = [[2, 1, 2]]  # A B c d

    def test_grace_notes_are_ignored(self):
        self.assertEqual(bodies("{F}ABc d|"), self.PLAIN)
        self.assertEqual(bodies("{/F}ABc d|"), self.PLAIN)
        self.assertEqual(bodies("{FGA}ABc d|"), self.PLAIN)

    def test_header_lines_comments_and_symbols(self):
        text = 'X:1\nT:Test\nM:4/4\nL:1/8\nK:Gmajor\n% a comment\nw: la la la\n"G"ABc d| % trailing\n'
        self.assertEqual(bodies(text), self.PLAIN)

    def test_chord_symbols_and_decorations(self):
        self.assertEqual(bodies('"Am"A "G"B|'), [[2]])
        self.assertEqual(bodies("!trill!A ~B c|"), [[2, 1]])
        self.assertEqual(bodies("[K:D]A B|"), [[2]])

    def test_broken_rhythm_keeps_even_slots(self):
        self.assertEqual(bodies("A>B c<d|"), self.PLAIN)

    def test_a_decoration_does_not_glue_its_neighbours_into_one_length(self):
        self.assertEqual(
            bodies("A!trill!2 B|"), bodies("A B|")
        )  # the 2 is not a length of A
        self.assertEqual(bodies('A"G"2 B|'), bodies("A B|"))


class RestAndChordTests(unittest.TestCase):
    def test_rest_occupies_a_slot(self):
        self.assertEqual(bodies("A B z B c|"), [[2, 0, 0, 1]])

    def test_long_rest(self):
        self.assertEqual(bodies("A z2 B|"), [[0, 0, 2]])

    def test_a_leading_rest_moves_the_first_onset_and_leaves_the_bar_its_length(self):
        self.assertEqual(written("z A B|"), [bar(None, 1, 0, 2)])

    def test_a_Z_is_a_whole_bar_of_the_meter(self):
        for meter, slots in (
            ("4/4", 8),
            ("6/8", 6),
            ("3/4", 6),
            ("(2+3)/8", 5),
            ("C|", 8),
        ):
            with self.subTest(meter):
                self.assertEqual(parse_abc("Z|", "Gmajor", meter).bars[0].slots, slots)

    def test_a_whole_bar_rest_next_to_notes_is_a_stray_mark(self):
        # collections have bars like ``|:X"Am"ed cB cd |``: the bar is the six eighths of the notes, not a bar of rest and six more
        self.assertEqual(parse_abc('|:X"Am"ed cB cd |', "Aminor", "3/4").bars[0].slots, 6)
        self.assertEqual(parse("Z A B|").bars[0].slots, 2)
        self.assertEqual(parse("A B Z|").bars[0].slots, 2)
        self.assertEqual(
            parse("Z|A B|").bars[0].slots, 8
        )  # alone in its bar it is what it says

    def test_a_capital_Z_is_a_whole_bar_of_rest(self):
        self.assertEqual(
            parse("A B|Z|c d|").bars,
            [bar(None, 0, 2), bar(None, NO_ONSET, *[0] * 7), bar(1, 0, 2)],
        )  # 4/4: eight slots

    def test_chord_counts_as_its_top_note(self):
        self.assertEqual(bodies("A [Bd] c d|"), [[5, -2, 2]])

    def test_chord_length(self):
        self.assertEqual(bodies("A [Bd]2 c|"), [[5, 0, -2]])
        self.assertEqual(
            bodies("[G,2G2] B|"), [[0, 4]]
        )  # inner length 2, top note G(7), then B(11)


class UnclosedAndOddTests(unittest.TestCase):
    def test_a_bracket_that_no_bracket_closes_is_no_chord(self):
        # "[" at the end of a line (the volta number is on the next one) or a lost "]" must not swallow what follows it
        self.assertEqual(bodies("A [B\nc d|"), bodies("A B\nc d|"))
        self.assertEqual(len(parse("A B :|[\n2 c d|").bars), 3)

    def test_a_bracket_without_its_closing_one_before_the_bar_line_is_a_typo_and_loses_no_notes(
        self,
    ):
        # real collections have ``|[D2B {d}BAB GFD|``: the bar is its nine notes, the next bar is not lost
        self.assertEqual(parse("A B c|[D E F|G A B|").source, [0, 1, 2])
        self.assertEqual(bodies("A B c|[D E F|G A B|"), bodies("A B c|D E F|G A B|"))
        self.assertEqual(
            bodies("A B c|[D E F|]G A B|"), bodies("A B c|D E F|G A B|")
        )  # the ``]`` after the bar line is not its closing one
        self.assertEqual(
            bodies("A [B c] d|"), bodies("A c d|")
        )  # a chord that is closed is still a chord (its top note)
        self.assertEqual(
            bodies("[K:D]A [B c] d|"), bodies("[K:D]A c d|")
        )  # an inline field's ``]`` does not close a chord either

    def test_a_note_with_no_length_is_no_note(self):
        tune = parse("A B0|")
        self.assertEqual(tune.bars, [bar(None, 0)])  # one slot, A
        self.assertEqual(tune.bars[0].slots, 1)
        self.assertEqual(parse("A B0 c|").bars[0].slots, 2)

    def test_a_zero_denominator_is_read_as_the_plain_length(self):
        self.assertEqual(bodies("A/0 B|"), bodies("A B|"))
        self.assertEqual(bodies("[AB]/0 c|"), bodies("B c|"))

    def test_a_tune_may_start_with_an_ending_mark(self):
        self.assertEqual(parse(":|1A B|").source, [0])

    def test_a_colon_after_music_is_an_end_repeat_whose_bar_line_was_left_out(self):
        self.assertEqual(self.order("|:A B|c d:\ne f|"), self.order("|:A B|c d:|\ne f|"))
        self.assertEqual(self.order("|:A B|c d:\ne f|"), [0, 1, 0, 1, 2])
        self.assertEqual(self.order("A B c d:|"), self.order("A B c d:"))

    def test_a_colon_after_an_ending_number_is_no_bar_line(self):
        # ``|1 :c d:|2 :e f||`` is in real collections, the colon is junk, the endings are the endings
        plain = self.order("|:A B|1 c d:|2 e f||")
        self.assertEqual(plain, [0, 1, 0, 2])
        for text in (
            "|:A B|1 :c d:|2 :e f||",
            "|:A B|1: c d:|2: e f||",
            "|:A B|[1 :c d:|[2 :e f||",
        ):
            with self.subTest(text):
                self.assertEqual(self.order(text), plain)
        self.assertEqual(
            self.order("|:A B|c d::e f:|"), [0, 1, 0, 1, 2, 2]
        )  # :: is a bar line (end one repeat, start the next)

    def order(self, abc):
        return parse(abc).source

    def test_a_stray_close_bracket_is_ignored(self):
        self.assertEqual(bodies("A ] B|"), bodies("A B|"))


class DurationTests(unittest.TestCase):
    def test_unit_note_length_header(self):
        self.assertEqual(bodies("A2 B2 c2 d2|"), [[0, 2, 0, 1, 0, 2, 0]])
        self.assertEqual(bodies("L:1/16\nA2 B2 c2 d2|"), [[2, 1, 2]])
        self.assertEqual(bodies("L:1/4\nA B|"), [[0, 2, 0]])

    def test_sixteenth_pairs_keep_the_first_note(self):
        self.assertEqual(bodies("e/f/ g|"), [[3]])
        self.assertEqual(bodies("e/f/g/a/ b|"), [[3, 4]])

    def test_dotted_pair_written_out(self):
        # A3/2 B/ c: A on slot 0, B on slot 1, c on slot 2
        self.assertEqual(bodies("A3/2B/ c|"), [[2, 1]])

    def test_a_tie_may_follow_a_space(self):
        self.assertEqual(bodies("A - A B|"), bodies("A- A B|"))

    def test_a_chord_is_tied_only_if_all_its_notes_are(self):
        def onsets(abc):
            return read_written(abc, "Cmajor", "4/4")[0][0].onsets

        self.assertEqual(onsets("[CE]-[CE] A|"), {0: 4, 2: 9})  # held
        self.assertEqual(onsets("[C-E-][CE] A|"), {0: 4, 2: 9})
        self.assertEqual(
            onsets("[CE-][CE] A|"), {0: 4, 1: 4, 2: 9}
        )  # only E is tied: the second chord sounds again

    def test_a_tie_keeps_its_accidental_over_the_bar_line(self):
        # F# held over the bar line: no onset at slot 0, G (7) is the first onset, one above the F# (6) it follows
        self.assertEqual(written("^F-|F G|", "Cmajor"), [bar(None, 0), bar(1, 1, 0)])

    def test_ties_merge_equal_pitches_including_across_bars(self):
        self.assertEqual(bodies("A2-A2|"), [[0, 0, 0]])
        self.assertEqual(
            written("A2-|A2 B|"), [bar(None, 0, 0), bar(2, 2, 0, 0)]
        )  # the second A is held: B is the first onset, at slot 2
        self.assertEqual(
            bodies("A-B|"), [[2]]
        )  # a tie to a different pitch is not a merge


class TripletTests(unittest.TestCase):
    def test_triplet_keeps_first_and_last(self):
        self.assertEqual(bodies("(3ABc d|"), [[3, 2]])

    def test_glued_triplet_reads_exactly_three_notes(self):
        self.assertEqual(bodies("(3ABcdef|"), [[3, 2, 2, 2]])

    def test_triplet_of_one_note(self):
        self.assertEqual(bodies("(3AAA B|"), [[0, 2]])

    def test_triplet_with_a_rest_is_timed_like_any_other(self):
        # B, the rest and c share two slots: c starts at 2 1/3, so it lies in slot 2, and d in slot 3
        self.assertEqual(bodies("A (3Bz c d|"), [[2, 1, 2]])

    def test_a_triplet_of_sixteenths_is_one_eighth_long(self):
        # d/ e/ f/ in the time of one eighth: only d starts a slot, g follows one slot later (d=14, g=19)
        self.assertEqual(bodies("(3d/e/f/ g|"), [[5]])

    def test_grace_notes_have_no_time_so_they_do_not_count_in_a_tuplet(self):
        for text in ("(3{g}ABc d|", "(3A{g}Bc d|", "(3{g}A{ag}B{g}c d|"):
            with self.subTest(text):
                self.assertEqual(bodies(text), [[3, 2]])
        # the bar is the length of the plain triplet, not one slot longer
        self.assertEqual(
            parse("(3{g}ABc d|").bars[0].slots, parse("(3ABc d|").bars[0].slots
        )

    def test_a_tuplet_goes_on_over_a_line_break(self):
        # (3AB c: the line break ends the bar, not the tuplet, c is two thirds of an eighth long and d starts in c's slot
        bars, _ = read_written("(3AB\nc d|", "Cmajor", "4/4")
        self.assertEqual([b.slots for b in bars], [2, 2])
        self.assertEqual(bars[1].onsets, {0: 12})

    def test_a_tuplet_in_a_compound_meter_defaults_to_three(self):
        # (5 is five in the time of three in 6/8 (7 in the time of 3 and 9 too), five in the time of two elsewhere
        self.assertEqual(parse_abc("(5ABcde|", "Gmajor", "6/8").bars[0].slots, 3)
        self.assertEqual(parse_abc("(5ABcde|", "Gmajor", "4/4").bars[0].slots, 2)

    def test_other_tuplets_scale_the_notes(self):
        # (2: two notes in the time of three, A at 0, B at 1 1/2 (slot 1), c at 3
        self.assertEqual(bodies("(2AB c|"), [[2, 0, 1]])
        # (4: four notes in the time of three, 3/4 each: A at 0 (B at 3/4 is in its slot and dropped), c at 1 1/2, d at 2 1/4, e at 3
        self.assertEqual(bodies("(4ABcd e|"), [[3, 2, 2]])


class RepeatTests(unittest.TestCase):
    EXPECTED = [bar(None, 0, 2, 1, 2), bar(2, 0, 2, 1, 2), bar(-5, 0, 2, 1, 4)]

    def test_repeats_and_numbered_endings_are_ignored(self):
        self.assertEqual(written("|:ABc d:|1 efg a|2 efg b|]"), self.EXPECTED)

    def test_bracketed_endings_are_not_chords(self):
        self.assertEqual(written("|:ABc d|[1 efg a:|[2 efg b|]"), self.EXPECTED)


class SelfContainedBarTests(unittest.TestCase):
    """v2 bars: entry + lead + body on a fixed grid, the body never depends on the neighbouring bars."""

    def test_first_bar_has_no_entry_and_full_length(self):
        self.assertEqual(
            parse("GABc d|").bars, [bar(None, 0, 2, 2, 1, 2)]
        )  # 5 slots = 4 body values + slot 0

    def test_entry_links_bars(self):
        # d(14) e(16) d(14) c(12) after a bar that ended on c(12): entry +2
        self.assertEqual(
            parse("GABc|dedc|").bars, [bar(None, 0, 2, 2, 1), bar(2, 0, 2, -2, -2)]
        )

    def test_body_does_not_depend_on_the_previous_bar(self):
        after_g = parse("G|ABcd|").bars[1]
        after_d = parse("D|ABcd|").bars[1]
        self.assertEqual((after_g.entry, after_d.entry), (2, 7))
        self.assertEqual(after_g.body, after_d.body)
        self.assertEqual(after_g.body, (2, 1, 2))

    def test_held_notes(self):
        self.assertEqual(parse("G2 A B2|").bars, [bar(None, 0, 0, 2, 2, 0)])

    def test_leading_rest_moves_the_first_onset(self):
        self.assertEqual(parse("z A B c|").bars, [bar(None, 1, 0, 2, 1)])
        self.assertEqual(parse("G|z A B c|").bars[1], bar(2, 1, 0, 2, 1))

    def test_bar_without_onsets(self):
        self.assertEqual(
            parse("A B|z4|c d|").bars,
            [
                bar(None, 0, 2),
                bar(None, NO_ONSET, 0, 0, 0),
                bar(1, 0, 2),
            ],  # the rest bar does not move the pitch
        )

    def test_tie_across_the_bar_line(self):
        self.assertEqual(parse("A2-|A2 B|").bars, [bar(None, 0, 0), bar(2, 2, 0, 0)])

    def test_dotted_pair_and_unit_length(self):
        self.assertEqual(parse("A3/2B/ c|").bars, [bar(None, 0, 2, 1)])
        self.assertEqual(parse("L:1/16\nA2 B2 c2 d2|").bars, [bar(None, 0, 2, 1, 2)])

    def test_accidental_persistence_is_kept(self):
        self.assertEqual(parse("F ^F F =F F|").bars, [bar(None, 0, 0, 0, -1, 0)])

    def test_slots_is_body_length_plus_one(self):
        for b in parse("G2 A B2|c d e f g a b c'|z4|").bars:
            self.assertEqual(b.slots, len(b.body) + 1)

    def test_to_dict(self):
        self.assertEqual(
            bar(2, 0, 1, 2).to_dict(), {"entry": 2, "lead": 0, "body": [1, 2]}
        )


class RepeatExpansionTests(unittest.TestCase):
    def order(self, abc, **kwargs):
        return parse(abc, **kwargs).source

    def test_simple_repeat(self):
        tune = parse("|:ABc d:|")
        self.assertEqual(tune.source, [0, 0])
        # second pass: entry measured from the last note before the repeat (d=14 -> A=9)
        self.assertEqual(tune.bars, [bar(None, 0, 2, 1, 2), bar(-5, 0, 2, 1, 2)])

    def test_repeat_in_the_middle(self):
        self.assertEqual(self.order("|:A B|c d:|e f|"), [0, 1, 0, 1, 2])

    def test_end_repeat_without_start_mark_repeats_from_the_beginning(self):
        self.assertEqual(self.order("A B|c d:|e f|"), [0, 1, 0, 1, 2])

    def test_consecutive_repeated_sections(self):
        self.assertEqual(self.order("|:A:||:B:|"), [0, 0, 1, 1])
        self.assertEqual(
            self.order("|:A:|B:|"), [0, 0, 1, 1]
        )  # a bare :| repeats from the previous repeat

    def test_first_and_second_endings(self):
        self.assertEqual(self.order("|:A B|c d|1 e f:|2 g a|"), [0, 1, 2, 0, 1, 3])

    def test_bracketed_endings(self):
        self.assertEqual(self.order("|:A B|[1 c d:|[2 e f|"), [0, 1, 0, 2])

    def test_ending_marker_on_the_next_line(self):
        self.assertEqual(self.order("|:A B|\n[1 c d:|[2 e f|"), [0, 1, 0, 2])

    def test_a_third_ending_is_played_on_the_third_pass(self):
        self.assertEqual(self.order("|:A|1 B:|2 C|3 D|"), [0, 1, 0, 2, 0, 3])

    def test_end_repeat_without_start_mark_repeats_from_the_latest_double_bar(self):
        self.assertEqual(self.order("A B||c d|e f:|"), [0, 1, 2, 1, 2])

    def test_an_ending_may_list_its_passes(self):
        self.assertEqual(self.order("|:A|[1,3 B:|[2,4 C:|"), [0, 1, 0, 2, 0, 1, 0, 2])

    def test_an_absurd_number_of_passes_is_a_typo_and_the_tune_is_played_as_written(
        self,
    ):
        self.assertEqual(self.order("|:A|1 B:|2 C|[999999 D|"), [0, 1, 2, 3])
        self.assertEqual(self.order("|:" + ":" * 40 + "A B:|"), [0])

    def test_a_double_colon_start_plays_three_times(self):
        self.assertEqual(self.order("|::A B|C D:|"), [0, 1, 0, 1, 0, 1])

    def test_music_after_the_endings_is_played_once(self):
        self.assertEqual(self.order("|:A|1 B:|2 C||D|E|"), [0, 1, 0, 2, 3, 4])

    # ABC 2.1 4.8 to 4.10: what a repeated section and its endings are
    def test_an_ending_lasts_until_a_double_bar_or_an_end_repeat_not_until_the_next_bar_line(
        self,
    ):
        self.assertEqual(self.order("|:A|1 B|C :|2 D|E ||F|"), [0, 1, 2, 0, 3, 4, 5])

    def test_the_next_ending_closes_the_one_before_it_even_without_an_end_repeat(self):
        self.assertEqual(self.order("|:A|1 B|2 C||"), [0, 1, 0, 2])

    def test_an_end_repeat_at_the_end_of_a_line_and_its_ending_mark_on_the_next_are_one_bar_line(
        self,
    ):
        self.assertEqual(self.order("|:A|1 B:|\n[2 C|"), [0, 1, 0, 2])
        self.assertEqual(self.order("|:A|1 B:| [2 C|"), [0, 1, 0, 2])

    def test_a_start_mark_that_nothing_closes_is_played_once(self):
        self.assertEqual(self.order("|:A B|C D|"), [0, 1])

    def test_a_double_bar_inside_a_section_that_has_a_start_mark_does_not_end_it(self):
        self.assertEqual(self.order("|:A||B:|"), [0, 1, 0, 1])

    def test_an_end_repeat_after_the_last_ending_is_no_request_to_play_the_ending_again(
        self,
    ):
        self.assertEqual(self.order("|:A|1 B:|2 C:|D|"), [0, 1, 0, 2, 3])
        # an ending of two bars, closed by :|
        self.assertEqual(self.order("|:A|1 B:|2 C|D :|E|"), [0, 1, 0, 2, 3, 4])
        self.assertEqual(self.order("|:A|1 B|C :|2 D|E :|"), [0, 1, 2, 0, 3, 4])

    def test_numbering_that_starts_again_at_1_is_the_next_section_whose_start_mark_was_left_out(
        self,
    ):
        self.assertEqual(self.order("|:A|1 B:|2 C|1 D:|2 E|"), [0, 1, 0, 2, 3, 4])

    def test_the_colons_of_a_start_count_when_an_end_repeat_closes_the_section(self):
        self.assertEqual(self.order("|::A|1 B:|2 C:|3 D||"), [0, 1, 0, 2, 0, 3])
        # ``|::`` and ``::|`` each mean three times: three, not four
        self.assertEqual(self.order("|::A B|C D::|"), [0, 1, 0, 1, 0, 1])

    def test_written_out_equals_repeat_signs(self):
        self.assertEqual(parse("A B|c d|A B|c d|").bars, parse("|:A B|c d:|").bars)
        self.assertEqual(
            parse("A B|c d|e f|A B|c d|g a|").bars,
            parse("|:A B|c d|1 e f:|2 g a|").bars,
        )

    def test_expansion_can_be_switched_off(self):
        self.assertEqual(self.order("|:A B|c d:|", expand_repeats=False), [0, 1])

    def test_malformed_repeats_terminate(self):
        for text in ("A:|:|:|B", "|1 A :|2 B|", "::|A|::", ":|:|:|", "|:|:|:A"):
            with self.subTest(text):
                self.assertIsInstance(parse(text).source, list)


def tokens(line):
    """``(kind, text)`` of every token of a line of music, white space left out."""
    return [
        (m.lastgroup, m.group())
        for m in _TOKEN_RE.finditer(line)
        if m.lastgroup != "space"
    ]


class TokenTests(unittest.TestCase):
    """What ``_TOKEN_RE`` makes of the music code, a construct at a time. The section numbers are those of ABC 2.1
    (https://abcnotation.com/wiki/abc:standard:v2.1), the sentences quoted in the comments are what the standard says.
    """

    def test_a_note_is_accidental_letter_octave_marks_and_length(self):  # 4.1-4.3
        self.assertEqual(
            tokens("^^C,',3/2 _b'// =G,4 A/ A/4 A14"),
            [
                ("note", "^^C,',3/2"),
                ("note", "_b'//"),
                ("note", "=G,4"),
                ("note", "A/"),
                ("note", "A/4"),
                ("note", "A14"),
            ],
        )

    def test_broken_rhythm_is_one_token_of_one_to_three_signs(self):  # 4.4
        self.assertEqual(
            [t for t in tokens("a>b c<d e>>f g<<<a") if t[0] == "broken"],
            [("broken", ">"), ("broken", "<"), ("broken", ">>"), ("broken", "<<<")],
        )

    def test_rests_and_multi_measure_rests(self):  # 4.5
        self.assertEqual(
            tokens("z2 x/ Z4 X"),
            [("rest", "z2"), ("rest", "x/"), ("rest", "Z4"), ("rest", "X")],
        )

    def test_every_bar_line_of_the_standard_is_one_token(
        self,
    ):  # 4.8: "quite liberal", e.g. |[| and [|:::
        for bar in (
            "|",
            "||",
            "|]",
            "[|",
            "|:",
            ":|",
            "::",
            ":|:",
            ":||:",
            "|::",
            "::|",
            "[|]",
            "|[|",
            "[|:::",
        ):
            with self.subTest(bar):
                self.assertEqual(tokens(bar), [("barline", bar)])

    def test_a_dotted_bar_line_is_a_dot_and_a_bar_line(self):  # 4.8: ".|"
        self.assertEqual(tokens(".|"), [("shorthand", "."), ("barline", "|")])

    def test_an_ending_is_a_list_of_numbers_and_ranges_with_no_spaces(
        self,
    ):  # 4.9, 4.10: [1,3  [1-3  [1,3,5-7  |1  :|2
        for bar in ("|1", ":|2", "[1", "[2", "[1,3", "[1-3", "[1,3,5-7", ":|[2"):
            with self.subTest(bar):
                self.assertEqual(tokens(bar), [("barline", bar)])
        self.assertEqual(
            tokens("| [1"), [("barline", "|"), ("barline", "[1")]
        )  # "| [1" is legal (a space before the bracket)

    def test_a_lone_dash_or_comma_after_a_bar_line_is_no_part_of_it(
        self,
    ):  # the standard knows no such ending
        self.assertEqual(tokens("|-"), [("barline", "|"), ("tie", "-")])
        self.assertEqual(tokens("|:,"), [("barline", "|:"), ("other", ",")])

    def test_a_chord_after_a_bar_line_is_not_a_bar_line(
        self,
    ):  # 4.17 against 4.8 and 4.9
        self.assertEqual(
            tokens("|[D2B]2"),
            [
                ("barline", "|"),
                ("open", "["),
                ("note", "D2"),
                ("note", "B"),
                ("close", "]2"),
            ],
        )

    def test_inline_fields_are_the_ones_the_standard_allows(
        self,
    ):  # 3.2: I K L M m N P Q R r U V
        text = (
            "[K:G] [M:9/8] [L:1/8] [Q:1/4=120] [P:A] [r:a remark] [I:setbarnb 10] [V:2]"
        )
        self.assertEqual([kind for kind, _ in tokens(text)], ["field"] * 8)

    def test_tuplets_in_the_simple_and_the_general_form(
        self,
    ):  # 4.13: (2 to (9, and (p:q:r with p any number
        for form in (
            "(3",
            "(5",
            "(3:2",
            "(3:2:2",
            "(3::2",
            "(3::",
            "(11:8:11",
            "(12:8",
        ):
            with self.subTest(form):
                self.assertEqual(
                    tokens(form + "abc"),
                    [("tuplet", form), ("note", "a"), ("note", "b"), ("note", "c")],
                )
        self.assertEqual(
            tokens("(33abc")[:2], [("tuplet", "(3"), ("other", "3")]
        )  # without colons only (2 to (9 are tuplets

    def test_a_chord_symbol_and_an_annotation_are_one_string_each(self):  # 4.18, 4.19
        self.assertEqual(
            tokens('"Am7"A2 "^above" "<(" ">)" "G(Em)" "C/E"'),
            [
                ("text", '"Am7"'),
                ("note", "A2"),
                ("text", '"^above"'),
                ("text", '"<("'),
                ("text", '">)"'),
                ("text", '"G(Em)"'),
                ("text", '"C/E"'),
            ],
        )

    def test_decorations_in_their_forms(self):  # 4.14
        self.assertEqual(
            tokens("!trill!A4 !D.S.! !>! !<(! +trill+"),
            [
                ("decoration", "!trill!"),
                ("note", "A4"),
                ("decoration", "!D.S.!"),
                ("decoration", "!>!"),
                ("decoration", "!<(!"),
                ("decoration", "+trill+"),
            ],
        )
        self.assertEqual(
            [kind for kind, _ in tokens(".A ~B HLMOPSTuv")],
            ["shorthand", "note", "shorthand", "note"] + ["shorthand"] * 9,
        )

    def test_a_decoration_name_has_no_space_bracket_bar_or_colon(
        self,
    ):  # 4.14: "symbol names may not contain any spaces, [, ], | or : signs"
        self.assertEqual(
            tokens("!a b!"),
            [("other", "!"), ("note", "a"), ("note", "b"), ("other", "!")],
        )  # not "!da capo!"
        self.assertEqual(
            tokens("[+GB][+GB]"),
            [
                ("open", "["),
                ("other", "+"),
                ("note", "G"),
                ("note", "B"),
                ("close", "]"),
                ("open", "["),
                ("other", "+"),
                ("note", "G"),
                ("note", "B"),
                ("close", "]"),
            ],
        )
        self.assertEqual(
            [kind for kind, _ in tokens("c!d|e!f")],
            ["note", "other", "note", "barline", "note", "other", "note"],
        )

    def test_slurs_grace_notes_the_spacer_the_overlay_and_the_reserved_characters(
        self,
    ):  # 4.11, 4.12, 6.1.2, 7.4, 8.1
        self.assertEqual(
            tokens("(c (d) {/g}"),
            [
                ("slur", "("),
                ("note", "c"),
                ("slur", "("),
                ("note", "d"),
                ("slur", ")"),
                ("grace", "{/"),
                ("note", "g"),
                ("grace", "}"),
            ],
        )
        self.assertEqual(tokens("y &"), [("spacer", "y"), ("overlay", "&")])
        self.assertEqual([kind for kind, _ in tokens("*#;?@`$")], ["ignored"] * 7)

    def test_a_backslash_continues_a_line_only_at_its_end(self):  # 6.1.1
        self.assertEqual(tokens("A \\"), [("note", "A"), ("continuation", "\\")])
        self.assertEqual(tokens("A \\ B")[1], ("other", "\\"))

    def test_the_tokens_cover_the_line_whatever_it_holds(self):
        for line in (
            "^^C,',3/2 {/g}A>B [CEG]2-[CEG] (3:2:2 abc|]",
            '"Am" !trill!A2 +x+ [K:G] |1 :|2 [1,3 y2 & \\',
            ']|[1 :: ( ) { } ! + " é\x00 ~.',
        ):
            with self.subTest(line):
                self.assertEqual(
                    "".join(m.group() for m in _TOKEN_RE.finditer(line)), line
                )


class StandardReadingTests(unittest.TestCase):
    """The places where the pattern changed to follow the standard: what the reader makes of them (Cmajor, 4/4, L:1/8)."""

    @staticmethod
    def bars(abc):
        return [
            (bar.slots, bar.entry, list(bar.body))
            for bar in parse_abc(abc, "Cmajor", "4/4").bars
        ]

    def test_a_tuplet_of_two_digits_is_a_tuplet_and_not_two_bar_lines(
        self,
    ):  # 4.13: (p:q:r, p any number
        # 11 notes in the time of 8 eighths: one bar of 8 slots. Before, "(11:8:11" was a slur, two digits and two stray colons.
        self.assertEqual(
            self.bars("(11:8:11 abcdefgabcd|"), [(8, None, [-9, 2, 3, 2, 2, -9, 2])]
        )
        self.assertEqual(
            [slots for slots, _, _ in self.bars("(10:8:10 abcdefgabc|d|")], [8, 1]
        )

    def test_a_plus_inside_a_chord_is_not_a_decoration_that_swallows_the_bracket(
        self,
    ):  # 4.14: no [ or ] in a symbol name
        # Nottingham "Dance All Night" has [+GB][+GB]: "+GB][+" was read as one +decoration+ and the bar came out two slots short.
        typo, clean = "L:1/4\nB/2G/2A/2G/2 [+GB][+GB]|", "L:1/4\nB/2G/2A/2G/2 [GB][GB]|"
        self.assertEqual(self.bars(typo), self.bars(clean))
        self.assertEqual(self.bars(typo)[0][0], 8)

    def test_exclamation_marks_around_music_are_not_a_decoration(
        self,
    ):  # 4.14: "!da capo! is not" legal either
        self.assertEqual(
            self.bars("A !B c! D|"), [(4, None, [2, 1, -10])]
        )  # all four notes are read
        # the old line-break dialect ("I:linebreak !"): a bar line between two ! is still a bar line
        self.assertEqual(self.bars("A B!c|d!e f|"), [(3, None, [2, 1]), (3, 2, [2, 1])])

    def test_a_dash_after_a_repeat_start_does_not_change_how_often_it_repeats(
        self,
    ):  # 4.10: an ending is a list of numbers and ranges
        # "|::" repeats three times, before, "-" after it was taken for part of the bar line and the section was played twice
        self.assertEqual(
            read_written("|::-ABc d:|", "Cmajor", "4/4")[1],
            read_written("|::ABc d:|", "Cmajor", "4/4")[1],
        )
        self.assertEqual(read_written("|::-ABc d:|", "Cmajor", "4/4")[1], [0, 0, 0])

    def test_a_broken_rhythm_mark_does_not_glue_an_ending_number_to_the_digit_after_it(
        self,
    ):  # 4.4 and 4.9: two tokens
        # before, the mark was deleted first and ":|1<2" was ending 12
        self.assertEqual(
            read_written("|:AB:|1<2 cd|", "Cmajor", "4/4")[1],
            read_written("|:AB:|1 2 cd|", "Cmajor", "4/4")[1],
        )

    def test_decorations_and_strings_still_stand_for_white_space(self):
        for decorated, plain in (
            ('"Am"A !trill!B c|', "A B c|"),
            ("+trill+A ~B c|", "A B c|"),
            ("!fermata!A>!trill!B c<d|", "A B c d|"),
        ):
            with self.subTest(decorated):
                self.assertEqual(self.bars(decorated), self.bars(plain))


class PhrasePitchesTests(unittest.TestCase):
    """``abc_pitches``: the notes of a typed phrase for a query, as MIDI numbers."""

    def test_the_notes_in_the_order_they_are_written(self):
        self.assertEqual(abc_pitches("D2 E ^F G"), [62, 64, 66, 67])
        self.assertEqual(abc_pitches("c d e' C, D,,"), [72, 74, 88, 48, 38])

    def test_the_key_gives_the_accidentals(self):
        self.assertEqual(abc_pitches("F G", "Gmajor"), [66, 67])
        self.assertEqual(abc_pitches("F =F G", "Gmajor"), [66, 65, 67])
        self.assertEqual(abc_pitches("[K:D]c"), [73])

    def test_a_note_shorter_than_a_slot_is_a_note(self):
        # the grid of a bar would keep two of them
        self.assertEqual(abc_pitches("D/ E/ F/ G/"), [62, 64, 65, 67])

    def test_rests_lengths_bar_lines_and_repeats_do_not_matter(self):
        self.assertEqual(abc_pitches("|:D3 z E2|F G:|"), [62, 64, 65, 67])
        # a tie is one sounding note, but the query merges equal neighbours
        self.assertEqual(abc_pitches("D-D E"), [62, 62, 64])
        # a chord is its top note, a grace note is nothing
        self.assertEqual(abc_pitches("[DF]2 A {c}B"), [65, 69, 71])

    def test_a_chord_that_is_never_closed_loses_no_note(self):
        self.assertEqual(abc_pitches("A [B c d"), [69, 71, 72, 74])

    def test_nothing_is_a_phrase_of_no_notes_and_a_bad_key_is_refused(self):
        self.assertEqual(abc_pitches(""), [])
        self.assertEqual(abc_pitches("z2 | z"), [])
        with self.assertRaises(UnknownModeError):
            abc_pitches("D E", "Hmajor")


if __name__ == "__main__":
    unittest.main()
