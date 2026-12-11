import unittest

from tunes.common.notes import pitches_from_names


class NameTests(unittest.TestCase):
    def test_names_numbers_and_commas(self):
        self.assertEqual(pitches_from_names(["D", "E", "F#", "G"]), [62, 64, 66, 67])
        self.assertEqual(pitches_from_names(["62,64", "66"]), [62, 64, 66])
        self.assertEqual(
            pitches_from_names(["D E F#, G"]), [62, 64, 66, 67]
        )  # one word with blanks is the same

    def test_sharps_and_flats_in_either_case(self):
        self.assertEqual(
            pitches_from_names(["Bb", "bb", "B", "c#", "Db"]), [70, 70, 71, 73, 73]
        )  # nearest octave each time

    def test_an_octave_is_taken_as_written(self):
        self.assertEqual(
            pitches_from_names(["C4", "A3", "c5", "C#5", "Cb4", "G-1"]),
            [60, 57, 72, 73, 59, 7],
        )

    def test_a_name_with_no_octave_goes_to_the_octave_nearest_to_the_note_before(self):
        self.assertEqual(
            pitches_from_names("D E F# G A B C D".split()),
            [62, 64, 66, 67, 69, 71, 72, 74],
        )  # up the scale
        self.assertEqual(
            pitches_from_names("A G F E D C B A".split()),
            [69, 67, 65, 64, 62, 60, 59, 57],
        )  # and down it
        self.assertEqual(
            pitches_from_names(["G", "D"]), [67, 62]
        )  # a fifth up is a fourth down unless the octave is written
        self.assertEqual(pitches_from_names(["G3", "D4"]), [55, 62])
        self.assertEqual(
            pitches_from_names(["C", "F#"]), [60, 66]
        )  # a tritone: a tie goes up

    def test_what_is_no_note_is_refused_naming_the_word(self):
        for bad in ("H", "D#b", "x2", "C10", "Dm", "128"):
            with self.subTest(bad):
                with self.assertRaises(ValueError) as caught:
                    pitches_from_names(["D", bad])
                self.assertIn(bad, str(caught.exception))

    def test_nothing_is_no_notes(self):
        self.assertEqual(pitches_from_names([]), [])


if __name__ == "__main__":
    unittest.main()
