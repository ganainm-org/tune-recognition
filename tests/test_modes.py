import unittest

from tunes.common.modes import (
    LETTERS,
    NATURAL,
    UnknownModeError,
    key_alterations,
    parse_mode,
)

# Semitone patterns written down independently of tunes.modes (which derives signatures from the circle of fifths).
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "locrian": [0, 1, 3, 5, 6, 8, 10],
}


def expected_signature(letter: str, acc: int, mode: str):
    """Alterations needed per letter so that the natural-letter scale equals the mode, None if a double accidental."""
    tonic = NATURAL[letter] + acc
    result = {}
    for degree in range(7):
        note = LETTERS[(LETTERS.index(letter) + degree) % 7]
        alt = (tonic + SCALES[mode][degree] - NATURAL[note]) % 12
        alt = alt - 12 if alt > 6 else alt
        if abs(alt) > 1:
            return None
        if alt:
            result[note] = alt
    return result


class KeySignatureTests(unittest.TestCase):
    def test_known_keys(self):
        cases = {
            "Cmajor": {},
            "Gmajor": {"F": 1},
            "Dmajor": {"F": 1, "C": 1},
            "Fmajor": {"B": -1},
            "Bbmajor": {"B": -1, "E": -1},
            "Aminor": {},
            "Eminor": {"F": 1},
            "Dminor": {"B": -1},
            "F#minor": {"F": 1, "C": 1, "G": 1},
            "Edorian": {"F": 1, "C": 1},  # = D major
            "Adorian": {"F": 1},  # = G major
            "Amixolydian": {"F": 1, "C": 1},  # = D major
            "Gmixolydian": {},  # = C major
            "Cmixolydian": {"B": -1},  # = F major
        }
        for name, expected in cases.items():
            with self.subTest(name):
                self.assertEqual(key_alterations(name), expected)

    def test_every_tonic_and_mode_against_independent_scales(self):
        checked = rejected = 0
        for letter in LETTERS:
            for acc, symbol in ((0, ""), (1, "#"), (-1, "b")):
                for mode in SCALES:
                    name = f"{letter}{symbol}{mode}"
                    expected = expected_signature(letter, acc, mode)
                    with self.subTest(name):
                        if expected is None:
                            with self.assertRaises(UnknownModeError):
                                key_alterations(name)
                            rejected += 1
                        else:
                            self.assertEqual(key_alterations(name), expected)
                            checked += 1
        self.assertGreater(checked, 100)
        self.assertGreater(rejected, 0)

    def test_spellings(self):
        self.assertEqual(parse_mode("Gmajor"), ("G", 0, "major"))
        self.assertEqual(parse_mode("gmaj"), ("G", 0, "major"))
        self.assertEqual(parse_mode("G"), ("G", 0, "major"))
        self.assertEqual(parse_mode("Am"), ("A", 0, "minor"))
        self.assertEqual(parse_mode("F#min"), ("F", 1, "minor"))
        self.assertEqual(parse_mode("Bbdorian"), ("B", -1, "dorian"))
        self.assertEqual(parse_mode("Ador"), ("A", 0, "dorian"))
        self.assertEqual(parse_mode("D mix"), ("D", 0, "mixolydian"))
        self.assertEqual(parse_mode("Aaeolian"), ("A", 0, "minor"))

    def test_rejects_garbage_and_theoretical_keys(self):
        for name in (
            "",
            "Hmajor",
            "Gblues",
            "G#major",
            "Fb major",
            "123",
            "G major minor",
            None,
        ):
            with self.subTest(name):
                with self.assertRaises(UnknownModeError):
                    key_alterations(name)


if __name__ == "__main__":
    unittest.main()
