import unittest

from tunes.common import meters


class SlotTests(unittest.TestCase):
    def test_common_meters(self):
        cases = {
            "4/4": 8,
            "2/4": 4,
            "3/4": 6,
            "6/8": 6,
            "9/8": 9,
            "12/8": 12,
            "3/2": 12,
            "2/2": 8,
            "5/4": 10,
            "3/8": 3,
            "C": 8,
            "C|": 8,
            " 6/8 ": 6,
            "6 / 8": 6,
        }
        for meter, slots in cases.items():
            with self.subTest(meter):
                self.assertEqual(meters.slots_per_bar(meter), slots)

    def test_unreadable_or_off_grid(self):
        for meter in ("", "7/16", "x", "6/0", "(2+3)/8", None):
            with self.subTest(meter):
                self.assertIsNone(meters.slots_per_bar(meter))


class DifferenceMarkTests(unittest.TestCase):
    def mark(self, a, ta, b, tb):
        return meters.difference_mark(a, ta, b, tb)

    def test_ordering_of_marks(self):
        self.assertEqual(self.mark("4/4", "reel", "4/4", "reel"), meters.SAME)
        self.assertEqual(self.mark("4/4", "reel", "4/4", "Hornpipe"), meters.TYPE)
        self.assertEqual(self.mark("6/8", "jig", "3/4", "waltz"), meters.GRID)
        self.assertEqual(self.mark("6/8", "jig", "9/8", "slip jig"), meters.SHAPE)
        self.assertEqual(self.mark("6/8", "jig", "7/16", "x"), meters.UNKNOWN)
        self.assertLess(meters.SAME, meters.TYPE)
        self.assertLess(meters.TYPE, meters.GRID)
        self.assertLess(meters.GRID, meters.SHAPE)

    def test_equivalent_spellings_are_the_same_meter(self):
        self.assertEqual(self.mark("C", "reel", "4/4", "reel"), meters.SAME)
        self.assertEqual(
            self.mark("2/2", "reel", "4/4", "reel"), meters.GRID
        )  # same 8 slots, different meter

    def test_missing_type_counts_as_same(self):
        self.assertEqual(self.mark("4/4", "", "4/4", "reel"), meters.SAME)
        self.assertEqual(self.mark("4/4", None, "4/4", None), meters.SAME)

    def test_symmetric(self):
        for a in (
            ("4/4", "reel"),
            ("6/8", "jig"),
            ("9/8", "slip jig"),
            ("3/4", "waltz"),
            ("4/4", "hornpipe"),
        ):
            for b in (
                ("4/4", "reel"),
                ("6/8", "jig"),
                ("9/8", "slip jig"),
                ("3/4", "waltz"),
                ("4/4", "hornpipe"),
            ):
                self.assertEqual(self.mark(*a, *b), self.mark(*b, *a))


if __name__ == "__main__":
    unittest.main()
