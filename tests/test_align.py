import dataclasses
import unittest

import numpy as np

from tunes import align


def matrix(a, b, match=2, mismatch=-3):
    return np.where(np.asarray(a)[:, None] == np.asarray(b)[None, :], match, mismatch)


class AlignTests(unittest.TestCase):
    def test_identical_sequences_align_diagonally(self):
        a = list(range(1, 9))
        al = align.best_local(matrix(a, a), 4)
        self.assertEqual(al.as_tuple(), (16, 0, 8, 0, 8))
        self.assertEqual(al.pairs, tuple((i, i) for i in range(8)))

    def test_nothing_in_common_is_an_empty_alignment(self):
        al = align.best_local(matrix([1, 2, 3], [4, 5, 6]), 4)
        self.assertEqual(al, align.Alignment())
        self.assertEqual(al.pairs, ())

    def test_an_extra_symbol_is_a_gap_not_a_pair(self):
        a = [1, 2, 3, 99, 4, 5, 6]
        b = [1, 2, 3, 4, 5, 6]
        al = align.best_local(matrix(a, b), 4)
        self.assertEqual((al.a_start, al.a_end, al.b_start, al.b_end), (0, 7, 0, 6))
        self.assertNotIn(
            3, [i for i, _ in al.pairs]
        )  # the extra symbol (index 3 of a) is in no pair
        self.assertEqual(len(al.pairs), 6)

    def test_the_path_lies_inside_the_reported_stretch_and_is_increasing(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            a, b = rng.integers(0, 4, 15), rng.integers(0, 4, 25)
            al = align.best_local(matrix(a, b), 3)
            if not al.score:
                continue
            self.assertTrue(
                all(
                    al.a_start <= i < al.a_end and al.b_start <= j < al.b_end
                    for i, j in al.pairs
                )
            )
            self.assertEqual(list(al.pairs), sorted(al.pairs))
            self.assertEqual(len({i for i, _ in al.pairs}), len(al.pairs))
            self.assertEqual(len({j for _, j in al.pairs}), len(al.pairs))

    def test_empty_input(self):
        self.assertEqual(
            align.best_local(np.zeros((0, 3), dtype=int), 4), align.Alignment()
        )


if __name__ == "__main__":
    unittest.main()


def slow_notes(sub, gap, a, b, wrong, extra, missing, reach=3):
    """The best local score with the note moves, one cell at a time (what ``best_local_notes`` does a row at a time)."""
    la, lb = sub.shape
    h = np.zeros((la + 1, lb + 1), dtype=int)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            k = i - 1
            best = max(
                0,
                h[i - 1, j - 1] + sub[i - 1, j - 1],
                h[i - 1, j] - gap,
                h[i, j - 1] - gap,
            )
            if j >= 2 and a[k] == b[j - 2] + b[j - 1]:
                best = max(best, h[i - 1, j - 2] + missing[k])  # a missing note
            if (
                i >= 2
                and j >= 2
                and a[k - 1] + a[k] == b[j - 2] + b[j - 1]
                and abs(a[k - 1] - b[j - 2]) <= reach
            ):
                best = max(best, h[i - 2, j - 2] + wrong[k])  # a wrong note
            if i >= 2 and j >= 1 and 1 <= abs(a[k]) <= 2 and a[k - 1] + a[k] == b[j - 1]:
                best = max(best, h[i - 2, j - 1] + extra[k])  # an extra note
            h[i, j] = best
    return int(h.max())


def moves(a, b, wrong=-2, extra=-5, missing=-6):
    n = len(a)
    return align.NoteMoves(
        np.asarray(a),
        np.asarray(b),
        np.full(n, wrong, dtype=np.int32),
        np.full(n, extra, dtype=np.int32),
        np.full(n, missing, dtype=np.int32),
    )


class NoteMoveTests(unittest.TestCase):
    def sub(self, a, b):
        return np.where(np.asarray(a)[:, None] == np.asarray(b)[None, :], 12, -12)

    def test_a_wrong_note_is_one_event_not_two_wrong_intervals(self):
        # a 4-note run 62 64 67 69 played with the third note wrong (68): the intervals 2 4 1 stand for 2 3 2
        setting = [2, 3, 2, 2, -4, 2, 3, -2]
        played = [2, 4, 1, 2, -4, 2, 3, -2]
        sub = self.sub(played, setting)
        plain = align.best_local(sub, 16)
        with_moves = align.best_local_notes(sub, 16, moves(played, setting, wrong=-4))
        self.assertGreater(with_moves.score, plain.score)
        self.assertEqual(
            with_moves.score, 12 * 6 - 4
        )  # six intervals match, the wrong note costs 4
        self.assertEqual(
            (
                with_moves.a_start,
                with_moves.a_end,
                with_moves.b_start,
                with_moves.b_end,
            ),
            (0, 8, 0, 8),
        )
        self.assertEqual(
            with_moves.forgiven, ((2, 2),)
        )  # the interval that leaves the wrong note arrives at a right one

    def test_an_extra_note_splits_an_interval(self):
        setting = [2, 4, -2, 3, 2, -4, 2]
        played = [2, 2, 2, -2, 3, 2, -4, 2]  # a passing note inside the leap 4
        sub = self.sub(played, setting)
        al = align.best_local_notes(sub, 16, moves(played, setting, extra=-3))
        self.assertEqual((al.a_start, al.a_end, al.b_start, al.b_end), (0, 8, 0, 7))
        self.assertIn((2, 1), al.forgiven)
        self.assertNotIn(
            1, [i for i, _ in al.pairs]
        )  # the first half of the split is in no pair: an extra note

    def test_a_missing_note_joins_two_intervals(self):
        setting = [2, 2, 2, -2, 3, 2, -4, 2]
        played = [2, 4, -2, 3, 2, -4, 2]
        sub = self.sub(played, setting)
        al = align.best_local_notes(sub, 16, moves(played, setting, missing=-3))
        self.assertEqual((al.a_start, al.a_end, al.b_start, al.b_end), (0, 7, 0, 8))
        self.assertIn((1, 2), al.forgiven)

    def test_a_wrong_note_further_than_reach_is_not_a_move(self):
        setting = [2, 3, 2, 2, -4, 2, 3, -2]
        played = [2, 8, -3, 2, -4, 2, 3, -2]  # the third note is five semitones off
        sub = self.sub(played, setting)
        near = align.best_local_notes(sub, 16, moves(played, setting, wrong=-4))
        far = align.best_local_notes(
            sub, 16, dataclasses.replace(moves(played, setting, wrong=-4), reach=6)
        )
        self.assertGreater(far.score, near.score)

    def test_the_numpy_rows_agree_with_one_cell_at_a_time_and_the_path_adds_up(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            la, lb = int(rng.integers(2, 14)), int(rng.integers(2, 16))
            a, b = rng.integers(-3, 4, la), rng.integers(-3, 4, lb)
            a[a == 0], b[b == 0] = 1, -1
            sub = np.where(a[:, None] == b[None, :], 12, -9).astype(np.int32)
            mv = align.NoteMoves(
                a,
                b,
                rng.integers(-8, 6, la).astype(np.int32),
                rng.integers(-8, 6, la).astype(np.int32),
                rng.integers(-8, 6, la).astype(np.int32),
            )
            al = align.best_local_notes(sub, 14, mv)
            self.assertEqual(
                al.score, slow_notes(sub, 14, a, b, mv.sub, mv.extra, mv.missing)
            )
            if al.score:
                self.assertTrue(
                    all(x < y for x, y in zip(al.pairs, al.pairs[1:]))
                )  # in order
                self.assertTrue(
                    al.a_start <= al.pairs[0][0]
                    and al.pairs[-1][0] < al.a_end
                    and al.b_start <= al.pairs[0][1]
                    and al.pairs[-1][1] < al.b_end
                )

    def test_without_a_note_move_in_reach_it_is_the_plain_alignment(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            a, b = rng.integers(1, 20, 8), rng.integers(1, 20, 9) * 7  # sums never meet
            sub = np.where(a[:, None] == b[None, :], 12, -9).astype(np.int32)
            self.assertEqual(
                align.best_local_notes(sub, 14, moves(a, b)).score,
                align.best_local(sub, 14).score,
            )

    def test_empty_input(self):
        self.assertEqual(
            align.best_local_notes(
                np.zeros((0, 3), dtype=int), 4, moves([], [1, 2, 3])
            ).score,
            0,
        )
