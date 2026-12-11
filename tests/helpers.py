"""
Helpers the library's tests share.
"""

import random

NOTES = "GABcdefgabc'"


def melody(seed, bars=8):
    """
    Bars of random notes of one to three eighths (so that rhythm tells tunes apart, as it does in real tunes).
    """
    rng = random.Random(seed)
    out = []
    for _ in range(bars):
        bar, slots = "", 0
        while slots < 8:
            length = min(rng.choice((1, 1, 2, 3)), 8 - slots)
            bar += rng.choice(NOTES) + ("" if length == 1 else str(length))
            slots += length
        out.append(bar)
    return out
