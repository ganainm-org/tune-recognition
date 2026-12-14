"""How well does recognition find a tune from a played phrase?  Simulated queries against a recognition index.

Every query is an excerpt of a setting of the index (``tunes.perform``): played in another key, with a share of the notes
wrong, dropped or added. The truth is the tune the excerpt is from. Only numbers are printed (no tune content), so the
same command can be run on the real index by its owner.

    uv run python bench/recognition.py index.npz --lengths 6,8,12,16,24 --noise 0,0.05,0.1,0.2

More options:

    --style session            timed performances (steady | session | rough: tempo drift, jitter, dotted rhythm, ornaments,
                               overlapping notes, velocity-0 note-offs), reduced to the melody by tunes.query like the page does
    --pitch-only               a timed style without that reduction: every note-on counts (the slice 2 tables)
    --outside-index OUT.outside.npz | --hold-out 0.1
                               queries from tunes the index does not have: how high do they score (false alarms), and how
                               many in-index queries are still found above the score only 5 % / 2 % of them reach
    --found-top 10             count the true tune as found in the top 10 instead of the top 5
    --exhaustive 30            align 30 queries per cell with every setting and compare with the seeds (slow at scale)

Corpora of 8,000 to 50,000 tunes to run it on: ``python -m tunes.corpus`` (random walks, or a model trained on O'Neill's).

Read it as an upper bound: the excerpt is *in* the index (a person plays a version of the tune that may differ from every
transcription), and a phrase that other tunes share is counted as a miss unless the true tune is also in the top ten.
"""

from __future__ import annotations

import argparse
import random
import time

from tunes import recheval
from tunes.sim.corpus import shared_windows
from tunes.sim.perform import STYLES
from tunes.search.qindex import QueryIndex
from tunes.recognise import Recogniser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("index")
    parser.add_argument("--lengths", default="6,8,12,16,24", help="notes per query")
    parser.add_argument(
        "--noise",
        default="0,0.05,0.1,0.2",
        help="share of the notes played wrong (see tunes.perform.Noise.level)",
    )
    parser.add_argument("--queries", type=int, default=300, help="queries per cell")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--style",
        default="untimed",
        choices=["untimed", *STYLES],
        help="untimed pitches, or a timed performance style",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--outside-index",
        help="an index of tunes that are not in the index (tunes.corpus writes one)",
    )
    group.add_argument(
        "--hold-out",
        type=float,
        help="take this share of the tunes out of the index and ask for them",
    )
    parser.add_argument(
        "--fa-rates", default="0.05,0.02", help="false-alarm rates of the thresholds"
    )
    parser.add_argument(
        "--pitch-only",
        action="store_true",
        help="a timed style: every note-on counts, nothing is left out (the page before tunes.query, the slice 2 tables)",
    )
    parser.add_argument(
        "--no-rhythm",
        action="store_true",
        help="a timed style without the lengths of the notes as evidence (the pitches of the melody only)",
    )
    parser.add_argument(
        "--found-top",
        type=int,
        default=5,
        help="places in which the true tune counts as found",
    )
    parser.add_argument(
        "--exhaustive",
        type=int,
        default=0,
        help="queries per cell to align with every setting",
    )
    parser.add_argument("--gram", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=150)
    parser.add_argument(
        "--min-weight",
        type=float,
        default=8.0,
        help="bits of seeds a setting needs to be aligned",
    )
    args = parser.parse_args(argv)
    style = None if args.style == "untimed" else args.style
    reduce = (
        style is not None and not args.pitch_only
    )  # a timed style goes through tunes.query unless asked not to
    index = QueryIndex.load(args.index)
    outside = None
    if args.outside_index:
        outside = QueryIndex.load(args.outside_index)
    elif args.hold_out:
        index, outside = recheval.hold_out(index, args.hold_out, args.seed)
    started = time.perf_counter()
    recogniser = Recogniser(
        index, gram=args.gram, top_k=args.top_k, min_weight=args.min_weight
    )
    seeded = time.perf_counter() - started
    print(
        f"{index.n_tunes} tunes, {index.n_settings} settings, {index.n_notes} notes, seeds of {args.gram} intervals: {len(recogniser.seeds)} (built in {seeded:.1f} s), generic above {recogniser.max_postings} places"
    )
    print(
        f"windows of 8 intervals found in another tune: {shared_windows(index, 8):.1%}, queries: {args.style}"
        + (f", {outside.n_tunes} tunes outside the index" if outside else "")
    )
    lengths = [int(x) for x in args.lengths.split(",")]
    noises = [float(x) for x in args.noise.split(",")]
    rates = [float(x) for x in args.fa_rates.split(",")]
    cells = [(noise, notes) for noise in noises for notes in lengths]

    print(
        f"\n{'notes':>5} {'noise':>6} {'top1':>6} {'top5':>6} {'top10':>6} {'mrr':>6} {'bits':>6} {'ms(med)':>8} {'ms(max)':>8} {'aligned':>8}"
    )
    inside_trials = {}
    for noise, notes in cells:
        trials = recheval.run_trials(
            recogniser,
            index,
            notes,
            noise,
            args.queries,
            random.Random(args.seed),
            style,
            reduce=reduce,
            rhythm=not args.no_rhythm,
        )
        inside_trials[(noise, notes)] = trials
        r = recheval.summarise(trials)
        print(
            f"{notes:>5} {noise:>6.2f} {r['top1']:>6.1%} {r['top5']:>6.1%} {r['top10']:>6.1%} {r['mrr']:>6.3f} {r['score']:>6.1f} {r['ms']:>8.1f} {r['ms_max']:>8.1f} {r['aligned']:>8.1f}"
        )

    if outside is not None:
        head = "".join(f" | {f'at {rate:.0%} alarms':^26}" for rate in rates)
        print(
            f"\nqueries from tunes the index does not have ({args.queries} per cell), bits = median best score, found = in-index queries with the tune in the top {args.found_top} and a score above the threshold\n{'':>12} {'top5':>6} {'bits':>6}{head}"
        )
        print(
            f"{'notes':>5} {'noise':>6} {'(in)':>6} {'(out)':>6}"
            + "".join(f" | {'thr':>6} {'found':>7} {'alarms':>7}  " for _ in rates)
        )
        for noise, notes in cells:
            out = recheval.run_trials(
                recogniser,
                outside,
                notes,
                noise,
                args.queries,
                random.Random(args.seed + 1),
                style,
                outside=True,
                reduce=reduce,
                rhythm=not args.no_rhythm,
            )
            inside = inside_trials[(noise, notes)]
            table = recheval.alarm_table(inside, out, rates, args.found_top)
            line = f"{notes:>5} {noise:>6.2f} {recheval.summarise(inside)['top5']:>6.1%} {recheval.summarise(out)['score']:>6.1f}"
            for row in table:
                line += f" | {row['threshold']:>6.1f} {row['found']:>7.1%} {row['alarms']:>7.1%}  "
            print(line)

    if args.exhaustive:
        print(
            f"\nseeds against aligning every setting ({args.exhaustive} queries per cell)\n{'notes':>5} {'noise':>6} {'top5 all':>9} {'top5 seeds':>11} {'lost':>6} {'gained':>7} {'agree1':>7} {'ms(all)':>9}"
        )
        for noise, notes in cells:
            r = recheval.compare_exhaustive(
                recogniser,
                notes,
                noise,
                args.exhaustive,
                random.Random(args.seed + 2),
                style,
            )
            print(
                f"{notes:>5} {noise:>6.2f} {r['top5_all']:>9.1%} {r['top5_seeds']:>11.1%} {r['lost']:>6.1%} {r['gained']:>7.1%} {r['agree1']:>7.1%} {r['ms_all']:>9.0f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
