"""Corpora of thousands of tunes for the recognition benchmark, without any real tune data of the dataset.

Recognition has to work in an index of 8,000 to 50,000 tunes, the only tune collection we may use as of now is
O'Neill's (2,110 tunes, of which about 800 have a repeat structure the generator can read). So the tunes of a benchmark
corpus are *made*, in one of two ways, and everything else is the same:

* **random walks** (:func:`random_walk_tunes`): the generator of :mod:`tunes.synth` (a random walk over scale degrees,
  parts of eight bars, the first half of a phrase repeated). Nothing real is in it.
* **real-melody based** (:class:`MelodyModel`): a Markov model of (step in scale degrees, duration) trained on real tunes
  (:mod:`tunes.realbase`) writes new tunes with the statistics of the real ones: which steps follow which, which rhythms
  fill a bar. A context seen fewer than ``min_count`` times is not used (the model backs off to a shorter context), so
  it does not copy the training tunes. Check how much it does copy with :func:`phrase_overlap`.

Some tunes share two to four bars with another one (``share_rate`` - a phrase of one tune inside
another, the owner's definition of similar), some are *variants* of an earlier tune under an id of their own
(``family_rate``: a mutated copy, the "same tune twice" case), and every tune has one to ``max_settings`` settings made
with the operations of :mod:`tunes.synth` (the first one is the tune as it is).

The corpus is built the way a real index is: settings go into a :class:`tunes.store.BarStore` and the index is read from
it (``QueryIndex.from_store``), so the notes are the ones the store keeps, not a shortcut. ABC text is never written.

An *outside* set is made to ask for tunes that are not in the index (false alarms): independent random walks, or for the
real-melody corpus real tunes the model was **not** trained on. Ids of the two never collide.

    python -m tunes.corpus walk OUT.npz --tunes 8000 --outside 500
    python -m tunes.corpus model OUT.npz --base tunes.csv --tunes 8000 --outside 80

writes ``OUT.npz`` and ``OUT.outside.npz``. A corpus made from O'Neill's is derived from it, local only.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from tunes.abc import ParsedTune
from tunes.search.qindex import QueryIndex, gram_keys
from tunes.store import StoreBuilder
from tunes.sim.synth import (
    BEAT,
    OPS,
    PHASE_OPS,
    SETTING_ID_BASE,
    TUNE_ID_BASE,
    TYPES,
    Bar,
    GenConfig,
    Key,
    Tune,
    apply_op,
    apply_phase_op,
    gen_part,
    key_choices,
    oracle_bars,
    played_bars,
)

OUTSIDE_ID_BASE = (
    7_000_000  # tune ids of the outside set, the corpus has TUNE_ID_BASE + n
)
VARIANT_OPS = (
    "mutate",
    "mutate",
    "swap_bar",
    "new_ending",
    "split_note",
)  # what makes a variant tune of another


def _kinds(available=None) -> tuple[list[str], list[float]]:
    kinds = [k for k in TYPES if available is None or k in available]
    return kinds, [TYPES[k][3] for k in kinds]


def random_walk_tunes(
    n: int, seed: int, first: int = 0, cfg: GenConfig | None = None
) -> list[Tune]:
    """
    ``n`` tunes of random walks (families ``first`` .. ``first + n - 1``), each from its own random stream.
    """
    cfg = cfg or GenConfig(families=max(n, 1), seed=seed)
    kinds, weights = _kinds()
    keys = key_choices(max_accidentals=cfg.max_accidentals)
    tunes = []
    for family in range(first, first + n):
        rng = random.Random(f"{seed}:walk:{family}")
        kind = rng.choices(kinds, weights)[0]
        key = rng.choice(keys)
        parts = [gen_part(rng, kind, family, p, cfg) for p in range(cfg.parts)]
        tunes.append(
            Tune(
                family,
                kind,
                key,
                parts,
                tuple(rng.random() < cfg.volta_rate for _ in parts),
            )
        )
    return tunes


_REST = "rest"
_START = "start"


@dataclass
class MelodyModel:
    """
    Markov model of (step in scale degrees, duration in eighths) with the position in the beat, per tune type.

    A *symbol* is ``(step, duration)`` (``step`` clipped to +-``MAX_STEP``, or ``"rest"``), the context of the next
    symbol is the ``order`` symbols before it and the position within the beat, a context that was seen fewer than
    ``min_count`` times is replaced by a shorter one (the oldest symbol dropped, down to the position alone). The higher
    the order, the more of the training tunes comes back (:func:`phrase_overlap` measures it). Parts are written as the
    generator does (:func:`tunes.synth.gen_part`): four fresh bars, the first two of them again, two fresh bars.
    """

    MAX_STEP = 5

    order: int = 2
    min_count: int = 3
    tables: dict = field(default_factory=dict)  # kind -> {context: Counter of symbols}
    starts: dict = field(
        default_factory=dict
    )  # kind -> Counter of the first degree of a part
    ranges: dict = field(default_factory=dict)  # kind -> (lowest, highest degree)
    modes: Counter = field(default_factory=Counter)
    trained: Counter = field(default_factory=Counter)  # tunes per kind

    def _symbol(self, degree: int | None, previous: int, dur: int):
        if degree is None:
            return (_REST, dur)
        return (max(-self.MAX_STEP, min(self.MAX_STEP, degree - previous)), dur)

    def _contexts(self, history: tuple, pos: int):
        """
        The contexts of the next symbol after ``history`` (the last symbols, oldest first), longest first.
        """
        return tuple(
            (history[len(history) - k :] if k else (), pos)
            for k in range(min(self.order, len(history)), -1, -1)
        )

    @classmethod
    def fit(cls, tunes: list[Tune], min_count: int = 3, order: int = 2) -> "MelodyModel":
        model = cls(order=order, min_count=min_count)
        degrees: dict[str, list[int]] = defaultdict(list)
        for tune in tunes:
            kind = tune.kind
            model.trained[kind] += 1
            model.modes[tune.key.mode] += 1
            table = model.tables.setdefault(kind, defaultdict(Counter))
            beat = BEAT[TYPES[kind][0]]
            for part in tune.parts:
                history: tuple = (_START,) * order
                previous = None
                for bar in part:
                    slot = 0
                    for degree, _chromatic, dur in bar.events:
                        if degree is not None and previous is None:
                            model.starts.setdefault(kind, Counter())[degree] += 1
                            symbol = (_START, dur)
                        else:
                            symbol = model._symbol(
                                degree, previous if previous is not None else 0, dur
                            )
                        for context in model._contexts(history, slot % beat):
                            table[context][symbol] += 1
                        history = (history + (symbol,))[1:]
                        if degree is not None:
                            previous = degree
                            degrees[kind].append(degree)
                        slot += dur
        for kind, values in degrees.items():
            model.ranges[kind] = (
                int(np.percentile(values, 0.5)),
                int(np.percentile(values, 99.5)),
            )
        return model

    def kinds(self, at_least: int = 20) -> list[str]:
        """
        The tune types the model has enough tunes of to write (and ``starts`` for).
        """
        return [k for k in TYPES if self.trained[k] >= at_least and k in self.starts]

    def part(
        self, rng: random.Random, kind: str, family: int, index: int, bars: int = 8
    ) -> list[Bar]:
        slots = TYPES[kind][1]
        beat = BEAT[TYPES[kind][0]]
        table, low_high = self.tables[kind], self.ranges[kind]
        starts = self.starts[kind]
        degree = rng.choices(list(starts), list(starts.values()))[0]
        state = {"degree": degree, "first": True, "history": (_START,) * self.order}

        def fresh(i: int) -> Bar:
            events = []
            slot = 0
            while slot < slots:
                left = slots - slot
                candidates = None
                for context in self._contexts(state["history"], slot % beat):
                    counter = table.get(context)
                    if counter and (
                        sum(counter.values()) >= self.min_count or not context[0]
                    ):
                        usable = {
                            s: c
                            for s, c in counter.items()
                            if s[1] <= left
                            and (s[0] == _START) == (state["first"] and s[0] != _REST)
                            and self._reachable(s, state["degree"], low_high)
                        }
                        if usable:
                            candidates = usable
                            break
                if candidates is None:
                    candidates = {(0, 1): 1}
                symbol = rng.choices(list(candidates), list(candidates.values()))[0]
                step, dur = symbol
                if step == _REST:
                    events.append((None, 0, dur))
                else:
                    if state["first"]:
                        state["first"] = False
                    else:
                        state["degree"] += step if step != _START else 0
                    events.append((state["degree"], 0, dur))
                state["history"] = (state["history"] + (symbol,))[1:]
                slot += dur
            return Bar(tuple(events), f"m{family}.p{index}.b{i}")

        half = bars // 2
        out = [fresh(i) for i in range(half)]
        out.extend(out[: max(1, half // 2)])
        out.extend(fresh(i) for i in range(len(out), bars))
        return out

    @staticmethod
    def _reachable(symbol, degree: int, low_high: tuple[int, int]) -> bool:
        step = symbol[0]
        if step == _REST or step == _START:
            return True
        return low_high[0] <= degree + step <= low_high[1]

    def tunes(
        self,
        n: int,
        seed: int,
        keys: list[Key],
        first: int = 0,
        cfg: GenConfig | None = None,
    ) -> list[Tune]:
        cfg = cfg or GenConfig(families=max(n, 1), seed=seed)
        kinds, weights = _kinds(self.kinds())
        if not kinds:
            raise ValueError("the model has no tune type with enough tunes to write")
        modes = [m for m in self.modes if any(k.mode == m for k in keys)]
        mode_weights = [self.modes[m] for m in modes]
        tunes = []
        for family in range(first, first + n):
            rng = random.Random(f"{seed}:model:{family}")
            kind = rng.choices(kinds, weights)[0]
            mode = rng.choices(modes, mode_weights)[0]
            key = rng.choice([k for k in keys if k.mode == mode])
            parts = [self.part(rng, kind, family, p) for p in range(cfg.parts)]
            tunes.append(
                Tune(
                    family,
                    kind,
                    key,
                    parts,
                    tuple(rng.random() < cfg.volta_rate for _ in parts),
                )
            )
        return tunes


def _full(bar: Bar, kind: str) -> bool:
    return sum(e[2] for e in bar.events) == TYPES[kind][
        1
    ] and not bar.base_origin.startswith("generic")


def share_phrases(tunes: list[Tune], rate: float, seed: int) -> int:
    """
    Copy two to four bars of the first part of one tune into the last part of another of the same type, for a share
    ``rate`` of the tunes (in place). Returns how many were copied.
    """
    rng = random.Random(f"{seed}:share")
    by_kind = defaultdict(list)
    for t in tunes:
        by_kind[t.kind].append(t)
    done = 0
    for tune in tunes:
        if rng.random() >= rate or len(by_kind[tune.kind]) < 2:
            continue
        donor = rng.choice(by_kind[tune.kind])
        count = rng.randint(2, 4)
        half = len(donor.parts[0]) // 2
        if donor is tune or count > half:
            continue
        at = rng.randrange(0, half - count + 1)
        source = donor.parts[0][at : at + count]
        target = tune.parts[-1]
        if not all(_full(b, tune.kind) for b in source) or count > len(target):
            continue
        place = rng.randrange(0, len(target) - count + 1)
        target[place : place + count] = source
        done += 1
    return done


def make_variants(
    tunes: list[Tune], rate: float, seed: int, cfg: GenConfig, keys: list[Key]
) -> int:
    """
    Replace a share ``rate`` of the tunes (never the first) by a *variant* of an earlier one - its music with one to
    three operations of :data:`VARIANT_OPS` applied, under the id of the replaced tune.
    """
    rng = random.Random(f"{seed}:variants")
    done = 0
    for i in range(1, len(tunes)):
        if rng.random() >= rate:
            continue
        source = tunes[rng.randrange(i)]
        parts = [list(p) for p in source.parts]
        key = source.key
        for op in rng.choices(VARIANT_OPS, k=rng.randint(1, 3)):
            key = apply_op(
                rng, op, parts, key, source.kind, cfg, f"v{tunes[i].family}", keys
            )
        tunes[i] = Tune(tunes[i].family, source.kind, key, parts, source.voltas)
        done += 1
    return done


def derive_setting(
    rng: random.Random, tune: Tune, tag: str, cfg: GenConfig, keys: list[Key]
):
    """
    ``(parts, key, style)`` of another setting of a tune - one to three of its operations applied, the way
    :func:`tunes.synth.generate_corpus` does.
    """
    names, op_weights = zip(*OPS.items())
    ops = rng.choices(names, op_weights, k=rng.randint(1, 3))
    ops = [o for o in ops if o not in PHASE_OPS] + [o for o in ops if o in PHASE_OPS][:1]
    parts = [list(p) for p in tune.parts]
    key = tune.key
    for op in ops:
        if op in PHASE_OPS:
            apply_phase_op(rng, op, parts, tune.kind, tag, tune.family, tune.voltas)
        else:
            key = apply_op(rng, op, parts, key, tune.kind, cfg, tag, keys)
    return parts, key, "written" if rng.random() < cfg.written_out_rate else "marked"


def build_index(
    tunes: list[Tune],
    seed: int,
    max_settings: int = 3,
    id_base: int = TUNE_ID_BASE,
    label: str = "Corpus",
    cfg: GenConfig | None = None,
) -> QueryIndex:
    """
    The recognition index of these tunes: each has one to ``max_settings`` settings, the first one the tune itself.
    Tune ids are ``id_base + family``, names are ``"<label> <family>"``.
    """
    cfg = cfg or GenConfig(families=max(len(tunes), 1), seed=seed)
    keys = key_choices(max_accidentals=cfg.max_accidentals)
    builder = StoreBuilder()
    names = {}
    # keep setting ids of different corpora apart too
    setting_id = SETTING_ID_BASE + (id_base - TUNE_ID_BASE)
    for tune in tunes:
        rng = random.Random(f"{seed}:settings:{tune.family}")
        tune_id = id_base + tune.family
        names[tune_id] = f"{label} {tune.family:05d}"
        for index in range(rng.randint(1, max_settings)):
            if index:
                parts, key, style = derive_setting(rng, tune, f"s{setting_id}", cfg, keys)
            else:
                parts, key, style = tune.parts, tune.key, "marked"
            played, source = played_bars(parts, tune.voltas, style)
            builder.add(
                tune_id,
                setting_id,
                TYPES[tune.kind][0],
                tune.kind,
                key.name,
                ParsedTune(oracle_bars(played, key), source),
            )
            setting_id += 1
    return QueryIndex.from_store(
        builder.build(),
        names,
        None,
        {
            "source": f"{label} (benchmark corpus, not real tunes)",
            "attribution": "",
            "link_template": "",
        },
    )


def _windows(index: QueryIndex, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    ``(keys, tune ids)`` of every window of ``n`` intervals inside a setting.
    """
    keys = gram_keys(index.interval, n)
    offset = index.note_offset
    row = np.repeat(np.arange(index.n_settings), np.diff(offset))[: len(keys)]
    inside = np.arange(len(keys)) + n <= offset[row + 1]
    return keys[inside], index.tune_id[row[inside]]


def phrase_overlap(index: QueryIndex, reference: QueryIndex, n: int = 8) -> float:
    """The share of the windows of ``n`` intervals of ``index`` that also occur in ``reference``: how much of a corpus
    is made of phrases a reference collection has (``reference`` = the training tunes of a model: how much it copies).
    """
    mine, theirs = _windows(index, n)[0], np.unique(_windows(reference, n)[0])
    return float(np.isin(mine, theirs).mean()) if len(mine) else 0.0


def shared_windows(index: QueryIndex, n: int = 8) -> float:
    """
    The share of the windows of ``n`` intervals that also occur in *another tune* of the index: how ambiguous a phrase
    of ``n + 1`` notes is (a repeat within one tune does not count). It grows with the size of the index, compare
    indexes of the same size. Only a number comes out, so it can be asked of the real index too.
    """
    keys, tunes = _windows(index, n)
    if not len(keys):
        return 0.0
    order = np.lexsort((tunes, keys))
    keys, tunes = keys[order], tunes[order]
    new_key = np.r_[True, keys[1:] != keys[:-1]]
    new_tune = np.r_[True, (tunes[1:] != tunes[:-1]) | new_key[1:]]
    run = np.cumsum(new_key) - 1
    distinct = np.bincount(run, weights=new_tune)  # tunes per distinct window
    return float((distinct[run] >= 2).mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark corpora of thousands of tunes"
    )
    sub = parser.add_subparsers(dest="kind", required=True)
    for name, help_ in (
        ("walk", "random-walk tunes (nothing real in it)"),
        ("model", "tunes written by a model trained on real tunes (--base)"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument(
            "output_file", help="OUT.npz, the outside set goes to OUT.outside.npz"
        )
        p.add_argument("--tunes", type=int, default=8000)
        p.add_argument(
            "--outside",
            type=int,
            default=500,
            help="tunes in the outside set (0: none)",
        )
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--max-settings", type=int, default=3)
        p.add_argument(
            "--share-rate",
            type=float,
            default=0.15,
            help="share of tunes with two to four bars of another tune",
        )
        p.add_argument(
            "--family-rate",
            type=float,
            default=0.15,
            help="share of tunes that are a variant of an earlier tune",
        )
        if name == "model":
            p.add_argument(
                "--base",
                required=True,
                help="tunes.csv of a real collection (tunes.abcbook): the model learns from it",
            )
            p.add_argument(
                "--order",
                type=int,
                default=5,
                help="symbols of context, the higher, the more of the training tunes comes back",
            )
            p.add_argument("--min-count", type=int, default=2)
    p = sub.add_parser(
        "stats",
        help="how ambiguous are the phrases of an index: aggregate numbers only",
    )
    p.add_argument("index")
    p.add_argument(
        "--reference",
        help="a second index: the share of the windows of the first that it has too",
    )
    args = parser.parse_args(argv)
    if args.kind == "stats":
        index = QueryIndex.load(args.index)
        reference = QueryIndex.load(args.reference) if args.reference else None
        print(
            f"{index.n_tunes} tunes, {index.n_settings} settings, {index.n_notes} notes"
        )
        for n in (5, 6, 7, 8):
            line = f"windows of {n} intervals ({n + 1} notes): {shared_windows(index, n):6.1%} also occur in another tune"
            if reference is not None:
                line += (
                    f", {phrase_overlap(index, reference, n):6.1%} occur in the reference"
                )
            print(line)
        return 0
    cfg = GenConfig(families=args.tunes, seed=args.seed)
    keys = key_choices(max_accidentals=cfg.max_accidentals)
    if args.kind == "model":
        from tunes.sim.realbase import load_base_tunes

        base, outcome = load_base_tunes(args.base)
        random.Random(f"{args.seed}:split").shuffle(base)
        held, train = base[: args.outside], base[args.outside :]
        model = MelodyModel.fit(train, args.min_count, args.order)
        if not model.kinds():
            raise SystemExit(
                f"{args.base}: {len(base)} usable tunes ({', '.join(f'{n} {why}' for why, n in outcome.most_common())}), "
                f"{len(train)} left after holding {len(held)} out, the model needs at least 20 of one tune type"
            )
        print(
            f"model: {len(train)} real tunes ({dict(model.trained)}), {len(held)} real tunes held out",
            file=sys.stderr,
        )
        tunes = model.tunes(args.tunes, args.seed, keys, cfg=cfg)
        outside = [
            replace(t, family=i, parts=[list(p) for p in t.parts])
            for i, t in enumerate(held)
        ]
    else:
        tunes = random_walk_tunes(args.tunes, args.seed, cfg=cfg)
        outside = random_walk_tunes(args.outside, args.seed + 1_000_003, cfg=cfg)
    shared = share_phrases(tunes, args.share_rate, args.seed)
    variants = make_variants(tunes, args.family_rate, args.seed, cfg, keys)
    index = build_index(tunes, args.seed, args.max_settings, TUNE_ID_BASE, "Corpus", cfg)
    index.info["corpus"] = {
        "kind": args.kind,
        "tunes": args.tunes,
        "seed": args.seed,
        "shared": shared,
        "variants": variants,
    }
    index.save(args.output_file)
    print(
        f"{index.n_tunes} tunes, {index.n_settings} settings, {index.n_notes} notes ({shared} with a shared phrase, {variants} variants) -> {args.output_file}"
    )
    if outside:
        out = build_index(outside, args.seed, 1, OUTSIDE_ID_BASE, "Outside", cfg)
        path = (
            args.output_file[:-4] + ".outside.npz"
            if args.output_file.endswith(".npz")
            else args.output_file + ".outside.npz"
        )
        out.save(path)
        print(
            f"{out.n_tunes} outside tunes, {out.n_settings} settings, {out.n_notes} notes -> {path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
