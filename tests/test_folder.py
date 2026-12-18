"""
An index as a folder of mapped files (the format at the top of ``tunes/search/qindex.py``), and the statistics of the start.
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from tests.test_recognise import build
from tunes import recognise
from tunes.recognise import Recogniser, clipped_counts, interval_probs, untimed_query
from tunes.search import qindex
from tunes.search.qindex import QueryIndex


def write_folder(
    index: QueryIndex,
    folder: str,
    gram: int = recognise.GRAM,
    mapped: tuple[str, ...] = ("interval", "duration", "bar"),
) -> dict:
    """A folder as the format says, by hand (the package only reads them; a writer for it is the business of whoever builds indexes)."""
    os.makedirs(folder)
    seeds = index.seeds(gram)
    rest = {
        "format": np.array(qindex.FORMAT),
        "format_version": np.array(qindex.FORMAT_VERSION),
        "info": np.array(json.dumps(index.info, sort_keys=True)),
        **{name: array for name, array in index.a.items() if name not in mapped},
    }
    np.savez_compressed(os.path.join(folder, "rest.npz"), **rest)
    with open(os.path.join(folder, "rest.npz"), "rb") as f:
        rest_hash = hashlib.sha256(f.read()).hexdigest()
    files = {
        "rest.npz": {
            "bytes": os.path.getsize(os.path.join(folder, "rest.npz")),
            "sha256": rest_hash,
        }
    }
    arrays = {
        **{name: index.a[name] for name in mapped},
        "seeds.keys": seeds.keys,
        "seeds.row": seeds.row,
        "seeds.pos": seeds.pos,
    }
    for name, array in arrays.items():
        np.save(os.path.join(folder, f"{name}.npy"), array)
        files[f"{name}.npy"] = {
            "bytes": os.path.getsize(os.path.join(folder, f"{name}.npy"))
        }
    manifest = {
        "format": qindex.FOLDER_FORMAT,
        "version": qindex.FOLDER_VERSION,
        "gram": gram,
        "notes": index.n_notes,
        "settings": index.n_settings,
        "tunes": index.n_tunes,
        "seeds": len(seeds),
        "mapped": sorted(mapped),
        "files": files,
    }
    with open(os.path.join(folder, qindex.FOLDER_MANIFEST), "w") as f:
        json.dump(manifest, f)
    return manifest


def is_mapped(array) -> bool:
    while array is not None:
        if isinstance(array, np.memmap):
            return True
        array = array.base
    return False


class FolderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        store, names, credits = build()
        cls.index = QueryIndex.from_store(
            store,
            names,
            credits,
            {"source": "test tunes", "attribution": "Data by testers"},
        )
        cls.folder = os.path.join(cls.dir, "folder")
        cls.manifest = write_folder(cls.index, cls.folder)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_a_folder_loads_as_the_index_it_was_made_from(self):
        back = QueryIndex.load(self.folder)
        self.assertEqual(
            (back.n_tunes, back.n_settings, back.n_notes, back.info),
            (
                self.index.n_tunes,
                self.index.n_settings,
                self.index.n_notes,
                self.index.info,
            ),
        )
        for name, array in self.index.a.items():
            self.assertTrue(np.array_equal(back.a[name], array), name)
            self.assertEqual(back.a[name].dtype, array.dtype, name)

    def test_the_big_arrays_and_the_seed_table_are_mapped_not_copied(self):
        back = QueryIndex.load(self.folder)
        for name in ("interval", "duration", "bar"):
            self.assertTrue(is_mapped(back.a[name]), name)
            self.assertFalse(back.a[name].flags.writeable, name)
        seeds = back.seeds(self.manifest["gram"])
        for part in ("keys", "row", "pos"):
            self.assertTrue(is_mapped(getattr(seeds, part)), part)
        self.assertFalse(
            is_mapped(QueryIndex.from_store(*build()[:1], {}, {}, {}).a["interval"])
        )

    def test_other_arrays_can_be_mapped_too(self):
        folder = os.path.join(self.dir, "wide")
        write_folder(
            self.index, folder, mapped=("interval", "duration", "bar", "credit", "name")
        )
        back = QueryIndex.load(folder)
        self.assertTrue(is_mapped(back.a["credit"]))
        self.assertTrue(np.array_equal(back.a["credit"], self.index.a["credit"]))

    def test_the_seed_table_comes_from_the_folder_and_another_gram_is_built(self):
        back = QueryIndex.load(self.folder)
        built = self.index.seeds(self.manifest["gram"])
        self.assertTrue(
            np.array_equal(back.seeds(self.manifest["gram"]).keys, built.keys)
        )
        other = back.seeds(self.manifest["gram"] - 1)
        self.assertFalse(is_mapped(other.keys))
        self.assertEqual(len(other), len(self.index.seeds(self.manifest["gram"] - 1)))

    def test_a_folder_recognises_as_the_index_it_was_made_from(self):
        plain, mapped = Recogniser(self.index), Recogniser(QueryIndex.load(self.folder))
        for row in range(0, self.index.n_settings, 2):
            pitches = [60]
            for step in self.index.intervals_of(row)[:11]:
                pitches.append(pitches[-1] + int(step))
            want, got = plain.recognise(untimed_query(pitches)), mapped.recognise(
                untimed_query(pitches)
            )
            self.assertTrue(want.hits)
            self.assertEqual(
                [(h.tune_id, h.setting_id, h.score) for h in got.hits],
                [(h.tune_id, h.setting_id, h.score) for h in want.hits],
            )

    def test_the_info_command_reads_a_folder(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            recognise.main(["info", self.folder])
        self.assertIn(str(self.index.n_settings), out.getvalue())

    def test_an_npz_still_loads_and_takes_no_seeds_from_nowhere(self):
        path = os.path.join(self.dir, "index.npz")
        self.index.save(path)
        back = QueryIndex.load(path)
        self.assertEqual(back._seeds, {})
        self.assertFalse(is_mapped(back.a["interval"]))


class DamagedFolderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        store, names, credits = build(tunes=8)
        cls.good = os.path.join(cls.dir, "good")
        write_folder(
            QueryIndex.from_store(store, names, credits, {"source": "test"}), cls.good
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def damaged(self) -> str:
        folder = os.path.join(tempfile.mkdtemp(dir=self.dir), "copy")
        shutil.copytree(self.good, folder)
        return folder

    def refuses(self, folder: str, text: str):
        with self.assertRaises(ValueError) as caught:
            QueryIndex.load(folder)
        self.assertIn(text, str(caught.exception))

    def edit_manifest(self, folder: str, **changes):
        path = os.path.join(folder, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        manifest.update(changes)
        with open(path, "w") as f:
            json.dump(manifest, f)

    def test_a_folder_without_a_manifest_is_unfinished(self):
        folder = self.damaged()
        os.remove(os.path.join(folder, "manifest.json"))
        self.refuses(folder, "no manifest.json")

    def test_something_that_is_not_an_index_folder(self):
        folder = self.damaged()
        self.edit_manifest(folder, format="something else")
        self.refuses(folder, "is not an index folder")

    def test_a_newer_format_is_refused(self):
        folder = self.damaged()
        self.edit_manifest(folder, version=99)
        self.refuses(folder, "version 99")

    def test_a_missing_file_is_named(self):
        folder = self.damaged()
        os.remove(os.path.join(folder, "seeds.keys.npy"))
        self.refuses(folder, "no seeds.keys.npy")

    def test_a_truncated_file_is_caught_by_its_size(self):
        folder = self.damaged()
        with open(os.path.join(folder, "interval.npy"), "r+b") as f:
            f.truncate(os.path.getsize(f.name) - 8)
        self.refuses(folder, "interval.npy")

    def test_a_rest_file_from_another_build_is_caught_by_its_hash(self):
        folder = self.damaged()
        path = os.path.join(folder, "rest.npz")
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data[:-1] + bytes([data[-1] ^ 1]))  # the same size, one bit different
        self.refuses(folder, "rest.npz")

    def test_counts_that_disagree_with_the_files_are_refused(self):
        folder = self.damaged()
        self.edit_manifest(folder, notes=1)
        self.refuses(folder, "has")
        folder = self.damaged()
        self.edit_manifest(folder, seeds=1)
        self.refuses(folder, "seed table")


class StatisticsTests(unittest.TestCase):
    """The counts the recogniser starts from, a block at a time, are the counts of the whole array at once."""

    def test_clipped_counts_equal_the_bincount_of_the_whole_array(self):
        rng = np.random.default_rng(0)
        values = rng.integers(-90, 91, size=5000).astype(np.int16)  # some beyond the clip
        want = np.bincount(np.clip(values, -63, 63).astype(np.int64) + 63, minlength=127)
        for block in (1, 7, 1000, 5000, 1 << 20):
            self.assertTrue(
                np.array_equal(clipped_counts(values, -63, 63, block), want), block
            )

    def test_an_empty_array_counts_nothing(self):
        self.assertEqual(
            clipped_counts(np.empty(0, dtype=np.int16), -63, 63).tolist(), [0] * 127
        )

    def test_the_interval_probabilities_are_what_they_were(self):
        rng = np.random.default_rng(1)
        values = rng.integers(-90, 91, size=3000).astype(np.int16)
        clip = recognise.CLIP_INTERVAL
        counts = (
            np.bincount(
                np.clip(values, -clip, clip).astype(np.int64) + clip,
                minlength=2 * clip + 1,
            )
            + 1.0
        )
        self.assertTrue(np.array_equal(interval_probs(values), counts / counts.sum()))

    def test_the_duration_prior_is_what_it_was(self):
        store, names, credits = build()
        index = QueryIndex.from_store(store, names, credits, {})
        counts = (
            np.bincount(np.clip(index.duration, 1, 4).astype(np.int64), minlength=5)[1:5]
            + 1.0
        )
        self.assertTrue(
            np.array_equal(Recogniser(index).duration_prior, counts / counts.sum())
        )


if __name__ == "__main__":
    unittest.main()
