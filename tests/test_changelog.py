"""Release notes become entries, and neither a tag nor a copy crosses the split."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from devresolve.changelog import collect as collecting
from devresolve.changelog.collect import COMMIT, FILES, RAW, CollectError, address, collect, git_blob, resolve_tag
from devresolve.changelog.dataset import (DATA, FILES as ENTRY_FILES, PARTS, ChangelogError, TestPartClosed, build,
                                             content_digest,
                                             differences, divide, entries_from, freeze_choice, leaks, lines,
                                             load_entries, part_of,
                                             read_split, texts_for_labelling)
from devresolve.changelog.duplicates import groups, near_pairs
from devresolve.changelog.parse import parse
from devresolve.contracts import ReleaseEntry

NOTES = """
.. _changes_1_4_1:

===========
Version 1.4
===========

Version 1.4.1
=============

**February 2024**

Changed models
--------------

The following models may change.

- |Fix| :class:`cluster.KMeans` is stable. :pr:`11` by `Ann Example`_.

Changelog
---------

..
    Entries carry |Fix| or |API|.

- |API| A general note :pr:`12` by :user:`Bo
  Example <bo>`, and :user:`Cy <cy-1>`.

:mod:`sklearn.cluster`
......................

- |Fix| |Enhancement| Two tags here. :issue:`#13` by `Di Example <di>`.
- :func:`~cluster.k_means` keeps its order, see :ref:`User Guide <k_means>`
  and `NEP 18 <https://example.org/nep>`_. |FIX|

  - nested ``x_`` item
  - another one

- Several changes to :class:`cluster.Birch`:

  - |Feature| First part, by `Ann Example`_.
  - |Fix| Second part.
    :pr:`14`

- |Fix| :pr:`15` by :user:`Bo Example <bo>`.

.. rubric:: Code and documentation contributors

Thanks to

- Ann Example

Version 1.4.0
=============

:mod:`sklearn.tree`
...................

* |Efficiency| Use this::

    >>> from sklearn import tree
    >>> tree.x   # kept

  It is faster since :pr:`16` was merged into it.

Code and Documentation Contributors
-----------------------------------

- Bo Example
"""


def entry(name="v1-3-0-cluster-001", release="1.3.0", text="Labels of `KMeans` are now sorted by size.", tag="fix",
          group=None):
    return ReleaseEntry(entry_version=1, id=name, release=release, module="sklearn.cluster", tag=tag,
                        text=f"|Fix| {text}" if tag else text, text_without_tag=text,
                        source_file="doc/whats_new/v1.3.rst",
                        source_hash="a" * 64, duplicate_group=group or name)


class ParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parsed = parse(NOTES)
        cls.items = cls.parsed.items

    def test_every_list_item_becomes_an_entry_with_its_place(self):
        self.assertEqual([(item.release, item.module, item.tag) for item in self.items], [
            ("1.4.1", "section:changed-models", "fix"), ("1.4.1", "section:general",
                                                         "api"), ("1.4.1", "sklearn.cluster", "several"),
            ("1.4.1", "sklearn.cluster", "fix"), ("1.4.1", "sklearn.cluster", "feature"), ("1.4.1", "sklearn.cluster",
                                                                                           "fix"),
            ("1.4.0", "sklearn.tree", "efficiency")])

    def test_text_keeps_the_statement_and_loses_tag_names_and_markup(self):
        self.assertEqual([item.text_without_tag for item in self.items], [
            "`cluster.KMeans` is stable.", "A general note.", "Two tags here.",
            "`cluster.k_means` keeps its order, see `User Guide` and NEP 18.\n- nested ``x_`` item\n- another one",
            "Several changes to `cluster.Birch`:\nFirst part.", "Several changes to `cluster.Birch`:\nSecond part.",
            "Use this::\n    >>> from sklearn import tree\n    >>> tree.x   # kept\n"
            "It is faster since #16 was merged into it."])
        self.assertFalse(any("Example" in item.text for item in self.items))

    def test_numbers_and_lines_lead_back_to_the_source(self):
        self.assertEqual([item.pull_requests for item in self.items], [(11,), (12,), (13,), (), (), (14,), (16,)])
        source = NOTES.split("\n")
        self.assertIn("Two tags here", source[self.items[2].line - 1])
        self.assertIn("Second part", source[self.items[5].line - 1])

    def test_what_is_no_entry_is_counted_with_its_line(self):
        reasons = [reason for reason, _ in self.parsed.unparsed]
        self.assertEqual(sorted(reasons), ["item without text", "running text"])

    def test_line_endings_change_nothing(self):
        self.assertEqual(parse(NOTES.replace("\n", "\r\n")), self.parsed)

    def test_a_tag_inside_an_example_is_removed_too(self):
        item = parse(NOTES.replace("# kept", "# |Fix| kept")).items[-1]
        self.assertEqual(item.tag, "several")
        self.assertIn(">>> tree.x   #  kept", item.text_without_tag)

    def test_ids_follow_the_releases(self):
        entries, places, _ = entries_from({"doc/whats_new/v1.4.rst": NOTES.encode()},
                                          {"doc/whats_new/v1.4.rst": "a" * 64})
        self.assertEqual([item.id for item in entries][:3],
                         ["v1-4-0-tree-001", "v1-4-1-changed-models-001", "v1-4-1-general-001"])
        self.assertEqual(set(places), {item.id for item in entries})


class DuplicateTests(unittest.TestCase):
    LONG = "`cluster.KMeans` now raises an error when the number of clusters is larger than the number of samples"

    def test_copies_and_copies_of_copies_share_a_group(self):
        texts = [self.LONG, "Something else entirely happens in this other note.", self.LONG.replace("KMeans", "Birch"),
                 self.LONG.replace("KMeans", "Birch").replace("samples", "rows")]
        self.assertEqual(groups(texts), [0, 1, 0, 0])

    def test_a_short_note_inside_a_longer_one_is_a_copy(self):
        self.assertEqual(near_pairs([self.LONG,
                                     f"A long introduction with many other words comes first here, "
                                      f"and it goes on. {self.LONG}, "
                                     "and after it follows more text about another thing "
                                      "that nobody has read before today"]), [(0, 1)])

    def test_common_phrases_do_not_join_notes(self):
        self.assertEqual(near_pairs(["Fixed a bug in the tree export of labels.",
                                     "Fixed a bug in the cosine distance of sparse rows.", "x", ""]), [])


class SplitTests(unittest.TestCase):
    def test_corrections_belong_to_their_release(self):
        self.assertEqual([part_of(release) for release in ("0.20.4", "1.3.2", "1.4.0", "1.5.2", "1.6.0", "1.8.0")],
                         ["train", "train", "validation", "validation", "test", "test"])

    def test_later_copy_is_withheld_from_every_part(self):
        parts, withheld = divide([entry(), entry("v1-3-0-cluster-002", group="v1-3-0-cluster-001"),
                                  entry("v1-6-0-cluster-001", "1.6.0", group="v1-3-0-cluster-001"),
                                  entry("v1-6-0-cluster-002", "1.6.0")])
        self.assertEqual(([item.id for item in parts["train"]], [item.id for item in parts["test"]],
                          [item.id for item in withheld]),
                         (["v1-3-0-cluster-001", "v1-3-0-cluster-002"], ["v1-6-0-cluster-002"], ["v1-6-0-cluster-001"]))

    def test_leaks_are_found(self):
        other = "Another statement about trees and their export into text files."
        clean = {"train": [entry()], "test": [entry("v1-6-0-tree-001", "1.6.0", other)]}
        self.assertEqual(leaks(clean), [])
        same_group = {**clean, "test": [entry("v1-6-0-tree-001", "1.6.0", other, group="v1-3-0-cluster-001")]}
        self.assertEqual(leaks(same_group), ["group v1-3-0-cluster-001 is in train and test"])
        copy = {**clean, "test": [entry("v1-6-0-cluster-001", "1.6.0")]}
        self.assertEqual(leaks(copy), ["v1-3-0-cluster-001 and v1-6-0-cluster-001 are near copies in two parts"])
        self.assertEqual(leaks({"train": [entry("v1-6-0-tree-001", "1.6.0")]}),
                         ["v1-6-0-tree-001 is not of a train release"])
        self.assertEqual(leaks({"train": [entry(), entry()]}), ["v1-3-0-cluster-001 is present twice"])
        # model_construct skips the contract, as an edited file or a later version of it would.
        tagged = ReleaseEntry.model_construct(**{**entry().model_dump(),
                                                 "text_without_tag": "|API| Labels are sorted."})
        self.assertEqual(leaks({"train": [tagged]}), ["v1-3-0-cluster-001 still shows its tag"])


class SmallData(unittest.TestCase):
    """A small copy of the tracked layout with invented notes."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.log = self.data / "log" / "openings.jsonl"
        self.write({"train": [entry()],
                    "validation": [entry("v1-4-0-tree-001", "1.4.0", "Trees are exported with their names now.")],
                    "test": [entry("v1-6-0-svm-001", "1.6.0", "A secret test sentence about support vectors.")]})

    def write(self, parts, digests=None):
        for part, found in parts.items():
            (self.data / ENTRY_FILES[part]).write_bytes(lines([item.model_dump(mode="json") for item in found]))
        split = {"digests": digests or {part: content_digest(found) for part, found in parts.items()}}
        (self.data / "split.json").write_text(json.dumps(split), encoding="utf-8")


class OpeningTests(SmallData):
    def test_test_part_is_refused_without_a_valid_choice(self):
        load = lambda choice=None: load_entries(("test",), choice=choice, data=self.data, log=self.log)
        path = self.data / "choice.json"
        with self.assertRaisesRegex(TestPartClosed, "until a choice is frozen"):
            load()
        with self.assertRaisesRegex(TestPartClosed, "missing"):
            load(path)
        path.write_text("{}", encoding="utf-8")
        with self.assertRaises(TestPartClosed):
            load(path)
        path.unlink()
        freeze_choice(path, "keyword-rules", {"c": 1.0}, "b" * 64, self.data)
        frozen = path.read_text(encoding="utf-8")
        path.write_text(frozen.replace("keyword-rules", "majority"), encoding="utf-8")
        with self.assertRaisesRegex(TestPartClosed, "edited after it was frozen"):
            load(path)
        self.assertFalse(self.log.exists())

    def test_choice_for_other_data_is_refused(self):
        path = self.data / "choice.json"
        freeze_choice(path, "keyword-rules", {}, "b" * 64, self.data)
        self.write({"train": [entry(text="Other training data was collected in the meantime.")]},
                   {**read_split(self.data)["digests"], "train": "c" * 64})
        with self.assertRaisesRegex(TestPartClosed, "other data"):
            load_entries(("test",), choice=path, data=self.data, log=self.log)

    def test_every_opening_is_recorded_and_a_choice_is_written_once(self):
        path = self.data / "choice.json"
        choice = freeze_choice(path, "keyword-rules", {}, "b" * 64, self.data)
        self.assertEqual([item.id for item in load_entries(("test",), choice=path, data=self.data, log=self.log)],
                         ["v1-6-0-svm-001"])
        self.assertEqual(len(texts_for_labelling(data=self.data, log=self.log)), 3)
        found = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([item["purpose"] for item in found], ["scoring", "labelling"])
        self.assertEqual(found[0]["choice"], choice.digest)
        with self.assertRaisesRegex(ChangelogError, "not replaced"):
            freeze_choice(path, "majority", {}, "b" * 64, self.data)

    def test_default_never_holds_test_notes_and_needs_no_log(self):
        self.assertEqual({part_of(item.release) for item in load_entries(data=self.data, log=self.log)},
                         {"train", "validation"})
        self.assertFalse(self.log.exists())
        for parts in ((), ("train", "train"), ("other",)):
            with self.subTest(parts=parts), self.assertRaises(ChangelogError):
                load_entries(parts, data=self.data)

    def test_edited_or_leaking_files_are_refused(self):
        path = self.data / ENTRY_FILES["train"]
        path.write_text(path.read_text(encoding="utf-8").replace("sorted by size", "sorted by name"), encoding="utf-8")
        with self.assertRaisesRegex(ChangelogError, "frozen split"):
            load_entries(data=self.data)
        self.write({"train": [entry()], "validation": [entry("v1-4-0-tree-001", "1.4.0", group="v1-3-0-cluster-001")]})
        with self.assertRaisesRegex(ChangelogError, "leaks"):
            load_entries(data=self.data)
        self.write({"train": [entry()], "validation": [entry("v1-6-0-svm-001", "1.6.0")]})
        with self.assertRaisesRegex(ChangelogError, "leaks"):
            load_entries(data=self.data)


class CollectTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.raw, self.data = Path(folder.name) / "raw", Path(folder.name) / "data"
        self.asked = []

    def get(self, url):
        self.asked.append(url)
        if url.endswith("/git/ref/tags/1.8.0"):
            return b'{"object": {"type": "tag", "sha": "1"}}'
        if url.endswith("/git/tags/1"):
            return json.dumps({"object": {"type": "commit", "sha": COMMIT}}).encode()
        return url.encode()

    def record(self):
        self.data.mkdir()
        files = [{"path": path, "sha256": sha256(address(path).encode()).hexdigest()} for path in FILES]
        (self.data / "sources.json").write_text(json.dumps({"files": files}), encoding="utf-8")

    def test_stopped_run_continues_with_the_missing_files(self):
        self.record()
        self.assertEqual(len(collect(self.raw, self.data, self.get)["downloaded"]), len(FILES))
        (self.raw / FILES[2]).unlink()
        (self.raw / FILES[3]).write_bytes(b"half")
        self.asked.clear()
        result = collect(self.raw, self.data, self.get)
        self.assertEqual((result["downloaded"], len(result["present"])), ([FILES[2], FILES[3]], len(FILES) - 2))
        self.assertEqual([url for url in self.asked if "raw." in url], [address(FILES[2]), address(FILES[3])])

    def test_failures_are_counted_and_named_and_do_not_stop_the_rest(self):
        waits = []

        def get(url):
            if url == address(FILES[0]):
                raise CollectError("HTTP 403")
            return self.get(url)
        result = collect(self.raw, self.data, get, waits.append)
        self.assertEqual(result["failed"], [{"address": address(FILES[0]), "reason": "HTTP 403"}])
        self.assertEqual((result["failed_attempts"], len(waits), len(result["downloaded"])), (3, 2, len(FILES) - 1))
        self.assertFalse((self.raw / FILES[0]).exists())

    def test_changed_content_and_a_moved_tag_are_refused(self):
        self.record()
        result = collect(self.raw, self.data, lambda url: self.get(url) if "api." in url else b"other", lambda _: None)
        self.assertEqual((len(result["failed"]), result["downloaded"]), (len(FILES), []))
        with self.assertRaisesRegex(CollectError, "no longer"):
            resolve_tag(lambda _: b'{"object": {"type": "commit", "sha": "2"}}')

    def test_addresses_are_fixed_and_a_git_name_is_right(self):
        self.assertTrue(all(url.startswith(f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{COMMIT}/")
                            for url in map(address, FILES)))
        self.assertEqual(git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
        with self.assertRaises(CollectError):
            collecting.NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.org")


class TrackedDataTests(unittest.TestCase):
    def test_parts_match_the_frozen_split_and_the_counts(self):
        known = load_entries()
        found = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
        self.assertEqual({part: sum(part_of(item.release) == part for item in known)
                          for part in ("train", "validation")},
                         {part: found["by_part"][part]["entries"] for part in ("train", "validation")})
        self.assertEqual({part: tuple(releases) for part, releases in read_split()["parts"].items()}, PARTS)
        self.assertEqual(sum(item["entries"] for item in found["by_part"].values()), found["entries"])

    @unittest.skipUnless(all((RAW / path).is_file() for path in FILES), "the release notes are not collected")
    def test_rebuild_gives_the_same_bytes(self):
        self.assertEqual(differences(), [])

    @unittest.skipUnless(all((RAW / path).is_file() for path in FILES), "the release notes are not collected")
    def test_frozen_split_is_not_replaced_by_another_one(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            build(data=data)
            before = {path.name: path.read_bytes() for path in data.iterdir()}
            with patch.dict("devresolve.changelog.dataset.PARTS",
                            {"train": PARTS["train"][:-1], "validation": ("1.3", "1.4", "1.5")}):
                with self.assertRaisesRegex(ChangelogError, "frozen"):
                    build(data=data)
            self.assertEqual({path.name: path.read_bytes() for path in data.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
