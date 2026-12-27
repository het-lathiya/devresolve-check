"""The tracked queries, frozen files and results fit together. What needs passages or models skips without them."""

import importlib.util
import json
import unittest

from devresolve.catalog.schema import refuse_local_paths
from devresolve.inventory.environment import ENVIRONMENTS, interpreter
from evals.retrieval_study import corpus, models, protocol, queries, rank, run, scoring
from evals.retrieval_study.results import PAGE, render

BUILT = corpus.CORPUS.is_file()
READY = all(interpreter(path) for path in ENVIRONMENTS.values())


class FrozenTests(unittest.TestCase):
    def setUp(self):
        self.protocol, self.queries = protocol.frozen()
        self.runs = run.saved()["runs"]

    def test_queries_and_split(self):
        items = self.queries.queries
        self.assertEqual(len(items), 110)
        self.assertGreaterEqual(3 * sum(not item.api_named for item in items), len(items))
        first, second = ({item.family for item in self.queries.of(half)} for half in queries.HALVES)
        self.assertFalse(first & second)
        self.assertIn("not independent", self.queries.note)
        for item in items:
            self.assertTrue(all(name.startswith(f"{item.version}/") for name in item.passages))

    def test_the_choice_follows_from_the_development_half(self):
        choice = protocol.read(protocol.CHOICE)
        found = {name: self.runs[run.key(name, "development", True)] for name in scoring.SIMPLICITY}
        again = scoring.choose(self.queries.of("development"), {name: item["queries"] for name, item in found.items()})
        self.assertEqual({key: choice[key] for key in again}, json.loads(json.dumps(again)))
        self.assertEqual(choice["runs"], {name: item["run_id"] for name, item in found.items()})

    def test_the_check_half_was_opened_once_and_after_the_choice(self):
        opening, choice = protocol.opened(self.protocol), protocol.read(protocol.CHOICE)
        self.assertLess(self.protocol["frozen_at"], choice["frozen_at"])
        self.assertLessEqual(choice["frozen_at"], opening["opened_at"])
        for name, item in self.runs.items():
            half = name.split("/")[0]
            compare = self.assertLessEqual if half == "check" else self.assertGreaterEqual
            compare(opening["opened_at"] if half == "check" else choice["frozen_at"], item["time"])
            self.assertEqual(item["repeat"]["same"], item["repeat"]["of"])

    def test_every_run_covers_its_half_and_the_filter_lets_nothing_through(self):
        for name, item in self.runs.items():
            half, system, notes = name.split("/")
            with self.subTest(run=name):
                self.assertEqual(set(item["queries"]), {query.id for query in self.queries.of(half)})
                self.assertEqual(item["corpus"], self.protocol["corpus" if notes == "all" else "parameter_corpus"])
                self.assertEqual(item["query_digest"], self.queries.digest)
                if not system.endswith("-unfiltered"):
                    self.assertEqual(sum(row["wrong_version"] for row in item["queries"].values()), 0)
                    versions = {query.id: query.version for query in self.queries.queries}
                    for query, row in item["queries"].items():
                        self.assertFalse([top for top in row["top"] if not top.startswith(
                            (f"{versions[query]}/", *(("note/",) if versions[query] == corpus.TARGET else ())))])

    def test_the_page_matches_the_saved_results(self):
        self.assertEqual(PAGE.read_text(encoding="utf-8"), render())

    def test_no_local_path_is_tracked(self):
        for path in (protocol.PROTOCOL, protocol.CHOICE, protocol.OPENING, protocol.RESULTS, queries.QUERIES):
            refuse_local_paths(json.loads(path.read_text(encoding="utf-8")))


@unittest.skipUnless(BUILT, "the passages are not built on this computer")
class LocalPassageTests(unittest.TestCase):
    def setUp(self):
        self.protocol, self.queries = protocol.frozen()
        self.passages = corpus.load(self.protocol["corpus"])

    def test_counts_and_queries_fit_the_passages(self):
        self.assertEqual(corpus.counts(self.passages), self.protocol["counts"])
        queries.check(self.queries, self.passages)
        self.assertEqual(queries.overview(self.queries, self.passages), self.protocol["overview"])

    def test_bm25_gives_the_saved_ranks(self):
        """Repeats finished runs. It chooses nothing and saves nothing."""
        runs = run.saved()["runs"]
        for filtered in (True, False):
            search = rank.bm25_search(self.passages, filtered)
            for half in queries.HALVES:
                before = runs[run.key("bm25", half, filtered)]["queries"]
                after, _ = run.evaluate(self.queries.of(half), self.passages, search, repeats=0)
                self.assertEqual(json.loads(json.dumps(after)), before)

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "the optional package rank-bm25 is not installed")
    def test_bm25_agrees_with_the_package_on_the_real_passages(self):
        import math

        from rank_bm25 import BM25Okapi

        class Same(BM25Okapi):
            """Only the idf is replaced, because the package uses another one."""
            def _calc_idf(self, holders):
                self.idf = {word: math.log(1 + (self.corpus_size - count + 0.5) / (count + 0.5))
                            for word, count in holders.items()}
        for version, items in rank.scopes(self.passages, True).items():
            documents = {item.id: rank.tokens(item.content) for item in items}
            own, other = rank.BM25(documents), Same(list(documents.values()), k1=rank.K1, b=rank.B)
            for query in self.queries.queries:
                if query.version == version:
                    words = rank.tokens(query.text)
                    found, expected = own.scores(words), dict(zip(documents, map(float, other.get_scores(words))))
                    self.assertLess(max(abs(found.get(name, 0.0) - score) for name, score in expected.items()), 1e-9)
                    lists = [[name for name, _ in rank.ordered(
                        ((name, round(score, 9)) for name, score in scores.items() if score), rank.TOP)]
                        for scores in (found, expected)]
                    self.assertEqual(*lists)


@unittest.skipUnless(READY, "the two comparison environments are not installed")
class RebuildTests(unittest.TestCase):
    def test_every_rebuild_gives_the_frozen_hash(self):
        """A docstring of a dependency follows the order of a set, which changed from start to start."""
        frozen = protocol.read(protocol.PROTOCOL)["parameter_corpus"]
        for attempt in range(3):
            with self.subTest(attempt=attempt):
                self.assertEqual(corpus.corpus_digest(corpus.build()), frozen)


@unittest.skipUnless(importlib.util.find_spec("transformers") and (models.FOLDER / "embedder").is_dir(),
                     "the optional packages or models of the study are not installed")
class LocalModelTests(unittest.TestCase):
    def test_related_texts_are_closer_and_vectors_have_length_one(self):
        vectors = models.Embedder().vectors(
            ["A cat sits in the garden.", "The cat is outside.", "Prices fell sharply."])
        near, far = float(vectors[0] @ vectors[1]), float(vectors[0] @ vectors[2])
        self.assertGreater(near, far + 0.2)
        self.assertAlmostEqual(float(vectors[0] @ vectors[0]), 1.0, places=5)

    def test_the_reranker_prefers_the_answer(self):
        good, bad = models.Reranker().score("How many people live in Berlin?",
                                            ["Berlin has 3.5 million inhabitants.", "New York has many museums."])
        self.assertGreater(good, bad)


if __name__ == "__main__":
    unittest.main()
