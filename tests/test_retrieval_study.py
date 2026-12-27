"""The retrieval study without a model, an environment or the real passages, on a small made-up corpus."""

from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from devresolve.contracts import ReleaseEntry, RunRecord
from evals.retrieval_study import corpus, models, protocol, queries, rank, run, scoring
from evals.retrieval_study.__main__ import main
from evals.retrieval_study.corpus import Passage

OLD, NEW = "1.3.2", "1.8.0"
FOLDER = Path(corpus.__file__).resolve().parent


def passage(version, symbol, parameter, text, summary=""):
    return Passage(f"{version}/sklearn.{symbol}/{parameter}", "parameter", version, f"sklearn.{symbol}", parameter,
                   f"sklearn.{symbol} {parameter}\n{summary}", text)


def note(release, number, text):
    return Passage(f"note/{release}/n{number}", "note", release, "", "", "sklearn.demo", text)


# Own words, not the documentation of the library.
SMALL = [
    passage(OLD, "demo.Grouper", "restarts", "int, default 10. How often the grouping starts again.",
            "Finds round groups."),
    passage(NEW, "demo.Grouper", "restarts", "auto, default auto. How often the grouping starts again.",
            "Finds round groups."),
    passage(OLD, "demo.Grouper", "limit", "int. Largest number of passes.", "Finds round groups."),
    passage(NEW, "demo.Grouper", "limit", "int.  Largest number of passes.", "Finds round groups."),
    passage(OLD, "demo.Line", "weight_decay", "float. Pulls the slope towards zero.", "Fits a straight line."),
    passage(NEW, "demo.Line", "weight_decay", "float. Pulls the slope towards zero.", "Fits a straight line."),
    passage(OLD, "demo.Line", "old_flag", "bool. Gone later.", "Fits a straight line."),
    passage(NEW, "demo.Line", "new_flag", "bool. Shrinks nothing.", "Fits a straight line."),
    note("1.4.0", 1, "Grouper restarts changed its default to auto."),
    note("1.4.1", 2, "Line is faster."),
]
OPEN = {"note": "Made up.", "queries": [
    {"id": "grouper-1", "family": "grouper", "half": "development", "version": NEW, "api_named": True,
     "text": "How often does Grouper start again by default?", "needed": [[f"{NEW}/sklearn.demo.Grouper/restarts"]]},
    {"id": "grouper-2", "family": "grouper", "half": "development", "version": OLD, "api_named": False,
     "text": "What is the largest count of passes over 100 rows?", "needed": [[f"{OLD}/sklearn.demo.Grouper/limit"]]},
    {"id": "line-1", "family": "line", "half": "check", "version": NEW, "api_named": True,
     "text": "Which settings of Line replace old_flag and shrink a slope?",
     "needed": [[f"{NEW}/sklearn.demo.Line/new_flag"], [f"{NEW}/sklearn.demo.Line/weight_decay"]]}]}


def query_file(**changes):
    content = json.loads(json.dumps(OPEN))
    content["queries"][0].update(changes)
    return queries.QueryFile.model_validate_json(json.dumps(content))


def reference_bm25(documents, query):
    """The formula written down directly: no index, exact fractions, one document at a time."""
    average = Fraction(sum(map(len, documents.values())), len(documents))
    k1, b = Fraction(3, 2), Fraction(3, 4)
    scores = {}
    for name, words in documents.items():
        total = 0.0
        for term in query:
            holders = sum(term in other for other in documents.values())
            inverse = math.log(1 + Fraction(2 * (len(documents) - holders) + 1, 2 * holders + 1))
            count = words.count(term)
            total += inverse * float(count * (k1 + 1) / (count + k1 * (1 - b + b * len(words) / average)))
        scores[name] = total
    return scores


def random_documents(seed, size=40):
    source = random.Random(seed)
    words = [f"t{number}" for number in range(25)]
    documents = {f"d{number:02}": source.choices(words, weights=range(25, 0, -1), k=source.randrange(1, 30))
                 for number in range(size)}
    return documents, [source.choices([*words, "unseen"], k=source.randrange(1, 7)) for _ in range(30)]


class CorpusTests(unittest.TestCase):
    def test_a_note_applies_only_after_the_prior_and_up_to_the_target(self):
        for release, old, new in (("1.3", False, False), ("1.3.2", False, False), ("1.4", False, True),
                                  ("1.4.1", False, True), ("1.8", False, True), ("1.8.0", False, True),
                                  ("1.8.1", False, False), ("1.10", False, False)):
            with self.subTest(release=release):
                item = note(release, 1, "x")
                self.assertEqual((corpus.applies(item, OLD), corpus.applies(item, NEW)), (old, new))

    def test_a_parameter_belongs_to_one_exact_version(self):
        self.assertTrue(corpus.applies(SMALL[0], OLD))
        self.assertFalse(corpus.applies(SMALL[0], NEW))
        for version in ("1.3", "1.8", "1.7.2", ""):
            with self.subTest(version=version), self.assertRaises(corpus.CorpusError):
                corpus.applies(SMALL[0], version)

    def test_white_space_is_no_difference_and_the_border_belongs_to_near(self):
        self.assertEqual(corpus.relation("a  b\nc", "a b c"), "identical")
        text = " ".join(f"t{number}" for number in range(10))
        self.assertAlmostEqual(corpus.similarity(text, text.replace("t4", "other")), 0.9)
        self.assertEqual(corpus.relation(text, text.replace("t4", "other")), "near")
        self.assertEqual(corpus.relation(text, text.replace("t4", "other").replace("t7", "more")), "different")

    def test_counts(self):
        found = corpus.counts(SMALL)
        self.assertEqual((found["shared"], found["identical"], found["one_version"], found["notes"]), (3, 2, 2, 2))
        self.assertEqual(found["shared"], found["identical"] + found["near"] + found["different"])

    def test_an_edit_changes_the_digest_and_order_or_white_space_does_not(self):
        self.assertEqual(corpus.corpus_digest(SMALL), corpus.corpus_digest(SMALL[::-1]))
        for text, same in (("int.   Largest number of\npasses.", True), ("int. Smallest number of passes.", False)):
            changed = [Passage(**{**vars(item), "text": text}) if item is SMALL[3] else item for item in SMALL]
            self.assertEqual(corpus.corpus_digest(changed) == corpus.corpus_digest(SMALL), same)

    def test_a_saved_corpus_must_be_the_frozen_one(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.json"
            with self.assertRaisesRegex(corpus.CorpusError, "not built"):
                corpus.load(None, path)
            corpus.save(SMALL, path)
            self.assertEqual(corpus.load(corpus.corpus_digest(SMALL), path), SMALL)
            with self.assertRaisesRegex(corpus.CorpusError, "not the frozen"):
                corpus.load("0" * 64, path)

    def test_an_alias_is_no_second_passage(self):
        entry = {"summary": "Finds groups.", "documented": {"limit": "int"}, "aliases": ["sklearn.demo.old.Grouper"]}
        found = corpus.parameter_passages({"scikit_learn": NEW, "objects": {"sklearn.demo.Grouper": entry}})
        self.assertEqual([item.id for item in found], [f"{NEW}/sklearn.demo.Grouper/limit"])

    def test_near_copies_of_a_note_are_kept_once_and_without_the_tag(self):
        def entry(name, group, release="1.4"):
            return ReleaseEntry.model_validate_json(json.dumps({
                "entry_version": 1, "id": name, "release": release, "module": "sklearn.demo", "tag": "fix",
                "text": "|Fix| Faster.", "text_without_tag": "Faster.", "source_file": "doc/v1.4.rst",
                "source_hash": "a" * 64, "duplicate_group": group}))
        found = corpus.note_passages([entry("b", "one"), entry("a", "one"), entry("c", "two")])
        self.assertEqual([item.id for item in found], ["note/1.4/a", "note/1.4/c"])
        self.assertNotIn("|", found[0].content)
        self.assertEqual(corpus.note_passages([entry("d", "three", "1.3.2"), entry("e", "four", "1.9")]), [])

    def test_no_system_can_read_the_version(self):
        self.assertFalse([item.id for item in SMALL if item.version in item.content])


class ExtractTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("extract", FOLDER / "extract.py")
        self.extract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.extract)

    def test_parameters_of_a_docstring(self):
        text = """Finds
        groups.

        More text.

        Parameters
        ----------
        first, second : int
            Both.

            - a list
        *rest : list
        Note: a remark at the margin.
        plain
            No type.

        Returns
        -------
        result : int
            Not a parameter.

        Other Parameters
        ----------------
        last : str, default="x"
            The last.
        """
        import inspect

        lines = inspect.cleandoc(text).splitlines()
        found = dict(self.extract.parameters(lines))
        self.assertEqual(list(found), ["first", "second", "rest", "plain", "last"])
        self.assertEqual(found["first"].split("\n")[:2], ["int", "Both."])
        self.assertIn("- a list", found["first"])
        self.assertIn("remark", found["rest"])
        self.assertEqual(self.extract.summary(lines), "Finds groups.")


class TokenTests(unittest.TestCase):
    def test_names_count_whole_and_by_part(self):
        self.assertEqual(rank.tokens("How do I set n_init in KMeans?"),
                         ["set", "n_init", "n", "init", "kmean", "k", "mean"])

    def test_plurals_and_stop_words(self):
        self.assertEqual([rank.singular(word) for word in ("queries", "trees", "rows", "loss", "bias", "radius", "is")],
                         ["query", "tree", "row", "loss", "bia", "radius", "is"])
        self.assertEqual(rank.tokens("the and of"), [])


class BM25Tests(unittest.TestCase):
    def test_equals_the_formula_written_down_directly(self):
        for seed in range(5):
            documents, asked = random_documents(seed)
            index = rank.BM25(documents)
            for query in asked:
                expected = {name: score for name, score in reference_bm25(documents, query).items() if score}
                found = index.scores(query)
                self.assertEqual(found.keys(), expected.keys())
                for name, score in expected.items():
                    self.assertAlmostEqual(found[name], score, delta=1e-9)

    @unittest.skipUnless(importlib.util.find_spec("rank_bm25"), "the optional package rank-bm25 is not installed")
    def test_equals_the_package_with_the_same_idf(self):
        from rank_bm25 import BM25Okapi

        class Same(BM25Okapi):
            """The package sets a floor for common words. Only that part is replaced by the idf used here."""
            def _calc_idf(self, holders):
                self.idf = {word: math.log(1 + (self.corpus_size - count + 0.5) / (count + 0.5))
                            for word, count in holders.items()}
        for seed in range(5):
            documents, asked = random_documents(seed)
            index, other = rank.BM25(documents), Same(list(documents.values()), k1=rank.K1, b=rank.B)
            for query in asked:
                found, expected = index.scores(query), dict(zip(documents, map(float, other.get_scores(query))))
                for name, score in expected.items():
                    self.assertAlmostEqual(found.get(name, 0.0), score, delta=1e-9)
                self.assertEqual(self.order(found), self.order(expected))

    def order(self, scores):
        return [name for name, _ in rank.ordered((name, round(score, 9)) for name, score in scores.items() if score)]

    def test_empty_question_and_empty_passages(self):
        self.assertEqual(rank.BM25({"a": ["x"]}).scores([]), {})
        self.assertEqual(rank.BM25({"a": [], "b": []}).scores(["x"]), {})

    def test_equal_scores_are_ordered_by_id(self):
        self.assertEqual(rank.ordered([("b", 1.0), ("c", 2.0), ("a", 1.0)]), [("c", 2.0), ("a", 1.0), ("b", 1.0)])


class FusionTests(unittest.TestCase):
    def test_example_by_hand(self):
        found = dict(rank.fuse([["a", "b"], ["b", "c"]]))
        self.assertAlmostEqual(found["b"], 1 / 62 + 1 / 61)
        self.assertEqual([name for name, _ in rank.fuse([["a", "b"], ["b", "c"]])], ["b", "a", "c"])

    def test_equals_a_second_implementation(self):
        source = random.Random(1)
        for _ in range(50):
            lists = [source.sample("abcdefghij", source.randrange(11)) for _ in range(2)]
            expected = {name: sum(Fraction(1, 61 + items.index(name)) for items in lists if name in items)
                        for name in set(lists[0]) | set(lists[1])}
            self.assertEqual([name for name, _ in rank.fuse(lists)],
                             sorted(expected, key=lambda name: (-float(expected[name]), name)))


def fake_dense(passages, embedder=None, filtered=True, folder=None):
    """Stands in for the model: letters in common. It sees only what the filter leaves."""
    parts = rank.scopes(passages, filtered)
    return lambda text, version: rank.ordered(
        (item.id, len(set(text.lower()) & set(item.content.lower())) / 26) for item in parts[version])


class FakeReranker:
    seen: list = []

    def score(self, text, passages):
        self.seen.extend(passages)
        return [float(len(set(text.split()) & set(item.split()))) for item in passages]


def without_models():
    return (mock.patch.object(models, "dense_search", fake_dense), mock.patch.object(models, "Embedder", object),
            mock.patch.object(models, "Reranker", FakeReranker))


class FilterTests(unittest.TestCase):
    def setUp(self):
        for patch in without_models():
            patch.start()
            self.addCleanup(patch.stop)

    def test_no_system_returns_a_passage_of_the_other_version(self):
        for system in run.SYSTEMS:
            search = run.build(system, SMALL, True)
            for version in (OLD, NEW):
                with self.subTest(system=system, version=version):
                    found = [item for item, _ in search("Grouper restarts default auto line weight_decay", version)]
                    allowed = {item.id for item in SMALL if corpus.applies(item, version)}
                    self.assertTrue(found)
                    self.assertLessEqual(set(found), allowed)

    def test_the_filter_comes_before_the_ranking(self):
        """Adding passages of the other version changes no score, so they were never counted."""
        only_new = [item for item in SMALL if corpus.applies(item, NEW)]
        for system in run.SYSTEMS:
            with self.subTest(system=system):
                question = ("Grouper restarts default passes", NEW)
                self.assertEqual(run.build(system, SMALL, True)(*question),
                                 run.build(system, only_new, True)(*question))

    def test_the_reranker_never_reads_the_other_version(self):
        FakeReranker.seen = []
        run.build("rerank", SMALL, True)("How often does the Grouper start again?", OLD)
        self.assertTrue(FakeReranker.seen)
        self.assertFalse([text for text in FakeReranker.seen if "auto" in text or "new_flag" in text])

    def test_the_control_does_mix_the_versions(self):
        for system in run.SYSTEMS:
            with self.subTest(system=system):
                found = [item for item, _ in run.build(system, SMALL, False)("Grouper restarts default", OLD)]
                self.assertTrue([item for item in found if item.startswith((NEW, "note"))])

    def test_later_candidates_keep_their_place_behind_the_reranked_ones(self):
        with mock.patch.object(rank, "CANDIDATES", 2):
            first = rank.ordered([("a", 4.0), ("b", 3.0), ("c", 2.0), ("d", 1.0)])
            search = rank.rerank_search(lambda *_: first, dict.fromkeys("abcd", ""), lambda _, texts: [0.0, 5.0])
            found = search("x", OLD)
        self.assertEqual([name for name, _ in found], ["b", "a", "c", "d"])
        self.assertEqual([score for _, score in found], sorted((score for _, score in found), reverse=True))
        self.assertEqual(rank.rerank_search(lambda *_: [], {}, None)("x", OLD), [])


class QueryTests(unittest.TestCase):
    def test_small_queries_fit(self):
        queries.check(query_file(), SMALL)

    def test_wrong_needed_passages_and_labels_are_refused(self):
        for change, words in (({"needed": [[f"{OLD}/sklearn.demo.Grouper/restarts"]]}, "does not have"),
                              ({"needed": [[f"{NEW}/sklearn.demo.Grouper/absent"]]}, "does not have"),
                              ({"api_named": False}, "naming"),
                              ({"needed": [[f"{NEW}/sklearn.demo.Line/new_flag"]]}, "same object"),
                              ({"text": "What is the largest count of passes over all rows?", "api_named": False},
                               "variants")):
            with self.subTest(change=change), self.assertRaisesRegex(queries.QueryError, words):
                queries.check(query_file(**change), SMALL)

    def test_malformed_files_are_refused(self):
        for change in ({"half": "check"}, {"id": "grouper-2"}, {"version": "1.7.0"}, {"needed": []}, {"needed": [[]]},
                       {"text": "What does Grouper do on 1.8.0 by default?"}, {"extra": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                query_file(**change)

    def test_an_ordinary_word_that_is_a_parameter_counts_as_a_name(self):
        known = queries.names(SMALL)
        self.assertEqual(queries.mentions_api("Is there a LIMIT for some_thing here?", known), ["LIMIT", "some_thing"])
        self.assertEqual(queries.mentions_api("a b c", frozenset({"limit"})), [])

    def test_slices(self):
        relations = corpus.shared_relations(SMALL)
        first, second, third = query_file().queries
        self.assertEqual(queries.slices(first, relations),
                         {"half": "development", "api": "named", "passage": "changed", "number": "no"})
        self.assertEqual((queries.slices(second, relations)["passage"], queries.slices(second, relations)["number"]),
                         ("unchanged", "yes"))
        self.assertEqual(queries.slices(third, relations)["passage"], "changed")


class ScoringTests(unittest.TestCase):
    def query(self, *needed):
        return query_file(needed=[list(group) for group in needed]).queries[0]

    def test_every_group_is_needed_and_one_member_is_enough(self):
        one = self.query(("a", "b"), ("c",))
        for ranking, complete, first in ((["b", "x", "c"], True, 1.0), (["b", "x", "y", "z", "w", "c"], False, 1.0),
                                         (["x", "a"], False, 0.5), (["x"], False, 0.0), ([], False, 0.0)):
            with self.subTest(ranking=ranking):
                found = scoring.measure(one, ranking, {"a", "b", "c", "x"})
                self.assertEqual((found["complete"], found["reciprocal_rank"]), (complete, first))

    def test_wrong_versions_are_counted_in_the_first_five_only(self):
        self.assertEqual(scoring.measure(self.query(("a",)), ["a", "o", "o2", "a2", "a3", "o3"], {"a", "a2", "a3"})
                         ["wrong_version"], 2)

    def results(self, hits):
        """Ten families with one query each. A system finds the first ones."""
        asked = []
        for number in range(20):
            item = json.loads(json.dumps(OPEN["queries"][0])) | {"id": f"q-{number}", "family": f"f-{number}"}
            asked.append(queries.Query.model_validate_json(json.dumps(item)))
        return asked, {name: {query.id: {"complete": index < count, "reciprocal_rank": float(index < count)}
                              for index, query in enumerate(asked)} for name, count in hits.items()}

    def test_the_simplest_system_that_is_not_clearly_worse(self):
        for hits, choice in (({"bm25": 18, "dense": 18, "fusion": 19, "rerank": 19}, "bm25"),
                             ({"bm25": 5, "dense": 6, "fusion": 18, "rerank": 19}, "fusion"),
                             ({"bm25": 2, "dense": 3, "fusion": 4, "rerank": 19}, "rerank"),
                             ({"bm25": 10, "dense": 10, "fusion": 10, "rerank": 10}, "bm25")):
            with self.subTest(hits=hits):
                self.assertEqual(scoring.choose(*self.results(hits))["choice"], choice)

    def test_an_equal_result_makes_the_simpler_system_the_best(self):
        self.assertEqual(scoring.choose(*self.results({name: 7 for name in scoring.SIMPLICITY}))["best"], "bm25")

    def test_better_and_worse_queries(self):
        asked, found = self.results({"bm25": 5, "dense": 7})
        self.assertEqual(scoring.compared(asked, found["bm25"], found["dense"]),
                         {"better": ["q-5", "q-6"], "worse": []})
        self.assertEqual(scoring.compared(asked, found["dense"], found["bm25"])["worse"], ["q-5", "q-6"])


class MeasuringTests(unittest.TestCase):
    def test_a_ranking_that_changes_on_a_repeat_stops_the_run(self):
        answers = iter([[("a", 1.0)], [("b", 1.0)]])
        with self.assertRaisesRegex(protocol.ProtocolError, "differently"):
            run.evaluate(query_file().queries[:1], SMALL, lambda *_: next(answers))

    def test_the_source_of_a_run_is_exactly_what_it_loads(self):
        """A folder in this list would tie the records to files that no run reads."""
        code = ("import sys, pathlib; import evals.retrieval_study.__main__; root = pathlib.Path.cwd();"
                "print(*sorted(pathlib.Path(item.__file__).relative_to(root).as_posix() for item in "
                "list(sys.modules.values()) if getattr(item, '__file__', None) and "
                "pathlib.Path(item.__file__).is_relative_to(root / 'src') or getattr(item, '__file__', None) and "
                "pathlib.Path(item.__file__).is_relative_to(root / 'evals')))")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=corpus.ROOT, capture_output=True, text=True,
                              timeout=60, check=True)
        self.assertEqual(set(done.stdout.split()) - {"evals/__init__.py"}, {name for name in run.SCOPE if name.endswith(".py")})

    def test_percentile_and_memory(self):
        self.assertEqual((run.percentile(range(1, 101), 0.95), run.percentile([7.0], 0.95)), (95, 7.0))
        self.assertGreater(run.peak_memory(), 5)


class OrderOfStepsTests(unittest.TestCase):
    """The whole study on the small corpus, in a folder of its own."""

    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        place = Path(self.folder.name)
        (place / "queries.json").write_text(json.dumps(OPEN), encoding="utf-8")
        corpus.save(SMALL, place / "corpus.json")
        load, load_queries = corpus.load, queries.load_queries
        for patch in (*without_models(), *(mock.patch.object(protocol, name, place / f"{name.lower()}.json")
                                           for name in ("PROTOCOL", "CHOICE", "OPENING", "RESULTS")),
                      mock.patch.object(queries, "load_queries", lambda: load_queries(place / "queries.json")),
                      mock.patch.object(corpus, "load", lambda expected: load(expected, place / "corpus.json")),
                      mock.patch.object(run, "load", lambda expected: load(expected, place / "corpus.json")),
                      mock.patch.object(run, "source_settings", lambda *scope: {"source_digest": "0" * 64}),
                      # A copy of the files without its Git folder has no commit to name.
                      mock.patch("devresolve.contracts.code_state", lambda: ("b" * 40, "clean")),
                      mock.patch.object(scoring, "RESAMPLES", 100)):
            patch.start()
            self.addCleanup(patch.stop)
        self.place = place

    def call(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(list(arguments))
        return code, output.getvalue(), errors.getvalue()

    def score(self, half, *extra, systems=run.SYSTEMS):
        return [self.call("run", "--system", system, "--half", half, *extra)[0] for system in systems]

    def test_steps_in_order(self):
        self.assertEqual(self.score("development", systems=("bm25",)), [2])
        self.assertEqual(self.call("freeze")[0], 0)
        self.assertEqual(self.call("freeze")[0], 2)
        self.assertEqual(self.score("check"), [2] * 4)
        self.assertIn("choice", self.call("open-check")[2])
        self.assertEqual(self.call("choose")[0], 2)
        self.assertEqual(self.score("development"), [0] * 4)
        self.assertEqual(self.score("check"), [2] * 4)
        self.assertEqual((self.call("choose")[0], self.call("choose")[0]), (0, 2))
        self.assertEqual(self.score("check"), [2] * 4)
        self.assertEqual((self.call("open-check")[0], self.call("open-check")[0]), (0, 2))
        records = self.place / "records.json"
        self.assertEqual(self.score("check", "--records", str(records)), [0] * 4)
        first = run.saved()["runs"]
        self.assertEqual(self.score("check"), [2] * 4)
        self.assertEqual(self.score("development"), [2] * 4)
        self.assertEqual(self.score("check", "--repeat"), [0] * 4)
        for name, item in run.saved()["runs"].items():
            again = item.pop("repeat", None)
            self.assertEqual(item, first[name])
            self.assertEqual(again and (again["same"], again["of"]), (1, 1) if name.startswith("check") else None)
        record = RunRecord.model_validate(json.loads(records.read_text(encoding="utf-8"))[0], strict=False)
        self.assertEqual((record.system, record.system_type), ("rerank", "local_model"))
        self.assertEqual({item.family for item in record.cases}, {"line"})
        for metric in record.metrics:
            if metric.kind != "value":
                name, _, value = metric.slice.partition(":")
                cases = [item for item in record.cases if metric.slice == "all" or item.values[name] == value]
                self.assertEqual((metric.numerator, metric.denominator),
                                 (sum(item.values[metric.name] for item in cases), len(cases)))

    def test_changed_queries_settings_or_choice_stop_a_run(self):
        self.call("freeze")
        with mock.patch.object(rank, "K1", 9.0):
            self.assertIn("setting", self.call("run", "--system", "bm25", "--half", "development")[2])
        changed = json.loads(json.dumps(OPEN))
        changed["queries"][0]["text"] = "How often does Grouper begin again by default?"
        (self.place / "queries.json").write_text(json.dumps(changed), encoding="utf-8")
        self.assertIn("frozen", self.call("run", "--system", "bm25", "--half", "development")[2])
        (self.place / "queries.json").write_text(json.dumps(OPEN), encoding="utf-8")
        self.score("development")
        self.call("choose")
        choice = json.loads(protocol.CHOICE.read_text(encoding="utf-8"))
        choice["choice"] = "rerank" if choice["choice"] != "rerank" else "bm25"
        protocol.CHOICE.write_text(json.dumps(choice), encoding="utf-8")
        self.assertIn("edited", self.call("open-check")[2])

    def test_the_check_half_is_never_scored_without_the_notes(self):
        self.call("freeze")
        self.score("development")
        self.call("choose")
        self.call("open-check")
        self.assertEqual(self.score("check", "--parameters-only"), [2] * 4)


class ModelFileTests(unittest.TestCase):
    def test_models_are_pinned_and_safe(self):
        for role in ("embedder", "reranker"):
            model = models.pinned(role)
            self.assertRegex(model["revision"], r"^[0-9a-f]{40}$")
            self.assertIn("model.safetensors", model["files"])
            self.assertFalse([name for name in model["files"] if name.endswith((".bin", ".py", ".pkl", ".pt"))])

    def test_a_missing_or_changed_file_is_refused_before_loading(self):
        with TemporaryDirectory() as folder:
            place = Path(folder)
            with self.assertRaisesRegex(models.ModelError, "not downloaded"):
                models.verified("embedder", place)
            (place / "embedder").mkdir()
            for name in models.pinned("embedder")["files"]:
                (place / "embedder" / name).write_bytes(b"other")
            with self.assertRaisesRegex(models.ModelError, "not the pinned"):
                models.verified("embedder", place)

    # Every module of the study except extract.py, which the other two interpreters run as a script.
    # A process of its own, because another test may already have loaded a model library in this one.
    IMPORTS = ("import importlib, pkgutil, sys; import evals.retrieval_study as study; "
               "names = [item.name for item in pkgutil.iter_modules(study.__path__) if item.name != 'extract']; "
               "[importlib.import_module(f'evals.retrieval_study.{name}') for name in names]; "
               "loaded = {name.split('.')[0] for name in sys.modules} & {'torch', 'transformers', 'safetensors'}; "
               "print(study.__file__, len(names), *sorted(loaded), sep='|')")

    def imports(self, root):
        done = subprocess.run([sys.executable, "-B", "-c", self.IMPORTS], cwd=root, capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        place, count, *found = done.stdout.strip().split("|")
        self.assertTrue(Path(place).is_relative_to(root), place)
        self.assertGreaterEqual(int(count), 9)
        return found

    def test_the_study_imports_no_model_library(self):
        self.assertEqual(self.imports(Path(corpus.ROOT).resolve()), [])

    def test_the_check_above_sees_a_model_library(self):
        """A copy of the study that loads a stand-in for torch at its first import."""
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            hidden = shutil.ignore_patterns("__pycache__", "private", "generated")
            shutil.copytree(FOLDER, root / "evals" / FOLDER.name, ignore=hidden)
            for name in run.SCOPE:
                if name.startswith("src/") and name.endswith(".py"):
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(Path(corpus.ROOT) / name, root / name)
            (root / "torch.py").write_text("", encoding="utf-8")
            self.assertEqual(self.imports(root), [])
            part = root / "evals" / FOLDER.name / "rank.py"
            part.write_text(part.read_text(encoding="utf-8").replace("\nimport ", "\nimport torch\nimport ", 1),
                            encoding="utf-8")
            self.assertEqual(self.imports(root), ["torch"])


if __name__ == "__main__":
    unittest.main()
