"""The rival that chooses by shared words. No test runs a program, uses a model or the network."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from devresolve.agent.answers import SAME, UNKNOWN
from devresolve.catalog.schema import PRIOR, TARGET
from devresolve.verifier.registry import Refused
from evals.agent_study.fixed_order import CHANGES, FAILS
from evals.word_match.__main__ import RESULTS, count, counted, run
from evals.word_match.matching import answer, candidates, score, words

KMEANS = "from sklearn.cluster import KMeans\n\nmodel = KMeans(n_clusters=15, random_state=seed).fit(X)"
CROWDED = "600 points in the plane around 15 centres that lie close together"


class Invented:
    """Stands for the comparer. It keeps what it was asked and refuses the first calls if told so."""

    def __init__(self, refuse: int = 0, agree: str = "no"):
        self.refuse, self.agree, self.asked = refuse, agree, []

    def timed(self, program, inputs, seeds, seconds):
        self.asked.append((program, inputs, seeds))
        if len(self.asked) <= self.refuse:
            raise Refused("invented")
        return {"agree": self.agree, PRIOR: {"values": {}}, TARGET: {"values": {}}}, 0.0


class WordMatchTests(unittest.TestCase):
    def test_the_words_and_their_score(self):
        self.assertEqual(words("KMeans, 1.5 or 600 rows of load_iris. 600!"), {"kmeans", "1.5", "or", "600", "rows", "of", "load_iris"})
        self.assertEqual(score("one two two 3", "Two 3 four"), 2 / 4)
        self.assertEqual((score("a b", "B A"), score("a", "b"), score("", "")), (1, 0, 0))

    def test_the_text_of_a_candidate(self):
        found = candidates([{"name": "one", "what": "does it", "inputs": {"data": {"x": "line x", "y": "line y"}}, "rows": "never"},
                            {"name": "two", "what": "does more", "inputs": "none, give {}", "rows": "own rows"}])
        self.assertEqual(found, [("one", {"data": "x"}, "line x"), ("one", {"data": "y"}, "line y"),
                                 ("two", {}, "does more own rows")])

    def test_the_best_candidate_runs_with_the_arguments_of_the_code(self):
        comparer = Invented()
        found = answer(KMEANS, CROWDED, comparer)
        self.assertEqual((found["verdict"], found["program"], found["data"], found["score"]), (CHANGES, "kmeans", "crowded", 1))
        self.assertEqual(comparer.asked, [("kmeans", {"estimator": "KMeans", "data": "crowded"}, 60)])

    def test_a_refused_candidate_is_skipped(self):
        first, second = Invented(), Invented(refuse=1, agree="yes")
        answer(KMEANS, CROWDED, first)
        found = answer(KMEANS, CROWDED, second)
        self.assertEqual((found["verdict"], len(second.asked)), (SAME, 2))
        self.assertEqual(second.asked[0], first.asked[0])
        self.assertNotEqual(second.asked[1], second.asked[0])
        self.assertGreaterEqual(found["refused"], 1)
        # The parser refuses by itself: no other data set of this program has 15 groups.
        nothing = Invented(refuse=99)
        self.assertEqual(answer(KMEANS, CROWDED, nothing)["verdict"], UNKNOWN)
        self.assertLess(len(nothing.asked), answer(KMEANS, CROWDED, nothing)["candidates"])

    def test_no_candidate_cannot_tell(self):
        comparer = Invented()
        found = answer("from sklearn.manifold import TSNE\n\nTSNE().fit(X)", "300 rows", comparer)
        self.assertEqual((found["verdict"], found["program"], found["candidates"], comparer.asked), (UNKNOWN, None, 0, []))

    def test_the_count(self):
        rows = [{"question": name, "verdict": verdict} for name, verdict in (("a", SAME), ("b", FAILS), ("c", UNKNOWN))]
        self.assertEqual(counted(rows, {"a": CHANGES, "b": FAILS, "c": UNKNOWN}), {
            "right": [2, 3], "dangerous": [1, 2], "misses": {"a": {"answer": SAME, "in_our_list": CHANGES}}})
        with self.assertRaises(ValueError):
            counted(rows[:2], {"a": CHANGES, "b": FAILS, "c": UNKNOWN})

    def test_the_page_has_the_counts_of_the_saved_answers(self):
        page, found = RESULTS.with_name("README.md").read_text(encoding="utf-8"), count()
        for name, item in found.items():
            self.assertIn(f"The 24 questions of the {name} study | {{}}/{{}} | {{}}/{{}} |".format(
                *item["right"], *item["dangerous"]), page)
        self.assertEqual({name: item["misses"] for name, item in found.items()},
                         {"second": {}, "first": {"q07": {"answer": FAILS, "in_our_list": SAME}}})

    def test_saved_answers_are_not_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.json"
            path.write_text("{}", encoding="ascii")
            with self.assertRaises(FileExistsError):
                run(path)
            self.assertEqual(path.read_text(encoding="ascii"), "{}")


if __name__ == "__main__":
    unittest.main()
