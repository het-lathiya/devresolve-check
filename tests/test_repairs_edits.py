"""Edits around the compared calls: order, nesting, imports, other calls and notebook commands."""

import json
import unittest

from devresolve.repair_report import PAIR_FORMATS, PAIR_NOTES
from tests.test_repairs import KMEANS, MSE, RMSE, SECRET, PairCase

OLD, NEW = "x = mean_squared_error(y, p, squared=False)", "x = root_mean_squared_error(y, p)"


def block(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def notebook(*cells: str) -> dict[str, str]:
    return {"book.ipynb": json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": cell}
        for cell in cells]})}


class EditCase(PairCase):
    def seen(self, old: str | dict, new: str | dict):
        """The answers, with the check that a difference is never reported as nothing open."""
        result = self.compare(old, new)
        self.assertGreater(result.coverage.other_edits, 0, "The edit was not counted.")
        self.assertNotEqual(result.exit_code, 0)
        return [pair.reason or pair.status for pair in result.pairs]

    def metric(self, old: str, new: str):
        return self.seen(MSE + RMSE + old, MSE + RMSE + new)

    def groups(self, old: str, new: str):
        return self.seen(KMEANS + old, KMEANS + new)


class OrderTests(EditCase):
    def test_a_line_moved_across_the_call(self):
        self.assertNotEqual(self.metric(block("y = y / 2", OLD), block(NEW, "y = y / 2")), ["preserved"])
        self.assertNotEqual(self.metric(block(OLD, "y = y / 2"), block("y = y / 2", NEW)), ["preserved"])
        self.assertNotEqual(self.metric(block(OLD, "x = x / 2", "use(x)"), block("x = x / 2", NEW, "use(x)")),
                            ["preserved"])

    def test_a_definition_moved_before_its_source(self):
        call = "m = KMeans(t{})"
        self.assertNotEqual(self.groups(block("s = f()", "t = s", call.format("")),
                                        block("t = s", "s = f()", call.format(", n_init=10"))), ["preserved"])

    def test_two_calls_with_one_result_swapped(self):
        found = self.groups(block("a = KMeans(3)", "a = KMeans(4)"),
                            block("a = KMeans(4, n_init=10)", "a = KMeans(3, n_init=10)"))
        self.assertNotIn("preserved", found)

    def test_nested_calls_swapped(self):
        header = KMEANS + "from sklearn.pipeline import make_pipeline\n"
        for old, new in (("make_pipeline(KMeans(3), KMeans(4))",
                          "make_pipeline(KMeans(4, n_init=10), KMeans(3, n_init=10))"),
                         ("make_pipeline(a=KMeans(3), b=KMeans(4))",
                          "make_pipeline(b=KMeans(3, n_init=10), a=KMeans(4, n_init=10))")):
            with self.subTest(old=old):
                self.assertNotEqual(self.compare(header + old + "\n", header + new + "\n").exit_code, 0)

    def test_independent_calls_swapped_keep_their_answers(self):
        found = self.groups(block("a = KMeans(3)", "b = KMeans(4)"),
                            block("b = KMeans(4, n_init=10)", "a = KMeans(3, n_init=10)"))
        self.assertEqual(found, ["preserved", "preserved"])

    def test_notebook_cells_reordered(self):
        imports = MSE + RMSE
        found = self.seen(notebook(imports, "y = y / 2", OLD), notebook(imports, NEW, "y = y / 2"))
        self.assertNotEqual(found, ["preserved"])
        found = self.seen(notebook(KMEANS, "a = KMeans(3)", "a = KMeans(4)"),
                          notebook(KMEANS, "a = KMeans(4, n_init=10)", "a = KMeans(3, n_init=10)"))
        self.assertNotIn("preserved", found)


class NestingTests(EditCase):
    def test_a_line_left_its_block(self):
        for old, new in ((block("if a:", "    b()", "    y = 1", OLD), block("if a:", "    b()", "y = 1", NEW)),
                         (block("if a:", "    y = 1", "    b()", OLD),
                          block("if a:", "    b()", "else:", "    y = 1", NEW)),
                         (block("for i in q:", "    y = f(y)", "    b()", OLD),
                          block("for i in q:", "    b()", "y = f(y)", NEW)),
                         (block("try:", "    y = 1", "except E:", "    b()", "finally:", "    c()", OLD),
                          block("try:", "    b()", "except E:", "    y = 1", "finally:", "    c()", NEW))):
            with self.subTest(old=old):
                self.assertNotEqual(self.metric(old, new), ["preserved"])

    def test_the_call_left_its_block(self):
        for head in ("for i in q:", "if a:", "while a:", "with a:"):
            for before, after in (("    ", ""), ("", "    ")):
                with self.subTest(head=head, after=after):
                    self.assertNotEqual(self.metric(block(head, "    b()", before + OLD),
                                                    block(head, "    b()", after + NEW)), ["preserved"])
        self.assertNotEqual(self.metric(block("if a:", "    " + OLD, "else:", "    b()"),
                                        block("if a:", "    b()", "else:", "    " + NEW)), ["preserved"])
        self.assertNotEqual(self.metric(block("try:", "    b()", "    " + OLD, "finally:", "    c()"),
                                        block("try:", "    b()", "finally:", "    c()", "    " + NEW)), ["preserved"])

    def test_the_call_behind_a_jump(self):
        for jump in ("return", "raise E", "return None"):
            for old, new in (((f"    {OLD}", f"    {jump}"), (f"    {jump}", f"    {NEW}")),
                             ((f"    {OLD}",), (f"    {jump}", f"    {NEW}")),
                             ((f"    {jump}", f"    {OLD}"), (f"    {NEW}", f"    {jump}"))):
                with self.subTest(jump=jump, new=new):
                    self.assertNotEqual(self.metric(block("def f(y, p):", *old), block("def f(y, p):", *new)),
                                        ["preserved"])
        self.assertNotEqual(self.metric(block("for i in q:", "    " + OLD, "    break"),
                                        block("for i in q:", "    break", "    " + NEW)), ["preserved"])

    def test_a_changed_enclosing_head(self):
        self.assertNotEqual(self.metric(block("if a:", "    " + OLD), block("if b:", "    " + NEW)), ["preserved"])

    def test_nesting_in_a_file_without_scikit_learn(self):
        old = {"m.py": MSE + RMSE + OLD + "\n", "h.py": block("for i in q:", "    a()", "    b()")}
        new = {"m.py": MSE + RMSE + NEW + "\n", "h.py": block("for i in q:", "    a()", "b()")}
        self.assertEqual(self.seen(old, new), ["preserved"])


class MissedEditTests(EditCase):
    def test_another_scikit_learn_call_added_or_removed(self):
        header = "from sklearn.preprocessing import normalize, scale\nimport sklearn\n" + MSE + RMSE
        for old, new, expected in (
                (("y = scale(y)", OLD), (NEW,), "changed_definition"),
                (("normalize(y, copy=False)", OLD), (NEW,), "changed_definition"),
                ((OLD,), ("y = scale(y)", NEW), "changed_definition"),
                (("y = scale(y)", OLD), ("y = scale(y, axis=1)", NEW), "changed_definition"),
                ((OLD, "scale(x, copy=False)"), (NEW,), "result_edited"),
                ((OLD,), ("sklearn.set_config(assume_finite=True)", NEW), "changed_configuration")):
            with self.subTest(old=old, new=new):
                result = self.compare(header + block(*old), header + block(*new))
                self.assertIn(expected, [pair.reason or pair.status for pair in result.pairs])
                self.assertEqual(result.exit_code, 3)

    def test_an_edited_configuration_reaches_every_call(self):
        alias = "from sklearn import set_config as adjust, config_context\n"
        old, new = alias + MSE + RMSE + OLD + "\n", alias + MSE + RMSE + NEW + "\n"
        for before, after in (("", "adjust(assume_finite=True)\n"), ("adjust(assume_finite=True)\n", ""),
                              ("adjust(assume_finite=True)\n", "adjust(assume_finite=False)\n"),
                              ("", "with config_context(assume_finite=True):\n    b()\n")):
            for sides in (({"m.py": old + before}, {"m.py": new + after}),
                          ({"m.py": old, "h.py": alias + before}, {"m.py": new, "h.py": alias + after})):
                with self.subTest(before=before, after=after, files=len(sides[0])):
                    result = self.compare(*sides)
                    self.assertIn("changed_configuration", [pair.reason for pair in result.pairs])
                    self.assertNotIn("preserved", [pair.status for pair in result.pairs])
                    self.assertEqual(result.exit_code, 3)
        # The same configuration in both copies is no edit.
        same = "adjust(assume_finite=True)\n"
        self.assertEqual([pair.status for pair in self.compare(old + same, new + same).pairs], ["preserved"])

    def test_a_file_on_one_side(self):
        for content in ("", "import os\n", MSE, '"""Text."""\n', "x = 1\n"):
            for extra in (0, 1):
                with self.subTest(content=content, extra=extra):
                    sides = [{"m.py": MSE + RMSE + OLD + "\n"}, {"m.py": MSE + RMSE + NEW + "\n"}]
                    sides[extra]["pkg/other.py"] = content
                    self.assertEqual(self.seen(*sides), ["preserved"])

    def test_handlers_and_cases(self):
        tried, matched = block("try:", "    b()", "{}", "    c()"), block("match k:", "    {}", "        c()")
        for code, old, new in ((tried, "except ValueError:", "except KeyError:"),
                               (tried, "except ValueError:", "except ValueError as e:"),
                               (tried, "except ValueError:", "except:"), (matched, "case 1:", "case 2:"),
                               (matched, "case 1 if a:", "case 1 if b:"), (matched, "case 1:", "case 1 if a:")):
            with self.subTest(new=new):
                self.metric(code.format(old) + OLD + "\n", code.format(new) + NEW + "\n")
        inside = block("try:", "    b()", "except {}:", "    {}")
        self.assertNotEqual(self.metric(inside.format("ValueError", OLD), inside.format("KeyError", NEW)),
                            ["preserved"])

    def test_changed_imports(self):
        scale = "from sklearn.preprocessing import "
        for old, new in (("from numpy import sum\n", "from math import fsum as sum\n"),
                         ("import numpy as np\n", "import math as np\n"), ("from numpy import sum\n", ""),
                         (scale + "scale\n", scale + "normalize as scale\n"),
                         ("", "from __future__ import annotations\n")):
            with self.subTest(old=old, new=new):
                self.assertEqual(self.seen(old + MSE + RMSE + OLD + "\n", new + MSE + RMSE + NEW + "\n"),
                                 ["preserved"])
        self.assertEqual(self.metric(block("from numpy import sum", OLD.replace("p,", "sum(p),")),
                                     block("from math import fsum as sum", NEW.replace("p)", "sum(p))"))),
                         ["changed_definition"])

    def test_the_import_of_a_proved_rename_is_no_other_edit(self):
        for old, new in ((MSE, RMSE), (MSE, MSE + RMSE),
                         ("from sklearn.metrics import mean_squared_error, r2_score\n",
                          "from sklearn.metrics import r2_score, root_mean_squared_error\n")):
            with self.subTest(new=new):
                result = self.compare(old + OLD + "\n", new + NEW + "\n")
                self.assertEqual(([pair.status for pair in result.pairs], result.coverage.other_edits,
                                  result.exit_code), (["preserved"], 0, 0))
        # The new import takes a name that other code already uses.
        self.seen(MSE + block("from q import load", "z = load()", OLD),
                  "from q import load\nfrom sklearn.metrics import root_mean_squared_error as load\n"
                  + block("z = load()", NEW.replace("root_mean_squared_error", "load")))

    def test_changed_notebook_commands(self):
        for old, new in (("!pip install a", f"!pip install {SECRET}"), ("%run a.py", "%run b.py"),
                         ("%%bash\nls", "%%bash\nrm x"), ("z = !ls", "z = !pwd"), ("%run a.py", "z = 1"),
                         ("!a \\\n  b", "!a \\\n  c"), ("if a:\n    !ls", "if a:\n    !pwd"),
                         ("%%time\nz = 1", "%%capture\nz = 1")):
            with self.subTest(old=old, new=new):
                result = self.compare(notebook(MSE + RMSE, old, OLD), notebook(MSE + RMSE, new, NEW))
                self.assertGreater(result.coverage.other_edits, 0)
                self.assertEqual(result.exit_code, 3)
                for render in PAIR_FORMATS.values():
                    self.assertNotIn(SECRET, render(result))
                    self.assertNotIn("pip install", render(result))
        same = "!pip install a"
        result = self.compare(notebook(MSE + RMSE, same, OLD), notebook(MSE + RMSE, same, NEW))
        self.assertEqual((result.coverage.other_edits, result.exit_code), (0, 0))
        self.assertNotEqual(self.seen(notebook(MSE + RMSE, "%run -i y", OLD),
                                      notebook(MSE + RMSE, "%run -i y --fast", NEW)), ["preserved"])


class OwnerTests(EditCase):
    def test_a_method_can_change_what_the_call_reads(self):
        code = KMEANS + block("class A:", "    def f(self):", "        {}", "        self.m = KMeans(self.k{})")
        for old, new, expected in (("self.setk(3)", "self.setk(5)", "changed_definition"),
                                   ("setk(self, 3)", "setk(self, 5)", "changed_definition"),
                                   ("self.k = 3", "self.k = 5", "changed_definition"),
                                   ("self.setk(3)", "pass", "changed_definition"),
                                   ("self.other = 3", "self.other = 5", "preserved")):
            with self.subTest(old=old, new=new):
                self.assertEqual(self.seen(code.format(old, ""), code.format(new, ", n_init=10")), [expected])
        after = KMEANS + block("class A:", "    def f(self):", "        self.m = KMeans(3{})", "        {}")
        self.assertEqual(self.seen(after.format("", "self.reset(1)"), after.format(", n_init=10", "self.reset(2)")),
                         ["result_edited"])

    def test_the_limits_are_stated(self):
        text = " ".join(PAIR_NOTES)
        for word in ("alias", "factor", "decorator", "caller", "another file", "patched", "exec"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
