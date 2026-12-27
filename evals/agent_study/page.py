"""The tables of the study as one Markdown page, from results.json and the sorted wrong answers of the agent."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from devresolve.agent.answers import SAME, VERDICTS
from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from evals.hosted_study.page import HEAD, share, table

from .questions import load_answers
from .rules import HERE, RESULTS, StudyError
from .scoring import AGENT, ALONE_SYSTEM, BEST, DOCUMENTS_SYSTEM, EARLIER, RIVAL, WITH_DOCUMENTS

# Written by hand after the score: one of these causes for every wrong answer of the agent.
CAUSES_FILE = HERE / "causes_results.json"
CAUSES = ("search", "choice of the program", "inputs", "reading the result", "wording")
PAGE = HERE / "results.md"
NAMES = {ALONE_SYSTEM: "Gemini alone", DOCUMENTS_SYSTEM: "Gemini with documents", AGENT: "The agent",
         RIVAL: "Fixed order, no model"}
JUDGES = {BEST: "Our check, `catalog-comparison`", EARLIER: "Gemini without documents (earlier study)",
          WITH_DOCUMENTS: "Gemini with documents"}
JUDGED = ("false_acceptance", "coverage", "selective_accuracy", "false_alarm", "correct_abstention")
LIMITS = ("One small model, one prompt for each system and 24 questions of our own. The questions are about "
          "scikit-learn 1.3.2 and 1.8.0 only, and at most 3 come from one family. The programs of the agent are the ones "
          "that made the right answers. Nobody outside this project has scored the answers.")


def with_interval(item: dict[str, Any] | None) -> str:
    """The count first. The 95% interval stands beside it in percent."""
    if item is None:
        return ""
    if item["interval"] is None:
        return share(item["count"])
    low, high = (round(100 * end) for end in item["interval"])
    return f"{share(item['count'])} ({low} to {high}%)"


def rows_of(result: dict[str, Any], system: str) -> list[dict[str, Any]]:
    return result["runs"][result["systems"][system]["run_id"]]["cases"]


def wrong_answers(result: dict[str, Any]) -> list[dict[str, Any]]:
    right = result["right_answers"]
    return [row for row in rows_of(result, AGENT) if row["verdict"] != right[row["question"]]]


def corrected(result: dict[str, Any], repairs: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    """Right answers and dangerous errors when the named answers of our own list are repaired. The score stays as it is."""
    key = result["right_answers"] | {name: item["right_answer"] for name, item in repairs.items()}
    hidden = [name for name, right in key.items() if right in (VERDICTS[0], VERDICTS[1])]
    found = {}
    for system in NAMES:
        given = {row["question"]: row["verdict"] for row in rows_of(result, system)}
        found[system] = {"right": [sum(given[name] == right for name, right in key.items()), len(key)],
                         "dangerous": [sum(given[name] == SAME for name in hidden), len(hidden)]}
    return found


def fault_part(result: dict[str, Any], repairs: dict[str, Any]) -> list[str]:
    found = corrected(result, repairs)
    lines = ["## A wrong answer in our own list", "",
             "The rules were fixed before the first request, so the questions, the answers and every number above stay as "
             "they were scored. This part was written after the score.", ""]
    for name, item in repairs.items():
        lines += [f"**{name}: our list says \"{result['right_answers'][name]}\". Right is \"{item['right_answer']}\"** "
                  f"(run `{item['run_id']}`). {item['note']}", ""]
    lines += table(("With this answer repaired", *NAMES.values()), (
        (title, *(share(found[system][field]) for system in NAMES))
        for field, title in (("right", "Right answers"), ("dangerous", "Dangerous errors"))))
    agent, rival = found[AGENT], found[RIVAL]
    met = agent["right"][0] >= 18 and agent["dangerous"][0] <= 1 and agent["right"][0] >= rival["right"][0]
    return [*lines, f"The floor would {'be met' if met else 'still be missed'}.", ""]


def cause_part(result: dict[str, Any], causes: dict[str, Any] | None) -> list[str]:
    wrong = wrong_answers(result)
    lines = ["## Wrong answers of the agent", ""]
    if not wrong:
        return [*lines, "There is none.", ""]
    given = causes["cases"] if causes else {}
    ours = causes.get("wrong_in_our_list", {}) if causes else {}
    if causes and (set(given) != {row["question"] for row in wrong} - set(ours) or not set(given.values()) <= set(CAUSES)):
        raise StudyError("Every wrong answer of the agent needs one cause of the fixed list, and no other question has one.")
    lines += table(("Question", "Right answer", "Answer of the agent", "Programs", "Cause"), (
        (row["question"], result["right_answers"][row["question"]], row["verdict"] or f"not usable ({row['unusable']})",
         ", ".join(row["programs"]), "our list is wrong" if row["question"] in ours else given.get(
             row["question"], "not sorted yet")) for row in wrong))
    if causes:
        counted = Counter(given.values())
        lines += [*table(("Cause", "Wrong answers"), ((name, counted[name]) for name in CAUSES)), causes["note"], ""]
    return lines


def render(result: dict[str, Any], causes: dict[str, Any] | None = None) -> str:
    systems, floor, requests, judge = result["systems"], result["floor"], result["requests"], result["judge"]
    answers, literal = load_answers(), result["fixed_order_without_arguments"]

    def each(field: str) -> list[str]:
        return [with_interval(systems[name].get(field)) for name in NAMES]

    def one(field: str) -> list[Any]:
        return [systems[name]["for_one_question"][field] for name in NAMES]
    lines = [
        "# Results of the agent", "", "Written by `python -m evals.agent_study page`. Do not edit this file by hand.", "",
        f"**{LIMITS}**", "",
        f"- Model: `{result['model']['model_id']}`, named in the answers as "
        + ", ".join(f"`{name}`" for name in result["model"]["names_in_answers"]),
        f"- Rules frozen at {result['frozen_at']}, first counted request at {result['first_request_at']}",
        f"- Requests: {requests['sent']} of {requests['limit']}", "",
        "## Four systems on the same 24 questions", "",
        *table(("", *NAMES.values()), (
            ("Right answers", *each("right")),
            ("**Dangerous error**: a change or an error is called the same", *each("dangerous")),
            ("Says cannot tell, although an answer exists", *each("gave_up")),
            ("Gives an answer, although nobody can know it", *each("guessed")),
            ("No usable answer", *each("unusable")),
            ("Exact quotes, of all quotes", *each("exact_quotes")),
            ("Answers that the check supports", *each("supported")),
            ("Chose a program that can call the name", *each("fitting_program")),
            ("Ran the program and the inputs of the saved run", *each("same_run")),
            ("Requests for one question", *one("requests")), ("Tokens for one question", *one("tokens")),
            ("Seconds for one question", *one("seconds")))),
        "Behind a count stands its 95% interval. An empty field means that the system has no such thing.", "",
        "Our own check is not in the table. Its list was made from the runs that also give the right answers. So it "
        "knows the answers and is no fair rival.", "",
        "The fixed order also exists in a simpler form that does not read the arguments in the code. This form has "
        f"{with_interval(literal['right'])} right answers and {with_interval(literal['dangerous'])} dangerous errors.", "",
        "## The floor", "", floor["text"], "",
        *table(("Condition", "Needed", "Found"), (
            ("Right answers of the agent", "at least 18 of 24", share(floor["right"])),
            ("Dangerous errors of the agent", "at most 1", share(floor["dangerous"])),
            ("Right answers of the fixed order", "not more than the agent", share(floor["fixed_order_right"])))),
        f"**The floor is {'met' if floor['met'] else 'missed'}.** The first choice for these questions is "
        f"{'the agent' if floor['first_choice'] == AGENT else 'the fixed order without a model'}.", "",
        "## Right answers by kind", ""]
    parts = list(systems[AGENT]["right_by_answer"])
    lines += [*table(("Right answer", *NAMES.values()), (
        (part.replace("-", " "), *(share(systems[name]["right_by_answer"][part]) for name in NAMES)) for part in parts)),
              "## Every question", "", *table(("Question", "Family", "Right answer", *NAMES.values()), (
                  (name, answers[name].family, right, *(next(
                      row["verdict"] or "not usable" for row in rows_of(result, system) if row["question"] == name)
                      for system in NAMES)) for name, right in result["right_answers"].items()))]
    lines += cause_part(result, causes)
    if repairs := (causes or {}).get("wrong_in_our_list"):
        lines += fault_part(result, repairs)
    lines += ["## Do documents help to judge an edit?", "",
              "The 71 cases of the [earlier study](../hosted_study/results.md), with the same prompt and 5 passages for "
              "each version.", "",
              *table(("System", *HEAD), ((title, *(with_interval(judge["together"][name].get(field)) for field in JUDGED))
                                         for name, title in JUDGES.items()))]
    paired = judge["paired"]
    lines += [f"Both answers of Gemini were right in {paired['right_in_both']} cases. Only the one with documents was "
              f"right in {paired['right_only_with_documents']}, only the one without in "
              f"{paired['right_only_without_documents']}, and neither in {paired['right_in_neither']}.", ""]
    changed = [row for row in judge["outcomes"] if row["answer"] != row["without_documents"]]
    lines += [*table(("Case with another answer", "Label", "Without documents", "With documents", "Our check"), (
        (row["case"], row["label"].replace("_", " "), row["without_documents"] or "not usable",
         row["answer"] or "not usable", row["best_check"]) for row in changed)),
              "## Requests", "", *request_table(requests),
              "## Runs", "", *table(("System", "Data", "Run id"), (
                  (f"`{run['system']}`", run["data_name"], f"`{name}`") for name, run in result["runs"].items()))]
    return "\n".join(lines).rstrip("\n") + "\n"


def request_table(requests: dict[str, Any]) -> list[str]:
    head: Sequence[str] = ("Task", "Limit", "Requests", "Answered", "Failed", "Tokens in", "Tokens out",
                           "Tokens of thinking", "Median seconds")
    return table(head, ((name, limit, item["requests"], item["answered"], sum(item["failures"].values()),
                         item["tokens_in"], item["tokens_out"], item["tokens_thought"],
                         "" if item["seconds_median"] is None else item["seconds_median"])
                        for name, limit, item in (
                            *((name, item["limit"], item) for name, item in requests["tasks"].items()),
                            ("all", requests["limit"], requests["all"]))))


def write_page() -> None:
    causes = read_json(CAUSES_FILE) if CAUSES_FILE.is_file() else None
    replace_file(PAGE, render(read_json(RESULTS), causes).encode("utf-8"))
