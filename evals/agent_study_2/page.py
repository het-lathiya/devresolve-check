"""The tables of the study as one Markdown page, from results.json and the sorted wrong answers of agent 2."""

from __future__ import annotations

from collections import Counter
from typing import Any

from devresolve.agent.answers import SAME, VERDICTS
from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from evals.agent_study.page import CAUSES, request_table, with_interval
from evals.hosted_study.page import share, table

from .questions import load_answers
from .rules import HERE, RESULTS, USEFUL, StudyError
from .scoring import FIXED, ONE, TWO, judged

# Filled in after the score: one of the causes of the first study for every wrong answer of agent 2.
CAUSES_FILE = HERE / "causes_results.json"
PAGE = HERE / "results.md"
NAMES = {ONE: "Agent 1", TWO: "Agent 2", FIXED: "Fixed order, no model"}
LIMITS = ("One small model and 24 questions of our own, at most 4 from one family. The right answers come from runs of the "
          "same programs that the systems can call. In every question with a run the "
          "arguments are plain values, besides random_state=seed, so the parser of agent 2 is tested only on easy code. The "
          "data of each such question are those of a program, which a user's data never are. The families overlap with the "
          "first study. Nobody outside this project has scored "
          "the answers.")


def yes(value: bool) -> str:
    return "yes" if value else "no"


def wrong_answers(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in result["rows"][TWO] if row["verdict"] != result["right_answers"][row["question"]]]


def corrected(result: dict[str, Any], repairs: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    """Right answers and dangerous errors when the named answers of our own list are repaired. The score stays."""
    right = result["right_answers"] | {name: item["right_answer"] for name, item in repairs.items()}
    hidden = [name for name, answer in right.items() if answer in VERDICTS[:2]]
    found = {}
    for system in NAMES:
        given = {row["question"]: row["verdict"] for row in result["rows"][system]}
        found[system] = {"right": [sum(given[name] == answer for name, answer in right.items()), len(right)],
                         "dangerous": [sum(given[name] == SAME for name in hidden), len(hidden)]}
    return found


def verdicts_of(rules: dict[str, Any]) -> list[str]:
    return [f"**Agent 2 is {'' if rules['useful'] else 'not '}useful by this rule.** The first choice for these questions is "
            f"{'agent 2' if rules['first_choice'] == TWO else 'the fixed order without a model'}.", "",
            f"**Agent 2 is {'' if rules['better_than_before'] else 'not '}better than before by this rule.**", ""]


def rule_part(result: dict[str, Any]) -> list[str]:
    rules, systems = result["rules"], result["systems"]
    text = rules["text"]
    right, dangerous = ({system: share(systems[system][name]["count"]) for system in NAMES}
                        for name in ("right", "dangerous"))
    return [
        "## The two rules", "", text["useful"], "", text["better"], "",
        *table(("Condition", "Needed", "Found"), (
            ("Useful: right answers of agent 2", f"at least {USEFUL['right_at_least']} of 24", right[TWO]),
            ("Useful: dangerous errors of agent 2", f"at most {USEFUL['dangerous_at_most']}", dangerous[TWO]),
            ("Useful: right answers of the fixed order", "not more than agent 2", right[FIXED]),
            ("Better: right answers of agent 1", "fewer than agent 2", right[ONE]),
            ("Better: dangerous errors of agent 1", "not fewer than agent 2", dangerous[ONE]))),
        *verdicts_of(rules)]


def fault_part(result: dict[str, Any], repairs: dict[str, Any]) -> list[str]:
    found = corrected(result, repairs)
    lines = ["## A wrong answer in our own list", "",
             "The rules were fixed before the first counted request, so the questions, the answers and every number above "
             "stay as they were scored. This part was written after the score.", ""]
    for name, item in repairs.items():
        lines += [f"**{name}: our list says \"{result['right_answers'][name]}\". Right is \"{item['right_answer']}\"** "
                  f"(run `{item['run_id']}`). {item['note']}", ""]
    lines += table(("", *NAMES.values()), (
        (f"{title}, {when}", *(share(values[system][field]) for system in NAMES))
        for field, title in (("right", "Right answers"), ("dangerous", "Dangerous errors"))
        for when, values in (("as scored", corrected(result, {})), ("with the list repaired", found))))
    rules = judged(*({system: found[system][name][0] for system in NAMES} for name in ("right", "dangerous")))
    return [*lines, f"With the list repaired: useful {yes(rules['useful'])}, better than before "
                    f"{yes(rules['better_than_before'])}.", ""]


def cause_part(result: dict[str, Any], causes: dict[str, Any] | None) -> list[str]:
    wrong = wrong_answers(result)
    lines = ["## Wrong answers of agent 2", ""]
    given, ours = ((causes or {}).get(name, {}) for name in ("cases", "wrong_in_our_list"))
    if causes and (set(given) != {row["question"] for row in wrong} - set(ours) or not set(given.values()) <= set(CAUSES)
                   or not set(ours) <= set(result["right_answers"])):
        raise StudyError("Every wrong answer of agent 2 needs one cause of the fixed list, and no other question has one.")
    if not wrong:
        return [*lines, "There is none.", ""]
    lines += table(("Question", "Right answer", "Answer of agent 2", "Programs", "Cause"), (
        (row["question"], result["right_answers"][row["question"]], row["verdict"] or f"not usable ({row['unusable']})",
         ", ".join(row["programs"]), "our list is wrong" if row["question"] in ours else given.get(
             row["question"], "not sorted yet")) for row in wrong))
    if causes:
        counted = Counter(given.values())
        lines += [*table(("Cause", "Wrong answers"), ((name, counted[name]) for name in CAUSES)), causes["note"], ""]
    return lines


def argument_part(result: dict[str, Any]) -> list[str]:
    found = {system: result["systems"][system]["arguments"] for system in (ONE, TWO)}

    def each(field: str, part: str) -> list[str]:
        return [with_interval(found[system][field][part]) for system in found]
    return [
        "## Arguments that do not stand in the code", "",
        *table(("", NAMES[ONE], NAMES[TWO]), (
            ("Asked for: calls with such an argument, of all calls", *each("asked", "calls")),
            ("Asked for: questions with at least one", *each("asked", "questions")),
            ("**Reached a program**: comparisons with such an argument, of all comparisons", *each("reached", "calls")),
            ("**Reached a program**: questions with at least one", *each("reached", "questions")),
            ("Calls in which the model gave any argument of the call", *each("any_argument", "calls")))),
        "Agent 1 has to give the arguments, and agent 2 must not give any. A call counts also when it was refused.", "",
        *(f"- {NAMES[system]}: " + (", ".join(f"`{name}`" for name in found[system]["names"]) or "none")
          for system in found), ""]


def pair_part(result: dict[str, Any]) -> list[str]:
    def listed(names: list[str]) -> str:
        return f"{len(names)}: {', '.join(names)}" if names else "0"
    return ["## Questions that only one of two systems got right", "",
            *table(("First", "Second", "Both", "Only the first", "Only the second", "Neither"), (
                (*(NAMES[system] for system in item["systems"]), item["both"], listed(item["only_first"]),
                 listed(item["only_second"]), item["neither"]) for item in result["pairs"]))]


def render(result: dict[str, Any], causes: dict[str, Any] | None = None) -> str:
    systems, requests, answers = result["systems"], result["requests"], load_answers()

    def each(field: str) -> list[str]:
        return [with_interval(systems[name].get(field)) for name in NAMES]

    def one(field: str) -> list[Any]:
        return [systems[name]["for_one_question"][field] for name in NAMES]
    given = {system: {row["question"]: row["verdict"] or "not usable" for row in rows}
             for system, rows in result["rows"].items()}
    lines = [
        "# Results of the second agent study", "",
        "Written by `python -m evals.agent_study_2 page`. Do not edit this file by hand.", "", f"**{LIMITS}**", "",
        "**Do not compare these scores with those of the [first study](../agent_study/results.md).** The questions differ. "
        "Agent 1 is here to have a fair comparison on the same questions.", "",
        f"- Model: `{result['model']['model_id']}`, named in the answers as "
        + ", ".join(f"`{name}`" for name in result["model"]["names_in_answers"]),
        f"- Rules frozen at {result['frozen_at']}, first counted request at {result['first_request_at']}",
        f"- Requests: {requests['sent']} of {requests['limit']}", "",
        "## Three systems on the same 24 questions", "",
        *table(("", *NAMES.values()), (
            ("Right answers", *each("right")),
            ("**Dangerous error**: a change or an error is called the same", *each("dangerous")),
            ("Says cannot tell, although an answer exists", *each("gave_up")),
            ("Gives an answer, although nobody can know it", *each("guessed")),
            ("No usable answer", *each("unusable")),
            ("Answers that the check supports", *each("supported")),
            ("Supported and right", *each("supported_and_right")),
            ("Exact quotes, of all quotes", *each("exact_quotes")),
            ("Requests, all questions", *(systems[name]["requests"] for name in NAMES)),
            ("Requests for one question", *one("requests")), ("Tokens for one question", *one("tokens")),
            ("Seconds for one question", *one("seconds")))),
        "Behind a count stands its 95% interval. An empty field means that the system has no such thing. The check of agent "
        "2 has one rule more than the check of agent 1, so their supported answers do not mean the same.", "",
        *rule_part(result), *argument_part(result), "## Right answers by kind", "",
        *table(("Right answer", *NAMES.values()), (
            (part.replace("-", " "), *(share(systems[name]["right_by_answer"][part]) for name in NAMES))
            for part in systems[TWO]["right_by_answer"])),
        "## Every question", "",
        *table(("Question", "Family", "Right answer", *NAMES.values()), (
            (name, answers[name].family, right, *(given[system][name] for system in NAMES))
            for name, right in result["right_answers"].items())),
        *pair_part(result), *cause_part(result, causes)]
    if repairs := (causes or {}).get("wrong_in_our_list"):
        lines += fault_part(result, repairs)
    lines += ["## Requests", "", *request_table(requests)]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_page() -> None:
    causes = read_json(CAUSES_FILE) if CAUSES_FILE.is_file() else None
    replace_file(PAGE, render(read_json(RESULTS), causes).encode("utf-8"))
