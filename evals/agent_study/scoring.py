"""Count the saved answers of the four systems once, and the second question beside the answers of the earlier study."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from functools import cache
import json
from pathlib import Path
from typing import Any

from devresolve.agent.answers import SAME, UNKNOWN, Answer, check, plain, read_answer
from devresolve.agent.requests import Requests
from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import LOCAL_PATH, digest, refuse_local_paths
from devresolve.contracts import ROOT, RunRecord, new_record
from devresolve.extraction.prompts import load_prompt
from devresolve.registry.measure import benchmark_case, benchmark_metrics, share
from devresolve.registry.site import wilson
from devresolve.registry.source import source_settings
from evals.hosted_study.client import MODEL
from evals.hosted_study.rules import case_files, case_key
from evals.hosted_study.scoring import count, last_answer, no_network, numbers, rows_of, scored, usage
from evals.hosted_study.tasks import verdict as judgement

from .fixed_order import CHANGES, FAILS, names_of
from .questions import RightAnswer, load_answers, load_questions
from .rules import AGENT_PROMPT, AGENT_PROMPTS, ALONE, DOCUMENTS, EXAMPLE_QUESTION, EXAMPLE_WITH_PROGRAM, FLOOR, \
    FLOOR_TEXT, FOLDER, HERE, JUDGE, LIMITS, RESULTS, TOTAL, StudyError, documentation, frozen, passages, prompt
from .tasks import saved_agent, saved_rival

EXAMPLE, WITH_PROGRAM, FAILURE = (HERE / f"{name}.json" for name in ("example", "example_with_program", "failure"))
QUESTION_DATA = "agent-questions"
ALONE_SYSTEM, DOCUMENTS_SYSTEM, AGENT, RIVAL = (
    "agent-model-alone", "agent-model-documents", "agent-graph", "agent-fixed-order")
WITH_DOCUMENTS = "judge-with-documents"
# The systems whose published numbers this module counts again.
SYSTEMS = (ALONE_SYSTEM, DOCUMENTS_SYSTEM, AGENT, RIVAL, WITH_DOCUMENTS)
EARLIER, BEST = "hosted-model", "catalog-comparison"
SHARES = ("right", "dangerous", "gave-up", "guessed", "supported", "fitting-program", "same-run", "unusable")
MEANS = ("requests", "tokens", "seconds")
SCOPE = ("src/devresolve/agent", "src/devresolve/verifier", "src/devresolve/registry/measure.py",
         "evals/retrieval_study/corpus.py", "evals/retrieval_study/rank.py", "evals/benchmark/schema.py",
         "evals/benchmark/scoring.py", "evals/hosted_study",
         *(f"evals/agent_study/{name}" for name in (
             "fixed_order.py", "questions.json", "answers.json", "questions.py", "rules.py", "scoring.py",
             "tasks.py", "prompts")))
Row = dict[str, Any]


def counted(pair: Sequence[int]) -> dict[str, Any]:
    """A count with its total, and the 95% interval beside it."""
    return {"count": list(pair), "interval": list(wilson(*pair)) if pair[1] else None}


def data_hash() -> str:
    return digest({"questions": [item.model_dump(mode="json") for item in load_questions()],
                   "answers": {name: item.model_dump(mode="json") for name, item in load_answers().items()}})


def values(row: Row, truth: RightAnswer) -> dict[str, Any]:
    """1 or 0 for every measure that this question counts in. The answer is judged by the right answers again."""
    verdict = row["verdict"]
    known = truth.answer != UNKNOWN
    return {
        "right": int(verdict == truth.answer), "unusable": int(verdict is None),
        **({"dangerous": int(verdict == SAME)} if truth.answer in (CHANGES, FAILS) else {}),
        **({"gave-up": int(verdict == UNKNOWN)} if known else {"guessed": int(verdict not in (None, UNKNOWN))}),
        **({"supported": int(row["supported"])} if row["supported"] is not None else {}),
        **({"fitting-program": int(row["fitting"]), "same-run": int(row["same_run"])}
           if known and row["fitting"] is not None else {}),
        "requests": row["requests"], "tokens": row["tokens_in"] + row["tokens_out"], "seconds": row["seconds"],
        "answer": truth.answer.replace(" ", "-")}


def cases(rows: Sequence[Row], answers: dict[str, RightAnswer]) -> list[dict[str, Any]]:
    found = []
    for row in rows:
        truth = answers[row["question"]]
        given = values(row, truth)
        found.append({"case": row["question"], "family": truth.family, "correct": bool(given["right"]),
                      "outcome": (row["verdict"] or "unusable").replace(" ", "-"), "values": given})
    return found


def metrics(found: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    slices = ["all", *(f"answer:{name}" for name in sorted({item["values"]["answer"] for item in found})),
              *(f"family:{name}" for name in sorted({item["family"] for item in found}))]
    rows = [share(name, part, pair) for part in slices for name in SHARES if (pair := count(found, name, part))[1]]
    for name in MEANS:
        top, bottom = count(found, name, "all")
        rows.append({"name": name, "slice": "all", "kind": "mean", "numerator": round(top, 3), "denominator": bottom})
    return rows


def quotes_of(answer: Answer | None, texts: dict[str, str]) -> list[int]:
    """Quotes that stand word for word in a passage that was returned, and all quotes."""
    given = answer.quotes if answer else ()
    return [sum(bool(plain(item.text)) and plain(item.text) in plain(texts.get(item.passage, "")) for item in given),
            len(given)]


def used(truth: RightAnswer, comparisons: Iterable[dict[str, Any]]) -> tuple[bool, bool]:
    """Whether a program was chosen that can call the name, and whether it was the program and the inputs of the run."""
    found = list(comparisons)
    return (any(truth.called in names_of(item["program"]) for item in found),
            any((item["program"], item["inputs"]) == (truth.program, truth.inputs) for item in found))


def asked_once(client: Requests, start: str, texts: dict[str, dict[str, str]] | None) -> list[Row]:
    """The rows of a system with one request for each question. Without passages nothing can be supported."""
    rows = []
    for item in load_questions():
        key = f"{start}/{item.id}"
        answer, reason = read_answer(last_answer(client, key))
        cost = usage(rows_of(client, key))
        given = texts[item.id] if texts else {}
        rows.append({
            "question": item.id, "verdict": answer.verdict if answer else None, "unusable": reason,
            "supported": None if texts is None else bool(answer) and not check(answer, given, {}),
            "quotes": None if texts is None else quotes_of(answer, given), "fitting": None, "same_run": None,
            "programs": [], "searches": 0, "tool_calls": 0, "refused": 0, "requests": cost["requests"],
            "tokens_in": cost["tokens_in"], "tokens_out": cost["tokens_out"] + cost["tokens_thought"],
            "seconds": cost["seconds_total"]})
    return rows


def agent_rows(saved: dict[str, Row], answers: dict[str, RightAnswer]) -> list[Row]:
    rows = []
    for item in load_questions():
        if item.id not in saved:
            raise StudyError(f"The answer of the agent for {item.id} is missing. Go on with the requests first.")
        found = saved[item.id]
        answer = Answer.model_validate_json(json.dumps(found["answer"])) if found["answer"] else None
        fitting, same_run = used(answers[item.id], found["comparisons"].values())
        supported = bool(answer) and not check(answer, found["passages"], found["comparisons"])
        if supported != found["supported"]:
            raise StudyError(f"The saved check of {item.id} does not fit this checkout.")
        rows.append({
            "question": item.id, "verdict": answer.verdict if answer else None,
            "unusable": None if answer else found["status"], "supported": supported,
            "quotes": quotes_of(answer, found["passages"]), "fitting": fitting, "same_run": same_run,
            "programs": [one["program"] for one in found["comparisons"].values()], "searches": len(found["searches"]),
            "tool_calls": found["tool_calls"], "refused": found["refused"],
            "requests": found["requests"] + found["repeats"], "tokens_in": found["tokens_in"],
            "tokens_out": found["tokens_out"] + found["tokens_thought"], "seconds": round(found["seconds"], 2)})
    return rows


def rival_rows(saved: dict[str, Row], answers: dict[str, RightAnswer]) -> list[Row]:
    rows = []
    for item in load_questions():
        found = saved[item.id]
        ran = [found["comparison"]] if found["comparison"] else []
        fitting, same_run = used(answers[item.id], ran)
        rows.append({
            "question": item.id, "verdict": found["verdict"], "unusable": None, "supported": None, "quotes": None,
            "fitting": fitting, "same_run": same_run, "programs": [one["program"] for one in ran],
            "searches": len(found["searches"]), "tool_calls": len(found["searches"]) + len(ran), "refused": 0,
            "requests": 0, "tokens_in": 0, "tokens_out": 0, "seconds": found["seconds"],
            "literally": found["literally"]["verdict"]})
    return rows


def moment(row: dict[str, Any]) -> str:
    return datetime.fromtimestamp(row["time"], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record(system: str, data_name: str, data: str, found: list, counts: list, settings: tuple[str, str],
           sent: Sequence[dict[str, Any]], prompt_name: str | None = None, prompt_hash: str | None = None) -> RunRecord:
    frozen_at, freeze_digest = settings
    model = {}
    if system != RIVAL:
        cost = usage(sent)
        model = {"first_request_at": moment(sent[0]) if sent else None, "model_id": MODEL,
                 "model_revision": ",".join(sorted({row["model"] for row in sent if row.get("model")})),
                 "prompt_name": prompt_name, "prompt_hash": prompt_hash,
                 **{f"count_{name}": value for name, value in cost.items() if name != "failures"},
                 **{f"count_failed_{name}": value for name, value in cost["failures"].items()}}
    return new_record(
        command=("python", "-m", "evals.agent_study", "score"), data_hash=data, seed=None, system=system,
        system_type="deterministic" if system == RIVAL else "hosted_model", metrics=counts, cases=found,
        configuration={**source_settings(*SCOPE), "data_name": data_name, "freeze_digest": freeze_digest,
                       "frozen_at": frozen_at, "passages": documentation().digest, **model})


def floor(agent: Sequence[dict[str, Any]], rival: Sequence[dict[str, Any]]) -> dict[str, Any]:
    right, dangerous, other = count(agent, "right", "all"), count(agent, "dangerous", "all"), count(rival, "right", "all")
    met = right[0] >= FLOOR["right_at_least"] and dangerous[0] <= FLOOR["dangerous_at_most"] and right[0] >= other[0]
    # A tie can still be useful, but then the simpler system is the better choice.
    return {"text": FLOOR_TEXT, "right": list(right), "dangerous": list(dangerous), "fixed_order_right": list(other),
            "met": met, "first_choice": AGENT if met and right[0] > other[0] else RIVAL}


def totals(rows: Sequence[Row], found: Sequence[dict[str, Any]]) -> dict[str, Any]:
    quotes = [row["quotes"] for row in rows if row["quotes"] is not None]
    counts = {name.replace("-", "_"): counted(pair) for name in SHARES if (pair := count(found, name, "all"))[1]}
    parts = sorted({item["values"]["answer"] for item in found})
    return {**counts, "exact_quotes": counted([sum(pair[0] for pair in quotes), sum(pair[1] for pair in quotes)])
            if quotes else None,
            "right_by_answer": {part: list(count(found, "right", f"answer:{part}")) for part in parts},
            **{name: sum(row[name] for row in rows) for name in ("requests", "tokens_in", "tokens_out", "tool_calls",
                                                                 "refused")},
            "seconds": round(sum(row["seconds"] for row in rows), 1),
            "for_one_question": {name: round(count(found, name, "all")[0] / len(found), 2) for name in MEANS}}


def cleaned(text: str) -> str:
    return "(left out, it holds a local path)" if LOCAL_PATH.search(text) else text


def shown(name: str, found: Row, truth: RightAnswer) -> dict[str, Any]:
    """One question of the agent for a reader: steps and values, only the quoted parts of a passage, no saved parts."""
    question = next(item for item in load_questions() if item.id == name)
    answer = found["answer"]
    quotes = answer["quotes"] if answer else []
    result = {
        "saved": True, "question": {"id": name, "text": question.text},
        "searches": [{"query": cleaned(item["query"]), "version": item["version"], "passages": [
            {"id": one, "quoted": [quote["text"] for quote in quotes if quote["passage"] == one and plain(
                quote["text"]) in plain(found["passages"].get(one, ""))]} for one in item["passages"]]}
            for item in found["searches"]],
        "comparisons": list(found["comparisons"].values()),
        "answer": answer and {**answer, "explanation": cleaned(answer["explanation"]),
                              "quotes": [{**quote, "text": cleaned(quote["text"])} for quote in quotes]},
        "supported": found["supported"], "right_answer": truth.answer,
        "right": bool(answer) and answer["verdict"] == truth.answer, "requests": found["requests"] + found["repeats"],
        "tokens_in": found["tokens_in"], "tokens_out": found["tokens_out"] + found["tokens_thought"],
        "seconds": round(found["seconds"], 2)}
    refuse_local_paths(result)
    return result


def judge_part(client: Requests, settings: tuple[str, str]) -> tuple[dict[str, Any], list[RunRecord], dict[str, list]]:
    """The 71 cases with documents, beside the saved answers without them and beside our best check."""
    before = read_json(ROOT / "evals" / "hosted_study" / "results.json")["judge"]
    earlier = {(row["data_name"], row["case"]): row for row in before["outcomes"]}
    sets, together, runs, tracked, outcomes = {}, {}, [], {}, []
    for name, content in case_files().items():
        read = {case.id: judgement(last_answer(client, f"judge/{case_key(name, case)}")) for case in content.cases}
        items = scored(name, {case: answer for case, (answer, _) in read.items()})
        run = record(WITH_DOCUMENTS, name, content.digest, [benchmark_case(item) for item in items],
                     benchmark_metrics(items), settings, rows_of(client, f"judge/{name}/"), JUDGE, prompt(JUDGE).hash)
        runs.append(run)
        tracked[run.run_id] = [{"case": case, "answer": answer, "unusable": None if answer else reason}
                               for case, (answer, reason) in read.items()]
        rows = {row["system"]: row for row in before["sets"][name]}
        rows[WITH_DOCUMENTS] = {"system": WITH_DOCUMENTS, "system_type": run.system_type, "run_id": run.run_id,
                                **numbers(run.metrics)}
        sets[name] = [rows[system] for system in (BEST, EARLIER, WITH_DOCUMENTS)]
        for row in sets[name]:
            total = together.setdefault(row["system"], {})
            for measure, pair in row.items():
                if isinstance(pair, list):
                    total[measure] = [a + b for a, b in zip(total.get(measure, [0, 0]), pair)]
        for item in items:
            old = earlier[name, item.case.id]
            outcomes.append({"case": item.case.id, "data_name": name, "family": item.case.family, "label": item.case.label,
                             "answer": read[item.case.id][0], "outcome": item.outcome, "without_documents": old["answer"],
                             "outcome_without_documents": old["outcome"], "best_check": old["best_check"]})
    right = ("correct", "correct_abstention")
    pairs = Counter((row["outcome"] in right, row["outcome_without_documents"] in right) for row in outcomes)
    return {"sets": sets, "together": {system: {name: counted(pair) for name, pair in row.items()}
                                       for system, row in together.items()},
            "paired": {"right_in_both": pairs[True, True], "right_only_with_documents": pairs[True, False],
                       "right_only_without_documents": pairs[False, True], "right_in_neither": pairs[False, False]},
            "outcomes": outcomes}, runs, tracked


def score(records: Path | None, folder: Path = FOLDER, results: Path = RESULTS, example: Path = EXAMPLE,
          with_program: Path = WITH_PROGRAM, failure: Path = FAILURE) -> dict[str, Any]:
    """The one score. A part whose answers are missing stops it, and a second score is refused."""
    settings = frozen_at, freeze_digest = frozen()
    if results.exists():
        raise StudyError("The study was scored already. The first score is not replaced.")
    client = Requests(no_network, folder, limits=LIMITS, total=TOTAL)
    answers, saved, other = load_answers(), saved_agent(freeze_digest, folder), saved_rival(freeze_digest, folder)
    if other is None:
        raise StudyError("The answers of the fixed order are missing. Run the command rival first.")
    texts = {item.id: {one["id"]: one["text"] for found in passages(documentation(), item.code).values() for one in found}
             for item in load_questions()}
    rows = {ALONE_SYSTEM: asked_once(client, "alone", None), DOCUMENTS_SYSTEM: asked_once(client, "documents", texts),
            AGENT: agent_rows(saved, answers), RIVAL: rival_rows(other, answers)}
    prompts = {ALONE_SYSTEM: ("alone/", ALONE, prompt(ALONE).hash),
               DOCUMENTS_SYSTEM: ("documents/", DOCUMENTS, prompt(DOCUMENTS).hash),
               AGENT: ("study-", AGENT_PROMPT, load_prompt(AGENT_PROMPT, AGENT_PROMPTS).hash),
               RIVAL: ("no-request/", None, None)}
    systems, found, runs, tracked = {}, {}, [], {}
    for system, items in rows.items():
        start, *named = prompts[system]
        found[system] = cases(items, answers)
        run = record(system, QUESTION_DATA, data_hash(), found[system], metrics(found[system]), settings,
                     rows_of(client, start), *named)
        runs.append(run)
        tracked[run.run_id] = items
        systems[system] = {"system_type": run.system_type, "run_id": run.run_id, **totals(items, found[system])}
    note = cases([{**row, "verdict": row["literally"]} for row in rows[RIVAL]], answers)
    judge, judge_runs, judge_rows = judge_part(client, settings)
    sent = [row for key in dict.fromkeys(item["key"] for item in client.requests) for row in client.tried(key)]
    first = min((row for row in sent if not row["key"].startswith("practice")), key=lambda row: row["number"])
    result = {
        "frozen_at": frozen_at, "freeze": freeze_digest, "first_request_at": moment(first),
        "model": {"model_id": MODEL, "names_in_answers": sorted({row["model"] for row in sent if row.get("model")})},
        "requests": {"limit": TOTAL, "sent": len(sent), "tasks": {
            task: {"limit": limit, **usage([row for row in sent if row["task"] == task])}
            for task, limit in LIMITS.items()}, "all": usage(sent)},
        "right_answers": {name: item.answer for name, item in answers.items()}, "systems": systems,
        "floor": floor(found[AGENT], found[RIVAL]),
        "fixed_order_without_arguments": {name: counted(count(note, name, "all")) for name in ("right", "dangerous")},
        "judge": judge,
        "runs": {run.run_id: {"system": run.system, "data_name": run.configuration["data_name"],
                              "cases": {**tracked, **judge_rows}[run.run_id]} for run in (*runs, *judge_runs)}}
    refuse_local_paths(result)
    wrong = next((row["question"] for row in rows[AGENT] if row["verdict"] != answers[row["question"]].answer), None)
    named = {example: EXAMPLE_QUESTION, with_program: EXAMPLE_WITH_PROGRAM, **({failure: wrong} if wrong else {})}
    pages = {path: shown(name, saved[name], answers[name]) for path, name in named.items()}
    if records:
        written = [run.model_dump(mode="json") for run in (*runs, *judge_runs)]
        replace_file(records, (json.dumps(written, indent=1) + "\n").encode("ascii"))
    # The results are written last, because they close the score.
    for path, content in (*pages.items(), (results, result)):
        replace_file(path, (json.dumps(content, indent=1) + "\n").encode("ascii"))
    return result


@cache
def saved_runs(path: Path) -> dict[str, dict[str, Any]]:
    return read_json(path)["runs"] if path.is_file() else {}


def recounted(run_id: str, asked: Iterable[tuple[str, str]]) -> tuple[str, dict[tuple[str, str], tuple[float, int]]] | None:
    """Count the published numbers of a run again from the tracked answers, for the run registry."""
    run = saved_runs(RESULTS).get(run_id)
    if run is None:
        return None
    name = run["data_name"]
    if name != QUESTION_DATA:
        items = scored(name, {row["case"]: row["answer"] for row in run["cases"]})
        return case_files()[name].digest, {(item["name"], item["slice"]): (item["numerator"], item["denominator"])
                                           for item in benchmark_metrics(items)}
    found = cases(run["cases"], load_answers())
    return data_hash(), {(metric, part): count(found, metric, part) for metric, part in asked}
