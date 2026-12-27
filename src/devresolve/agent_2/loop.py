"""The steps of one question in version 2. The requests, the tools and the limits are those of version 1.

New here: the model sees only the programs that fit the call, the code fills the inputs, and the check can send an
answer back. The check never writes or replaces a verdict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from devresolve.agent import answers, loop, tools
from devresolve.agent.answers import SAME, UNKNOWN, VERDICTS, Answer
from devresolve.agent.comparing import Comparer
from devresolve.agent.documents import Documentation
from devresolve.agent.loop import MAX_REQUESTS, State
from devresolve.agent.requests import Requests
from devresolve.catalog.schema import PRIOR, TARGET
from devresolve.extraction.prompts import load_prompt

from .arguments import DATA, FromCode, describe, fitting
from .call import read_call

PROMPTS = Path(__file__).resolve().parent / "prompts"
PROMPT = "agent-v2"
CHANGES, FAILS = VERDICTS[:2]
FITTING = "The programs of run_comparison that can call the name in the code, as JSON:\n"
NO_PROGRAM = "No program can call the scikit-learn name in this code. So there is no run_comparison for this question."
NO_COMPARISON, CONTRADICTION = "no_comparison", "contradiction"
BACK = {
    NO_COMPARISON: "Your answer rests on no comparison, although a program can call the name in the code. Run the "
                   "program whose data is closest to the question, then answer. If you cannot run it any more, answer "
                   f"\"{UNKNOWN}\" unless a passage decides the question for this data.",
    CONTRADICTION: "Your verdict does not fit the comparisons of this run. An error only on 1.8.0 means "
                   f"\"{FAILS}\". Another difference, agree is no, means \"{CHANGES}\". agree is yes or by_chance means "
                   f"\"{SAME}\". Look at the comparison again and write the whole answer again."}
MISFIT = "The verdict does not fit the comparisons of this run."


def system_prompt(code: str) -> str:
    """The prompt and the programs for this call. The code itself stands only in the question."""
    found = describe(read_call(code))
    return load_prompt(PROMPT, PROMPTS).text.rstrip("\n") + "\n\n" + (FITTING + json.dumps(found) if found else NO_PROGRAM)


def declarations(code: str) -> list[dict[str, Any]]:
    """The search of version 1, and a comparison that takes only a fitting program and its data."""
    search = next(item for item in tools.DECLARATIONS if item["name"] == tools.SEARCH)
    programs = describe(read_call(code))
    if not programs:
        return [search]
    data = list(dict.fromkeys(value for item in programs if isinstance(item["inputs"], dict)
                              for value in item["inputs"][DATA]))
    chosen = {DATA: {"type": "string", "enum": data}} if data else {}
    return [search, {
        "name": tools.COMPARE,
        "description": "Run the call of the question with one reviewed program on scikit-learn 1.3.2 and 1.8.0. The "
                       "arguments and the seeds come from the code. Returns the values or the error of each version, and "
                       "whether they agree: yes, no, by_chance or not_decided.",
        "parametersJsonSchema": {
            "type": "object", "required": ["program", "inputs"], "additionalProperties": False,
            "properties": {"program": {"type": "string", "enum": [item["name"] for item in programs]},
                           "inputs": {"type": "object", "properties": chosen, "additionalProperties": False,
                                      "description": "The data, when the list of programs names data for the program. Else {}. No "
                                                     "argument of the call."}}}}]


class ForCode:
    """The requests of version 1 with the prompt and the tools for this code. Everything else in a body stays."""

    def __init__(self, model: Requests, code: str):
        self.model, self.system_type = model, model.system_type
        self.changed = {"systemInstruction": {"parts": [{"text": system_prompt(code)}]},
                        "tools": [{"functionDeclarations": declarations(code)}]}

    def ask(self, task: str, key: str, body: dict[str, Any]) -> dict[str, Any]:
        return self.model.ask(task, key, {**body, **self.changed})


def start(question: str, code: str, thread: str, task: str, system_type: str) -> State:
    if not isinstance(code, str) or not code.strip() or code not in question:
        raise ValueError("The code has to stand in the question.")
    return {**loop.start(question, thread, task, system_type), "code": code}


def think(state: State, model: Requests) -> State:
    return loop.think(state, ForCode(model, state["code"]))


def act(state: State, documentation: Documentation, comparer: Comparer) -> State:
    return loop.act(state, documentation, FromCode(comparer, state["code"]))


def shown_by(comparison: dict[str, Any]) -> str | None:
    """The verdict that a comparison shows, or None when it decides nothing."""
    old, new = comparison[PRIOR], comparison[TARGET]
    if "error" in new and "error" not in old and "problem" not in old:
        return FAILS
    return {"no": CHANGES, "yes": SAME, "by_chance": SAME}.get(comparison["agree"])


def misfit(answer: Answer, comparisons: dict[str, dict[str, Any]]) -> bool:
    """The answer names comparisons, or all of the run count. "cannot tell" claims nothing, so it never misfits."""
    if answer.verdict == UNKNOWN:
        return False
    named = [comparisons[name] for name in answer.comparisons if name in comparisons] or list(comparisons.values())
    found = {shown_by(item) for item in named} - {None}
    hidden = answer.verdict == SAME and any(item["agree"] == "no" for item in comparisons.values())
    return hidden or bool(found) and answer.verdict not in found


def check(answer: Answer, passages: dict[str, str], comparisons: dict[str, dict[str, Any]]) -> list[str]:
    """The check of version 1, and whether the verdict fits the comparisons."""
    return answers.check(answer, passages, comparisons) + ([MISFIT] if misfit(answer, comparisons) else [])


def review(state: State) -> State:
    """Check the answer. One without a comparison and one against its comparison go back to the model, each once."""
    now = [step for step in state["steps"] if step["round"] == state["round"]]
    found = state["answer"] and Answer.model_validate_json(json.dumps(state["answer"]))
    problems = check(found, state["passages"], state["comparisons"]) if found else []
    step = {"step": "check", "round": state["round"], "outcome": "ok" if found and not problems else "invalid",
            "problems": len(problems), "seconds": 0.0}
    # A second try without a usable reply leaves the first answer as it was.
    status = {"status": "answered"} if found else {}
    if found and state["status"] == "answered" and sum(item["step"] == "model" for item in now) < MAX_REQUESTS:
        back = {item.get("sent_back") for item in now}
        # A refused comparison was tried.
        untried = fitting(read_call(state["code"])) and not any(item["step"] == tools.COMPARE for item in now)
        reason = (NO_COMPARISON if untried and NO_COMPARISON not in back else
                  CONTRADICTION if misfit(found, state["comparisons"]) and CONTRADICTION not in back else None)
        if reason:
            return {"steps": [*state["steps"], {**step, "outcome": "invalid", "sent_back": reason}], "problems": problems,
                    "contents": [*state["contents"], {"role": "user", "parts": [{"text": BACK[reason]}]}],
                    # The next request may use the tools again. The limits still count.
                    "status": "open", "next": "model", "must_answer": False}
    return {"problems": problems, "steps": [*state["steps"], step], "next": "end", **status}
