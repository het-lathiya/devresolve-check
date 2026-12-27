"""Prewritten replies in the form of the service, for tests and for the example commands. No key and no network.

Everything behind the reply is the real code: the body is built, counted, saved and read in the same way. The results
say nothing about any model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from devresolve.catalog.schema import TARGET
from devresolve.verifier.runner import Side
from evals.hosted_study.client import MODEL
from evals.retrieval_study.corpus import Passage

from .requests import Requests

SIGNATURE = "scripted-thought-signature"
MANY = 1_000_000


def call(name: str, signature: str | None = SIGNATURE, **arguments: Any) -> dict[str, Any]:
    """One part with a function call. The service signs only the first call of a turn."""
    return {"functionCall": {"name": name, "args": arguments}, **({"thoughtSignature": signature} if signature else {})}


def search(query: str, version: str, signature: str | None = SIGNATURE) -> dict[str, Any]:
    return call("search_documentation", signature, query=query, version=version)


def compare(program: str, inputs: dict[str, Any], seeds: int = 0, signature: str | None = SIGNATURE) -> dict[str, Any]:
    return call("run_comparison", signature, program=program, inputs=inputs, seeds=seeds)


def answer(verdict: str, explanation: str = "A scripted answer.", quotes: Sequence[tuple[str, str]] = (),
           comparisons: Sequence[str] = ()) -> dict[str, Any]:
    return {"explanation": explanation, "quotes": [{"passage": name, "text": text} for name, text in quotes],
            "comparisons": list(comparisons), "verdict": verdict}


def written(reply: Any, body: dict[str, Any]) -> tuple[int, bytes]:
    """A list holds content parts, a tuple is a status with bytes, a text is a text, another object is an answer."""
    if isinstance(reply, BaseException):
        raise reply
    if isinstance(reply, tuple):
        return reply
    if isinstance(reply, dict) and "functionCall" in reply:
        reply = [reply]
    parts = reply if isinstance(reply, list) else [{"text": reply if isinstance(reply, str) else json.dumps(reply)}]
    # Four characters are one token, the stated rule of the search loop for a provider without its own count.
    usage = {"promptTokenCount": len(json.dumps(body)) // 4, "candidatesTokenCount": len(json.dumps(parts)) // 4}
    return 200, json.dumps({"modelVersion": MODEL, "usageMetadata": usage, "candidates": [
        {"finishReason": "STOP", "content": {"role": "model", "parts": parts}}]}).encode("utf-8")


class Scripted(Requests):
    """The replies in the order of the requests, or one function that gets the body and returns the reply.

    An entry can also be such a function, an exception, or a status with bytes. The place in the list is the number of
    the request in the folder, so a new process goes on where the last one stopped. Without limits there is none.
    """

    system_type = "scripted"

    def __init__(self, replies: Sequence[Any] | Callable[[dict[str, Any]], Any], folder: Path | None = None, *,
                 limits: dict[str, int] | None = None, total: int = MANY):
        self.replies = replies
        self.bodies: list[dict[str, Any]] = []
        super().__init__(self.reply, folder or Path(mkdtemp(prefix="scripted-")), limits=limits or {}, total=total,
                         sleep=lambda _: None)

    def limit(self, task: str) -> int:
        return self.limits.get(task, 0) if self.limits else MANY

    def reply(self, raw: bytes) -> tuple[int, bytes]:
        body = json.loads(raw)
        self.bodies.append(body)
        found = self.replies
        if not callable(found):
            if len(self.requests) > len(found):
                raise AssertionError("The script has no reply for this request.")
            found = found[len(self.requests) - 1]
        return written(found(body) if callable(found) else found, body)


# The examples of the commands and of the comparison with the plain loop. Their passages and results are invented, so
# they need neither the built documentation nor the two environments.
def passage(version: str, symbol: str, parameter: str, text: str) -> Passage:
    return Passage(f"{version}/{symbol}/{parameter}", "parameter", version, symbol, parameter,
                   f"{symbol} {parameter}\nExample text.", text)


GROUPS, METRIC = "sklearn.cluster.KMeans", "sklearn.metrics.mean_squared_error"
PASSAGES = (
    passage("1.3.2", GROUPS, "n_init", "The number of starts. Without a value there are ten starts."),
    passage("1.8.0", GROUPS, "n_init", "The number of starts. Without a value the init method decides how many."),
    passage("1.3.2", METRIC, "squared", "False gives the root of the mean squared error."),
    passage("1.8.0", METRIC, "multioutput", "How the errors of several outputs become one number."))


def prewritten_side(version: str, program: str, inputs: dict[str, Any], seeds: tuple[int, ...], _: float) -> Side:
    """An invented result with the shape of a real one."""
    new = version == TARGET
    if program == "squared-error-metric" and new and "squared" in inputs:
        return Side(None, {"outcome": "error", "warnings": [], "error": {
            "type": "TypeError", "bases": [], "message": "got an unexpected keyword argument 'squared'"}})
    if seeds:
        found = {"kind": "samples", "values": [100.0 + seed + 50 * (new and "n_init" not in inputs) for seed in seeds]}
    else:
        found = {"kind": "scalar", "type": "float", "value": 0.5}
    return Side(None, {"outcome": "value", "warnings": [], "observations": {"value": found}})


def last_comparison(body: dict[str, Any]) -> str:
    return [part["functionResponse"]["response"]["id"] for content in body["contents"] for part in content["parts"]
            if "id" in part.get("functionResponse", {}).get("response", {})][-1]


EXAMPLES: dict[str, tuple[Any, ...]] = {
    "mean_squared_error(truth, predicted, squared=False) gets one output. What happens in 1.8.0?": (
        [search("mean_squared_error squared", "1.3.2"), search("mean_squared_error squared", "1.8.0", None),
         compare("squared-error-metric", {"call": "mean_squared_error", "data": "one_output", "squared": False},
                 signature=None)],
        lambda body: answer("call fails", "The parameter squared is gone.",
                            [(f"1.3.2/{METRIC}/squared", "False gives the root")], [last_comparison(body)])),
    "KMeans(15).fit(points) gets 600 points in 15 crowded groups. Does the result stay?": (
        search("KMeans n_init default", "1.8.0"),
        # Too few seeds. The program refuses, and the script asks again in the right way.
        compare("kmeans-blobs", {"call": "KMeans"}, 5),
        compare("kmeans-blobs", {"call": "KMeans"}, 30),
        lambda body: answer("result changes", "There are fewer starts and a larger inertia.", [],
                            [last_comparison(body)])),
    "OneHotEncoder().fit_transform(rows) gets words. Does the result stay?": (
        compare("one-hot-encoder", {}),
        lambda body: answer("same on the tested input", "Both versions give the same table.",
                            [(f"1.8.0/{GROUPS}/n_init", "words that stand nowhere")], [last_comparison(body)])),
    "My own class calls something in scikit-learn. Is it safe?": (
        search("own class", "1.8.0"), answer("cannot tell", "The question does not name a call.")),
    "KMeans(8, n_init=10).fit(points) states its starts. Does the result stay?": (
        [search("KMeans n_init", version, None) for version in ("1.3.2", "1.8.0") * 3] + [
            compare("kmeans-blobs", {"call": "KMeans", "n_init": 10}, 30, None)],
        # Seven calls in one turn. The seventh is refused, and the next request may only answer.
        answer("cannot tell", "No comparison was possible.")),
}


def example_reply(body: dict[str, Any]) -> Any:
    """The next reply for the question in the body. It depends on nothing else, so it is the same after a restart."""
    question = json.loads(body["contents"][0]["parts"][0]["text"])["question"]
    if question not in EXAMPLES:
        return answer("cannot tell", "The script knows only its own examples.")
    found = EXAMPLES[question][sum(content["role"] == "model" for content in body["contents"])]
    return found(body) if callable(found) else found
