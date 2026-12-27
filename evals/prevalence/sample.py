"""The sample: ask the search of GitHub for every project that meets the rules, draw 200 and save their commits.

Names and commits go to a folder that Git ignores. The tracked summary holds counts and hashes only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import random
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from devresolve.catalog.files import replace_file
from devresolve.catalog.loader import read_json
from devresolve.catalog.schema import digest
from devresolve.contracts import ROOT

from .fetch import head_of

HERE = Path(__file__).resolve().parent
RULES, SAMPLE = HERE / "rules.json", HERE / "sample.json"
PRIVATE = ROOT / "data" / "generated" / "prevalence"
CANDIDATES, DRAWN = PRIVATE / "candidates.json", PRIVATE / "drawn.json"
SEARCH = "https://api.github.com/search/repositories"
FIRST_DAY = date(2008, 1, 1)
# The service gives at most 1000 results for a question. Small answers also change less between two pages.
MOST_RESULTS, PAGE = 300, 100
TRIES = 3
# Ten questions a minute are allowed without a login.
PAUSE = 6.5


class StudyError(RuntimeError):
    """The study cannot go on. The message never holds a project name."""


def rules() -> dict[str, Any]:
    return read_json(RULES)


def save(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, (json.dumps(content, indent=1, ensure_ascii=True) + "\n").encode("ascii"))


def ask(query: str, page: int) -> dict[str, Any]:
    address = f"{SEARCH}?{urlencode({'q': query, 'sort': 'stars', 'per_page': PAGE, 'page': page})}"
    request = Request(address, headers={"User-Agent": "public-code-study", "Accept": "application/vnd.github+json"})
    for attempt in range(6):
        time.sleep(PAUSE)
        try:
            with urlopen(request, timeout=60) as answer:
                return json.loads(answer.read())
        except HTTPError as error:
            if error.code not in (403, 429, 500, 502, 503, 504):
                raise StudyError(f"The search answered with {error.code}.") from None
            reset = error.headers.get("Retry-After")
            wait = int(reset) if reset else max(30, int(error.headers.get("X-RateLimit-Reset", 0)) - int(time.time()))
            time.sleep(min(wait, 300) + 1)
        except (URLError, TimeoutError, ValueError):
            time.sleep(10 * (attempt + 1))
    raise StudyError("The search did not answer.")


def query_of(rule: dict[str, Any], topic: str, first: date, last: date) -> str:
    return (f"topic:{topic} language:{rule['language']} fork:false archived:false stars:>={rule['least_stars']} "
            f"pushed:>={rule['pushed_from']} size:<={rule['largest_size_kb']} created:{first}..{last}")


def collect(rule: dict[str, Any], topic: str, first: date, last: date, incomplete: list[int]) -> dict[int, dict]:
    """Every result of one span of creation days. A span with too many results is halved."""
    query = query_of(rule, topic, first, last)
    found: dict[int, dict] = {}
    for _ in range(TRIES):
        answer = ask(query, 1)
        total = answer["total_count"]
        if total > MOST_RESULTS and first < last:
            middle = first + (last - first) // 2
            return {**collect(rule, topic, first, middle, incomplete),
                    **collect(rule, topic, middle + timedelta(days=1), last, incomplete)}
        whole = not answer["incomplete_results"]
        found.update((item["id"], item) for item in answer["items"])
        for page in range(2, -(-min(total, 1000) // PAGE) + 1):
            answer = ask(query, page)
            whole &= not answer["incomplete_results"]
            found.update((item["id"], item) for item in answer["items"])
        if whole and len(found) >= total:
            return found
    incomplete.append(total - len(found))
    return found


def refusal(item: dict[str, Any], rule: dict[str, Any]) -> str | None:
    """The first rule that a result breaks. The search is asked for the rules too, but its answer is checked again."""
    licence = (item.get("license") or {}).get("spdx_id")
    checks = {
        "topic": bool(set(rule["topics"]) & set(item["topics"])), "language": item["language"] == rule["language"],
        "fork": item["fork"] is False, "archived": item["archived"] is False, "private": item["private"] is False,
        "stars": item["stargazers_count"] >= rule["least_stars"], "size": item["size"] <= rule["largest_size_kb"],
        "pushed": (item["pushed_at"] or "") >= rule["pushed_from"], "licence": licence not in (None, "NOASSERTION")}
    return next((name for name, met in checks.items() if not met), None)


def draw(candidates: list[dict[str, Any]], seed: int, count: int) -> list[dict[str, Any]]:
    """The same list and seed always give the same projects in the same order."""
    ordered = sorted(candidates, key=lambda item: item["id"])
    return random.Random(seed).sample(ordered, min(count, len(ordered)))


def make_sample() -> dict[str, Any]:
    if SAMPLE.exists() or DRAWN.exists():
        raise StudyError("The sample exists. It is drawn once.")
    given = rules()
    rule = given["selection"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    incomplete: list[int] = []
    results: dict[int, dict] = {}
    for topic in rule["topics"]:
        results.update(collect(rule, topic, FIRST_DAY, date.fromisoformat(rule["created_until"]), incomplete))
    refused: dict[str, int] = {}
    candidates = []
    for number in sorted(results):
        item = results[number]
        if reason := refusal(item, rule):
            refused[reason] = refused.get(reason, 0) + 1
            continue
        candidates.append({name: item[name] for name in ("id", "full_name", "clone_url", "created_at", "pushed_at",
                                                         "stargazers_count", "size", "language", "topics")}
                          | {"licence": item["license"]["spdx_id"]})
    save(CANDIDATES, candidates)
    chosen = draw(candidates, rule["seed"], rule["drawn"])
    with ThreadPoolExecutor(4) as pool:
        heads = list(pool.map(lambda item: head_of(item["clone_url"]), chosen))
    # A project without a commit stays in the list. It counts as not fetched.
    drawn = [{"number": number, "id": item["id"], "full_name": item["full_name"], "clone_url": item["clone_url"],
              "commit": head} for number, (item, head) in enumerate(zip(chosen, heads, strict=True), 1)]
    save(DRAWN, drawn)
    summary = {
        "selection_hash": digest(rule), "collected_at": started, "found_by_search": len(results),
        "left_out_afterwards": refused, "missing_from_search": sum(incomplete), "candidates": len(candidates),
        "candidates_hash": digest(candidates), "seed": rule["seed"], "drawn": len(drawn),
        "without_commit": sum(item["commit"] is None for item in drawn), "drawn_hash": digest(drawn)}
    save(SAMPLE, summary)
    return summary


def load_drawn() -> list[dict[str, Any]]:
    """The saved list, unless it or the rules behind it changed."""
    drawn, summary = read_json(DRAWN), read_json(SAMPLE)
    if digest(drawn) != summary["drawn_hash"] or digest(rules()["selection"]) != summary["selection_hash"]:
        raise StudyError("The list or its rules changed after the draw.")
    return drawn
