"""Bounded public issue pilot; persist only private sanitized candidates and aggregates."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode

from .acquisition import fetch


BASE = "https://api.github.com/repos/scikit-learn/scikit-learn/"
MODULES = ("metrics", "preprocessing", "cluster")
PRIVATE = Path(__file__).resolve().parents[2] / "data" / "private" / "issues"


def pages(endpoint: str, params: dict, per_page: int, max_pages: int, observations: list,
          request=fetch, *, start_page: int = 1):
    if endpoint not in {"issues", "labels"}:
        raise ValueError("Unsupported GitHub endpoint.")
    for page in range(start_page, start_page + max_pages):
        if observations and observations[-1].get("remaining") == "0":
            raise ValueError("GitHub rate limit exhausted; stop acquisition.")
        query = {**params, "per_page": per_page, "page": page}
        url = BASE + endpoint + "?" + urlencode(query)
        observation = {"endpoint": endpoint, "params": query}
        observations.append(observation)
        try:
            raw, headers = request(url, {url}, limit=5_000_000)
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError("Unexpected GitHub response shape.")
        except (ValueError, OSError) as exc:
            observation["error"] = str(exc)
            raise ValueError(f"GitHub {endpoint} acquisition failed: {exc}") from exc
        observation.update(count=len(rows), remaining=headers.get("x-ratelimit-remaining", "unknown"),
                           limit=headers.get("x-ratelimit-limit", "unknown"), reset=headers.get("x-ratelimit-reset", "unknown"))
        has_next = 'rel="next"' in headers.get("link", "")
        observation["has_next"] = has_next
        yield rows
        if not has_next:
            break
        if observation["remaining"] == "0":
            raise ValueError("GitHub rate limit exhausted; stop pagination.")
        time.sleep(0.3)


def discover_labels(rows: list[dict]) -> dict[str, str]:
    result = {}
    for row in rows:
        name = row.get("name", "")
        for module in MODULES:
            if name.casefold().replace(" ", "") in {module, f"module:{module}"}:
                result[module] = name
    return result


def sanitize(text: str) -> str:
    # Keep problem text only; remove typical resolution sections and identifying tokens.
    text = re.split(r"(?im)^\s*#{1,6}\s*(?:solution|resolution|proposed (?:fix|solution)|fix|workaround|closing notes)\b", text, maxsplit=1)[0]
    text = re.sub(r"(?im)^.*\b(?:fixed by|resolved by|closed by|merged in)\b.*$", "", text)
    patterns = (
        r"(?is)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        r"https?://[^\s<>]+|www\.[^\s<>]+",
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        r"(?<![\w@])@[A-Za-z0-9_-]+",
        r"\b(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{12,}|AKIA[A-Z0-9]{16})\b",
        r"(?i)\b(?:api[_ -]?key|access[_ -]?token|token|password|authorization|client[_ -]?secret|secret)\s*[:=]\s*[^\s,;]+",
        r"(?i)\bBearer\s+[A-Za-z0-9._~-]+",
        r"(?i)(?:[A-Z]:[\\/]Users[\\/]|/home/|/Users/)[^\s<>]+",
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
        r"\b(?:module\s*:\s*(?:metrics|preprocessing|cluster))\b|(?<!\w)#\d+",
    )
    for pattern in patterns:
        text = re.sub(pattern, " [redacted] ", text, flags=re.IGNORECASE)
    return " ".join(text.split())[:6000]


def normalized_tokens(text: str) -> tuple[str, set[str]]:
    words = re.findall(r"\w+", text.casefold())
    return " ".join(words), set(words)


class IssueSample:
    def __init__(self, labels: dict[str, str], quota: int | None = None):
        self.labels = labels
        self.quota = quota
        self.counts = Counter()
        self.distribution = Counter()
        self.seen = set()
        self.groups = []
        self.identities = []
        self.features = []
        self.targets = []

    def add(self, rows: list[dict]) -> None:
        for issue in rows:
            self.counts["fetched"] += 1
            if "pull_request" in issue:
                self.counts["pull_requests"] += 1
                continue
            number = issue.get("number")
            if not isinstance(number, int) or not issue.get("created_at"):
                self.counts["invalid_identity"] += 1
                continue
            if number in self.seen:
                self.counts["duplicate_identity"] += 1
                continue
            self.seen.add(number)
            self.counts["unique_issues"] += 1
            names = {label.get("name") for label in issue.get("labels", []) if isinstance(label, dict)}
            relevant = [module for module, label in self.labels.items() if label in names]
            if not names:
                self.counts["no_labels"] += 1
            if not relevant:
                self.counts["missing_labels"] += 1
            elif len(relevant) > 1:
                self.counts["multiple_labels"] += 1
            else:
                self.counts["single_label"] += 1
            feature = sanitize((issue.get("title") or "") + "\n" + (issue.get("body") or ""))
            normalized, tokens = normalized_tokens(feature)
            if not normalized:
                self.counts["empty_features"] += 1
                continue
            group = sha256(normalized.encode("utf-8")).hexdigest()
            duplicate = False
            for previous, previous_tokens, group_id in self.groups:
                if previous == normalized:
                    self.counts["duplicate_content"] += 1
                    group, duplicate = group_id, True
                    break
                if len(tokens) >= 5 and len(previous_tokens) >= 5 and len(tokens & previous_tokens) / len(tokens | previous_tokens) >= 0.85:
                    self.counts["near_duplicate"] += 1
                    group, duplicate = group_id, True
                    break
            self.groups.append((normalized, tokens, group))
            identity = {"issue_number": number, "created_at": issue["created_at"],
                        "updated_at": issue.get("updated_at"), "duplicate_group": group, "selected": False}
            self.identities.append(identity)
            if duplicate or len(relevant) != 1:
                continue
            module = relevant[0]
            if self.quota is not None and self.distribution[module] >= self.quota:
                self.counts["quota_excluded"] += 1
                continue
            identity["selected"] = True
            self.distribution[module] += 1
            self.features.append({"issue_number": number, "text": feature})
            self.targets.append({"issue_number": number, "module": module})

    def summary(self) -> dict:
        keys = ("fetched", "pull_requests", "invalid_identity", "duplicate_identity", "unique_issues",
                "missing_labels", "no_labels", "multiple_labels", "single_label", "empty_features", "duplicate_content",
                "near_duplicate", "quota_excluded")
        return {**{key: self.counts[key] for key in keys}, "eligible": len(self.features),
                "distribution": {module: self.distribution[module] for module in MODULES}}


def audit(output: Path = PRIVATE, request=fetch) -> dict:
    observations, errors = [], []
    labels = {}
    label_rows = []
    try:
        for batch in pages("labels", {}, 100, 3, observations, request):
            label_rows.extend(batch)
        labels = discover_labels(label_rows)
    except ValueError as exc:
        errors.append(str(exc))
        labels = discover_labels(label_rows)
    pilot = IssueSample(labels, quota=10)
    unfiltered = IssueSample(labels)
    # Oldest open issues reduce the recent pull-request-heavy history and avoid closed resolutions.
    params = {"state": "open", "sort": "created", "direction": "asc"}
    if labels:
        for module in MODULES:
            if module not in labels:
                continue
            try:
                for batch in pages("issues", {**params, "labels": labels[module]}, 15, 3, observations, request):
                    pilot.add(batch)
                    if pilot.distribution[module] >= 10:
                        break
            except ValueError as exc:
                errors.append(str(exc))
                break
    if not any("rate limit" in error.lower() or "HTTP 403" in error for error in errors):
        try:
            for batch in pages("issues", params, 15, 2, observations, request):
                unfiltered.add(batch)
        except ValueError as exc:
            errors.append(str(exc))
    report = {"acquired_at_utc": datetime.now(timezone.utc).isoformat(), "labels": labels,
              "label_names_inspected": len(label_rows), "pilot": pilot.summary(), "unfiltered": unfiltered.summary(),
              "requests": observations, "errors": errors,
              "label_statistics_complete": len(labels) == len(MODULES),
              "status": "complete" if not errors and len(labels) == len(MODULES) and len(pilot.features) >= 30 and unfiltered.counts["unique_issues"] else "partial"}
    output.mkdir(parents=True, exist_ok=True)
    private = {"identities": pilot.identities, "features": pilot.features, "labels": pilot.targets}
    # Use separate timestamped snapshots, so a failed later acquisition cannot overwrite the pilot.
    run = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir()
    (run / "candidates.json").write_text(json.dumps(private, indent=2), encoding="utf-8")
    (run / "aggregate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = audit()
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
