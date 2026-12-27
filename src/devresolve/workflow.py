"""Transient, bounded human reviews with an ordinary loop or actual LangGraph."""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import monotonic, perf_counter
from typing import Literal, TypedDict
from uuid import uuid4

from devresolve_server.generation_provider import MockProvider
from devresolve_server.investigation import InvestigationService, ReviewedEvidence
from devresolve_server.index_readiness import IndexReadiness
from devresolve_server.investigation_schemas import StrictModel
from devresolve_server.retrieval import INDEX
from devresolve.comparison import review_pair, uncertain as uncertain_pair
from devresolve.compatibility import CompatibilityReviewer, Finding, family, unresolved
from devresolve.reports import (
    Clarification, Disposition, MigrationReport, verify_finding,
)
from devresolve.scanner import CallFact, digest

Action = Literal["clarify", "skip", "approved", "rejected", "uncertain", "cancel"]


class ReviewBinding(StrictModel):
    review_id: str
    input_digest: str
    finding_id: str
    target: str | None
    corpus_identity: str
    evidence_identity: str
    nonce: str


class ReviewRequest(StrictModel):
    binding: ReviewBinding
    stage: Literal["clarification", "review"]
    actions: list[Action]
    choices: list[Clarification]
    candidate_ids: list[str]
    clarification_side: Literal["before", "after"] | None


class ReviewCommand(StrictModel):
    binding: ReviewBinding
    action: Action
    clarification: Clarification | None = None
    candidate_id: str | None = None


@dataclass(frozen=True)
class ReviewLimits:
    findings: int = 50
    investigations: int = 100
    tools: int = 100
    attempts: int = 200
    execution_seconds: float = 30
    expiration_seconds: float = 900

    def __post_init__(self):
        bounded = ((self.findings, 1, 100), (self.investigations, 0, 200),
                   (self.tools, 0, 200), (self.attempts, 0, 400))
        if (any(type(value) is not int or not low <= value <= high for value, low, high in bounded)
                or not 0 < self.execution_seconds <= 120 or not 0 < self.expiration_seconds <= 3600):
            raise ValueError("Review budget exceeds the supported limits.")


class ReviewState(TypedDict):
    schema_version: int
    review_id: str
    input_digest: str
    prior: str | None
    target: str | None
    corpus_identity: str
    finding_ids: list[str]
    cursor: int
    phase: str
    processed: dict[str, str]
    evidence_ids: dict[str, list[str]]
    missing_facts: list[str]
    decisions: dict[str, dict]
    clarifications: dict[str, dict]
    claimed_candidates: list[str]
    pending: dict | None
    remaining: dict[str, float]
    expiration: float
    disposition: str
    completed_effects: list[str]
    metrics: dict[str, float]


RESOURCE_KEYS = ("investigations", "tools", "attempts", "active_ms")
METRICS = (*RESOURCE_KEYS, "provider_failures", "budget_exhausted", "completed_findings",
           "interruptions", "resumes", "clarifications", "cached_replays", "export_count", "uncertain_operations")


class ObservedService(InvestigationService):
    """Capture safe diagnostic counters from the existing bounded service."""

    last = None

    def run(self, request, **kwargs):
        result = super().run(request, **kwargs)
        self.last = result.diagnostics
        return result


class BudgetedReviewer:
    def __init__(self, engine: "ReviewEngine", state: ReviewState):
        self.engine, self.state = engine, state

    def review(self, call: CallFact, prior: str | None, target: str | None) -> Finding:
        remaining = self.state["remaining"]
        # Reserve the worst-case per-investigation tool and scripted-attempt
        # allowance before dispatch. Debit only the actual consumption.
        if (remaining["investigations"] < 1 or remaining["tools"] < 1 or remaining["active_ms"] <= 0
                or (self.engine.provider is not None and remaining["attempts"] < 2)
                or self.engine.clock() >= self.state["expiration"]):
            self.state["metrics"]["budget_exhausted"] += 1
            return unresolved(call, prior, target, "The bounded review budget is exhausted.")
        started = perf_counter()
        allowance = remaining["active_ms"]
        service = ObservedService(self.engine.index, strategy="fixed", provider=self.engine.provider,
                                  budget_seconds=min(2, remaining["active_ms"] / 1000))
        try:
            result = CompatibilityReviewer(service=service).review(call, prior, target)
        except (OSError, RuntimeError, ValueError):
            # If a call failed before diagnostics were available, reserve its
            # worst-case allowance and never dispatch it again on node replay.
            elapsed = (perf_counter() - started) * 1000
            for name, amount in {"investigations": 1, "tools": 1,
                                 "attempts": 2 if self.engine.provider else 0, "active_ms": elapsed}.items():
                remaining[name] = max(0, remaining[name] - amount)
            self.state["metrics"]["investigations"] += 1
            self.state["metrics"]["active_ms"] += elapsed
            self.state["metrics"]["uncertain_operations"] += 1
            return unresolved(call, prior, target, "An investigation failed; its resource allowance was reserved.")
        elapsed = (perf_counter() - started) * 1000
        if service.last is not None:
            consumption = {"investigations": 1, "tools": result.tool_calls,
                           "attempts": result.provider_attempts, "active_ms": elapsed}
            for name, amount in consumption.items():
                remaining[name] = max(0, remaining[name] - amount)
                self.state["metrics"][name] += amount
            if service.last.fallback_reason and service.last.attempts:
                self.state["metrics"]["provider_failures"] += 1
            if elapsed > allowance or self.engine.clock() >= self.state["expiration"]:
                self.state["metrics"]["budget_exhausted"] += 1
                return unresolved(call, prior, target, "The review execution deadline was exhausted.").model_copy(
                    update={"tool_calls": result.tool_calls, "provider_attempts": result.provider_attempts})
        return result


def typed_choices(call: CallFact | None) -> dict[str, dict]:
    if call is None or call.resolution != "resolved" or call.dynamic_kwargs or call.starred_args:
        return {}
    unknown = set(call.unknown_arguments)
    if unknown == {"squared"} and family(call) == "metrics":
        return {"rmse": {"squared": False}, "mse": {"squared": True}}
    if unknown in ({"sparse"}, {"sparse_output"}) and family(call) == "preprocessing":
        keyword = next(iter(unknown))
        return {"dense": {keyword: False}, "sparse": {keyword: True}}
    if family(call) == "cluster" and unknown and unknown <= {"affinity", "metric", "linkage"}:
        result = {}
        for metric in ("manhattan", "euclidean"):
            if all(call.arguments.get(key, metric) == metric for key in ("affinity", "metric")) and call.arguments.get("linkage", "average") == "average":
                result[metric + "_average"] = {key: "average" if key == "linkage" else metric for key in unknown}
        return result
    return {}


def clarified_call(call: CallFact, values: dict) -> CallFact:
    return replace(call, id=digest([call.id, "human", values])[:24], reason="human_clarified",
                   arguments={**call.arguments, **values},
                   unknown_arguments=[name for name in call.unknown_arguments if name not in values],
                   fingerprint=digest([call.fingerprint, "human", values]))


class ReviewEngine:
    """Shared deterministic operations. Checkpoints contain only identities and counters."""

    def __init__(self, report: MigrationReport, index: Path, limits: ReviewLimits,
                 origin: Literal["interactive", "scripted_demo"], provider: MockProvider | None, clock):
        self.report = MigrationReport.model_validate_json(report.model_dump_json())
        if self.report.review_disposition != "pending" or len(self.report.findings) > limits.findings:
            raise ValueError("Review requires a pending report within the finding limit.")
        if provider is not None and not isinstance(provider, MockProvider):
            raise ValueError("Only an injected offline scripted provider is permitted.")
        self.index, self.limits, self.origin, self.provider, self.clock = index, limits, origin, provider, clock
        self.review_id = uuid4().hex
        self.findings = {item.id: item for item in self.report.findings}
        self.results: dict[str, Finding] = {}
        self.operations: dict[str, tuple[Finding, dict, dict]] = {}
        self.exported: MigrationReport | None = None

    def initial(self) -> ReviewState:
        return {
            "schema_version": 1, "review_id": self.review_id, "input_digest": self.report.report_id,
            "prior": self.report.prior, "target": self.report.target, "corpus_identity": self.report.source_corpus_identity,
            "finding_ids": list(self.findings), "cursor": 0, "phase": "validate", "processed": {},
            "evidence_ids": {}, "missing_facts": [], "decisions": {}, "clarifications": {}, "claimed_candidates": [],
            "pending": None, "remaining": {"investigations": self.limits.investigations, "tools": self.limits.tools,
                                          "attempts": self.limits.attempts, "active_ms": self.limits.execution_seconds * 1000},
            "expiration": self.clock() + self.limits.expiration_seconds, "disposition": "pending",
            "completed_effects": [], "metrics": {key: 0 for key in METRICS},
        }

    def validate(self, state: ReviewState) -> ReviewState:
        if (state["review_id"] != self.review_id or state["input_digest"] != self.report.report_id or
                state["finding_ids"] != list(self.findings) or state["schema_version"] != 1 or
                state["prior"] != self.report.prior or state["target"] != self.report.target or
                state["corpus_identity"] != self.report.source_corpus_identity):
            raise ValueError("Stale or changed review input.")
        if self.clock() >= state["expiration"]:
            raise ValueError("Review checkpoint expired.")
        return {**state, "phase": "investigate"}

    def current(self, state: ReviewState) -> Finding:
        return self.findings[state["finding_ids"][state["cursor"]]]

    def operation(self, state: ReviewState, key: str, work) -> Finding:
        # An in-memory memo protects node re-entry before checkpoint completion.
        if key in self.operations:
            result, deltas, consumed = self.operations[key]
            state["metrics"]["cached_replays"] += 1
            if key not in state["completed_effects"]:
                for name, delta in deltas.items():
                    state["metrics"][name] += delta
                for name, amount in consumed.items():
                    state["remaining"][name] = max(0, state["remaining"][name] - amount)
                state["completed_effects"].append(key)
            return result
        metrics_before, budget_before = state["metrics"].copy(), state["remaining"].copy()
        result = work(BudgetedReviewer(self, state))
        self.operations[key] = (result, {name: state["metrics"][name] - metrics_before[name] for name in METRICS},
                                {name: budget_before[name] - state["remaining"][name] for name in RESOURCE_KEYS})
        state["completed_effects"].append(key)
        return result

    def analyze(self, finding: Finding, reviewer, before=None, after=None) -> Finding:
        before = before or finding.before
        after = after or finding.after
        if before and after:
            return review_pair(before, after, self.report.prior, self.report.target, reviewer)
        return reviewer.review(before or after, self.report.prior, self.report.target)

    def record_result(self, state: ReviewState, original: Finding, result: Finding):
        self.results[original.id] = result
        state["processed"][original.id] = result.status
        state["evidence_ids"][original.id] = sorted(source.id for source in result.sources)
        if result.certainty == "uncertain" and original.id not in state["missing_facts"]:
            state["missing_facts"].append(original.id)
        elif result.certainty == "verified" and original.id in state["missing_facts"]:
            state["missing_facts"].remove(original.id)

    def investigate(self, state: ReviewState) -> ReviewState:
        state = deepcopy(state)
        if state["cursor"] >= len(state["finding_ids"]):
            state["phase"] = "export"
            return state
        finding = self.current(state)
        result = finding
        if finding.certainty == "verified":
            result = self.operation(state, "investigate:" + finding.id, lambda reviewer: self.analyze(finding, reviewer))
            if result.certainty == "verified" and (
                    result.action != finding.action or result.sources != finding.sources or result.claims != finding.claims
                    or result.status != finding.status):
                result = uncertain_pair(finding.before, finding.after, finding.prior, finding.target,
                                        "insufficient_evidence", "The current investigation differs from the frozen report.")
        self.record_result(state, finding, result)
        state["phase"] = "collect"
        return state

    def request(self, state: ReviewState, stage: Literal["clarification", "review"], actions: list[Action],
                choices=(), candidates=(), side=None):
        original = self.current(state)
        result = self.results[original.id]
        evidence = digest([result.status, result.action.model_dump() if result.action else None,
                           [source.model_dump() for source in result.sources]])
        binding = ReviewBinding(review_id=self.review_id, input_digest=self.report.report_id, finding_id=original.id,
                                target=self.report.target, corpus_identity=self.report.source_corpus_identity,
                                evidence_identity=evidence, nonce=digest([self.review_id, original.id, stage, evidence]))
        state["pending"] = ReviewRequest(binding=binding, stage=stage, actions=actions, choices=list(choices),
                                         candidate_ids=list(candidates), clarification_side=side).model_dump(mode="json")
        state["metrics"]["interruptions"] += 1

    def collect(self, state: ReviewState) -> ReviewState:
        state = deepcopy(state)
        finding = self.current(state)
        candidates = [call.id for call in finding.candidate_after if call.id not in state["claimed_candidates"]]
        if finding.status == "ambiguous" and finding.before and candidates:
            self.request(state, "clarification", ["clarify", "skip", "cancel"], ["match_candidate"], candidates)
        elif (finding.certainty == "uncertain" and finding.status == "unresolved" and
              (self.report.analysis_mode == "compatibility" or (finding.before and finding.after))):
            for side in ("before", "after"):
                choices = typed_choices(getattr(finding, side))
                if choices:
                    self.request(state, "clarification", ["clarify", "skip", "cancel"], choices, side=side)
                    break
        state["phase"] = "clarify" if state["pending"] else "validate_evidence"
        return state

    def checked_command(self, state: ReviewState, command: ReviewCommand) -> ReviewRequest:
        if self.clock() >= state["expiration"]:
            raise ValueError("Review checkpoint expired.")
        if state["pending"] is None:
            raise ValueError("The review is not waiting for a decision.")
        request = ReviewRequest.model_validate(state["pending"])
        if command.binding != request.binding or command.action not in request.actions:
            raise ValueError("Stale, mismatched, replayed or unauthorized review decision.")
        current = self.current(state)
        result = self.results[current.id]
        evidence = digest([result.status, result.action.model_dump() if result.action else None,
                           [source.model_dump() for source in result.sources]])
        if (request.binding.review_id != self.review_id or request.binding.input_digest != self.report.report_id
                or request.binding.finding_id != current.id or request.binding.target != self.report.target
                or request.binding.corpus_identity != self.report.source_corpus_identity
                or request.binding.evidence_identity != evidence):
            raise ValueError("The bound review or evidence changed.")
        if command.action == "approved":
            if not IndexReadiness(self.index, ReviewedEvidence()).available():
                raise ValueError("The reviewed evidence index is no longer available for approval.")
        if command.action == "clarify":
            if command.clarification not in request.choices:
                raise ValueError("Clarification must be one of the offered choices.")
            if command.clarification == "match_candidate":
                if command.candidate_id not in request.candidate_ids:
                    raise ValueError("Candidate is not available in this review.")
            elif command.candidate_id is not None:
                raise ValueError("Unexpected candidate ID.")
        elif command.clarification is not None or command.candidate_id is not None:
            raise ValueError("Disposition cannot include a clarification.")
        return request

    def acknowledge(self, state: ReviewState, command: ReviewCommand):
        request = self.checked_command(state, command)
        state["pending"] = None
        state["metrics"]["resumes"] += 1
        if command.action == "cancel":
            state["phase"], state["disposition"] = "cancelled", "cancelled"
        return request

    def clarify(self, state: ReviewState, command: ReviewCommand) -> ReviewState:
        state = deepcopy(state)
        request = self.acknowledge(state, command)
        if command.action == "cancel":
            return state
        finding = self.current(state)
        if command.action == "clarify":
            before, after = finding.before, finding.after
            if command.clarification == "match_candidate":
                after = next(call for call in finding.candidate_after if call.id == command.candidate_id)
                state["claimed_candidates"].append(after.id)
            else:
                call = before if request.clarification_side == "before" else after
                replacement = clarified_call(call, typed_choices(call)[command.clarification])
                if request.clarification_side == "before":
                    before = replacement
                else:
                    after = replacement
            result = self.operation(state, "clarify:" + finding.id,
                                    lambda reviewer: self.analyze(finding, reviewer, before, after))
            state["clarifications"][finding.id] = {"value": command.clarification, "candidate_id": command.candidate_id}
            state["metrics"]["clarifications"] += 1
            self.record_result(state, finding, result)
        state["phase"] = "validate_evidence"
        return state

    def validate_evidence(self, state: ReviewState) -> ReviewState:
        state = deepcopy(state)
        finding = self.current(state)
        result = self.results[finding.id]
        try:
            verify_finding(result, ReviewedEvidence(), self.report.prior, self.report.target)
        except (OSError, ValueError):
            result = uncertain_pair(finding.before, finding.after, finding.prior, finding.target,
                                    "insufficient_evidence", "The evidence could not be validated during review.")
            self.record_result(state, finding, result)
        actions: list[Action] = ["rejected", "uncertain", "cancel"]
        if result.certainty == "verified":
            actions.insert(0, "approved")
        self.request(state, "review", actions)
        state["phase"] = "review"
        return state

    def review(self, state: ReviewState, command: ReviewCommand) -> ReviewState:
        state = deepcopy(state)
        self.acknowledge(state, command)
        if command.action == "cancel":
            return state
        finding = self.current(state)
        if finding.id in state["decisions"]:
            raise ValueError("Finding disposition was already recorded.")
        result = self.results[finding.id]
        state["decisions"][finding.id] = {
            "decision": command.action,
            "verification_status": "verified" if result.certainty == "verified" else
            "insufficient_evidence" if result.status == "insufficient_evidence" else "unresolved",
        }
        state["metrics"]["completed_findings"] += 1
        state["cursor"] += 1
        state["phase"] = "investigate"
        return state

    def export(self, state: ReviewState) -> ReviewState:
        state = deepcopy(state)
        if set(state["decisions"]) != set(state["finding_ids"]):
            raise ValueError("Cannot export an incomplete review.")
        if self.exported is None:
            dispositions = []
            for finding_id in state["finding_ids"]:
                clarification = state["clarifications"].get(finding_id)
                dispositions.append(Disposition(finding_id=finding_id, **state["decisions"][finding_id],
                                               clarification=clarification["value"] if clarification else None,
                                               candidate_id=clarification["candidate_id"] if clarification else None,
                                               resolution=self.results[finding_id] if clarification else None))
            payload = self.report.model_dump(mode="json")
            payload.update(review_disposition="reviewed", review_origin=self.origin,
                           decisions=[item.model_dump(mode="json") for item in dispositions])
            self.exported = MigrationReport.model_validate_json(json.dumps(payload))
        if "export" not in state["completed_effects"]:
            state["completed_effects"].append("export")
            state["metrics"]["export_count"] += 1
        state["phase"], state["disposition"] = "done", "reviewed"
        return state


class ReviewSession:
    """Shared review interface; graph dependencies load only for graph mode."""

    def __init__(self, report: MigrationReport, *, index: Path = INDEX, mode: Literal["loop", "graph"] = "loop",
                 limits: ReviewLimits = ReviewLimits(), origin: Literal["interactive", "scripted_demo"] = "interactive",
                 provider: MockProvider | None = None, clock=monotonic):
        self.engine = ReviewEngine(report, index, limits, origin, provider, clock)
        self.state = self.engine.initial()
        self.mode = mode
        self.started = self.retrieved = False
        self.graph = None
        if mode == "graph":
            self.graph = self.build_graph()
            self.config = {"configurable": {"thread_id": self.engine.review_id}, "recursion_limit": 1000}
        elif mode != "loop":
            raise ValueError("Unknown review engine.")

    def build_graph(self):
        try:
            from langgraph.graph import StateGraph, START, END
            from langgraph.checkpoint.memory import InMemorySaver
            from langgraph.types import interrupt
        except ImportError:
            raise ValueError("Install src/devresolve/requirements-graph.txt in an optional environment.") from None
        engine = self.engine
        builder = StateGraph(ReviewState)
        for node in ("validate", "investigate", "collect", "validate_evidence", "export"):
            builder.add_node(node, getattr(engine, node))
        def clarify_node(state):
            command = ReviewCommand.model_validate(interrupt(state["pending"]))
            return engine.clarify(state, command)
        def review_node(state):
            command = ReviewCommand.model_validate(interrupt(state["pending"]))
            return engine.review(state, command)
        builder.add_node("clarify", clarify_node)
        builder.add_node("review", review_node)
        builder.add_edge(START, "validate")
        builder.add_edge("validate", "investigate")
        builder.add_conditional_edges("investigate", lambda state: state["phase"], {"collect": "collect", "export": "export"})
        builder.add_conditional_edges("collect", lambda state: state["phase"], {"clarify": "clarify", "validate_evidence": "validate_evidence"})
        builder.add_conditional_edges("clarify", lambda state: state["phase"], {"validate_evidence": "validate_evidence", "cancelled": END})
        builder.add_edge("validate_evidence", "review")
        builder.add_conditional_edges("review", lambda state: state["phase"], {"investigate": "investigate", "cancelled": END})
        builder.add_edge("export", END)
        return builder.compile(checkpointer=InMemorySaver())

    def pending(self) -> ReviewRequest | None:
        return ReviewRequest.model_validate(self.state["pending"]) if self.state["pending"] else None

    def advance(self, command: ReviewCommand | None = None):
        if self.graph is not None:
            from langgraph.types import Command
            from langsmith import tracing_context
            value = self.state if command is None else Command(resume=command.model_dump(mode="json"))
            with tracing_context(enabled=False):
                result = self.graph.invoke(value, self.config)
            self.state = {key: result[key] for key in ReviewState.__annotations__}
            if self.state["pending"]:
                interrupts = result.get("__interrupt__", ())
                if len(interrupts) != 1 or interrupts[0].value != self.state["pending"]:
                    raise RuntimeError("Expected an actual LangGraph interrupt.")
        else:
            if command is not None:
                self.state = getattr(self.engine, self.state["phase"])(self.state, command)
            while self.state["phase"] not in {"clarify", "review", "done", "cancelled"}:
                self.state = getattr(self.engine, self.state["phase"])(self.state)
        return self.pending()

    def start(self) -> ReviewRequest | None:
        if self.started:
            raise ValueError("Review already started.")
        self.started = True
        return self.advance()

    def resume(self, command: ReviewCommand | dict, *, report: MigrationReport | None = None) -> ReviewRequest | None:
        if report is not None and MigrationReport.model_validate_json(report.model_dump_json()).report_id != self.engine.report.report_id:
            raise ValueError("Review input changed.")
        command = ReviewCommand.model_validate(command)
        self.engine.checked_command(self.state, command)
        return self.advance(command)

    def export(self) -> MigrationReport:
        if self.state["phase"] != "done" or self.engine.exported is None or self.retrieved:
            raise ValueError("No completed export is available or it was already retrieved.")
        self.retrieved = True
        return self.engine.exported


def scripted_decision(request: ReviewRequest, reject_id: str | None = None) -> ReviewCommand:
    """Explicitly scripted human decisions for the authored development sample."""
    if request.stage == "clarification":
        choice = "rmse" if "rmse" in request.choices else request.choices[0]
        return ReviewCommand(binding=request.binding, action="clarify", clarification=choice,
                             candidate_id=request.candidate_ids[0] if choice == "match_candidate" else None)
    action = "rejected" if request.binding.finding_id == reject_id else "approved" if "approved" in request.actions else "uncertain"
    return ReviewCommand(binding=request.binding, action=action)


def run_cli(*, sample: bool, report_path: Path | None, mode: str, scripted: bool,
            output: Path, index: Path):
    from devresolve.reports import SAMPLE_ROOT, export_report, sample_report

    if sample == (report_path is not None):
        raise ValueError("Select the authored sample or a versioned local report.")
    if scripted and not sample:
        raise ValueError("Scripted demonstration decisions are restricted to the authored sample.")
    if sample:
        if output.resolve().is_relative_to(SAMPLE_ROOT.resolve()):
            raise ValueError("Choose an export directory outside the sample source.")
        report = sample_report(index)
    else:
        if (output.resolve() / "review.json") == report_path.resolve():
            raise ValueError("Choose a separate directory for the reviewed export.")
        with report_path.open("rb") as file:
            data = file.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            raise ValueError("Review input exceeds 8 MiB.")
        report = MigrationReport.model_validate_json(data)
    session = ReviewSession(report, index=index, mode=mode, origin="scripted_demo" if scripted else "interactive")
    reject_id = next((item.id for item in report.findings if item.status == "behavior_change"), None)
    request = session.start()
    while request:
        if scripted:
            command = scripted_decision(request, reject_id)
        else:
            finding = session.engine.results[request.binding.finding_id]
            print(f"\n{finding.title} · {(finding.before or finding.after).path}:{(finding.before or finding.after).line}")
            print(finding.rationale)
            if finding.expected_behavior:
                print("Intended behavior:", finding.expected_behavior)
            if finding.observed_change:
                print("Proposed change:", finding.observed_change)
            print("Allowed decisions:", ", ".join(request.actions))
            try:
                action = input("Decision: ").strip()
                choice = candidate = None
                if action == "clarify":
                    print("Clarifications:", ", ".join(request.choices))
                    choice = input("Clarification: ").strip()
                    if choice == "match_candidate":
                        for call in session.engine.current(session.state).candidate_after:
                            if call.id in request.candidate_ids:
                                print(f"{call.id}: {call.path}:{call.line}, {call.symbol}, {call.arguments}")
                        candidate = input("Candidate ID: ").strip()
                command = ReviewCommand(binding=request.binding, action=action,
                                        clarification=choice, candidate_id=candidate)
            except (EOFError, KeyboardInterrupt):
                command = ReviewCommand(binding=request.binding, action="cancel")
            except ValueError:
                print("Invalid decision; choose an offered action.")
                continue
        try:
            request = session.resume(command)
        except ValueError:
            if scripted:
                raise
            print("Decision rejected. Check the current binding, evidence and available options.")
            if session.engine.clock() >= session.state["expiration"]:
                raise
    if session.state["disposition"] == "reviewed":
        export_report(session.export(), output)
    print(json.dumps({"engine": mode, "origin": session.engine.origin,
                      "disposition": session.state["disposition"], "metrics": session.state["metrics"]}, indent=2))
    return 0 if session.state["disposition"] == "reviewed" else 1
