"""Reusable, bounded investigation service over the reviewed local index."""

from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from typing import Callable, Literal, Mapping
from uuid import uuid4

from pydantic import ValidationError

from .execution import BoundedExecutor, CapacityExhausted, LOCAL_EXECUTOR, PROVIDER_EXECUTOR
from .environment import root_environment
from .generation_provider import GenerationProvider, ProviderContext, ProviderError, configured_provider
from .investigation_policy import Decision, abstain, decide
from .investigation_schemas import (
    AnswerProposal, EvidenceSource, InvestigationInput, InvestigationResponse, Lookup,
    Mode, ProviderProposal,
)
from .retrieval import CORPUS, INDEX, load_evidence, search
from .sources import BY_ID, TARGETS


LOGGER = logging.getLogger(__name__)
Strategy = Literal["none", "fixed", "adaptive"]
# The factual templates were reviewed against this logical corpus. A changed
# corpus requires a corresponding review of the policy before use.
REVIEWED_CORPUS = "c259a96f6c5cef1ca5db82ee66ecf7612b08d903e389236000b11e37f42a33ba"


@dataclass
class InvestigationState:
    request: InvestigationInput
    deadline: float
    evidence: dict[str, dict] = field(default_factory=dict)
    decision: Decision = field(default_factory=Decision)
    symbols: tuple[str, ...] = ()
    missing_information: set[str] = field(default_factory=set)
    remaining_tools: int = 1
    attempts: int = 0
    proposal_outcomes: list[str] = field(default_factory=list)
    fallback_reason: str | None = None
    final_decision: str | None = None
    retrieval_ms: float = 0.0
    lookup_ms: float = 0.0
    provider_ms: float = 0.0


@dataclass(frozen=True)
class Diagnostics:
    request_id: str
    target: str | None
    route: str | None
    status: str
    mode: Mode
    tool_calls: int
    attempts: int
    duration_ms: float
    retrieval_ms: float
    lookup_ms: float
    provider_ms: float
    fallback_reason: str | None
    proposal_outcomes: tuple[str, ...]


@dataclass(frozen=True)
class InvestigationRun:
    response: InvestigationResponse
    diagnostics: Diagnostics


class EvidenceConflict(ValueError):
    pass


class ReviewedEvidence:
    def __init__(self):
        passages = load_evidence(CORPUS)
        digest = sha256(json.dumps(passages, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=False).encode()).hexdigest()
        if digest != REVIEWED_CORPUS:
            raise EvidenceConflict("The reviewed evidence corpus has changed.")
        self.records = {row["passage_id"]: row for row in passages}

    def add(self, state: InvestigationState, rows: list[dict]) -> None:
        for row in rows:
            original = self.records.get(row.get("id"))
            if original is None or original["version"] != state.request.target:
                raise EvidenceConflict("Unknown or wrong-version evidence.")
            fields = ("source_id", "version", "symbol", "module", "anchor", "section",
                      "text", "verification", "historical_version")
            if (any(row.get(key) != original[key] for key in fields) or
                    row.get("canonical_url") != original["url"] or
                    row.get("url") != original["url"] + "#" + original["anchor"]):
                raise EvidenceConflict("Retrieved evidence conflicts with reviewed documentation.")
            state.evidence[row["id"]] = original
        state.missing_information = state.decision.required - state.evidence.keys()

    def sources(self, state: InvestigationState) -> list[EvidenceSource]:
        if state.missing_information:
            raise EvidenceConflict("Required evidence is missing.")
        sources = []
        for item in sorted(state.decision.required):
            row = state.evidence[item]
            spec = BY_ID[row["source_id"]]
            if spec.historical_version or spec.version != state.request.target:
                raise EvidenceConflict("Current facts require exact-version current API evidence.")
            sources.append(EvidenceSource(id=item, version=spec.version, url=spec.url + "#" + row["anchor"]))
        return sources


def lookup_documentation(index: Path, target: str, lookup: Lookup) -> list[dict]:
    """Select only approved exact-version signature or parameter/change passages."""
    if target not in TARGETS:
        raise ValueError("Unsupported lookup target.")
    lookup = Lookup.model_validate(lookup.model_dump())
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT passage_id AS id, source_id, version, symbol, module, section,
                url AS canonical_url, anchor, url || '#' || anchor AS url,
                text, verification, historical_version
            FROM passages WHERE version = ? AND symbol = ? AND
                ((? = 'lookup_signature' AND section = 'signature and behavior') OR
                 (? = 'lookup_change' AND section != 'signature and behavior'))
            ORDER BY passage_id
            """, (target, lookup.symbol, lookup.tool, lookup.tool)).fetchall()
    return [dict(row) for row in rows]


def fixed_lookup(state: InvestigationState, evidence: ReviewedEvidence) -> Lookup | None:
    if not state.missing_information:
        return None
    missing = [evidence.records[item] for item in sorted(state.missing_information)]
    row = missing[0]
    tool = "lookup_signature" if row["section_type"] == "signature" else "lookup_change"
    return Lookup(kind="lookup", tool=tool, symbol=row["symbol"])


def bounded_proposal(provider: GenerationProvider, context: ProviderContext, timeout: float,
                     executor: BoundedExecutor) -> str:
    value = executor.call(lambda: provider.propose(context, timeout), timeout)
    if not isinstance(value, str) or len(value) > 65536:
        raise ValueError("Invalid provider output.")
    return value


class InvestigationService:
    def __init__(self, index: Path = INDEX, *, provider: GenerationProvider | None = None,
                 provider_failure: str | None = None, strategy: Strategy = "fixed",
                 budget_seconds: float = 2.0, retrieve: Callable = search,
                 local_executor: BoundedExecutor = LOCAL_EXECUTOR,
                 provider_executor: BoundedExecutor = PROVIDER_EXECUTOR):
        if strategy not in {"none", "fixed", "adaptive"} or not 0 < budget_seconds <= 30:
            raise ValueError("Invalid investigation configuration.")
        if provider_failure not in {None, "provider_disabled", "provider_configuration_missing", "provider_configuration_invalid"}:
            raise ValueError("Invalid provider failure code.")
        self.index = index
        self.provider = provider
        self.provider_failure = provider_failure
        self.strategy = strategy
        self.budget_seconds = budget_seconds
        self.retrieve = retrieve
        self.local_executor = local_executor
        self.provider_executor = provider_executor
        try:
            self.reviewed = ReviewedEvidence()
        except (ValueError, OSError):
            self.reviewed = None

    @classmethod
    def from_environment(cls, index: Path = INDEX, *, strategy: Strategy = "fixed",
                         budget_seconds: float = 2.0, hosted_budget_seconds: float | None = None,
                         env: Mapping[str, str] | None = None):
        settings = root_environment(env)
        provider, failure = configured_provider(settings)
        if provider is not None:
            try:
                budget_seconds = (hosted_budget_seconds if hosted_budget_seconds is not None else
                                  float(settings.get("HOSTED_INVESTIGATION_BUDGET_SECONDS", "12")))
            except ValueError:
                raise ValueError("Invalid hosted investigation deadline configuration.") from None
        return cls(index, provider=provider, provider_failure=failure, strategy=strategy,
                   budget_seconds=budget_seconds)

    def _lookup(self, state: InvestigationState, lookup: Lookup) -> None:
        if not state.remaining_tools or perf_counter() >= state.deadline:
            raise ValueError("Lookup budget exhausted.")
        if lookup.symbol not in state.symbols:
            raise ValueError("Lookup symbol outside the investigation.")
        state.remaining_tools -= 1
        started = perf_counter()
        try:
            rows = self.local_executor.call(lambda: lookup_documentation(self.index, state.request.target, lookup),
                                            state.deadline - perf_counter())
        finally:
            state.lookup_ms += (perf_counter() - started) * 1000
        self.reviewed.add(state, rows)

    def _render(self, state: InvestigationState, request_id: str, mode: Mode) -> InvestigationResponse:
        decision = state.decision
        if decision.action and state.missing_information:
            decision = abstain("Insufficient exact-version evidence to validate the intended action.")
        status = "answer" if decision.action else "ask" if decision.question else "abstain"
        return InvestigationResponse(
            request_id=request_id, target=state.request.target, status=status, mode=mode,
            action=decision.action, claims=list(decision.claims),
            sources=self.reviewed.sources(state) if decision.action else [],
            question=decision.question, reason=decision.reason, check=decision.check,
            tool_calls=1 - state.remaining_tools,
        )

    def _accept(self, state: InvestigationState, proposal, local: InvestigationResponse) -> bool:
        if proposal.target != state.request.target or proposal.kind != local.status:
            return False
        if isinstance(proposal, AnswerProposal):
            return (proposal.action == local.action and
                    len(proposal.evidence_ids) == len(set(proposal.evidence_ids)) and
                    set(proposal.evidence_ids) == state.decision.required and
                    set(proposal.evidence_ids) <= state.evidence.keys())
        return True

    def _generate(self, state: InvestigationState, request_id: str) -> Mode:
        if self.provider is None:
            if self.provider_failure:
                state.fallback_reason = self.provider_failure
                return "fallback"
            return "local"
        for _ in range(2):
            remaining = state.deadline - perf_counter()
            if remaining <= 0:
                state.fallback_reason = "deadline_exhausted"
                break
            state.attempts += 1
            # The provider receives bounded, typed intent and reviewed public
            # evidence. Raw report text and unsupported prior values stay local.
            context = ProviderContext(state.request.target,
                                      state.request.prior if state.request.prior in TARGETS else None,
                                      state.decision.action.model_copy(deep=True),
                                      tuple(dict(row) for row in state.evidence.values()),
                                      state.symbols, state.remaining_tools if self.strategy == "adaptive" else 0)
            try:
                started = perf_counter()
                try:
                    raw = bounded_proposal(self.provider, context, remaining, self.provider_executor)
                except CapacityExhausted:
                    state.attempts -= 1
                    state.fallback_reason = "provider_capacity_exhausted"
                    state.proposal_outcomes.append(state.fallback_reason)
                    break
                finally:
                    state.provider_ms += (perf_counter() - started) * 1000
                if perf_counter() >= state.deadline:
                    raise TimeoutError
                try:
                    decoded = json.loads(raw)
                except ValueError:
                    state.fallback_reason = "invalid_json"
                    state.proposal_outcomes.append("invalid_json")
                    continue
                proposal = ProviderProposal.model_validate(decoded).proposal
                if isinstance(proposal, Lookup):
                    if self.strategy != "adaptive" or not state.remaining_tools or not state.missing_information:
                        raise ValueError("Lookup not permitted.")
                    self._lookup(state, proposal)
                    state.proposal_outcomes.append("lookup")
                    state.fallback_reason = "model_attempts_exhausted"
                    continue
                if self._accept(state, proposal, self._render(state, request_id, "local")):
                    state.proposal_outcomes.append("accepted")
                    state.fallback_reason = None
                    return "hosted"
                state.fallback_reason = "proposal_rejected"
            except EvidenceConflict:
                raise
            except TimeoutError:
                state.fallback_reason = "provider_timeout"
                state.proposal_outcomes.append("provider_timeout")
                break
            except ValidationError:
                state.fallback_reason = "invalid_schema"
            except ProviderError as exc:
                state.fallback_reason = exc.category
                state.proposal_outcomes.append(exc.category)
                if not exc.retry:
                    break
                continue
            except ValueError:
                state.fallback_reason = "invalid_tool_or_output"
            except (RuntimeError, OSError, sqlite3.Error):
                state.fallback_reason = "provider_or_lookup_failure"
            state.proposal_outcomes.append(state.fallback_reason)
        return "fallback"

    def run(self, request: InvestigationInput, *, request_id: str | None = None) -> InvestigationRun:
        request = InvestigationInput.model_validate(request.model_dump())
        started = perf_counter()
        state = InvestigationState(request, started + self.budget_seconds)
        request_id = request_id or uuid4().hex
        mode: Mode = "local"
        try:
            if self.reviewed is None:
                raise EvidenceConflict("Reviewed evidence is unavailable.")
            stage_started = perf_counter()
            try:
                retrieved = self.local_executor.call(lambda: self.retrieve(request.report, request.target, self.index),
                                                     state.deadline - perf_counter())
            finally:
                state.retrieval_ms = (perf_counter() - stage_started) * 1000
            if retrieved["status"] == "ask":
                state.decision = Decision(question=retrieved["question"])
            elif retrieved["status"] == "abstain":
                state.decision = abstain(retrieved["reason"])
            elif request.prior and not re.fullmatch(r"\d+\.\d+\.\d+", request.prior):
                state.decision = Decision(question="What exact previous scikit-learn version was used?")
            elif any(version != request.target for version in re.findall(
                    r"\bsklearn\.__version__\s*(?:==|=|:|is)\s*['\"]?(\d+\.\d+\.\d+)", request.report, re.IGNORECASE)):
                state.decision = Decision(question="What exact scikit-learn version is imported by the failing interpreter?")
            else:
                state.decision = decide(request)
                state.symbols = tuple(sorted({self.reviewed.records[item]["symbol"] for item in state.decision.required}))
                self.reviewed.add(state, retrieved["sources"])
            if perf_counter() >= state.deadline:
                state.fallback_reason = "deadline_exhausted"
                mode = "fallback"
            else:
                if self.strategy == "fixed":
                    lookup = fixed_lookup(state, self.reviewed)
                    if lookup:
                        self._lookup(state, lookup)
                if perf_counter() >= state.deadline:
                    state.fallback_reason = "deadline_exhausted"
                    mode = "fallback"
                elif state.decision.action:
                    mode = self._generate(state, request_id)
                elif self.provider_failure:
                    mode = "fallback"
                    state.fallback_reason = self.provider_failure
        except TimeoutError:
            if not state.decision.action:
                state.decision = abstain("The investigation time budget was exhausted.")
            state.fallback_reason = "deadline_exhausted"
            mode = "fallback"
        except (EvidenceConflict, OSError, ValueError, RuntimeError, sqlite3.Error):
            state.decision = abstain("The local evidence is unavailable or conflicts with the reviewed documentation.")
            state.fallback_reason = "evidence_unavailable_or_conflicting"
            mode = "fallback"
        response = self._render(state, request_id, mode)
        state.final_decision = response.status
        diagnostics = Diagnostics(request_id, request.target if request.target in TARGETS else None,
                                  state.decision.action.symbol if state.decision.action else None,
                                  response.status, mode, response.tool_calls, state.attempts,
                                  (perf_counter() - started) * 1000, state.retrieval_ms, state.lookup_ms,
                                  state.provider_ms, state.fallback_reason,
                                  tuple(state.proposal_outcomes))
        LOGGER.info("investigation %s", diagnostics)
        return InvestigationRun(response, diagnostics)

    def investigate(self, request: InvestigationInput) -> InvestigationResponse:
        return self.run(request).response
