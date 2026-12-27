"""Strict public investigation contract and bounded provider proposal types."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .sources import TARGETS


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class InvestigationInput(StrictModel):
    report: Annotated[str, Field(min_length=1, max_length=4000)]
    target: str | None = None
    prior: str | None = None

    @field_validator("report", "target", "prior")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Text must not be blank.")
        if value is not None:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("Text must contain valid Unicode.") from None
        return value


Symbol = Literal["mean_squared_error", "root_mean_squared_error", "OneHotEncoder", "AgglomerativeClustering"]
Mode = Literal["local", "hosted", "fallback"]
Status = Literal["answer", "ask", "abstain"]
Linkage = Literal["ward", "average", "complete", "single"]
Metric = Literal["euclidean", "manhattan", "cosine", "precomputed"]


class RenameArg(StrictModel):
    kind: Literal["rename_arg"] = "rename_arg"
    symbol: Symbol
    old: Literal["sparse", "affinity"]
    new: Literal["sparse_output", "metric"]
    value: StrictBool | Metric
    linkage: Linkage | None = None

    @model_validator(mode="after")
    def valid_rename(self):
        if self.symbol == "OneHotEncoder" and (self.old, self.new) == ("sparse", "sparse_output"):
            if type(self.value) is bool and self.linkage is None:
                return self
        if self.symbol == "AgglomerativeClustering" and (self.old, self.new) == ("affinity", "metric"):
            if self.value in ("euclidean", "manhattan", "cosine", "precomputed") and self.linkage:
                if self.linkage != "ward" or self.value == "euclidean":
                    return self
        raise ValueError("Unsupported argument rename or incompatible value.")


class ReplaceFunction(StrictModel):
    kind: Literal["replace_function"] = "replace_function"
    symbol: Literal["mean_squared_error"]
    new: Literal["root_mean_squared_error"]
    drop: list[Literal["squared"]]

    @field_validator("drop")
    @classmethod
    def only_squared(cls, value):
        if value != ["squared"]:
            raise ValueError("Expected removal of the squared keyword.")
        return value


class Explain(StrictModel):
    kind: Literal["explain"] = "explain"
    symbol: Symbol
    arguments: dict[Literal["squared", "sparse_output", "metric", "linkage"], StrictBool | Metric | Linkage] = Field(default_factory=dict)
    drop: list[Literal["squared"]] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_arguments(self):
        args = self.arguments
        if self.symbol == "mean_squared_error":
            if (not args and self.drop in ([], ["squared"])) or (
                    set(args) == {"squared"} and type(args["squared"]) is bool and not self.drop):
                return self
        elif self.symbol == "root_mean_squared_error" and not args and self.drop in ([], ["squared"]):
            return self
        elif self.symbol == "OneHotEncoder" and set(args) == {"sparse_output"} and type(args["sparse_output"]) is bool and not self.drop:
            return self
        elif self.symbol == "AgglomerativeClustering" and set(args) == {"metric", "linkage"} and not self.drop:
            if args["metric"] in ("euclidean", "manhattan", "cosine", "precomputed") and args["linkage"] in ("ward", "average", "complete", "single"):
                if args["linkage"] != "ward" or args["metric"] == "euclidean":
                    return self
        raise ValueError("Unsupported explanation parameters.")


Action = Annotated[RenameArg | ReplaceFunction | Explain, Field(discriminator="kind")]


class Claim(StrictModel):
    text: Annotated[str, Field(min_length=1)]
    evidence_ids: Annotated[list[str], Field(min_length=1)]


class EvidenceSource(StrictModel):
    id: str
    version: str
    url: str


class InvestigationResponse(StrictModel):
    request_id: Annotated[str, Field(min_length=1)]
    status: Status
    mode: Mode
    target: str | None
    action: Action | None
    claims: list[Claim]
    sources: list[EvidenceSource]
    question: str | None
    reason: str | None
    check: str | None
    tool_calls: Annotated[int, Field(ge=0, le=1)]

    @model_validator(mode="after")
    def consistent(self):
        if self.status == "answer":
            ids = {source.id for source in self.sources}
            cited = {item for claim in self.claims for item in claim.evidence_ids}
            if (self.target not in TARGETS or self.action is None or not self.check or
                    not self.check.strip() or not self.claims or not ids or cited != ids or
                    len(ids) != len(self.sources) or any(s.version != self.target for s in self.sources) or
                    self.question is not None or self.reason is not None):
                raise ValueError("Inconsistent answer fields.")
            if self.target == "1.3.2" and (isinstance(self.action, ReplaceFunction) or
                    self.action.symbol == "root_mean_squared_error" or
                    (isinstance(self.action, Explain) and self.action.drop)):
                raise ValueError("Action is incompatible with the older target.")
            if self.target == "1.8.0" and isinstance(self.action, Explain) and "squared" in self.action.arguments:
                raise ValueError("Action is incompatible with the newer target.")
        else:
            if self.action is not None or self.check is not None or self.claims or self.sources:
                raise ValueError("Nonanswers cannot contain actions or claims.")
            if self.status == "ask":
                if not self.question or self.question.count("?") != 1 or self.reason is not None:
                    raise ValueError("A clarification needs one question.")
            elif not self.reason or not self.reason.strip() or self.question is not None:
                raise ValueError("An abstention needs a reason.")
        return self


class Lookup(StrictModel):
    kind: Literal["lookup"]
    tool: Literal["lookup_signature", "lookup_change"]
    symbol: Symbol


class AnswerProposal(StrictModel):
    kind: Literal["answer"]
    target: str
    action: Action
    evidence_ids: Annotated[list[str], Field(min_length=1, max_length=8)]


class DeferProposal(StrictModel):
    kind: Literal["ask", "abstain"]
    target: str | None


class ProviderProposal(StrictModel):
    proposal: Annotated[Lookup | AnswerProposal | DeferProposal, Field(discriminator="kind")]
