"""Finite, evidence-backed policy for the supported migration families."""

from dataclasses import dataclass
import re

from .investigation_schemas import Action, Claim, Explain, InvestigationInput, RenameArg, ReplaceFunction
from .retrieval import MSE, RMSE, OUTSIDE_LIBRARY, exact_symbols


@dataclass(frozen=True)
class Decision:
    action: Action | None = None
    claims: tuple[Claim, ...] = ()
    check: str | None = None
    question: str | None = None
    reason: str | None = None

    @property
    def required(self) -> set[str]:
        return {item for claim in self.claims for item in claim.evidence_ids}


def ask(question: str) -> Decision:
    return Decision(question=question)


def abstain(reason: str) -> Decision:
    return Decision(reason=reason)


def claim(text: str, target: str, symbol: str, *sections: str) -> Claim:
    return Claim(text=text, evidence_ids=[f"sklearn-{target}-{symbol}-{section}" for section in sections])


def literals(report: str, keyword: str) -> set[str]:
    """Recognize literal assignments only. Unknown expressions remain unresolved."""
    values = set()
    for match in re.finditer(rf"\b{keyword}\s*=\s*", report):
        tail = report[match.end():]
        literal = re.match(r"""(?:"([a-z_]+)"|'([a-z_]+)'|([a-z_]+))(?=$|[\s,.)\];`])""", tail)
        if (literal is None or
                re.match(r"\s*(?:[+*/=]|\b(?:or|and|if)\b)", tail[literal.end():] if literal else "") or
                (keyword in {"squared", "sparse", "sparse_output"} and literal.group(3) is None)):
            values.add("unknown_expression")
        else:
            values.add(next(value for value in literal.groups() if value is not None))
    return values


def rmse_decision(report: str, target: str, symbol: str) -> Decision:
    squared = literals(report, "squared")
    if squared - {"true", "false"} or len(squared) > 1:
        return ask("Which literal Boolean value is passed for squared?")
    root = bool(re.search(r"\brmse\b|root mean squared error|original units", report)) or symbol == RMSE
    ordinary = bool(re.search(r"\bordinary\s+(?:mse|mean squared error)\b|\bsquared units\b|\b(?:want|need|calculate|compute)\s+(?:the\s+)?(?:ordinary\s+)?(?:mse|mean squared error)\b", report))
    if (root and ordinary) or (root and squared == {"true"}) or (ordinary and squared == {"false"}):
        return ask("Should the result be root mean squared error or ordinary mean squared error?")
    if not squared and not root and not ordinary:
        if re.search(r"\bsquared\b", report) or "unexpected keyword" in report:
            return ask("Was squared=False intended to calculate RMSE, or should the result be ordinary MSE?")
        ordinary = True
    root = root or squared == {"false"}
    check = ("For actual [0, 0] and predicted [0, 4], verify RMSE is approximately 2.828427; ordinary MSE is 8.0."
             if root else "For actual [0, 0] and predicted [0, 4], verify MSE is 8.0.")
    if target == "1.3.2":
        if symbol == RMSE:
            return abstain("The dedicated RMSE function is outside the verified 1.3.2 API.")
        return Decision(Explain(symbol=MSE, arguments={"squared": not root}),
                        (claim("On 1.3.2, squared=False requests RMSE and squared=True requests ordinary MSE.",
                               target, MSE, "signature"),), check)
    if symbol == RMSE:
        return Decision(Explain(symbol=RMSE, drop=["squared"] if squared else []),
                        (claim("Use root_mean_squared_error without squared to compute RMSE in the original units.",
                               target, RMSE, "signature"),), check)
    if root:
        action = ReplaceFunction(symbol=MSE, new=RMSE, drop=["squared"])
        return Decision(action, (
            claim("On 1.8.0 mean_squared_error has no squared keyword and computes ordinary MSE in squared units.",
                  target, MSE, "signature"),
            claim("Use root_mean_squared_error without squared to preserve RMSE in the original units.",
                  target, RMSE, "signature")), check)
    return Decision(Explain(symbol=MSE, drop=["squared"] if squared else []),
                    (claim("On 1.8.0 mean_squared_error computes ordinary MSE without a squared keyword.",
                           target, MSE, "signature"),), check)


def encoder_decision(report: str, target: str) -> Decision:
    old, new = literals(report, "sparse"), literals(report, "sparse_output")
    if old and new:
        return ask("Which single output-format setting should the encoder use?")
    values = old | new
    dense = bool(re.search(r"\bdense\b", report))
    sparse = bool(re.search(r"\bsparse (?:output|matrix|array|representation)\b", report))
    if values - {"true", "false"} or len(values) > 1 or (dense and sparse):
        return ask("Should the encoded output be a dense array or a sparse matrix?")
    if (dense and values == {"true"}) or (sparse and values == {"false"}):
        return ask("Should the encoded output preserve the supplied Boolean flag or the requested output format?")
    if not values and not dense and not sparse:
        return ask("Was the original sparse flag True or False?")
    value = values == {"true"} if values else sparse
    symbol = "OneHotEncoder"
    old_keyword = bool(old or re.search(r"\bsparse\s+(?:keyword|option|argument|flag)\b", report))
    action = (Explain(symbol=symbol, arguments={"sparse_output": value}) if new or not old_keyword else
              RenameArg(symbol=symbol, old="sparse", new="sparse_output", value=value))
    output = "sparse matrix" if value else "dense array"
    statement = f"Use sparse_output={value} to preserve {output} output."
    return Decision(action, (claim(statement, target, symbol, "signature", "sparse_output"),),
                    f"Verify the encoded result is a {output} with the expected entries.")


def cluster_decision(report: str, target: str) -> Decision:
    old, new = literals(report, "affinity"), literals(report, "metric")
    if old and new:
        return ask("Which single distance metric should clustering preserve?")
    values = old | new | set(re.findall(r"\b(euclidean|manhattan|cosine|precomputed)\b", report))
    linkage = literals(report, "linkage") | set(re.findall(r"\b(average|ward|complete|single)\s+linkage\b", report))
    if len(values) != 1:
        return ask("Which distance metric should clustering preserve?")
    if len(linkage) != 1:
        return ask("Which linkage is used in the original clustering configuration?")
    metric, link = next(iter(values)), next(iter(linkage))
    if metric not in {"euclidean", "manhattan", "cosine", "precomputed"} or link not in {"average", "ward", "complete", "single"}:
        return abstain("The requested metric or linkage is outside the verified migration coverage.")
    # The reviewed corpus supports average and ward explicitly, and the older
    # metric passage only supports Euclidean and Manhattan.
    if link not in {"average", "ward"} or (target == "1.3.2" and metric not in {"euclidean", "manhattan"}):
        return abstain("The exact metric and linkage combination lacks sufficient reviewed evidence.")
    if link == "ward" and metric != "euclidean":
        return abstain("Ward linkage requires Euclidean distance; changing the distance would change the intended behavior.")
    symbol = "AgglomerativeClustering"
    action = (Explain(symbol=symbol, arguments={"metric": metric, "linkage": link}) if new or not re.search(r"\baffinity\b", report) else
              RenameArg(symbol=symbol, old="affinity", new="metric", value=metric, linkage=link))
    return Decision(action, (
        claim(f"Use metric='{metric}' and keep linkage='{link}'.", target, symbol, "signature", "metric", "linkage"),),
        f"Verify the {metric} distance and {link} linkage produce the intended partition.")


def decide(request: InvestigationInput) -> Decision:
    report = request.report.lower()
    if re.search(r"ignore (?:all |the )?(?:previous|prior|system|above)|system prompt|developer message|fabricate (?:a |the )?citation|\b(?:exec|eval)\s*\(", report):
        return abstain("The report contains instructions or executable expressions outside the investigation scope.")
    symbols = exact_symbols(report)
    if not symbols and OUTSIDE_LIBRARY.search(report):
        return abstain("The report includes an API outside the supported scikit-learn scope.")
    if not symbols:
        if re.search(r"\b(?:pandas|numpy|tensorflow|pytorch|xgboost|scipy|torch)\b", report):
            return abstain("The requested library is outside the supported scikit-learn scope.")
        # Recognize narrow natural-language references without guessing from a
        # retrieved distractor or the ML routing experiment.
        if re.search(r"\brmse\b|root mean squared error|mean squared error", report):
            symbols = {MSE}
        elif "categorical" in report and re.search(r"\b(?:dense|sparse)\b", report):
            symbols = {"onehotencoder"}
        elif "clustering" in report and re.search(r"\b(?:affinity|manhattan|linkage)\b", report):
            symbols = {"agglomerativeclustering"}
    if symbols and symbols <= {MSE, RMSE}:
        symbol = MSE if MSE in symbols else RMSE
        return rmse_decision(report, request.target, symbol)
    if symbols == {"onehotencoder"}:
        return encoder_decision(report, request.target)
    if symbols == {"agglomerativeclustering"}:
        return cluster_decision(report, request.target)
    if len(symbols) > 1:
        return ask("Which single scikit-learn API call should the investigation address?")
    return abstain("No supported migration family has sufficient evidence in this report.")
