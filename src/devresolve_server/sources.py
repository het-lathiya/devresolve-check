"""Explicit versioned documentation allowlist and stable source identities."""

from dataclasses import dataclass


TARGETS = ("1.3.2", "1.8.0")


@dataclass(frozen=True)
class Source:
    version: str
    module: str
    symbol: str
    parameters: tuple[str, ...] = ()
    historical_version: str = ""
    note_term: str = ""

    @property
    def qualified(self) -> str:
        return f"sklearn.{self.module}.{self.symbol}"

    @property
    def id(self) -> str:
        suffix = f"-release-{self.historical_version}" if self.historical_version else ""
        return f"sklearn-{self.version}-{self.symbol}{suffix}"

    @property
    def url(self) -> str:
        base = f"https://scikit-learn.org/{self.version.rsplit('.', 1)[0]}/"
        if self.historical_version:
            return f"{base}whats_new/v{self.historical_version}.html"
        return f"{base}modules/generated/{self.qualified}.html"

    @property
    def sections(self) -> tuple[str, ...]:
        if self.historical_version:
            return ("change",)
        # The older MSE summary already covers its squared parameter.
        if self.symbol == "mean_squared_error":
            return ("signature",)
        return ("signature", *self.parameters)


SOURCES = (
    Source("1.3.2", "metrics", "mean_squared_error", ("squared",)),
    Source("1.8.0", "metrics", "mean_squared_error"),
    Source("1.8.0", "metrics", "root_mean_squared_error"),
    Source("1.3.2", "preprocessing", "OneHotEncoder", ("sparse", "sparse_output")),
    Source("1.8.0", "preprocessing", "OneHotEncoder", ("sparse_output",)),
    Source("1.3.2", "cluster", "AgglomerativeClustering", ("affinity", "metric", "linkage")),
    Source("1.8.0", "cluster", "AgglomerativeClustering", ("metric", "linkage")),
    Source("1.8.0", "metrics", "mean_absolute_error"),
    Source("1.8.0", "preprocessing", "OrdinalEncoder"),
    Source("1.8.0", "cluster", "KMeans"),
    Source("1.3.2", "preprocessing", "OneHotEncoder", historical_version="1.2", note_term="sparse_output"),
    Source("1.8.0", "metrics", "mean_squared_error", historical_version="1.4", note_term="squared"),
)
BY_ID = {source.id: source for source in SOURCES}
EXPECTED_IDS = {f"{source.id}-{section}" for source in SOURCES for section in source.sections}
SYMBOL_MODULES = {source.symbol.casefold(): source.module for source in SOURCES}
