"""reliacode: validated LLM content analysis."""

from importlib.metadata import PackageNotFoundError, version

from reliacode.anthropic_backend import AnthropicBackend
from reliacode.backends import (
    Backend,
    BackendError,
    FakeBackend,
    OpenAICompatibleBackend,
    RequestParameters,
    Response,
)
from reliacode.batches import BatchFailure, BatchInfo, BatchRun, code_in_batches
from reliacode.codebook import (
    Category,
    Codebook,
    Example,
    Variable,
    load_codebook,
    parse_codebook,
)
from reliacode.coding import CodingResult, CodingRun, Rule, code
from reliacode.errors import CodebookError, Problem
from reliacode.ledger import (
    Budget,
    BudgetError,
    Ledger,
    LedgerEntry,
    LedgerError,
    LedgerSummary,
    ModelPrice,
    PriceTable,
    read_ledger,
    summarize,
)
from reliacode.methods import MethodsText, methods_text
from reliacode.prevalence import (
    CodebookPrevalence,
    VariablePrevalence,
    codebook_prevalence,
    variable_prevalence,
)
from reliacode.reliability import (
    CodebookReliability,
    Codes,
    CodesError,
    VariableReliability,
    codebook_reliability,
    read_codes,
    variable_reliability,
)

try:
    #: The version of reliacode that is installed, as text, such as ``"0.1.0"``.
    __version__ = version("reliacode")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "AnthropicBackend",
    "Backend",
    "BackendError",
    "BatchFailure",
    "BatchInfo",
    "BatchRun",
    "Budget",
    "BudgetError",
    "Category",
    "Codebook",
    "CodebookError",
    "CodebookPrevalence",
    "CodebookReliability",
    "Codes",
    "CodesError",
    "CodingResult",
    "CodingRun",
    "Example",
    "FakeBackend",
    "Ledger",
    "LedgerEntry",
    "LedgerError",
    "LedgerSummary",
    "MethodsText",
    "ModelPrice",
    "OpenAICompatibleBackend",
    "PriceTable",
    "Problem",
    "RequestParameters",
    "Response",
    "Rule",
    "Variable",
    "VariablePrevalence",
    "VariableReliability",
    "__version__",
    "code",
    "code_in_batches",
    "codebook_prevalence",
    "codebook_reliability",
    "load_codebook",
    "methods_text",
    "parse_codebook",
    "read_codes",
    "read_ledger",
    "summarize",
    "variable_prevalence",
    "variable_reliability",
]
