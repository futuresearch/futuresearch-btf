"""Offline research tools for Bench to the Future releases: search, read, forecast, score.

The stable API (see INTEGRATING.md): `Release` (questions, prompts, tool calls),
`schemas` (tool definitions for OpenAI, Anthropic or MCP), `ToolResult`, `ERROR_CODES`,
`UnknownQuestion`, `render` and `validate`; `futuresearch_btf.score.score` scores a run file.
"""

__version__ = "0.5.4"

# the module (not the function), so futuresearch_btf.score.score works after `import futuresearch_btf`;
# re-exported by the alias, not __all__
from . import score as score
from .corpus import QuestionView, Release, UnknownQuestion
from .prompt import render, validate
from .tools import ERROR_CODES, ToolResult, schemas

__all__ = [
    "ERROR_CODES",
    "QuestionView",
    "Release",
    "ToolResult",
    "UnknownQuestion",
    "__version__",
    "render",
    "schemas",
    "validate",
]
