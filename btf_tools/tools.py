"""The research tools as data, their definitions for any harness, and one dispatcher that runs them.

`schemas(format)` returns the tool definitions in the shape a function-calling API takes
(OpenAI Chat Completions, OpenAI Responses, Anthropic or MCP). `call_tool(release, question_id,
name, args)` runs one tool call for one question and returns a `ToolResult`. Both read the same
specs, and the reference agent and the MCP server use them too, so the definitions a model sees
cannot drift between harnesses.

Tools come in numbered toolsets, each frozen once released, so a run can be repeated exactly:

- toolset 1 is what btf_tools 0.2.1 to 0.3.x offered, byte for byte.
- toolset 2 (0.4.0) adds reading a page by URL, an optional `cited_doc_ids` on
  `submit_forecast`, refusals the model can act on (a missing query, a string cdf), the list of
  tools in the unknown-tool message, and tool results without \\u escapes for non-ASCII text.
  The first BTF-3 open runs used it.
- toolset 3 (the default; as it is from 0.5.4, the first public version) fixes friction seen in those
  runs: `search` says what the corpus holds (`CORPUS_NOTE`), takes plain words and reads
  `site:<domain>` as a filter on the page's host (`site_filter`; quoted phrases and OR stay
  words); `read_page` says links may not be in the corpus, and its refusal of a missing URL says
  to search for the page instead (links in question backgrounds often point to pages that are not
  openly licensed); `read_page` reads a shortened or slightly mistyped doc_id as the one visible
  id it matches (`QuestionView.resolve_doc_id`); and `submit_forecast` keeps only cited ids that
  name a visible page, recording the rest as `invalid_cited_doc_ids` (never shown to the model,
  and never a reason to refuse the forecast).

The research window comes only from the question behind `question_id`. No argument names a date
or another question, so no tool call can widen what a question sees.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .prompt import as_numbers, render, validate

if TYPE_CHECKING:
    from .corpus import Release

#: Machine-readable reasons a call did not do what was asked. Never part of what the model is
#: shown (`ToolResult.output`), so adding codes does not change any prompt.
ERROR_CODES = (
    "bad_arguments",
    "unknown_tool",
    "tool_not_offered",
    "not_visible",
    "invalid_forecast",
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    #: JSON Schema of the arguments
    parameters: dict
    #: research tools are left out of closed-book runs
    research: bool = False


_GET_QUESTION = ToolSpec(
    "get_question",
    "Today's date, the question to forecast, its background, resolution criteria and answer format.",
    {"type": "object", "properties": {}},
)
_SEARCH = ToolSpec(
    "search",
    "Search web pages captured on or before today. Returns doc_id, title, url, date_scraped and a snippet.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "description": "1-50, default 10"},
        },
        "required": ["query"],
    },
    research=True,
)

TOOLSETS: dict[int, tuple[ToolSpec, ...]] = {
    1: (
        _GET_QUESTION,
        _SEARCH,
        ToolSpec(
            "read_page",
            "Read one page (20,000 characters) of a document's text. The result says how many pages there are.",
            {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "page": {"type": "integer", "description": "1-based, default 1"},
                },
                "required": ["doc_id"],
            },
            research=True,
        ),
        ToolSpec(
            "submit_forecast",
            "Submit the final forecast once: `probability` for a binary question, `cdf` (five values) for a numeric one.",
            {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string"},
                    "probability": {"type": "number"},
                    "cdf": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["rationale"],
            },
        ),
    ),
    2: (
        _GET_QUESTION,
        _SEARCH,
        ToolSpec(
            "read_page",
            "Read one page (20,000 characters) of a document's text, by the doc_id from a search result or by "
            "its URL. The result says how many pages there are.",
            {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "from a search result"},
                    "url": {
                        "type": "string",
                        "description": "the page's URL, instead of a doc_id",
                    },
                    "page": {"type": "integer", "description": "1-based, default 1"},
                },
            },
            research=True,
        ),
        ToolSpec(
            "submit_forecast",
            "Submit the final forecast once: `probability` for a binary question, `cdf` (five values) for a numeric one.",
            {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string"},
                    "probability": {"type": "number"},
                    "cdf": {"type": "array", "items": {"type": "number"}},
                    "cited_doc_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "doc_ids of the pages the forecast relies on",
                    },
                },
                "required": ["rationale"],
            },
        ),
    ),
}
#: What toolset 3's `search` tells a model about the corpus: what is missing and what news there is,
#: with named examples. The outlets named as absent have no page in the BTF-3 open release (checked
#: 2026-11-06), nor can an openly licensed release hold them; the ones named as present say "may".
CORPUS_NOTE = (
    "The pages are only ones whose licences let them be shared freely, mostly from governments, "
    "courts, international bodies and Wikipedia. Most news outlets are not here: there is nothing "
    "from Reuters, the Associated Press, Bloomberg, The New York Times or Politico, for example, "
    "and nothing behind a paywall. There may be some openly licensed news, from sources such as "
    "Voice of America, and official press releases, such as the White House's and the State "
    "Department's."
)
_CITED_DOC_IDS = {
    "type": "array",
    "items": {"type": "string"},
    "description": "doc_ids of the pages the forecast relies on",
}
TOOLSETS[3] = (
    _GET_QUESTION,
    ToolSpec(
        "search",
        "Search web pages captured on or before today. "
        + CORPUS_NOTE
        + " Write plain words, and add site: with a domain (e.g. site:congress.gov) to search only "
        "that site. The search matches words, not exact phrases, and reads quotes and OR as ordinary "
        "text. Returns doc_id, title, url, date_scraped and a snippet.",
        _SEARCH.parameters,
        research=True,
    ),
    ToolSpec(
        "read_page",
        "Read one page (20,000 characters) of a document's text, by the doc_id from a search result or by "
        "its URL. The result says how many pages there are. The corpus holds only openly licensed pages, "
        "so a link, for example one in the question, may not be in it: then search for the page's title "
        "or subject instead.",
        {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "from a search result, copied exactly",
                },
                "url": {
                    "type": "string",
                    "description": "the page's URL, instead of a doc_id",
                },
                "page": {"type": "integer", "description": "1-based, default 1"},
            },
        },
        research=True,
    ),
    ToolSpec(
        "submit_forecast",
        "Submit the final forecast once: `probability` for a binary question, `cdf` (five values) for a numeric one.",
        {
            "type": "object",
            "properties": {
                "rationale": {"type": "string"},
                "probability": {"type": "number"},
                "cdf": {"type": "array", "items": {"type": "number"}},
                "cited_doc_ids": _CITED_DOC_IDS,
            },
            "required": ["rationale"],
        },
    ),
)
#: Toolset 3 reads `site:<domain>` in a search query as a filter (the page's host is the domain or a
#: subdomain of it), not as words. Several mean any of them; one may follow a bracket or quote.
#: `-site:` and `site:` glued to another word stay words.
SITE = re.compile(r"(?<![^\s(\[\"'])site:([^\s)\]\"']+)", re.IGNORECASE)


def site_filter(query: str) -> tuple[str, list[str]]:
    """(the query's words without its site: terms, the domains they name), as toolset 3 reads them.
    `site:https://www.fcc.gov/news` names fcc.gov."""
    domains = []
    for raw in SITE.findall(query):
        d = re.sub(
            r"^[a-z][a-z0-9+.-]*://", "", raw.strip("\"'()[]<>,;"), flags=re.IGNORECASE
        )
        d = d.split("/")[0].split("?")[0].split("#")[0].split(":")[0].strip(".").lower()
        d = d.removeprefix("www.")
        if d and d not in domains:
            domains.append(d)
    return SITE.sub(" ", query).strip(), domains


#: Toolset 3's refusal of a URL the question cannot read: the window-blind refusal (the same
#: whether the corpus has no copy or only copies outside the window), plus what to do instead.
NOT_IN_CORPUS = (
    "The corpus holds only openly licensed pages, so many links (news sites especially) are not "
    "in it: search for the page's title or subject instead."
)
#: Toolset 3's refusal of a doc_id that names no visible page, even read leniently.
NO_SUCH_DOC_ID = (
    "copy the doc_id exactly as a search result gave it, or read the page by its url"
)
LATEST_TOOLSET = max(TOOLSETS)
#: The latest toolset's specs (what the MCP server and the examples offer).
TOOL_SPECS: tuple[ToolSpec, ...] = TOOLSETS[LATEST_TOOLSET]

Format = Literal["openai", "openai-responses", "anthropic", "mcp"]
FORMATS = ("openai", "openai-responses", "anthropic", "mcp")


def _specs(toolset: int) -> tuple[ToolSpec, ...]:
    if toolset not in TOOLSETS:
        raise ValueError(f"unknown toolset {toolset!r}: use one of {sorted(TOOLSETS)}")
    return TOOLSETS[toolset]


def offered(
    *,
    closed_book: bool = False,
    get_question: bool = False,
    toolset: int = LATEST_TOOLSET,
) -> list[ToolSpec]:
    """The tools a run offers: `schemas` advertises exactly these and `call_tool` serves only these."""
    return [
        s
        for s in _specs(toolset)
        if (s.name != "get_question" or get_question)
        and not (closed_book and s.research)
    ]


def schemas(
    format: Format = "openai",
    *,
    closed_book: bool = False,
    get_question: bool | None = None,
    toolset: int = LATEST_TOOLSET,
) -> list[dict]:
    """Tool definitions for a function-calling API.

    `openai`: Chat Completions `tools` entries. `openai-responses`: Responses API `tools` entries.
    `anthropic`: Messages API `tools` entries. `mcp`: MCP `tools/list` entries. `get_question` is
    offered by default only for `mcp`, since in the others the question goes in the prompt
    (`Release.prompt`). `closed_book` leaves only `submit_forecast` (and `get_question` if
    offered). `toolset` picks a frozen set of definitions (see the module docstring).
    """
    if format not in FORMATS:
        raise ValueError(f"unknown format {format!r}: use one of {', '.join(FORMATS)}")
    gq = (format == "mcp") if get_question is None else get_question
    out = []
    for s in offered(closed_book=closed_book, get_question=gq, toolset=toolset):
        params = copy.deepcopy(s.parameters)
        if closed_book and "cited_doc_ids" in params["properties"]:
            del params["properties"][
                "cited_doc_ids"
            ]  # no pages to cite, so do not invite ids
        if format == "openai":
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": s.name,
                        "description": s.description,
                        "parameters": params,
                    },
                }
            )
        elif format == "openai-responses":
            # strict false: the Responses API treats a missing `strict` as true, and these
            # schemas have optional fields
            out.append(
                {
                    "type": "function",
                    "name": s.name,
                    "description": s.description,
                    "parameters": params,
                    "strict": False,
                }
            )
        elif format == "anthropic":
            out.append(
                {"name": s.name, "description": s.description, "input_schema": params}
            )
        else:
            out.append(
                {"name": s.name, "description": s.description, "inputSchema": params}
            )
    return out


@dataclass(frozen=True)
class ToolResult:
    """What one tool call returned.

    `output` is what to show the model: a list of search results, a page, a string, or
    `{"error": ...}` when the call was refused. `text` is the same as a string, ready for a
    tool-result message. `code` says why a call was refused (one of `ERROR_CODES`, None when it
    worked). `forecast` is set when `submit_forecast` accepted a forecast, ready for the forecast
    file: `question_id`, `probability`, `cdf` and `rationale`, plus `cited_doc_ids` from toolset 2
    and, from toolset 3, `invalid_cited_doc_ids` when some citations named no visible page.
    """

    name: str
    output: dict | list | str
    code: str | None = None
    forecast: dict | None = None
    # toolset 1 escapes non-ASCII characters in `text` (as 0.2.1 did); later toolsets do not
    _ensure_ascii: bool = field(default=False, repr=False, compare=False)

    @property
    def is_error(self) -> bool:
        return self.code is not None

    @property
    def text(self) -> str:
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, default=str, ensure_ascii=self._ensure_ascii)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "ok": self.code is None,
            "code": self.code,
            "output": self.output,
            "forecast": self.forecast,
        }


def _str(a: dict, key: str) -> str | None:
    # str(x), as 0.2.1 read these; None when even that fails (deep nesting, huge integers)
    try:
        return str(a.get(key, ""))
    except (RecursionError, ValueError):
        return None


def _int(a: dict, key: str, default: int) -> int | None:
    # int(x or default), exactly as 0.2.1 read these, so a missing value or 0 means the default
    # and 3.7 or "5" are truncated; None when the value cannot be read as an integer at all
    try:
        return int(a.get(key) or default)
    except (TypeError, ValueError, OverflowError):  # Overflow: 1e400, Infinity
        return None


#: Deeper values are refused before `json.dumps` sees them. Whether dumps runs out of stack on a
#: deep value depends on the platform's stack size (Python 3.14 on Linux encoded a 100,000-deep list
#: that macOS refused), so the limit is a fixed depth, the same everywhere.
MAX_DEPTH = 100


def _too_deep(x: object, limit: int = MAX_DEPTH) -> bool:
    stack = [(x, 1)]
    while stack:
        v, depth = stack.pop()
        if isinstance(v, (dict, list, tuple)):
            if depth > limit:
                return True
            stack.extend(
                (w, depth + 1) for w in (v.values() if isinstance(v, dict) else v)
            )
    return False


def _jsonable(x: object) -> bool:
    if _too_deep(x):
        return False
    try:
        json.dumps(x)
    except (RecursionError, ValueError, TypeError):
        return False
    return True


def call_tool(
    rel: Release,
    question_id: str,
    name: str,
    args: Mapping | str | None = None,
    *,
    closed_book: bool = False,
    get_question: bool = False,
    toolset: int = LATEST_TOOLSET,
) -> ToolResult:
    """Run one tool call for one question.

    `args` is the call's arguments as a mapping or as the JSON string a model sent (None or ""
    mean none). Nothing a model can send raises: a bad call comes back as a `ToolResult` whose
    `output` is `{"error": ...}` and whose `code` says why. Raises `UnknownQuestion` for a
    question id the release does not have, ValueError for an unknown `toolset`, and TypeError if
    `args` is neither a mapping, a string nor None (harness bugs, not model ones). The call
    records nothing: turn limits, research budgets and what to do after a forecast is accepted
    are the harness's to decide. Serve with the same `toolset`, `closed_book` and `get_question`
    you passed to `schemas`.
    """
    v1 = toolset == 1
    v3 = toolset >= 3
    specs = {s.name: s for s in _specs(toolset)}
    q = rel.question(question_id)

    def refused(n: str, code: str, message: str) -> ToolResult:
        return ToolResult(n, {"error": message}, code, _ensure_ascii=v1)

    def ok(
        n: str, output, code: str | None = None, forecast: dict | None = None
    ) -> ToolResult:
        return ToolResult(n, output, code, forecast, _ensure_ascii=v1)

    if args is None or args == "":
        a: object = {}
    elif isinstance(args, str):
        try:
            a = json.loads(args)
        except (
            ValueError,
            RecursionError,
        ) as e:  # JSONDecodeError, huge integers, deep nesting
            return refused(name, "bad_arguments", f"arguments are not valid JSON: {e}")
    elif isinstance(args, Mapping):
        a = dict(args)
    else:
        raise TypeError(
            f"args must be a mapping, a JSON string or None, not {type(args).__name__}"
        )

    # which tool before what arguments: an unknown or unoffered tool is refused as such whatever
    # its arguments, as the 0.2.1 agent did
    served = [
        s.name
        for s in offered(
            closed_book=closed_book, get_question=get_question, toolset=toolset
        )
    ]
    if not isinstance(name, str):
        name = str(name)[:100]
    if closed_book and name in specs and specs[name].research:
        return refused(name, "tool_not_offered", f"there is no {name} tool in this run")
    if name not in served:
        msg = f"unknown tool {name!r}" + (
            "" if v1 else f"; the tools are: {', '.join(served)}"
        )
        return refused(name, "unknown_tool", msg)
    if not isinstance(a, dict):
        return refused(name, "bad_arguments", "arguments must be a JSON object")

    if name == "search":
        k = _int(a, "max_results", 10)
        if v1:
            query = _str(a, "query")
            if query is None:
                return refused(name, "bad_arguments", "`query` must be a string")
        else:
            query = a.get("query")
            if not isinstance(query, str) or not query.strip():
                return refused(
                    name,
                    "bad_arguments",
                    "`query` (a string of search words) is required",
                )
        if k is None:
            return refused(name, "bad_arguments", "`max_results` must be an integer")
        if v3:
            words, domains = site_filter(query)
            if domains:
                if not re.search(r"\w", words):
                    return refused(
                        name,
                        "bad_arguments",
                        "add search words to `query`, not only site:",
                    )
                return ok(name, rel.view(question_id).search(words, k, domains=domains))
        return ok(name, rel.view(question_id).search(query, k))

    if name == "read_page":
        page = _int(a, "page", 1)
        view = rel.view(question_id)  # only search and read_page need the corpus
        if v1:
            doc_id = _str(a, "doc_id")
            if doc_id is None:
                return refused(name, "bad_arguments", "`doc_id` must be a string")
            if page is None:
                return refused(name, "bad_arguments", "`page` must be an integer")
            out = view.read_page(doc_id, page)
        else:
            doc_id, url = a.get("doc_id"), a.get("url")
            for key, value in (("doc_id", doc_id), ("url", url)):
                if value is not None and not isinstance(value, str):
                    return refused(name, "bad_arguments", f"`{key}` must be a string")
            if page is None:
                return refused(name, "bad_arguments", "`page` must be an integer")
            by_url = False
            if doc_id and doc_id.strip():
                doc_id = doc_id.strip()
                # a URL put in doc_id (a common slip) is read as the URL it is
                if doc_id not in view.visible and doc_id.lower().startswith(
                    ("http://", "https://")
                ):
                    out, by_url = view.read_url(doc_id, page), True
                elif v3 and doc_id not in view.visible:
                    # toolset 3: a shortened or slightly mistyped id reads the one page it matches
                    found = view.resolve_doc_id(doc_id)
                    if found is not None:
                        out = view.read_page(found, page)
                    else:
                        out = view.read_page(doc_id, page)
                        out = {"error": f"{out['error']}: {NO_SUCH_DOC_ID}"}
                else:
                    out = view.read_page(doc_id, page)
            elif url and url.strip():
                out, by_url = view.read_url(url, page), True
            else:
                return refused(
                    name,
                    "bad_arguments",
                    "give `doc_id` (from a search result) or `url`",
                )
            if v3 and by_url and "error" in out:
                out = {"error": f"{out['error']}. {NOT_IN_CORPUS}"}
        return ok(name, out, "not_visible" if "error" in out else None)

    if name == "submit_forecast":
        raw_cdf = a.get("cdf")
        probability, cdf = as_numbers(a.get("probability"), raw_cdf)
        err = validate(q, probability, cdf)
        if (
            err
            and not v1
            and q["question_type"] == "numeric"
            and isinstance(raw_cdf, str)
        ):
            err = "`cdf` must be a list of five numbers, not a string"
        if not err and not _jsonable(
            a.get("rationale")
        ):  # it goes into the forecast file
            err = "`rationale` must be text"
        cited = None
        if not v1 and not closed_book:  # a closed-book run has no pages to cite
            cited = a.get("cited_doc_ids")
            if cited is not None and not (
                isinstance(cited, list) and all(isinstance(c, str) for c in cited)
            ):
                err = err or "`cited_doc_ids` must be a list of doc_id strings"
        if err:
            return refused(name, "invalid_forecast", err)
        forecast = {
            "question_id": question_id,
            "probability": probability,
            "cdf": cdf,
            "rationale": a.get("rationale"),
        }
        if not v1:
            forecast["cited_doc_ids"] = cited
            # not shown to the model: labels the forecast file line
            forecast["toolset"] = toolset
        if v3 and cited:
            # toolset 3: keep only citations that name a page this question can see (read as
            # read_page reads ids and URLs); the rest are recorded, never a reason to refuse
            view = rel.view(question_id)
            keep: list[str] = []
            bad: list[str] = []
            for c in cited:
                s = c.strip()
                if len(s) > 2_000:
                    found = None
                elif s.lower().startswith(("http://", "https://")):
                    found = view.resolve_url(s)
                else:
                    found = view.resolve_doc_id(s)
                if found is None:
                    bad.append(c)
                elif found not in keep:
                    keep.append(found)
            forecast["cited_doc_ids"] = keep
            if bad:
                forecast["invalid_cited_doc_ids"] = bad
        return ok(name, "forecast recorded", forecast=forecast)

    # get_question
    return ok(name, f"Today is {str(q['present_date'])[:10]}.\n\n{render(q)[1]}")
