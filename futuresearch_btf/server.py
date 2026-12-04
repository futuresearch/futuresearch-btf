"""MCP server over one question's corpus, for any agent harness that speaks MCP.

    python -m futuresearch_btf serve --data <release dir> --question-id <id> --out forecast.json

Tools: `get_question`, `search`, `read_page`, `submit_forecast`, with the descriptions in
`tools.TOOL_SPECS` and every call run through `Release.call_tool`, so they behave exactly as in
any other harness. The forecast is written to `--out` (the last valid submission wins). One
server serves one question, so a harness cannot read pages outside that question's window by
mistake.
"""

# No `from __future__ import annotations` here: MCP reads the tool signatures, and the
# Annotated descriptions refer to names local to build_server, which string annotations lose.
import importlib
import json
from pathlib import Path
from typing import Annotated, cast

from .corpus import Release
from .tools import TOOL_SPECS


def _server_class():
    """mcp 2.x renamed FastMCP to MCPServer; the decorator and run() are the same in both.

    Imported by name because mcp is an optional dependency (pip install futuresearch-btf[mcp]).
    """
    try:
        return importlib.import_module("mcp.server.mcpserver").MCPServer
    except ImportError:
        return importlib.import_module("mcp.server.fastmcp").FastMCP


def build_server(data: Path, question_id: str, out: Path):
    from pydantic import Field  # a dependency of mcp

    rel = Release(data)
    system, _ = rel.prompt(question_id)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mcp = _server_class()("btf-tools", instructions=system)
    desc = {s.name: s.description for s in TOOL_SPECS}
    params = {s.name: s.parameters["properties"] for s in TOOL_SPECS}

    def run(name: str, args: dict):
        result = rel.call_tool(
            question_id,
            name,
            {k: v for k, v in args.items() if v is not None},
            get_question=True,
        )
        if result.forecast is not None:
            out.write_text(json.dumps(result.forecast))
        return result

    @mcp.tool(name="get_question", description=desc["get_question"])
    def get_question() -> str:
        return cast(str, run("get_question", {}).output)

    @mcp.tool(name="search", description=desc["search"])
    def search(
        query: str,
        max_results: Annotated[
            int, Field(description=params["search"]["max_results"]["description"])
        ] = 10,
    ) -> list[dict] | dict:  # dict: a refusal ({"error": ...}) the model can act on
        return cast(
            "list[dict] | dict",
            run("search", {"query": query, "max_results": max_results}).output,
        )

    rp, sf = params["read_page"], params["submit_forecast"]

    @mcp.tool(name="read_page", description=desc["read_page"])
    def read_page(
        doc_id: Annotated[
            str | None, Field(description=rp["doc_id"]["description"])
        ] = None,
        url: Annotated[str | None, Field(description=rp["url"]["description"])] = None,
        page: Annotated[int, Field(description=rp["page"]["description"])] = 1,
    ) -> dict:
        return cast(
            dict, run("read_page", {"doc_id": doc_id, "url": url, "page": page}).output
        )

    # strict: JSON true/false and numeric strings are not probabilities (call_tool agrees on bools)
    Number = Annotated[float, Field(strict=True)]

    @mcp.tool(name="submit_forecast", description=desc["submit_forecast"])
    def submit_forecast(
        rationale: str,
        probability: Number | None = None,  # pyright: ignore[reportInvalidTypeForm]
        cdf: list[Number] | None = None,  # pyright: ignore[reportInvalidTypeForm]
        cited_doc_ids: Annotated[
            list[str] | None, Field(description=sf["cited_doc_ids"]["description"])
        ] = None,
    ) -> str:
        result = run(
            "submit_forecast",
            {
                "rationale": rationale,
                "probability": probability,
                "cdf": cdf,
                "cited_doc_ids": cited_doc_ids,
            },
        )
        if result.is_error:
            return f"rejected: {cast(dict, result.output)['error']}"
        return "forecast recorded"

    return mcp


def serve(data: Path, question_id: str, out: Path) -> None:
    build_server(data, question_id, out).run()
