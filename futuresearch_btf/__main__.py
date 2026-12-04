"""futuresearch_btf command line: questions, search, serve, serve-http, run, schemas, score."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from .tools import LATEST_TOOLSET, TOOLSETS

DATA_HELP = "the release directory"
TOOLSET_HELP = (
    f"tool definitions: {LATEST_TOOLSET} (default), 2 (as in 0.4.x) "
    "or 1 (as in 0.2.1 to 0.3.x)"
)


def _need(module: str, extra: str) -> None:
    """Exit with the install command when the optional dependency `module` is missing."""
    try:
        importlib.import_module(module)
    except ModuleNotFoundError:
        raise SystemExit(
            f'this command needs {module}: pip install "futuresearch-btf[{extra}]"'
        ) from None


def main() -> None:
    try:
        _main()
        sys.stdout.flush()
    except BrokenPipeError:
        # the reader closed the pipe early (e.g. `| head`): exit without a traceback
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)


def _main() -> None:
    ap = argparse.ArgumentParser(prog="python -m futuresearch_btf")
    sub = ap.add_subparsers(dest="cmd", required=True)

    qs = sub.add_parser("questions", help="list the question ids, types and questions")
    qs.add_argument("--data", type=Path, required=True, help=DATA_HELP)

    s = sub.add_parser(
        "search",
        help="run the search tool for one question, as a model would; one JSON line per result",
    )
    s.add_argument("--data", type=Path, required=True, help=DATA_HELP)
    s.add_argument("--question-id", required=True)
    s.add_argument("query")
    s.add_argument(
        "-k",
        type=int,
        default=10,
        help="max_results, as a model would send it (default 10, at most 50)",
    )
    s.add_argument(
        "--toolset",
        type=int,
        choices=sorted(TOOLSETS),
        default=LATEST_TOOLSET,
        help=TOOLSET_HELP,
    )

    v = sub.add_parser("serve", help="MCP server (stdio) for one question")
    v.add_argument("--data", type=Path, required=True, help=DATA_HELP)
    v.add_argument("--question-id", required=True)
    v.add_argument(
        "--out",
        type=Path,
        required=True,
        help="where submit_forecast writes the forecast JSON",
    )

    r = sub.add_parser("run", help="reference agent over LiteLLM")
    r.add_argument("--data", type=Path, required=True, help=DATA_HELP)
    r.add_argument(
        "--model",
        required=True,
        help="a LiteLLM model string, e.g. anthropic/claude-sonnet-5",
    )
    r.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSONL of forecasts; reruns skip finished questions",
    )
    r.add_argument(
        "--question-ids", nargs="+", help="default: every question in the release"
    )
    r.add_argument("--max-turns", type=int, default=30)
    r.add_argument(
        "--llm-kwargs",
        default="{}",
        help="JSON passed to litellm.completion, e.g. '{\"temperature\": 0}'",
    )
    r.add_argument(
        "--closed-book",
        action="store_true",
        help="no-research baseline: only submit_forecast, no search or reader",
    )
    r.add_argument(
        "--transcripts",
        type=Path,
        help="directory for each question's full conversation, as <question_id>.json",
    )
    r.add_argument(
        "--toolset",
        type=int,
        choices=sorted(TOOLSETS),
        default=LATEST_TOOLSET,
        help=TOOLSET_HELP,
    )
    r.add_argument(
        "--model-cutoff", help="the model's training data cutoff, recorded on each line"
    )

    h = sub.add_parser(
        "schemas", help="print the tool definitions for a function-calling API, as JSON"
    )
    h.add_argument(
        "--format",
        choices=["openai", "openai-responses", "anthropic", "mcp"],
        default="openai",
    )
    h.add_argument(
        "--toolset",
        type=int,
        choices=sorted(TOOLSETS),
        default=LATEST_TOOLSET,
        help=TOOLSET_HELP,
    )
    h.add_argument(
        "--closed-book",
        action="store_true",
        help="only submit_forecast (no research tools)",
    )
    h.add_argument(
        "--get-question",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="include get_question (default: only for --format mcp)",
    )

    w = sub.add_parser(
        "serve-http",
        help="HTTP server over the release: every question, JSON in and out",
    )
    w.add_argument("--data", type=Path, required=True, help=DATA_HELP)
    w.add_argument(
        "--host", default="127.0.0.1", help="default 127.0.0.1 (this machine only)"
    )
    w.add_argument(
        "--port", type=int, default=8765, help="default 8765; 0 picks a free port"
    )
    w.add_argument(
        "--token",
        help="require `Authorization: Bearer <token>` (default: $FUTURESEARCH_BTF_TOKEN)",
    )
    w.add_argument("--quiet", action="store_true", help="no per-request log lines")
    w.add_argument(
        "--window-endpoints",
        action="store_true",
        help="also serve POST /v1/search and /v1/read for any research window (trusted callers only)",
    )

    c = sub.add_parser("score", help="score a run file against the resolutions")
    c.add_argument("--data", type=Path, required=True, help=DATA_HELP)
    c.add_argument("--runs", type=Path, required=True)
    c.add_argument(
        "--json",
        action="store_true",
        help="print the per-question table as JSON instead of the summary",
    )

    a = ap.parse_args()
    if a.cmd in ("search", "serve") and getattr(a, "question_id", None):
        from .corpus import Release, UnknownQuestion

        try:
            Release(a.data).question(a.question_id)
        except UnknownQuestion:
            raise SystemExit(
                f"no question {a.question_id!r} in {a.data}; "
                f"`python -m futuresearch_btf questions --data {a.data}` lists them"
            ) from None
    if a.cmd == "questions":
        from .corpus import Release

        qs = Release(a.data).questions[["question_id", "question_type", "question"]]
        for qid, qtype, text in qs.itertuples(index=False):
            print(f"{qid}\t{qtype}\t{text[:100]}")
    elif a.cmd == "search":
        from .corpus import Release

        # through call_tool, so the command shows what a model gets from `search` in that toolset
        # (toolset 3 reads site: as a filter); one whole result per line instead of one JSON list
        res = Release(a.data).call_tool(
            a.question_id,
            "search",
            {"query": a.query, "max_results": a.k},
            toolset=a.toolset,
        )
        if res.is_error:
            print(res.text)
            raise SystemExit(1)
        for hit in res.output:
            print(json.dumps(hit, default=str, ensure_ascii=False))
    elif a.cmd == "serve":
        _need("mcp", "mcp")
        from .server import serve

        serve(a.data, a.question_id, a.out)
    elif a.cmd == "serve-http":
        from .http_server import serve_http

        serve_http(a.data, a.host, a.port, a.token, a.quiet, a.window_endpoints)
    elif a.cmd == "run":
        _need("litellm", "agent")
        from .agent import run

        run(
            a.data,
            a.model,
            a.out,
            a.question_ids,
            a.max_turns,
            json.loads(a.llm_kwargs),
            a.closed_book,
            a.transcripts,
            a.toolset,
            a.model_cutoff,
        )
    elif a.cmd == "schemas":
        from .tools import schemas

        print(
            json.dumps(
                schemas(
                    a.format,
                    closed_book=a.closed_book,
                    get_question=a.get_question,
                    toolset=a.toolset,
                ),
                indent=2,
            )
        )
    elif a.cmd == "score":
        from .score import score

        df = score(a.data, a.runs, echo=not a.json)
        if a.json:
            print(df.to_json(orient="records"))


if __name__ == "__main__":
    main()
