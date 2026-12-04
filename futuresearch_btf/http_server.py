"""A local HTTP server over a downloaded release: one process, every question, JSON in and out.

    python -m futuresearch_btf serve-http --data <release> [--host 127.0.0.1] [--port 8765] [--window-endpoints]

For harnesses not written in Python, and for agents running in separate containers. It uses only
the standard library (a threaded `http.server`), so it needs nothing beyond the core install.

Two kinds of endpoint:

- **Per question**, for a harness serving a model: `GET /v1/questions`, `GET /v1/prompt`,
  `GET /v1/tools`, `POST /v1/call`. The window comes from the question, exactly as
  `Release.call_tool`. This is the only kind a model's container should be able to reach.
- **Per window** (`POST /v1/search`, `POST /v1/read`), off unless `--window-endpoints`: for
  trusted integrations that carry a research window instead of a question id. Whoever calls them
  chooses the window, so they can read pages captured after a question's present date.

Answers are never served: `/v1/questions` serves an allow-list of columns, without `resolution`
or `resolution_explanation`.

Status codes are for harness mistakes (400 bad request, 401 missing or wrong token, 403 window
endpoints off, 404 unknown path or question, 405 wrong method, 411 no Content-Length, 413 body too
large); a model's mistake inside `/v1/call` is a 200 with `"ok": false`, as `ToolResult.to_dict()`.
Set a token (`$FUTURESEARCH_BTF_TOKEN`, or `--token`) to require `Authorization: Bearer <token>` on every
endpoint except `/v1/health`.
"""

from __future__ import annotations

import errno
import hmac
import json
import math
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .corpus import Release, UnknownQuestion
from .tools import FORMATS, LATEST_TOOLSET, TOOLSETS, ToolResult, schemas

MAX_BODY = 2 * 1024 * 1024
#: The question columns /v1/questions serves; everything else (the answer above all) stays out.
PUBLIC_COLUMNS = (
    "question_id",
    "question_type",
    "question",
    "background",
    "resolution_criteria",
    "present_date",
    "date_cutoff_start",
    "date_cutoff_end",
    "expected_resolution_date",
    "units",
    *(f"cutpoint_{k}" for k in range(1, 6)),
)


class HarnessError(Exception):
    def __init__(self, status: HTTPStatus, message: str, allow: str | None = None):
        super().__init__(message)
        self.status = status
        self.allow = allow


def _bad(message: str) -> HarnessError:
    return HarnessError(HTTPStatus.BAD_REQUEST, message)


def _bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in (
        "true",
        "1",
        "yes",
        "false",
        "0",
        "no",
        "",
    ):
        return value.lower() in ("true", "1", "yes")
    raise _bad(f"`{name}` must be true or false")


def _int(value, name: str, default: int, zero_is_default: bool = True) -> int:
    """A whole number, strictly: not a bool, not 2.5, not Infinity. Missing means `default`, and
    so does 0 unless `zero_is_default` is off (a toolset of 0 is an error, not the default)."""
    if value is None or value == "":
        return default
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise _bad(f"`{name}` must be an integer")
    try:
        out = int(value)
    except (TypeError, ValueError, OverflowError):
        raise _bad(f"`{name}` must be an integer") from None
    return default if out == 0 and zero_is_default else out


def _domains(value) -> list[str] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(d, str) for d in value)
    ):
        raise _bad('`domains` must be a non-empty list of host names, e.g. ["fcc.gov"]')
    out = []
    for raw in value:
        d = raw.strip()
        host = urlsplit(d).hostname if "://" in d else d.split("/")[0].split(":")[0]
        host = (host or "").lower().strip(".")
        if not host or " " in host:
            raise _bad(f"`domains` entry {d!r} is not a host name")
        out.append(host)
    return out


def _clean(x):
    """JSON without NaN or Infinity (strict parsers such as JavaScript's JSON.parse reject them)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def _reply(result: ToolResult) -> dict:
    # `text` is exactly what the Python API and the reference agent show the model
    return {**result.to_dict(), "text": result.text}


class Api:
    """The endpoints, independent of the HTTP plumbing (easy to test and to embed)."""

    def __init__(self, rel: Release, window_endpoints: bool = False):
        self.rel = rel
        self.window_endpoints = window_endpoints

    def health(self, _q: dict, _body: dict) -> dict:
        return {
            "ok": True,
            "btf_tools": __version__,
            "questions": len(self.rel.questions),
            "pages": len(self.rel.pages),
            "toolsets": sorted(TOOLSETS),
            "window_endpoints": self.window_endpoints,
        }

    def questions(self, _q: dict, _body: dict) -> dict:
        cols = [c for c in PUBLIC_COLUMNS if c in self.rel.questions.columns]
        rows = json.loads(
            cast(
                str,
                self.rel.questions[cols].to_json(orient="records", date_format="iso"),
            )
        )
        return {"questions": rows}

    def prompt(self, q: dict, _body: dict) -> dict:
        qid = q.get("question_id")
        if not qid:
            raise _bad("`question_id` is required")
        try:
            system, user = self.rel.prompt(
                qid, _bool(q.get("closed_book", False), "closed_book")
            )
        except UnknownQuestion:
            raise HarnessError(HTTPStatus.NOT_FOUND, f"no question {qid!r}") from None
        return {"question_id": qid, "system": system, "user": user}

    def tools(self, q: dict, _body: dict) -> dict:
        fmt = q.get("format", "openai")
        if fmt not in FORMATS:
            raise _bad(f"`format` must be one of {', '.join(FORMATS)}")
        closed_book = _bool(q.get("closed_book", False), "closed_book")
        gq = q.get("get_question")
        get_question = (fmt == "mcp") if gq is None else _bool(gq, "get_question")
        toolset = _int(
            q.get("toolset"), "toolset", LATEST_TOOLSET, zero_is_default=False
        )
        try:
            out = schemas(
                fmt, closed_book=closed_book, get_question=get_question, toolset=toolset
            )
        except ValueError as e:
            raise _bad(str(e)) from None
        # the flags to send with every /v1/call, so it serves exactly these tools
        return {
            "tools": out,
            "toolset": toolset,
            "closed_book": closed_book,
            "get_question": get_question,
        }

    def call(self, _q: dict, body: dict) -> dict:
        qid, name = body.get("question_id"), body.get("name")
        if not isinstance(qid, str) or not isinstance(name, str):
            raise _bad("`question_id` and `name` (strings) are required")
        args = body.get("args")
        if args is not None and not isinstance(args, dict | str):
            raise _bad("`args` must be an object, or the JSON string the model sent")
        try:
            result = self.rel.call_tool(
                qid,
                name,
                args,
                closed_book=_bool(body.get("closed_book", False), "closed_book"),
                get_question=_bool(body.get("get_question", False), "get_question"),
                toolset=_int(
                    body.get("toolset"),
                    "toolset",
                    LATEST_TOOLSET,
                    zero_is_default=False,
                ),
            )
        except UnknownQuestion:
            raise HarnessError(HTTPStatus.NOT_FOUND, f"no question {qid!r}") from None
        except ValueError as e:  # an unknown toolset
            raise _bad(str(e)) from None
        return _reply(result)

    def _view(self, body: dict):
        if not self.window_endpoints:
            raise HarnessError(
                HTTPStatus.FORBIDDEN,
                "the per-window endpoints are off; start the server with --window-endpoints",
            )
        qid = body.get("question_id")
        start, end = body.get("date_cutoff_start"), body.get("date_cutoff_end")
        has_window = start is not None or end is not None
        if qid is not None and has_window:
            raise _bad(
                "give `question_id` or a window (`date_cutoff_start`, `date_cutoff_end`), not both"
            )
        if qid is None and not has_window:
            raise _bad(
                "give `question_id`, or `date_cutoff_start` and `date_cutoff_end`"
            )
        if qid is not None:
            if not isinstance(qid, str):
                raise _bad("`question_id` must be a string")
            try:
                return self.rel.view(qid)
            except UnknownQuestion:
                raise HarnessError(
                    HTTPStatus.NOT_FOUND, f"no question {qid!r}"
                ) from None
        if start is None or end is None:
            raise _bad("give both `date_cutoff_start` and `date_cutoff_end`")
        try:
            return self.rel.window_view(start, end)
        except (ValueError, TypeError) as e:
            raise _bad(str(e)) from None

    def search(self, _q: dict, body: dict) -> dict:
        query = body.get("query")
        if not isinstance(query, str):
            raise _bad("`query` (a string) is required")
        domains = _domains(body.get("domains"))
        with_text = _bool(body.get("with_text", False), "with_text")
        view = self._view(body)
        k = _int(body.get("max_results"), "max_results", 10)
        return _reply(
            ToolResult(
                "search", view.search(query, k, domains=domains, with_text=with_text)
            )
        )

    def read(self, _q: dict, body: dict) -> dict:
        doc_id, url = body.get("doc_id"), body.get("url")
        by_id = isinstance(doc_id, str) and doc_id.strip()
        if not by_id and not (isinstance(url, str) and url.strip()):
            raise _bad("give `doc_id` or `url` (a string)")
        full = _bool(body.get("full", False), "full")
        view = self._view(body)
        if full:
            out = (
                view.read_full(doc_id=cast(str, doc_id).strip())
                if by_id
                else view.read_full(url=url)
            )
        else:
            page = _int(body.get("page"), "page", 1)
            out = (
                view.read_page(cast(str, doc_id).strip(), page)
                if by_id
                else view.read_url(cast(str, url), page)
            )
        return _reply(
            ToolResult("read_page", out, "not_visible" if "error" in out else None)
        )


ROUTES = {
    ("GET", "/v1/health"): "health",
    ("GET", "/v1/questions"): "questions",
    ("GET", "/v1/prompt"): "prompt",
    ("GET", "/v1/tools"): "tools",
    ("POST", "/v1/call"): "call",
    ("POST", "/v1/search"): "search",
    ("POST", "/v1/read"): "read",
}
OPEN = {"/v1/health"}


def _authorized(header: str, token: str) -> bool:
    scheme, _, credential = header.strip().partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(
        credential.strip().encode(), token.encode()
    )


def _handler(api: Api, token: str | None, quiet: bool):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"futuresearch_btf/{__version__}"
        protocol_version = "HTTP/1.1"
        # seconds a connection may sit idle or half-sent before it is dropped
        timeout = 60

        def log_message(self, format, *args):  # one line per request, on stderr
            if not quiet:
                sys.stderr.write(
                    f"futuresearch_btf http: {self.address_string()} {format % args}\n"
                )

        def _send(
            self, status: HTTPStatus, payload: dict, allow: str | None = None
        ) -> None:
            body = json.dumps(
                _clean(payload), default=str, ensure_ascii=False, allow_nan=False
            )
            data = body.encode("utf-8", "backslashreplace")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if allow:
                self.send_header("Allow", allow)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _body(self) -> dict:
            if self.headers.get("Transfer-Encoding"):
                raise HarnessError(
                    HTTPStatus.LENGTH_REQUIRED,
                    "send the body with a Content-Length; chunked bodies are not supported",
                )
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                return {}
            try:
                length = int(raw_length)
            except ValueError:
                raise _bad("Content-Length must be a whole number") from None
            if length < 0:
                raise _bad("Content-Length must not be negative")
            if length > MAX_BODY:
                raise HarnessError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"body over {MAX_BODY} bytes"
                )
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw or b"{}")
            except (ValueError, RecursionError):
                raise _bad("the body is not valid JSON") from None
            if not isinstance(body, dict):
                raise _bad("the body must be a JSON object")
            return body

        def _handle(self, method: str) -> None:
            try:
                parts = urlsplit(self.path)
                route = ROUTES.get((method, parts.path))
                if route is None:
                    allowed = sorted(m for m, p in ROUTES if p == parts.path)
                    if allowed:
                        raise HarnessError(
                            HTTPStatus.METHOD_NOT_ALLOWED,
                            f"{method} is not allowed on {parts.path}",
                            allow=", ".join(allowed),
                        )
                    raise HarnessError(
                        HTTPStatus.NOT_FOUND, f"no endpoint {parts.path}"
                    )
                if (
                    token
                    and parts.path not in OPEN
                    and not _authorized(self.headers.get("Authorization", ""), token)
                ):
                    raise HarnessError(
                        HTTPStatus.UNAUTHORIZED, "missing or wrong bearer token"
                    )
                if method == "POST":
                    body = self._body()
                else:
                    body = {}
                    if self.headers.get("Content-Length", "0") not in ("", "0"):
                        # a GET body is never read: do not reuse
                        self.close_connection = True
                query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
                self._send(HTTPStatus.OK, getattr(api, route)(query, body))
            except HarnessError as e:
                # a refused request may leave its body unread: close rather than misread it next
                self.close_connection = True
                self._send(e.status, {"ok": False, "error": str(e)}, allow=e.allow)
            except Exception as e:  # never leak a traceback to the client; log it
                sys.stderr.write(
                    f"futuresearch_btf http: internal error on {self.path}: {type(e).__name__}: {e}\n"
                )
                self.close_connection = True
                self._send(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": "internal error"},
                )

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _other(self) -> None:
            self._handle(self.command)

        # 405 (or 404), as JSON
        do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _other

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # http.server's default listen backlog is 5: harnesses that open several connections at once
    # would see some refused
    request_queue_size = 128


def make_server(
    data: Path | str,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    quiet: bool = False,
    window_endpoints: bool = False,
) -> ThreadingHTTPServer:
    """The server, with the release loaded and its index built; call `serve_forever()` on it."""
    rel = Release(data)
    rel.build_index()
    return _Server((host, port), _handler(Api(rel, window_endpoints), token, quiet))


def serve_http(
    data: Path,
    host: str,
    port: int,
    token: str | None,
    quiet: bool = False,
    window_endpoints: bool = False,
) -> None:
    token = token or os.environ.get("FUTURESEARCH_BTF_TOKEN") or None
    try:
        server = make_server(data, host, port, token, quiet, window_endpoints)
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"futuresearch_btf: port {port} is in use; pick another with --port (0 picks a free one)"
            ) from None
        raise
    where = f"http://{server.server_address[0]}:{server.server_address[1]}"
    auth = "bearer token required" if token else "no token"
    windows = ", per-window endpoints ON" if window_endpoints else ""
    sys.stderr.write(
        f"futuresearch_btf {__version__}: serving {data} on {where} ({auth}{windows})\n"
    )
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        sys.stderr.write(
            "futuresearch_btf: warning: listening beyond this machine without a token\n"
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
