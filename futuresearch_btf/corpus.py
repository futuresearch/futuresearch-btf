"""Offline research over a BTF release: a shared page corpus, BM25 search, paged reading.

Scoping follows how BTF questions have always been researched (the BTFv2 rule):
one shared corpus, and a question sees a page if it was scraped inside the
question's window, `date_cutoff_start` (the present day minus 28 days) to
`date_cutoff_end` (the end of the present day). When the corpus holds several
copies of a URL, a question sees only the copy that was current at the end of
its window, so it is never ranked on text the page lost or gained later.
`corpus/question_pages.parquet` records which question's crawl captured each
page; it is provenance, not scope.

Search is BM25 (tantivy's: k1 1.2, b 0.75) over passages of about 150 words,
each carrying its page's title. A page scores as its best passage, and that
passage is the snippet. The index is built once per release on first use,
single-threaded so that it comes out the same on every machine, and kept in
`<release>/.btf_index/` (or `~/.cache/futuresearch_btf/` if the release is read-only).
Results tie-break on `doc_id`, so the same query always returns the same list.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime
from functools import cached_property, lru_cache
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TOKEN = re.compile(r"[^\W_]+")
STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once
only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with you your yours yourself yourselves""".split()
)
PASSAGE_WORDS = 150
SNIPPET_CHARS = 600
#: Index at most this much of a page. Some pages are book-length; reading still serves all of it.
INDEX_CHARS = 300_000
PAGE_SIZE_CHARS = 20_000
#: The most text one whole-page read returns (integrations; models read 20,000 at a time).
FULL_READ_CHARS = 1_000_000
#: Passages fetched per search before they are grouped into pages.
CANDIDATE_PASSAGES = 500
LOOKBACK_DAYS = 28
#: Bump when passages, fields or tokenization change, so old indexes are rebuilt.
INDEX_VERSION = "2"
#: Question views kept per Release (each holds its question's visible-page map).
VIEW_CACHE = 64
#: Explicit-window views kept per Release, in their own cache so they never evict question views.
WINDOW_VIEW_CACHE = 8
#: A domain-filtered search widens its candidate passages (x8 per round) up to this many.
MAX_DOMAIN_CANDIDATES = 32_000
#: The shortest doc_id prefix `resolve_doc_id` reads as the one visible id it starts.
MIN_ID_PREFIX = 8
#: The most characters a mistyped doc_id may differ by (after its first MIN_ID_PREFIX) and still
#: be read as the one visible id it nearly matches.
MAX_ID_TYPOS = 2
NEVER = np.iinfo(np.int64).max


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def passages(text: str) -> list[str]:
    words = text[:INDEX_CHARS].split()
    return [
        " ".join(words[i : i + PASSAGE_WORDS])
        for i in range(0, len(words), PASSAGE_WORDS)
    ] or [""]


def _seconds(values) -> np.ndarray:
    """Unix seconds from ISO 8601 strings, with or without a fraction of a second."""
    return (
        pd.to_datetime(pd.Series(values), utc=True, format="ISO8601")
        .dt.as_unit("s")
        .astype("int64")
        .to_numpy()
    )


_ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def span(start, end) -> tuple[int, int]:
    """An explicit research window in unix seconds, inclusive at both ends, compared exactly as a
    question's window is. Each end is an ISO 8601 date AND time (a string such as
    "2026-10-28T00:00:00Z", or a datetime): a date alone is refused, since "2026-10-27" as an end
    would mean that day's first second and silently leave the day out."""
    for name, v in (("start", start), ("end", end)):
        if isinstance(v, datetime) and not pd.isna(v):
            continue
        if not (isinstance(v, str) and _ISO_DATETIME.match(v.strip())):
            raise ValueError(
                f"the window {name} must be an ISO 8601 date and time, e.g. 2026-10-28T00:00:00Z"
            )
    try:
        s, e = (int(x) for x in _seconds([start, end]))
    except (ValueError, TypeError):
        raise ValueError(
            "the window must be ISO 8601 dates and times, e.g. 2026-10-28T00:00:00Z"
        ) from None
    if s > e:
        raise ValueError(f"the window starts after it ends: {start} > {end}")
    return s, e


def window(q: dict) -> tuple[int, int]:
    """A question's research window in unix seconds, inclusive at both ends."""
    if q.get("date_cutoff_start") and q.get("date_cutoff_end"):
        start, end = _seconds([q["date_cutoff_start"], q["date_cutoff_end"]])
        return int(start), int(end)
    # the BTFv2 rule: the present day minus 28 days to the end of the present day
    day = int(_seconds([q["present_date"]])[0]) // 86_400 * 86_400
    return day - LOOKBACK_DAYS * 86_400, day + 86_400


class UnknownQuestion(KeyError):
    """A question id that is not in the release."""


class Release:
    """A downloaded release directory (the HF repo's files).

    Safe to share between threads: questions, pages and the index load once, and each
    question's view is built once and cached.
    """

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self._views: OrderedDict[str, QuestionView] = OrderedDict()
        self._window_views: OrderedDict[tuple, QuestionView] = OrderedDict()
        self._views_lock = threading.Lock()

    # picklable (for process pools): only the root travels, everything else reloads on use
    def __getstate__(self) -> dict:
        return {"root": self.root}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["root"])

    @cached_property
    def questions(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "questions.parquet")

    @cached_property
    def _pages_opened(self) -> tuple[pq.ParquetFile, tuple[int, int]]:
        """pages.parquet as this Release first opened it, and its (size, mtime_ns) then."""
        fh = (self.root / "corpus/pages.parquet").open("rb")
        st = os.fstat(fh.fileno())
        return pq.ParquetFile(fh), (st.st_size, st.st_mtime_ns)

    @property
    def _pages_file(self) -> pq.ParquetFile:
        return self._pages_opened[0]

    @property
    def _pages_sig(self) -> tuple[int, int]:
        """Part of every text and index cache key: reads refuse a pages.parquet changed since."""
        return self._pages_opened[1]

    @cached_property
    def _group_starts(self) -> list[int]:
        meta, starts, n = self._pages_file.metadata, [], 0
        for g in range(meta.num_row_groups):
            starts.append(n)
            n += meta.row_group(g).num_rows
        return starts

    @cached_property
    def pages(self) -> pd.DataFrame:
        """Every page's metadata (no text), in file order, which is the page number.

        Adds `scraped` and `superseded` (when the next copy of the same URL was
        scraped, or never) in unix seconds. Text is read on demand by `text()`,
        a row group at a time, so memory does not grow with the corpus.
        """
        cols = [c for c in self._pages_file.schema_arrow.names if c != "text"]
        p = self._pages_file.read(columns=cols).to_pandas()
        p["scraped"] = _seconds(p["date_scraped"])
        by_url = p.sort_values(["url", "scraped", "doc_id"])
        # fill_value keeps the column int64
        nxt = by_url.groupby("url")["scraped"].shift(-1, fill_value=NEVER)
        p["superseded"] = nxt.reindex(p.index).astype("int64")
        return p

    def text(self, page: int) -> str:
        g = bisect.bisect_right(self._group_starts, page) - 1
        return (
            _group_text(str(self.root), *self._pages_sig, g)[
                page - self._group_starts[g]
            ]
            or ""
        )

    @cached_property
    def edges(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "corpus/question_pages.parquet")

    def question(self, question_id: str) -> dict:
        q = self.questions
        row = q[q["question_id"] == question_id]
        if row.empty:
            raise UnknownQuestion(f"no question {question_id!r} in {self.root}")
        return {k: (None if _isna(v) else v) for k, v in row.iloc[0].to_dict().items()}

    def question_ids(self) -> list[str]:
        """Every question id, in file order."""
        return self.questions["question_id"].tolist()

    def prompt(self, question_id: str, closed_book: bool = False) -> tuple[str, str]:
        """(system, user) messages for one question: the reference agent's prompt."""
        from .prompt import render

        return render(self.question(question_id), closed_book)

    @cached_property
    def index(self):
        return _open_index(self)

    def build_index(self) -> Path:
        """Build the search index now if it is not built yet (it is otherwise built by the first
        search), and return its directory. Do this once before starting parallel workers."""
        self.index
        return _index_dir(self)

    def view(self, question_id: str) -> QuestionView:
        """Search and read for one question, scoped to its research window."""
        return self._cached_view(
            self._views,
            VIEW_CACHE,
            question_id,
            lambda: QuestionView(self, self.question(question_id)),
        )

    def window_view(self, start, end) -> QuestionView:
        """Search and read for an explicit research window, `start` to `end` inclusive (ISO 8601
        strings or datetimes), with the same visibility rule as a question's window: for each URL,
        the latest copy scraped inside it. For integrations that carry a window rather than a
        question id; a harness serving a model should scope by question with `view`."""
        s, e = span(start, end)
        return self._cached_view(
            self._window_views,
            WINDOW_VIEW_CACHE,
            (s, e),
            lambda: QuestionView(self, span=(s, e)),
        )

    def _cached_view(self, cache: OrderedDict, size: int, key, build) -> QuestionView:
        with self._views_lock:
            view = cache.get(key)
            if view is None:
                view = cache[key] = build()
                while len(cache) > size:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            return view

    def call_tool(
        self,
        question_id: str,
        name: str,
        args: Mapping | str | None = None,
        *,
        closed_book: bool = False,
        get_question: bool = False,
        toolset: int | None = None,
    ):
        """Run one tool call for one question; see `futuresearch_btf.tools.call_tool`."""
        from .tools import LATEST_TOOLSET, call_tool

        return call_tool(
            self,
            question_id,
            name,
            args,
            closed_book=closed_book,
            get_question=get_question,
            toolset=LATEST_TOOLSET if toolset is None else toolset,
        )


def _open_pages(root: str, size: int, mtime_ns: int):
    """A release's pages.parquet, opened only if it still has this size and mtime."""
    fh = (Path(root) / "corpus/pages.parquet").open("rb")
    st = os.fstat(fh.fileno())
    if (st.st_size, st.st_mtime_ns) != (size, mtime_ns):
        fh.close()
        raise RuntimeError(
            f"{root}/corpus/pages.parquet changed after this release was opened: open it again"
        )
    return fh


@lru_cache(maxsize=64)
def _group_text(root: str, size: int, mtime_ns: int, g: int) -> list[str | None]:
    with _open_pages(root, size, mtime_ns) as fh:
        f = pq.ParquetFile(fh)
        return f.read_row_group(g, columns=["text"]).column("text").to_pylist()


def _isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _schema():
    import tantivy

    sb = tantivy.SchemaBuilder()
    sb.add_text_field("body", stored=False)
    sb.add_unsigned_field("page", stored=True)
    sb.add_unsigned_field("passage", stored=True)
    sb.add_integer_field("scraped", indexed=True, fast=True)
    sb.add_integer_field("superseded", indexed=True, fast=True)
    return sb.build()


@lru_cache(maxsize=16)
def _stamp(root: str, size: int, mtime_ns: int) -> str:
    """The index's name, from the index version, the parquet footer (row-group sizes, offsets and
    statistics, which change when any page's text, title or URL does) and every page's doc_id and
    capture time: a release changed in place (a newer revision downloaded into the same folder)
    gets a new index."""
    h = hashlib.sha256(f"{INDEX_VERSION}:{size}:".encode())
    with _open_pages(root, size, mtime_ns) as fh:
        fh.seek(-8, os.SEEK_END)
        footer_len = int.from_bytes(fh.read(4), "little")
        fh.seek(-(8 + footer_len), os.SEEK_END)
        h.update(fh.read(footer_len))
        fh.seek(0)
        p = pq.read_table(fh, columns=["doc_id", "date_scraped"])
    for col in ("doc_id", "date_scraped"):
        h.update("\x1f".join(map(str, p.column(col).to_pylist())).encode())
    return h.hexdigest()[:16]


def _index_dir(rel: Release) -> Path:
    """`$BTF_INDEX_DIR/<stamp>` if set, else `<release>/.btf_index/<stamp>`, or
    `~/.cache/futuresearch_btf/<stamp>` when the release folder is read-only."""
    stamp = _stamp(str(rel.root.resolve()), *rel._pages_sig)
    if os.environ.get("BTF_INDEX_DIR"):
        return Path(os.environ["BTF_INDEX_DIR"]) / stamp
    if os.access(rel.root, os.W_OK):
        return rel.root / ".btf_index" / stamp
    return Path.home() / ".cache/futuresearch_btf" / stamp


@lru_cache(maxsize=4)
def _open_cached(path: str):
    import tantivy

    return tantivy.Index.open(path)


#: Serializes index builds inside one process (threads sharing a release). Separate
#: processes that build the same index at once each build a copy; the first to finish is kept.
_BUILD_LOCK = threading.Lock()


def _open_index(rel: Release):
    with _BUILD_LOCK:
        return _open_or_build(rel)


def _build(rel: Release, path: Path) -> None:
    """Write the index of `rel` into the empty folder `path`, ending with its DONE marker."""
    import tantivy

    idx = tantivy.Index(_schema(), path=str(path))
    writer = idx.writer(heap_size=500_000_000, num_threads=1)
    p = rel.pages
    f = rel._pages_file
    for g, first in enumerate(rel._group_starts):
        texts = f.read_row_group(g, columns=["text"]).column("text").to_pylist()
        for k, text in enumerate(texts):
            i = first + k
            title = p.at[i, "title"] or ""
            for j, passage in enumerate(passages(text or "")):
                writer.add_document(
                    tantivy.Document(
                        body=f"{title} {passage}",
                        page=i,
                        passage=j,
                        scraped=int(p.at[i, "scraped"]),
                        superseded=int(p.at[i, "superseded"]),
                    )
                )
    writer.commit()
    writer.wait_merging_threads()
    (path / "DONE").write_text(
        json.dumps({"pages": len(p), "index_version": INDEX_VERSION})
    )


def _open_or_build(rel: Release):
    """The index of `rel`, built first if it is not there. It is built in a folder of this
    process's own and renamed into place when complete, so the index folder is never partial."""
    path = _index_dir(rel)
    done = path / "DONE"
    if path.exists() and not done.exists():
        # 0.5.3 and earlier built in place: an interrupted build left this
        shutil.rmtree(path, ignore_errors=True)
    if not done.exists():
        # stderr, not stdout: under `serve`, stdout is the MCP protocol stream
        print(
            f"futuresearch_btf: indexing {len(rel.pages):,} pages into {path} (once per release)",
            file=sys.stderr,
            flush=True,
        )
        tmp = path.with_name(f"{path.name}.{os.getpid()}.building")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            _build(rel, tmp)
            try:
                tmp.rename(path)
            except OSError:
                if not done.exists():  # not just another process finishing first
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return _open_cached(str(path))


def _url_variants(url: str) -> list[str]:
    """The URL as given, then the near-misses a model makes, in this order (the first visible
    match wins): surrounding spaces and trailing punctuation, a #fragment, an upper-case scheme
    or host, a slash at the end of the path (before any ?query), http/https, and www."""
    out: list[str] = []

    def add(u: str) -> None:
        if u and u not in out:
            out.append(u)

    def lower_host(u: str) -> str:
        scheme, sep, rest = u.partition("://")
        if not sep:
            return u
        host, slash, path = rest.partition("/")
        return f"{scheme.lower()}://{host.lower()}{slash}{path}"

    def toggle_slash(u: str) -> str:
        path, q, query = u.partition("?")
        return (path[:-1] if path.endswith("/") else path + "/") + q + query

    base = url.strip()
    add(url)
    add(base)
    add(base.rstrip(").,;:]>'\""))
    for u in list(out):
        add(u.split("#", 1)[0])
    for u in list(out):
        add(lower_host(u))
    for u in list(out):
        add(toggle_slash(u))
    for u in list(out):
        if u.startswith("https://"):
            add("http://" + u[8:])
        elif u.startswith("http://"):
            add("https://" + u[7:])
    for u in list(out):
        scheme, sep, rest = u.partition("://")
        if sep:
            add(
                f"{scheme}://{rest[4:]}"
                if rest.startswith("www.")
                else f"{scheme}://www.{rest}"
            )
    return out


def _on_domains(url: str, domains: list[str]) -> bool:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:  # an unparseable URL in the corpus
        return False
    return any(
        host == d or host.endswith("." + d)
        for d in (x.lower().strip(".") for x in domains)
    )


def _snippet(text: str, passage: int) -> str:
    ps = passages(text)
    return ps[passage if passage < len(ps) else 0][:SNIPPET_CHARS]


class QuestionView:
    """Search and read over the pages one question may see: those inside its window."""

    def __init__(
        self,
        rel: Release,
        q: dict | None = None,
        *,
        span: tuple[int, int] | None = None,
    ):
        if (q is None) == (span is None):
            raise TypeError("give a question row or a span, not both")
        self.rel = rel
        self.question_id = q["question_id"] if q is not None else None
        self.start, self.end = (
            window(q) if q is not None else cast("tuple[int, int]", span)
        )
        p = rel.pages
        visible = (
            (p["scraped"] >= self.start)
            & (p["scraped"] <= self.end)
            & (p["superseded"] > self.end)
        )
        self.visible = {
            d: i for d, i in zip(p.loc[visible, "doc_id"], p.index[visible])
        }
        self._visible_pages = frozenset(self.visible.values())
        # refusal wording: a question's (what a model sees) is unchanged; a bare window says so
        self._scope = "to this question" if q is not None else "in this window"

    @cached_property
    def _by_url(self) -> dict[str, str]:
        # one visible copy per URL at most: the latest scraped inside the window
        urls = self.rel.pages["url"]
        return {urls.iat[i]: d for d, i in self.visible.items()}

    def resolve_url(self, url: str) -> str | None:
        """The doc_id of the copy of `url` (or of its first visible near miss) in this window."""
        for u in _url_variants(url):
            doc_id = self._by_url.get(u)
            if doc_id is not None:
                return doc_id
        return None

    def resolve_doc_id(self, doc_id: str) -> str | None:
        """The visible doc_id that `doc_id` names: itself; else the one visible id it is a prefix of
        (at least MIN_ID_PREFIX characters, as models sometimes shorten ids); else the one visible id
        of the same length that shares its first MIN_ID_PREFIX characters and differs in at most
        MAX_ID_TYPOS others (a mistyped character or two). None when no id fits, or more than one.
        Only visible ids are matched, so a near miss never reveals a page outside the window."""
        d = doc_id.strip()
        if d in self.visible:
            return d
        d = d.lower()
        if len(d) < MIN_ID_PREFIX:
            return None
        starts = [v for v in self.visible if v.lower().startswith(d)]
        if starts:
            return starts[0] if len(starts) == 1 else None
        head = d[:MIN_ID_PREFIX]
        near = [
            v
            for v in self.visible
            if len(v) == len(d)
            and v.lower().startswith(head)
            and sum(a != b for a, b in zip(v.lower(), d)) <= MAX_ID_TYPOS
        ]
        return near[0] if len(near) == 1 else None

    def read_url(self, url: str, page: int = 1) -> dict:
        """read_page for the copy of `url` this question can see. The refusal is the same whether
        the corpus has no copy of the URL or only copies outside the window, so it never tells a
        model that a page was captured after its present date."""
        doc_id = self.resolve_url(url)
        if doc_id is not None:
            return self.read_page(doc_id, page)
        return {"error": f"no copy of {url.strip()[:300]!r} is visible {self._scope}"}

    def read_full(self, doc_id: str | None = None, url: str | None = None) -> dict:
        """A whole page in one read (up to FULL_READ_CHARS), by doc_id or URL, for integrations
        that want the text rather than a model's 20,000-character pages."""
        if doc_id is None and url is not None:
            doc_id = self.resolve_url(url)
            if doc_id is None:
                return {
                    "error": f"no copy of {url.strip()[:300]!r} is visible {self._scope}"
                }
        if doc_id not in self.visible:
            return {"error": f"doc_id {doc_id!r} is not visible {self._scope}"}
        i = self.visible[doc_id]
        r = self.rel.pages.iloc[i]
        text = self.rel.text(i)
        return {
            "doc_id": doc_id,
            "title": r["title"],
            "url": r["url"],
            "date_scraped": str(r["date_scraped"]),
            "chars": len(text),
            "truncated": len(text) > FULL_READ_CHARS,
            "text": text[:FULL_READ_CHARS],
        }

    def _query(self, tokens: list[str]):
        import tantivy

        idx = self.rel.index
        schema = idx.schema
        text = idx.parse_query(" ".join(tokens), ["body"])
        in_window = tantivy.Query.range_query(
            schema, "scraped", tantivy.FieldType.Integer, self.start, self.end
        )
        current = tantivy.Query.range_query(
            schema, "superseded", tantivy.FieldType.Integer, self.end + 1, int(NEVER)
        )
        # the filters score 0, so they decide what is visible but never the ranking
        return tantivy.Query.boolean_query(
            [
                (tantivy.Occur.Must, text),
                (tantivy.Occur.Must, tantivy.Query.const_score_query(in_window, 0.0)),
                (tantivy.Occur.Must, tantivy.Query.const_score_query(current, 0.0)),
            ]
        )

    def search(
        self,
        query: str,
        max_results: int = 10,
        domains: list[str] | None = None,
        with_text: bool = False,
    ) -> list[dict]:
        """Best pages first. For integrations (neither is a model tool argument): `domains` keeps
        only pages whose host is one of them or a subdomain of one, e.g. ["fcc.gov"];
        `with_text` adds each page's searchable text (its first INDEX_CHARS characters)."""
        tokens = tokenize(query)
        if not tokens:
            return []
        try:
            query_obj = self._query(tokens)
        except (
            ValueError
        ):  # tantivy drops tokens over 40 bytes; none left is "Invalid query"
            return []
        searcher = self.rel.index.searcher()
        want = max(1, min(max_results, 50))
        urls = self.rel.pages["url"]
        limit = CANDIDATE_PASSAGES
        while True:
            best: dict[int, tuple[float, int]] = {}
            hits = searcher.search(query_obj, limit).hits
            for score, addr in hits:
                doc = searcher.doc(addr)
                page, passage = int(doc["page"][0]), int(doc["passage"][0])
                # the index applies the window too; this check keeps an index that does not match
                # the release (built from other files) from ever showing a page outside it
                if page not in self._visible_pages:
                    continue
                if domains and not _on_domains(urls.iat[page], domains):
                    continue
                if page not in best or score > best[page][0]:
                    best[page] = (float(score), passage)
            # without a domain filter one round of CANDIDATE_PASSAGES is the rule (and always was);
            # with one, widen until enough pages match, the matches run out, or the cap is hit
            if (
                not domains
                or len(best) >= want
                or len(hits) < limit
                or limit >= MAX_DOMAIN_CANDIDATES
            ):
                break
            limit = min(limit * 8, MAX_DOMAIN_CANDIDATES)
        p = self.rel.pages
        ranked = sorted(
            best.items(), key=lambda kv: (-round(kv[1][0], 6), p.at[kv[0], "doc_id"])
        )
        out = []
        for page, (score, passage) in ranked[: max(1, min(max_results, 50))]:
            r = p.iloc[page]
            out.append(
                {
                    "doc_id": r["doc_id"],
                    "title": r["title"],
                    "url": r["url"],
                    "date_scraped": str(r["date_scraped"]),
                    "score": round(score, 3),
                    "snippet": _snippet(self.rel.text(page), passage),
                }
            )
            if with_text:
                out[-1]["text"] = self.rel.text(page)[:INDEX_CHARS]
        return out

    def read_page(self, doc_id: str, page: int = 1) -> dict:
        if doc_id not in self.visible:
            return {"error": f"doc_id {doc_id!r} is not visible {self._scope}"}
        i = self.visible[doc_id]
        r = self.rel.pages.iloc[i]
        text = self.rel.text(i)
        n = max(1, math.ceil(len(text) / PAGE_SIZE_CHARS))
        page = min(max(1, int(page)), n)
        return {
            "doc_id": doc_id,
            "title": r["title"],
            "url": r["url"],
            "date_scraped": str(r["date_scraped"]),
            "page": page,
            "n_pages": n,
            "text": text[(page - 1) * PAGE_SIZE_CHARS : page * PAGE_SIZE_CHARS],
        }
