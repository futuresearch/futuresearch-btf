# futuresearch-btf changes

Toolsets are frozen once publicly released (toolset 3 from 0.5.4): a run can always be repeated with the toolset it
used (see `INTEGRATING.md`, section 6).

## 0.5.4 (2026-12-04)

The first release on PyPI. One sentence a model sees changes; toolsets 1 and 2 are as before.

- **Toolset 3's `search` no longer names The Conversation and ProPublica** as possible sources of openly licensed
  news (`tools.CORPUS_NOTE`): BTF-3 open has no page from either. Runs made with 0.5.1 to 0.5.3, the leaderboard's
  among them, saw the earlier sentence. Toolset 3 is frozen from this version.
- **The package imports as `futuresearch_btf`**, and its commands run as `python -m futuresearch_btf` (or
  `futuresearch-btf` once installed). Versions before 0.5.4 imported as `btf_tools`. The token variable is now
  `FUTURESEARCH_BTF_TOKEN` and the fallback index folder `~/.cache/futuresearch_btf/`. Run files and
  `/v1/health` keep the field `btf_tools` for the version.
- **A README**, for PyPI and GitHub.
- **The wheel carries only the code's licence** (`LICENSE-code.txt`). The dataset cards and licences are no longer in
  the package.
- **The command line exits quietly when its reader stops early**, as in `python -m futuresearch_btf questions ... | head`,
  instead of printing a `BrokenPipeError` traceback.
- **Reading a page refuses a corpus file replaced after the release was opened** (a newer revision downloaded into
  the same folder under a running server), instead of serving one page's text under another page's id. Open the
  release again.
- **`--question-ids` needs at least one id.** With none after it, `run` and the two examples used to run every
  question; now they stop with an error.
- **`run` stops when `--out` holds forecasts made with another model, toolset or `--closed-book` setting**, instead
  of skipping the questions that file already answers. Use a different `--out` for each.
- **`run` and `serve` name the extra to install** when `litellm` or `mcp` is missing. Before, `run` wrote an error
  line for every question and exited 0, and `serve` failed on a missing `pydantic`.
- **Needs pandas 2.0 or newer.** Earlier pandas fails on the questions' dates.
- **The search index folder is never half-built.** The index is built in a folder of its own and renamed into place
  when complete. Before, processes started together before the index existed could delete each other's build, and
  some then searched a partial index. Search results are unchanged, and an index built by an earlier version is
  still used.
- **A run file's lines end only at newlines.** `score` and the two examples used to drop a line whose text held
  U+2028, U+2029 or U+0085, which another harness can write inside a string.
- **Run files redact more names**: settings whose name contains `auth` or `cookie` (an `X-Auth` or `Cookie` header),
  as well as key, secret, token, password and credential.

## 0.5.3 (2026-11-17)

Nothing a model sees changes: toolsets 1, 2 and 3 are as in 0.5.2.

- **The code is Apache-2.0** (`LICENSE-code.txt`), so anyone, a company included, can run, change and ship it.
  Earlier versions shipped under the release's CC BY-NC 4.0 licence; the questions and run files keep the licence
  their release states.
- **Reads a public release's corpus**, whose pages carry four more columns (`licence_basis`, `licence_url`,
  `attribution`, `copyright_notice`). They are for people reusing the pages and are not shown to a model: search,
  read and the prompt are the same as for a page file without them.

## 0.5.2 (2026-11-06)

Nothing a model sees changes: toolsets 1, 2 and 3 are as in 0.5.1.

- **`python -m btf_tools search` shows what a model gets.** It now runs the `search` tool through `call_tool`, so in
  toolset 3 it reads `site:<domain>` as a filter and refuses a query of only `site:` terms, as the model's search
  does. It returns 10 results by default, like the tool (`-k` sets `max_results`), takes `--toolset` (default: the
  latest) and prints each result as one whole JSON line. Before, it ran a plain keyword search, showed 5 results and
  cut each line at 800 characters. This is the one change to a command within 0.5.x; no run uses it.
- **The reference agent records its settings** (toolsets 2 and 3): every line, failed ones included, carries
  `btf_tools` (the version), `max_turns` and `llm_kwargs`, so a run can be repeated from its file. In `llm_kwargs`,
  any setting whose name contains key, secret, token, password, authorization or credential is written as
  `"<redacted>"`, at any depth; names with "tokens", such as `max_tokens`, are counts and are kept. Toolset 1 lines
  keep the 0.2.1 shape.
- `INTEGRATING.md`: index time, memory and disk for a corpus the size of BTF-3 open; what to report with a score,
  with a recipe for 95% intervals; how toolset 3 reads `site:`; the stability promise now covers toolset 3 and
  0.5.x. The `--toolset` help no longer says the published runs used toolset 1 (the first BTF-3 open runs used
  toolset 2).

## 0.5.1 (2026-11-06)

0.5.0 was only ever in the private BTF-3 open release; 0.5.1 finishes toolset 3 before it is published.

- **`search` (toolset 3) reads `site:<domain>` as a filter**: only pages whose host is that domain or a subdomain of it
  (`site:congress.gov`; several `site:` terms mean any of them; `site:https://www.fcc.gov/x` names fcc.gov). Before, the
  description told models not to use it, and GPT-5.6 Sol still wrote it in 69 of its searches. A query with only `site:`
  terms is refused with a message saying to add search words. Quoted phrases and OR are still read as words. Toolset 2
  is unchanged (`site:` stays ordinary words there).
- **The reference agent records who answered** (toolsets 2 and 3): `providers`, `model_versions` and `response_ids`,
  as the API reported them. OpenRouter can route one model name to several hosts (for GLM-5.3, dozens, many running
  4-bit versions), so a run file now says which one served it.
- **Cache tokens are recorded through OpenRouter**: `cache_read_tokens` and `cache_write_tokens` also read
  `usage.prompt_tokens_details.cached_tokens` and `.cache_write_tokens`. Before, every OpenRouter run recorded 0.
  Costs were right either way (they come from the provider's own figure).

## 0.5.0 (2026-11-06)

- **Toolset 3, the new default, fixes tool friction seen in the first BTF-3 open runs** (9 models x 20 questions).
  Toolsets 1 and 2 are unchanged, so earlier runs repeat exactly with `--toolset 2`.
  - `search` says what the corpus holds (`tools.CORPUS_NOTE`): only pages whose licences let them be shared freely,
    mostly from governments, courts, international bodies and Wikipedia; nothing from most news outlets (it names
    Reuters, the Associated Press, Bloomberg, The New York Times and Politico, none of which has a page in the BTF-3
    open release) and nothing behind a paywall; and possibly some openly licensed news (The Conversation, ProPublica,
    Voice of America) and official press releases. A version that also said "finding no reporting on something does
    not mean it did not happen" was tested on 3 models x 20 questions and left out: it did not change how models
    treated missing coverage, and it lowered their forecasts on questions that resolved YES.
  - `search` says it takes plain words. Models wrote `site:` filters and quoted phrases (GPT-5.6 Sol put `site:` in a
    quarter of its queries), which the keyword search reads as ordinary words.
  - `read_page` says that a link, for example one in the question, may not be in the corpus, and its refusal of a URL
    the question cannot read now says to search for the page's title or subject instead. Of 90 attempts to open
    links from the question text, 20 worked: question backgrounds cite news sites that are not openly licensed. The
    refusal is still the same whether the corpus has no copy of the page or only copies outside the window.
  - `read_page` reads a shortened `doc_id` (at least 8 characters) or one with up to two mistyped characters as the
    one page the question can see that it matches (`QuestionView.resolve_doc_id`); when none or several match, the
    refusal says to copy the id exactly. Only pages inside the window are matched.
  - `submit_forecast` keeps only the `cited_doc_ids` that name a page the question can see (ids read as `read_page`
    reads them, URLs too) and records the rest as `invalid_cited_doc_ids`. A bad citation never refuses a forecast,
    and the model is not shown the check.
- The reference agent writes `invalid_cited_doc_ids` when there are any. `run --toolset` and `schemas --toolset`
  accept 3 and default to it.

## 0.4.4 (2026-11-05)

- **Fix: on Intel and AMD machines, 0.4.3 and earlier hid almost every page.** A page never replaced by a later copy of
  its URL is marked with int64's largest value, and the marking went through a float, where that value is one past
  int64's range. Casting it back is undefined: ARM64 (Apple Silicon) happened to keep the right value, x86-64 turned it
  into int64's smallest, so on x86-64 those pages counted as superseded before every window and searches came back
  nearly empty. The column now stays int64 throughout, and every machine sees the same pages.
- The search index version is now 2, so an index built by an earlier version is rebuilt once on first use.
- A forecast `rationale` nested more than 100 levels deep is refused as `invalid_forecast` on every platform. Before,
  whether it was refused depended on the platform's stack size.
- Nothing a model sees changes; toolsets 1 and 2 are as in 0.4.0. Results from 0.4.3 runs on Apple Silicon stand.

## 0.4.3 (2026-11-04)

- The examples (`openai_chat.py`, `anthropic_messages.py`) end a question as the reference agent does: on the last
  turn the model is told to submit, research calls are refused, and it gets two more turns. Before, a model that
  kept researching (DeepSeek V4.1 Flash through OpenRouter, in our test) used up its turns and lost the question.
- The reference agent's `cost_usd` is the provider's own figure when the response carries one (OpenRouter's
  `usage.cost`), and `null` when nothing can price a call. Before, a model missing from LiteLLM's price table was
  recorded as costing $0.00.
- Nothing a model sees changes in the reference agent; toolsets 1 and 2 are as in 0.4.0.

## 0.4.2 (2026-11-03)

- Per-window endpoints: `POST /v1/search` takes `"with_text": true` (each result's searchable text), and
  `POST /v1/read` takes `"full": true` (a whole page in one read). For integrations that write their own snippets
  or read whole pages; nothing a model sees changes.
- `QuestionView.resolve_url`, `QuestionView.read_full`, and `search(..., with_text=True)` in Python.

## 0.4.1 (2026-11-03)

- `python -m btf_tools serve-http`: one process serves the whole release over HTTP (standard library only): per
  question `GET /v1/questions` (an allow-list of columns, never the answers), `GET /v1/prompt`, `GET /v1/tools`,
  `POST /v1/call` (its reply carries `text`, exactly what a model is shown); with `--window-endpoints`,
  `POST /v1/search` and `POST /v1/read` for integrations that carry a research window (full ISO 8601 date-times).
  Localhost by default, optional bearer token, 2 MB bodies with a `Content-Length`, strict JSON replies.
- `python -m btf_tools score --json` prints the per-question table as JSON.
- `Release.window_view(start, end)`: search and read over an explicit research window, with a question's
  visibility rule.
- `QuestionView.search(..., domains=[...])` keeps only pages on those hosts and searches until it has enough
  of them (not a model tool argument).
- Nothing a model sees changes; toolsets 1 and 2 are as in 0.4.0.

## 0.4.0 (2026-11-03)

- **Toolset 2, now the default.** `read_page` takes a `url` as well as a `doc_id`: the URL opens the one copy of
  that page the question can see, forgiving spaces, a `#fragment`, a trailing slash, `http`/`https` and `www.`.
  `submit_forecast` takes an optional `cited_doc_ids`, which goes into the forecast. A search without a query, a
  `read_page` with neither `doc_id` nor `url`, a `cdf` sent as a string and `cited_doc_ids` that are not a list of
  strings are refused with a message the model can act on. The unknown-tool message lists the tools there are.
  Tool results keep non-ASCII text as it is instead of escaping it.
- **Toolset 1 kept.** `toolset=1` (and `run --toolset 1`) gives exactly the definitions, behaviour and messages
  of 0.2.1 to 0.3.x.
  More URL slips are forgiven: trailing punctuation, an upper-case scheme or host, a slash before a `?query`, and a
  URL sent as a `doc_id`. In closed-book runs `submit_forecast` does not offer `cited_doc_ids`. Accepted
  forecasts carry `toolset`, so lines written from them say which tools they used.
- `schemas("openai-responses")` for the OpenAI Responses API, with `"strict": false`.
- Reference agent: `--toolset` and `--model-cutoff`; lines record `toolset` (from toolset 2), `cited_doc_ids` and
  `model_cutoff`, failed lines included.
- MCP server: toolset 2; `probability` and `cdf` values must be JSON numbers; a refused search reaches the model.
- `python -m btf_tools questions` lists the question ids; an unknown id gets a short message.
- Fixes: indexing no longer fails when `date_scraped` mixes whole-second and fractional times; a closed-book call
  no longer reads the corpus (a release downloaded without it works again); transcripts keep a forecast whose text
  holds a lone surrogate.

## 0.3.0 (2026-11-03)

- The harness API: `schemas()` (OpenAI, Anthropic, MCP), `Release.call_tool()` returning a `ToolResult`,
  `ERROR_CODES`, `Release.question_ids()`, `prompt()`, `build_index()`, `UnknownQuestion`; the `schemas` command
  and a `btf_tools` console script.
- Two example harnesses in `examples/` (OpenAI SDK, Anthropic SDK).
- Model mistakes no longer raise (huge or infinite numbers, deep nesting, overlong words); a release updated in
  place gets a new index; `BTF_INDEX_DIR`; a `Release` can be sent to worker processes; runs survive a
  half-written line.

## 0.2.1 (2026-11-03)

- The scorer checks every line: each question is scored, pending, failed, invalid or missing.
- MCP `get_question` starts with today's date; the one-time index message goes to stderr.
- `INTEGRATING.md`, the integration guide.

## 0.2.0 (2026-10-28)

- tantivy pinned for identical search everywhere; `run --closed-book` and `--transcripts`.
