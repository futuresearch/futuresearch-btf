# Running your own forecaster on a BTF release

This file is the contract between a release and any forecaster run on it: what to show the model, what answer to
send back, which evidence the forecaster may use, how forecasts are scored and what to report with a result. The
reference agent in this package (`python -m futuresearch_btf run`) follows it, so it doubles as a worked example.

Some BTF releases have numeric questions. BTF-3 open has only binary ones, so you can skip everything about `cdf`
and cutpoints.

It describes `futuresearch-btf` 0.5.4; `CHANGELOG.md` lists what changed between versions. To see the installed
version, run `python -c "import futuresearch_btf; print(futuresearch_btf.__version__)"`.

## What a release contains

BTF-3 open is two Hugging Face datasets: the questions, and the page corpus, which goes in the `corpus/` folder of
the questions download:

```bash
hf download futuresearch-ai/BTF-3-open --repo-type dataset --local-dir <release>
hf download futuresearch-ai/BTF-3-open-corpus --repo-type dataset --local-dir <release>/corpus
```

| Path | What it is |
|---|---|
| `README.md` | The dataset card: what the release is, its numbers and its licence |
| `LICENSE.md` | The licences of the questions, the tools and the pages |
| `PRIVACY.md` | What personal information the release holds, and how to have a page removed |
| `questions.parquet` | One row per question |
| `corpus/question_pages.parquet` | Which question each page was collected for (provenance only) |
| `corpus/pages.parquet` | Every page in the corpus with its text, shared by all questions. From the corpus dataset |

The corpus dataset's own card, licence and `removals.csv` land in `corpus/` too.

The tools need Python 3.11 or later. Install them with `pip install futuresearch-btf`. Add the
`agent` extra for the reference agent and `mcp` for the MCP server, e.g. `pip install "futuresearch-btf[agent]"`.

The first search builds a local index of the corpus and keeps it in `<release>/.btf_index/` (or
`~/.cache/futuresearch_btf/` if the release directory is read-only, or the folder in the `BTF_INDEX_DIR` environment
variable when that is set). A release updated in place gets a new index automatically. This happens once. How
long it takes depends on the corpus, and the dataset card gives the figures for its release. For BTF-3 open (about
250,000 pages) it takes about five minutes and up to 4 GB of memory, and the index needs about 5 GB of disk; after
that, a process searching it uses about 1 GB of memory for one question and up to about 3.5 GB once it has served
every question, as a full run does. Build it before you start parallel workers or MCP servers, with
`Release(<release>).build_index()` or one `python -m futuresearch_btf search --data <release> --question-id <id> "test"`:
two processes building it at the same time can get in each other's way, and a first search inside an MCP session
may hit your client's timeout.

## 1. What to show the model

Each question is one row of `questions.parquet`. Give the model:

- **Today's date:** the date part of `present_date`, a UTC timestamp which the benchmark treats as the
  moment the question was posed. Tell the model that this is today, and that it should
  reason as if nothing after it has happened yet.
- `question`, `background`, `resolution_criteria` and `expected_resolution_date`.
- For numeric questions, `units` and the five cutpoints `cutpoint_1` to `cutpoint_5`.

Never show `resolution` or `resolution_explanation`. They hold the answer, and are empty until the question
resolves.

The wording is yours. `Release.prompt(question_id)` returns the reference agent's prompt as (system, user)
messages. Reuse it or write your own, as long as the model gets this information about the question and nothing
more.

## 2. What to answer

- **Binary questions:** `probability`, a number from 0 to 1: the probability that the question resolves YES.
- **Numeric questions:** `cdf`, a list of five numbers from 0 to 1 that never decrease. The first is the
  probability that the resolved value is below `cutpoint_1`, the second that it is below `cutpoint_2`, and so on.
  "Below" is strict: a value equal to a cutpoint is not below it.

`futuresearch_btf.validate(rel.question(question_id), probability, cdf)` returns `None` for a well-formed answer and a
short message saying what is wrong otherwise; pass `None` for the argument your question type does not use. The
scorer runs the same check on every line (section 5), after reading numeric strings such as `"0.3"` as numbers,
so an answer that fails it is not scored.

## 3. The forecast file

A JSONL file: one JSON object per line, one line per question.

| Field | Needed | Meaning |
|---|---|---|
| `question_id` | always | The question's id from `questions.parquet` |
| `probability` | binary questions | As in section 2 |
| `cdf` | numeric questions | As in section 2 |
| `model` | recommended | The model, named as you would in a report |
| `rationale` | recommended | The forecaster's reasoning, short |
| `cited_doc_ids` | recommended | The `doc_id`s of the pages the forecast relies on; `submit_forecast` takes them from the model (from toolset 2; toolset 3 keeps only ids of pages the question can see) |
| `model_cutoff` | recommended | The model's training data cutoff, `YYYY-MM` or `YYYY-MM-DD`, or `unknown` |
| `closed_book` | optional | `true` if the forecaster did no research |
| `toolset` | optional | The tool definitions the run used (section 6); 1 if absent |
| `btf_tools` | recommended | The `futuresearch-btf` version that served the tools |
| `error` | optional | Only on a line with no forecast: why there is none. The question then counts as failed (even `"error": false` does: leave the field out on success) |

```jsonl
{"question_id": "3f1c9a2e-5d4b-5e8f-9a07-6b2c1d0e4f13", "probability": 0.35, "model": "my-model-v2", "rationale": "The agency has scheduled the vote but ...", "cited_doc_ids": ["a81f03c2-6e1d-4b7a-9c35-2d8e0f4b1a67", "0c9e77d4-3b2a-4f18-8e6c-9a1d5b7c2e40"], "model_cutoff": "2026-03"}
{"question_id": "9b7e4d10-2c6a-5f3e-8d21-4a5b6c7d8e90", "cdf": [0.05, 0.2, 0.5, 0.8, 0.95], "model": "my-model-v2", "model_cutoff": "2026-03"}
```

A line that is not a JSON object with a `question_id` is reported and skipped. The scorer ignores fields it does
not know, so you can keep your own (cost, turns, timing) on the same line. If a question appears on several
lines, the last one counts, so a retry can simply be appended. Lines for questions the release does not contain
are skipped and reported. Keep one file per configuration (model, prompt, settings).

From 0.5.1 (toolsets 2 and 3) the reference agent also writes who answered, as the API reported it: `providers`
(the hosts that served the calls, e.g. `Anthropic`), `model_versions` and `response_ids` (one per call; OpenRouter's
let you look a call up later). Pin a host through the model call's settings to make a rerun use the same one.

From 0.5.2 (toolsets 2 and 3) every line the reference agent writes also says how it was made: `btf_tools` (the
version), `max_turns` and `llm_kwargs` (the `--llm-kwargs` settings, ready to pass again). In `llm_kwargs`, the
value of any setting whose name contains key, secret, token, password, auth, cookie or credential, at any depth,
is written as `"<redacted>"`; names with "tokens", such as `max_tokens`, are counts and are kept. Even so, keep
API keys in environment variables rather than in `--llm-kwargs`.

The reference agent writes `model`, `rationale`, `closed_book`, `toolset` and `cited_doc_ids` (from toolset 2;
`null` when the model cites nothing; from toolset 3, `invalid_cited_doc_ids` lists citations that named no page
the question can see) and `model_cutoff` with `--model-cutoff`, plus its own counts of turns,
searches, reads, tokens and cost. `cost_usd` is the provider's own figure when it reports one (OpenRouter
does), otherwise LiteLLM's price table, and `null` when neither can price a call: a model LiteLLM does not
know, or one it lists without prices. From toolset 2, `result.forecast` carries `toolset` too, so a line written from it
is labelled.

## 4. What evidence the forecaster may use

The rule that keeps scores comparable: **a forecaster may use the pages its question can see and what its model
already knows, and nothing else.**

- **No live web.** No search engines, no fetching URLs from the internet, and no other datasets or APIs that carry
  information from after `present_date`. If you can, run the forecaster with network access off, apart from your
  model endpoint.
- **The research window.** A question can see the pages scraped inside its window, from `date_cutoff_start` to
  `date_cutoff_end`, both inclusive. When the corpus holds several copies of the same URL, the question sees only
  the latest copy scraped inside its window. `search` and `read_page` apply this rule for you. The window is on
  capture date (`date_scraped`), not publication date, so a page captured inside it can be years old.
- **Your own retriever.** You may index the corpus yourself, with any search method, as long as you apply the same
  rule: for each question, the latest copy of each URL whose `date_scraped` is inside the window, and no other
  pages. All times are UTC; `date_scraped` is ISO 8601 without a time zone suffix, with a fraction of a second
  except for captures on a whole second (parse it as ISO 8601, not with one fixed format). Two details decide the
  edge cases. Two copies are of the same URL only when the URL strings are identical (`http` and `https`, `www.` or
  a trailing slash make different URLs). Times are compared after dropping fractions of a second, from the page
  times and the window ends alike; when two copies of a URL then share a second, the one with the larger `doc_id`
  counts. Check your implementation against `read_page`, which refuses exactly the pages outside the rule; a release
  whose questions share one window and whose pages all fall inside it exercises only the latest-copy part.
- **The end of the window.** `date_cutoff_end` is midnight UTC at the end of the present day, and a page scraped
  at exactly that moment is inside. So a question can see pages captured later on its present day than the moment
  it was posed. Earlier BTF releases worked the same way.
- **The model's own knowledge** is allowed. Record `model_cutoff`: a model whose training data runs past
  `present_date` may already know some outcomes, and its scores should be read with that in mind.
- **`question_pages.parquet`** records which question each page was collected for. You may limit a question's
  research to its own URLs, reading the copy the window rule selects (an older copy listed there may have been
  replaced by a later capture inside the window). You may not reach outside the window.
- **One configuration per result.** Picking the best of several runs by its score overstates skill. If you try
  several prompts or settings, report all of them, or say that you tuned on this release.

## 5. Scoring

```bash
python -m futuresearch_btf score --data <release> --runs forecasts.jsonl
```

- **Binary:** the Brier score, (probability - outcome)², with outcome 1 for YES and 0 for NO.
- **Numeric:** the mean over the five cutpoints of (cdf_k - b_k)², where b_k is 1 if the resolved value is below
  cutpoint_k and 0 otherwise. This is a ranked probability score over the six ranges the cutpoints make, on the
  same 0 to 1 scale as Brier.
- Lower is better. Answering 0.5 on every binary question scores 0.25.
- In `questions.parquet`, `resolution` is 1.0 (YES) or 0.0 (NO) for a binary question and the resolved value for
  a numeric one, and empty until the question resolves.

The scorer prints one row per question type (binary, numeric): the number of questions in the release, how many
are scored, pending, failed, invalid and missing, and the mean score. It does not combine the two types into one
number. Every question has exactly one status:

- **Scored:** a well-formed answer to a resolved question.
- **Pending:** a well-formed answer to a question without a resolution yet. When resolutions are added to a
  release, download it again and rescore the same forecast file.
- **Failed:** the line has an `error` (any value but `null`), even if it also holds an answer.
- **Invalid:** the answer fails `validate()`; numeric strings such as `"0.3"` are read as numbers first. The
  scorer lists the first few with the reason.
- **Missing:** the file has no line for the question.

The mean covers scored questions only, so report the other counts next to it. A mean over fewer questions is not
comparable with a mean over all of them, so rerun failed and missing questions: rerun with the same `--out`, the
reference agent and the example harnesses retry only those. If some still fail, also report the mean with each
failed or missing binary question scored as 0.25, the score of a 0.5 forecast. In Python,
`futuresearch_btf.score.score(release_dir, runs_file)` prints the same summary and returns a table with one row per
question: `question_id`, `question_type`, `model`, `status`, `score` and `problem`.

## 6. Connecting your harness

Four ways, plus a lower-level API. If you already have an agent, the first (Python) or the second (any language) is
the one you want.

### Your own agent loop

Most agent loops give the model a list of tool definitions and run each tool call the model makes. `futuresearch_btf`
supplies both: the definitions in the format your model API takes, and one function that runs any call against
the right question's pages. With the OpenAI SDK the wiring looks like this:

```python
# simplified: examples/openai_chat.py also handles the last turn
import json
import os
from openai import OpenAI
from futuresearch_btf import Release, schemas

client = OpenAI()
rel = Release("<release>")
rel.build_index()                     # once, before any parallel work
tools = schemas("openai")
os.makedirs("runs", exist_ok=True)
with open("runs/mine.jsonl", "a") as out:
    for question_id in rel.question_ids():
        system, user = rel.prompt(question_id)   # or your own wording (section 1)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        line = {"question_id": question_id, "model": "my-model", "error": "no forecast"}
        for turn in range(30):
            msg = client.chat.completions.create(model="my-model", messages=messages, tools=tools).choices[0].message
            messages.append(msg.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
            for call in msg.tool_calls or []:    # every tool call needs its own tool message
                result = rel.call_tool(question_id, call.function.name, call.function.arguments)
                if result.forecast:              # submit_forecast accepted a forecast
                    line = {**result.forecast, "model": "my-model"}
                    break
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result.text})
            if "error" not in line:
                break
        out.write(json.dumps(line) + "\n")
```

Two complete versions are in [`examples/`](https://github.com/futuresearch/futuresearch-btf/tree/main/examples): `openai_chat.py` (the OpenAI SDK, `pip install openai`, or any
OpenAI-compatible server through `--base-url`) and `anthropic_messages.py` (the Anthropic SDK,
`pip install anthropic`; tool results go back as `tool_result` blocks with `is_error=result.is_error`). Each runs a
model over a whole release and writes the forecast file; `--model-cutoff` adds `model_cutoff` to every line,
`--max-turns` (default 30) and `--question-ids` limit the run, and a rerun skips questions that already have a
forecast. Copy one and change what you need. Both end a question as the reference agent does (on the last turn
the model is told to submit, research calls are refused, and it gets two more turns), so a model that keeps
researching still answers. They do not count searches or reads, cache prompts, or keep transcripts, so publish
numbers from the reference agent.

`schemas("openai")` is the Chat Completions format; `schemas("openai-responses")` is the same definitions for the
Responses API, which returns calls as `function_call` items and gets `call.arguments` back as a
`function_call_output` item. The definitions are not strict-mode schemas (optional fields have no `null` type), so
each Responses definition says `"strict": false`; keep it. For a closed-book run, use
`rel.prompt(question_id, closed_book=True)`, `schemas(..., closed_book=True)` and
`call_tool(..., closed_book=True)`; the examples and the MCP server only do research runs. For a harness not
written in Python, use the HTTP server below (or `python -m futuresearch_btf schemas --format ...` for the definitions
alone).

**Toolsets.** The tool definitions and their behaviour come in numbered toolsets, and a released toolset never
changes, so a run can be repeated exactly. Toolset 3 is the default. It is toolset 2 with four changes, made after
the first BTF-3 open runs:

- `search` tells the model what the corpus holds: freely shareable pages, mostly from governments, courts,
  international bodies and Wikipedia; nothing from most news outlets or from behind a paywall (it names examples);
  possibly some openly licensed news and official press releases. It asks for plain words and reads
  `site:<domain>` as a filter on the page's host. Quoted phrases and OR are still ordinary words.
- `read_page` warns that links, for example in the question, may not be in the corpus, and its refusal of such a
  URL says to search for the page instead.
- `read_page` reads a shortened (8 or more characters) or slightly mistyped `doc_id` as the one page it matches.
- `submit_forecast` keeps only cited ids that name a page the question can see, and records the rest as
  `invalid_cited_doc_ids`.

Toolset 2 (0.4.x) reads pages by `doc_id` or by URL, takes `cited_doc_ids` with a forecast, and refuses a
search without a query. Toolset 1 is what 0.2.1 to 0.3.x offered. Use toolsets 1 and 2 only to repeat a
run made with them; each line of a run file says which toolset it used (a line without `toolset` used toolset 1).
`schemas(..., toolset=2)` with `call_tool(..., toolset=2)`, or `python -m futuresearch_btf run --toolset 2`, reproduces
toolset 2, and the same goes for 1. Pass the same toolset to `schemas` and `call_tool`.

**What `call_tool` does.** `rel.call_tool(question_id, name, args)` runs one tool call for one question. `args`
is the call's arguments as a dict, or the JSON string the model sent.

- **Model mistakes never raise.** A call that cannot be served comes back with `output` = `{"error": ...}`, which
  you show the model so it can correct itself, and a `code` that says why. In toolsets 2 and 3: `bad_arguments`
  (not JSON, not an object, a missing, empty or non-string `query`, a query with only `site:` terms (toolset 3), a
  `read_page` with neither `doc_id` nor `url`, or a `max_results` or `page` that cannot be read as an integer),
  `unknown_tool` (the message lists the tools there are), `tool_not_offered` (a research tool in a closed-book
  run), `not_visible` (a page outside the question's window, or one that does not exist) or `invalid_forecast` (an
  answer that fails `validate()`, a `cdf` sent as a string, or `cited_doc_ids` that are not a list of strings).
  Toolset 1 keeps the 0.3.x behaviour: a missing query searches nothing and returns `[]`, a `read_page` without a
  `doc_id` is `not_visible`, and the unknown-tool message does not list the tools.
- **Some mistakes are not refused.** `max_results` and `page` are read with `int()`, so 3.7 counts as 3 and `"5"`
  as 5, and a missing value or 0 means the default. A `probability` sent as the string `"0.3"` is read as 0.3.
  `submit_forecast` does not require a `rationale`. Toolsets 1 and 2 do not check that cited pages exist; toolset 3
  drops the ones that do not, without refusing the forecast. A URL sent as a
  `doc_id` is read as the URL.
- **Harness mistakes do raise:** `UnknownQuestion` (a `KeyError`) for a question id the release does not have,
  `ValueError` for a toolset that does not exist, and `TypeError` for `args` that are not a dict, a string or
  `None`.
- **The window comes from `question_id` alone.** No argument can name a date or another question, so no call can
  widen what a question sees.
- **It keeps no state.** Turn limits, research budgets and what to do once a forecast is accepted are up to your
  harness. It is safe to call from several threads at once (in an async loop, run it with `asyncio.to_thread`),
  and a `Release` can be passed to worker processes.
- **The tools it serves are the tools `schemas()` offers.** `closed_book=True` serves only `submit_forecast`,
  without `cited_doc_ids` (there are no pages to cite).
  `get_question=True` also serves `get_question`, which `schemas()` includes by default only in the MCP format (also
  when closed-book), since otherwise the question is already in the prompt. If you hand a model
  `schemas("mcp")`, call `call_tool` with `get_question=True`.

The `ToolResult` it returns has `name`, `output`, `text` (the output as a string, ready for a tool-result
message), `code`, `is_error`, `forecast` (set when a forecast was accepted: `question_id`, `probability`, `cdf`,
`rationale` and, from toolset 2, `cited_doc_ids` and `toolset`) and `to_dict()` (`name`, `ok`, `code`, `output`,
`forecast`).

### HTTP, from any language

One process serves the whole release over HTTP, JSON in and out. It needs nothing beyond the core install:

```bash
export FUTURESEARCH_BTF_TOKEN=...   # optional; better than --token, which other users of the machine can see
python -m futuresearch_btf serve-http --data <release> --port 8765
```

It listens on this machine only (`--host 127.0.0.1`) unless told otherwise; `--port 0` picks a free port. It builds
the index before it accepts connections (a few minutes the first time; about five on BTF-3 open), then logs
`serving <release> on <url>` to stderr: it is ready when `GET /v1/health` answers 200. With a token set, every endpoint but `/v1/health` needs
`Authorization: Bearer <token>`.

| Endpoint | Reply |
|---|---|
| `GET /v1/health` | `{"ok", "btf_tools", "questions", "pages", "toolsets", "window_endpoints"}` |
| `GET /v1/questions` | `{"questions": [...]}`: the question columns of section 1, never `resolution` or `resolution_explanation` |
| `GET /v1/prompt?question_id=<id>&closed_book=false` | `{"question_id", "system", "user"}`: `Release.prompt` |
| `GET /v1/tools?format=openai&closed_book=false&get_question=false` (`toolset` defaults to the latest, 3) | `{"tools": schemas(...), "toolset", "closed_book", "get_question"}` |
| `POST /v1/call` `{"question_id", "name", "args", "toolset"?, "closed_book"?, "get_question"?}` | `ToolResult.to_dict()` plus `text` |

`args` is the call's arguments as an object, or the JSON string the model sent. Send `/v1/call` the same `toolset`,
`closed_book` and `get_question` that `/v1/tools` reported, so it serves the tools the model was given (`format=mcp`
turns `get_question` on). Give the model `text` as the tool's result: it is exactly what the Python API and the
reference agent show a model, so do not re-serialise `output`. For example:

```bash
H="Authorization: Bearer $FUTURESEARCH_BTF_TOKEN"
curl -s -H "$H" "localhost:8765/v1/tools?format=anthropic"
curl -s -H "$H" localhost:8765/v1/call \
  -d '{"question_id": "<id>", "name": "search", "args": {"query": "FCC open meeting agenda"}}'
```

A model's mistake inside `/v1/call` is a 200 with `"ok": false`. Other status codes are for harness mistakes and
come with `{"ok": false, "error": "<message>"}`: 400 (a malformed body or argument), 401 (missing or wrong token),
403 (window endpoints off), 404 (unknown endpoint or question), 405 (wrong method), 411 (a chunked body: send it
with a `Content-Length`), 413 (a body over 2 MB). A POST without a body is read as `{}`. It is safe to call
concurrently. MCP over HTTP is not offered; use `serve` (stdio) for MCP.

**Per-window endpoints.** With `--window-endpoints`, the server also offers `POST /v1/search`
`{"query", "max_results"?, "domains"?, scope}` and `POST /v1/read` `{"doc_id" or "url", "page"?, scope}`, with the
same reply shape. They are for your own code, such as a retriever or a pre-fetch step, not for a model. The scope is
`"question_id"`, which gives exactly the per-question tools' pages, or `"date_cutoff_start"` and
`"date_cutoff_end"`: ISO 8601 dates and times (a date alone is refused), both inclusive, with the section 4 rule.
Whoever names the window can read pages captured after a question's present date, so keep these endpoints out of a
model's reach; they are off by default for that reason. A window other than a question's own is outside the
benchmark's rule, so say so when you report a score that used one. `domains` keeps only pages on those hosts or
their subdomains, e.g. `["fcc.gov"]`, and searches until it has enough of them. `"with_text": true` adds each
result's searchable text (its first 300,000 characters) as `text`, and `/v1/read` with `"full": true` returns a
whole page (up to 1,000,000 characters, with `chars` and `truncated`) instead of a 20,000-character page.

### The reference agent with your model

Any model that LiteLLM can call with tools:

```bash
python -m futuresearch_btf run --data <release> --model <litellm model string> --out runs/mine.jsonl
```

`--max-turns` caps the model's turns (default 30). Research calls are refused on the last one, and the model then
gets two more turns to submit; one turn can hold several tool calls. `--closed-book` runs the no-research
baseline, which every research run should be compared with. `--transcripts <dir>` keeps each question's whole
conversation as `<dir>/<question_id>.json`. `--llm-kwargs` passes a JSON object to `litellm.completion`. A rerun
with the same `--out` retries only the questions without a forecast in that file, whatever settings produced the
existing lines, so use a new `--out` for each configuration. `--toolset 2` or `--toolset 1` repeats a run made with
an older toolset, and `--model-cutoff 2026-03` records the model's cutoff on every line.

To see what the model's `search` returns for a query, run
`python -m futuresearch_btf search --data <release> --question-id <id> "your query"`. It goes through `call_tool`, so it
gives exactly the results a model gets (10 by default, `-k` for more, `--toolset` for an older toolset), one JSON
line per result.

### MCP

For a harness that speaks MCP:

```bash
python -m futuresearch_btf serve --data <release> --question-id <id> --out forecast.json
```

This starts one MCP server (stdio) for one question, with the latest toolset's tools (toolset 3):

- `get_question()`
- `search(query, max_results=10)`
- `read_page(doc_id=None, url=None, page=1)`
- `submit_forecast(rationale, probability=None, cdf=None, cited_doc_ids=None)`, where `rationale` is required

Their names and descriptions are those of `schemas("mcp")`, and every call runs through `call_tool`. The server
always serves the latest toolset; to repeat a run with an older one, use the Python API or the reference agent. The
server's instructions hold the system prompt, and `get_question` starts with today's date as well, so the model gets
the date even if your client does not pass server instructions on.

A model sees a few differences from `call_tool`. The server publishes input schemas generated from its own
signatures and checks argument types itself first, so a bad argument comes back as an MCP error with the
server's message rather than as `bad_arguments`. `probability` and the values in `cdf` must be JSON numbers (not
`true`, not `"0.3"`), but a whole list sent as a JSON string, such as `"[0.1, 0.2, 0.5, 0.8, 0.9]"`, is parsed
first and accepted. Search results arrive as one content item per result. A refused forecast comes back as
`rejected: <reason>`.

The last valid submission is written to `--out` as one JSON object with `question_id`, `probability`, `cdf`,
`rationale`, `cited_doc_ids` and `toolset` (and `invalid_cited_doc_ids` when some citations named no page the
question can see); add `model` and the other fields from section 3 and append it to your JSONL file.
If the model never submits a valid forecast, nothing is written and a file left at that path from an earlier run
stays as it was, so use a new `--out` per question and write the `error` line yourself. The server creates the
folder `--out` is in. Most MCP clients take a configuration like this, one server per question:

```json
{"mcpServers": {"btf": {"command": "python", "args": ["-m", "futuresearch_btf", "serve", "--data", "/data/btf3open",
  "--question-id", "<question_id>", "--out", "/runs/<question_id>.json"]}}}
```

### Lower level

`rel.view(question_id)` returns a `QuestionView` with `search(query, max_results)` and `read_page(doc_id, page)`,
scoped to the question's window, for code that wants the results without the tool-call layer.
`futuresearch_btf.render(question_row, closed_book=False)` is the function behind `Release.prompt`. To build your own
retriever instead, apply the window rule in section 4 to `corpus/pages.parquet`. `rel.question(question_id)` and
`rel.questions` return whole rows, `resolution` included, so never pass them to a model as they are.

### What the tools return

`search(query, max_results=10)` returns up to `max_results` results, best first. Each has `doc_id`, `title`,
`url`, `date_scraped`, `score` and `snippet`, the page's best-matching passage (up to 600 characters). Ranking is
BM25 over passages of about 150 words, each indexed with its page's title, and a page ranks by its best passage
among the top 500 passages. Queries are plain words: case and punctuation are ignored, common English stopwords
are dropped (a query of stopwords only returns nothing), words longer than 40 characters are ignored, and there
is no phrase or boolean syntax. In toolset 3, `site:<domain>` keeps only pages whose host is that domain or a
subdomain of it and is not searched as a word; several `site:` terms mean any of them, and a scheme, `www.` or a
path is ignored, so `site:https://www.fcc.gov/x` means fcc.gov. A query with only `site:` terms is refused. In
toolsets 1 and 2, `site:` terms are ordinary words. Search covers the first 300,000 characters of each page. The
same query always returns the same list. The BM25 term statistics come from the whole corpus, pages outside the
question's window included, so scores and order can differ slightly from an index built only on the pages a
question can see; the results themselves are always pages it can see.

`read_page(doc_id=None, url=None, page=1)` returns `doc_id`, `title`, `url`, `date_scraped`, `page`, `n_pages` and
`text`, up to 20,000 characters per page, and serves the whole page however long it is. Give the `doc_id` from a
search result, or the page's `url` (toolset 2; `doc_id` wins if both are given). A URL opens the one copy of that
page the question can see, the latest captured inside its window. Near misses are forgiven, tried in this order
after the URL as given: surrounding spaces and trailing punctuation, a `#fragment`, an upper-case scheme or host,
a slash at the end of the path (before any `?query`), `http` for `https`, and a missing or extra `www.`. The first
variant that matches a visible copy wins, so where `http://x/a` and `https://x/a` are different pages, the one
asked for is served. URLs quoted in a question's background often point to pages that are not in the open corpus
(copyrighted sources, or pages published after the present date); those are refused. A page the question cannot see
returns `{"error": ...}` instead, with the same message whether the corpus has no copy of a URL or only copies
captured later, so a refusal never tells the model that a page changed after today.

`get_question()` returns "Today is <date>." followed by the question as `Release.prompt` renders it.

`submit_forecast(rationale, probability, cdf, cited_doc_ids)` returns "forecast recorded" when the answer passes
`validate()`, and `{"error": ...}` saying what is wrong when it does not.

Out-of-range arguments are clamped, not refused: `max_results` to 1 to 50, `page` to 1 to `n_pages`.
A missing value or 0 means the default (10 results, page 1).

### Stability

A released toolset never changes: toolsets 1, 2 and 3 keep their definitions, behaviour and messages in every later
version (toolset 3 as it is from 0.5.4, the first public version), in the Python API, the HTTP server
and the reference agent (the MCP server serves the latest). The HTTP endpoints under `/v1` follow the same rules as
the Python API. Within a minor version (now 0.5.x) these stay as they are too: the names `futuresearch_btf` exports
(`Release` and its methods `question_ids`, `question`, `questions`, `prompt`, `view`, `build_index` and
`call_tool`; `QuestionView`, `schemas`, `ToolResult`, `ERROR_CODES`, `UnknownQuestion`, `render`, `validate`),
`futuresearch_btf.score.score`, the commands (0.5.2 changed what `search` prints, before any 0.5.x release was public), and
everything a model is shown: the tools, their definitions, the prompts
and the error messages. Patch releases (0.5.2, ...) only add what a model does not see, such as error codes,
`ToolResult` fields, run-file fields, command options or Python functions, so ignore ones you do not know. New
tools, arguments or result fields, or any other change to what a model is shown, come as a new toolset in a new
minor version (0.6.0), with the old toolsets kept. One exception: the text after "arguments are not valid JSON:" is
Python's own message and can differ between Python versions.

## 7. Reporting a result

When you share a score, include:

- the release and the revision of each dataset: the Hugging Face commits you downloaded (`--revision <commit>` on
  each `hf download` pins one). After a plain `hf download`, the first line of a `.metadata` file is the commit
  that file came from: `<release>/.cache/huggingface/download/questions.parquet.metadata` for the questions and
  `<release>/corpus/.cache/huggingface/download/pages.parquet.metadata` for the corpus;
- the `futuresearch-btf` version;
- the model and its training cutoff;
- the harness: the reference agent or your own, closed-book or with research, and whether network access was off;
- the toolset (the `toolset` field on each line), or a description of your own tools;
- the settings: the turn limit and the model call's settings, such as reasoning effort (`max_turns` and
  `llm_kwargs` on each line the reference agent writes), and the host that served the model (`providers`);
- the same model's closed-book score on the same questions;
- the scorer's output, with all of its counts;
- a 95% confidence interval, and for a comparison of two runs, the interval on the per-question difference;
- whether you tried other prompts or settings on this release (section 4).

Publishing the forecast file lets others rescore it question by question. This computes the intervals with a
percentile bootstrap over questions (5,000 resamples), the method the BTF-3 open leaderboard uses. It needs only
`futuresearch-btf` and the packages it installs:

```python
import numpy as np
from futuresearch_btf.score import score

release = "btf3open"   # the folder you downloaded the release to
a = score(release, "runs/a.jsonl", echo=False).set_index("question_id")
b = score(release, "runs/b.jsonl", echo=False).set_index("question_id")
both = a.index[(a.status == "scored") & (b.status == "scored")]
sa, sb = a.loc[both, "score"].to_numpy(float), b.loc[both, "score"].to_numpy(float)
idx = np.random.default_rng(0).integers(0, len(both), (5000, len(both)))
print("A", sa.mean(), np.percentile(sa[idx].mean(1), [2.5, 97.5]))
print("B", sb.mean(), np.percentile(sb[idx].mean(1), [2.5, 97.5]))
print("B - A", (sb - sa).mean(), np.percentile((sb - sa)[idx].mean(1), [2.5, 97.5]))
```

It uses only the questions both runs scored, so check the scorer's counts first. From the spread of scores in our
runs, a 95% interval on one model's mean over all the questions of BTF-3 open would be about ±0.02 to ±0.03. To
compare two models, use the interval on their per-question difference, which is narrower when both find the same
questions hard. Some questions turn on the same event, so they are not fully independent, and a bootstrap over
questions gives intervals that are slightly too narrow.
