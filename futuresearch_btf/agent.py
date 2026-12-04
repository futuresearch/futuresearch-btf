"""Reference forecasting agent: a plain tool-calling loop over LiteLLM.

    python -m futuresearch_btf run --data <release dir> --model anthropic/claude-opus-5-5 --out runs/opus.jsonl

Any model LiteLLM can call with tools works (OpenAI, Anthropic, Gemini, vLLM,
OpenRouter, ...). The loop is deliberately minimal: the system prompt and the
question from `prompt.py`, the three tools and one result per tool call. On the
last turn the model is told to submit; from then on research calls are refused
and it gets `FINAL_ATTEMPTS` more turns to call `submit_forecast`. The submit is
asked for in words, not forced through `tool_choice`, because some models
(Claude Opus 5.5 among them) reject a forced tool call. Results append to `--out`
as JSONL, one line per question, and a rerun retries only the questions without a forecast.

Every turn resends the whole conversation, pages read included, so for Claude
models the newest message carries a prompt-cache breakpoint (`_cache_points`)
and the next turn reads everything before it from the cache. OpenAI and Gemini
cache prefixes on their own.

`--closed-book` is the no-research baseline: only `submit_forecast`, and a
system prompt that says there are no tools. `--transcripts DIR` writes each
question's full conversation (tool results included) to `DIR/<question_id>.json`.

From toolset 2 every line also records how it was made (`_record_settings`): the
package version (`btf_tools`), `max_turns` and the caller's `llm_kwargs` with secrets
redacted, so a run can be repeated from its file. Toolset 1 lines keep the
0.2.1 shape.
"""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .corpus import Release
from .prompt import render
from .tools import LATEST_TOOLSET, schemas

NUDGE = "Use one of the tools: search, read_page, or submit_forecast."
NUDGE_CLOSED_BOOK = "Call submit_forecast."
LAST_TURN = "This is your last turn. Call submit_forecast now."
OUT_OF_BUDGET = "The research budget is used up. Call submit_forecast now."
FINAL_ATTEMPTS = 2

#: Setting names whose values are written as REDACTED in a run file's `llm_kwargs`: anything
#: naming a key, secret, token, password, auth (Authorization, X-Auth), cookie or credential.
#: "tokens" (max_tokens, budget_tokens) are counts, not secrets, so they stay.
SECRET_NAME = re.compile(
    r"key|secret|token(?!s)|password|auth|cookie|credential", re.IGNORECASE
)
REDACTED = "<redacted>"


def _redact(x: Any) -> Any:
    """`x` as JSON-ready data, with the value of every dict key that names a secret replaced
    by REDACTED, at any depth (an `api_key`, or an `x-api-key` inside `extra_headers`)."""
    if isinstance(x, dict):
        return {
            str(k): REDACTED if SECRET_NAME.search(str(k)) else _redact(v)
            for k, v in x.items()
        }
    if isinstance(x, (list, tuple)):
        return [_redact(v) for v in x]
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


def _record_settings(
    rec: dict,
    toolset: int,
    max_turns: int,
    llm_kwargs: dict,
    model_cutoff: str | None,
) -> None:
    """What every line records about the run beyond the forecast. Toolset 1 lines are exactly
    the 0.2.1 shape (plus `model_cutoff` when given); later toolsets say which tools, which
    package version, how many turns and which model-call settings made them."""
    if toolset != 1:
        rec["toolset"] = toolset
        rec["btf_tools"] = __version__
        rec["max_turns"] = max_turns
        rec["llm_kwargs"] = _redact(llm_kwargs)
    if model_cutoff:
        rec["model_cutoff"] = model_cutoff


def _cache_points(model: str) -> list[dict]:
    """LiteLLM `cache_control_injection_points` for this model: one breakpoint on the
    newest message for Claude, none for providers that cache without being asked."""
    return [{"location": "message", "index": -1}] if "claude" in model.lower() else []


def _turn_cost(litellm, resp, usage) -> float | None:
    """One call's cost in USD, or None when nothing can price it. The provider's own figure comes
    first (OpenRouter returns `usage.cost`); then LiteLLM's price table. That table raises for a model
    it does not know and returns 0.0 for some it knows without prices, so a zero for a call that used
    tokens is unknown, not free."""
    reported = getattr(usage, "cost", None)
    if isinstance(reported, (int, float)) and not isinstance(reported, bool):
        return float(reported)
    try:
        cost = float(litellm.completion_cost(resp) or 0)
    except Exception:
        return None
    used = int(getattr(usage, "prompt_tokens", 0) or 0) + int(
        getattr(usage, "completion_tokens", 0) or 0
    )
    return None if cost == 0 and used else cost


def _record_served(rec: dict, served: list[tuple], toolset: int) -> None:
    """Who answered: `providers` and `model_versions` (sorted, distinct) and `response_ids` (one per
    call, in order), as the API reported them. Left out when it reported none, and for toolset 1."""
    if toolset == 1:
        return
    providers = sorted({p for p, _m, _i in served if p})
    versions = sorted({m for _p, m, _i in served if m})
    ids = [i for _p, _m, i in served if i]
    if providers:
        rec["providers"] = providers
    if versions:
        rec["model_versions"] = versions
    if ids:
        rec["response_ids"] = ids


def _save_transcript(transcripts: Path | None, rec: dict, messages: list[dict]) -> None:
    if transcripts is None:
        return
    transcripts.mkdir(parents=True, exist_ok=True)
    # bytes with backslashreplace: a lone surrogate a model sent must not lose the forecast
    (transcripts / f"{rec['question_id']}.json").write_bytes(
        json.dumps(
            {**rec, "messages": messages}, default=str, ensure_ascii=False
        ).encode("utf-8", "backslashreplace")
    )


def run_question(
    rel: Release,
    question_id: str,
    model: str,
    max_turns: int = 30,
    closed_book: bool = False,
    transcripts: Path | None = None,
    toolset: int = LATEST_TOOLSET,
    model_cutoff: str | None = None,
    **llm_kwargs,
) -> dict:
    import litellm  # pyright: ignore[reportMissingImports]  # optional: pip install futuresearch-btf[agent]

    # the settings as the caller gave them (what to pass to --llm-kwargs to repeat the run),
    # before the automatic cache breakpoint is added
    given = dict(llm_kwargs)
    points = _cache_points(model)
    if points and "cache_control_injection_points" not in llm_kwargs:
        llm_kwargs = {**llm_kwargs, "cache_control_injection_points": points}
    q = rel.question(question_id)
    # the same definitions every harness gets (tools.TOOLSETS), in OpenAI format
    tools = schemas("openai", closed_book=closed_book, toolset=toolset)
    nudge = NUDGE_CLOSED_BOOK if closed_book else NUDGE
    system, user = render(q, closed_book)
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    rec = {
        "question_id": question_id,
        "model": model,
        "probability": None,
        "cdf": None,
        "rationale": None,
        "turns": 0,
        "searches": 0,
        "reads": 0,
        "cost_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "closed_book": closed_book,
        "error": None,
    }
    # toolset 1 records are exactly the 0.2.1 shape; later toolsets say how they were made
    _record_settings(rec, toolset, max_turns, given, model_cutoff)
    t0 = time.time()
    # (provider, model version, response id) per call: who actually answered (OpenRouter routes one
    # model name to several hosts), recorded from toolset 2 on (toolset 1 keeps the 0.2.1 record)
    served: list[tuple] = []
    for turn in range(max_turns + FINAL_ATTEMPTS):
        final = turn >= max_turns - 1
        if turn == max_turns - 1:
            messages.append({"role": "user", "content": LAST_TURN})
        resp = litellm.completion(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            **llm_kwargs,
        )
        usage = getattr(resp, "usage", None)
        # Anthropic-style fields first, then OpenAI-style prompt_tokens_details (what OpenRouter
        # returns: before 0.5.1 these read 0 for every OpenRouter run)
        details = getattr(usage, "prompt_tokens_details", None)
        rec["input_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
        rec["output_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
        rec["cache_read_tokens"] += int(
            getattr(usage, "cache_read_input_tokens", 0)
            or getattr(details, "cached_tokens", 0)
            or 0
        )
        rec["cache_write_tokens"] += int(
            getattr(usage, "cache_creation_input_tokens", 0)
            or getattr(details, "cache_write_tokens", 0)
            or 0
        )
        served.append(
            tuple(
                v if isinstance(v, str) else None
                for v in (
                    getattr(resp, "provider", None),
                    getattr(resp, "model", None),
                    getattr(resp, "id", None),
                )
            )
        )
        cost = _turn_cost(litellm, resp, usage)
        # one unpriced call makes the total unknown: null, never a sum that looks real
        if cost is None:
            rec["cost_usd"] = None
        elif rec["cost_usd"] is not None:
            rec["cost_usd"] += cost
        rec["turns"] = turn + 1
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        calls = msg.tool_calls or []
        if not calls:
            messages.append({"role": "user", "content": LAST_TURN if final else nudge})
            continue
        for call in calls:
            name = call.function.name
            raw = call.function.arguments or "{}"
            research = name in ("search", "read_page")
            # the JSON check and the budget refusal come before the dispatcher, in this order,
            # so a bad-JSON call on the last turn still gets the JSON error
            try:
                json.loads(raw)
            except (
                ValueError,
                RecursionError,
            ) as e:  # as call_tool: huge ints, deep nesting
                content = json.dumps({"error": f"arguments are not valid JSON: {e}"})
            else:
                if final and research and not closed_book:
                    content = json.dumps({"error": OUT_OF_BUDGET})
                else:
                    if research and not closed_book:
                        rec["searches" if name == "search" else "reads"] += 1
                    result = rel.call_tool(
                        question_id, name, raw, closed_book=closed_book, toolset=toolset
                    )
                    if result.forecast is not None:
                        rec.update(
                            probability=result.forecast["probability"],
                            cdf=result.forecast["cdf"],
                            rationale=result.forecast["rationale"],
                            seconds=round(time.time() - t0, 1),
                        )
                        for key in ("cited_doc_ids", "invalid_cited_doc_ids"):
                            if key in result.forecast:
                                rec[key] = result.forecast[key]
                        _record_served(rec, served, toolset)
                        _save_transcript(transcripts, rec, messages)
                        return rec
                    content = result.text
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": content}
            )
    rec.update(
        error="no valid forecast within max_turns", seconds=round(time.time() - t0, 1)
    )
    _record_served(rec, served, toolset)
    _save_transcript(transcripts, rec, messages)
    return rec


def run(
    data: Path,
    model: str,
    out: Path,
    question_ids: list[str] | None,
    max_turns: int,
    llm_kwargs: dict,
    closed_book: bool = False,
    transcripts: Path | None = None,
    toolset: int = LATEST_TOOLSET,
    model_cutoff: str | None = None,
) -> None:
    rel = Release(data)
    ids = question_ids or rel.questions["question_id"].tolist()
    # a rerun retries questions that errored, and skips the ones with a forecast
    done = set()
    if out.exists():
        # read as the scorer does: a half-written line (a killed run) is skipped, not fatal
        from .score import read_runs

        latest, _bad = read_runs(out)
        mine = {"model": model, "closed_book": closed_book, "toolset": toolset}
        for r in latest.values():
            other = {k: r[k] for k, v in mine.items() if k in r and r[k] != v}
            if other:
                was = ", ".join(f"{k}={v}" for k, v in other.items())
                now = ", ".join(f"{k}={mine[k]}" for k in other)
                raise SystemExit(
                    f"{out} holds forecasts made with {was}; this run has {now}. "
                    "Use another --out."
                )
        done = {qid for qid, r in latest.items() if not r.get("error")}
        if out.read_bytes()[-1:] not in (b"", b"\n"):  # end the half-written line first
            with out.open("a") as fh:
                fh.write("\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, qid in enumerate(ids, 1):
        if qid in done:
            continue
        try:
            rec = run_question(
                rel,
                qid,
                model,
                max_turns,
                closed_book,
                transcripts,
                toolset=toolset,
                model_cutoff=model_cutoff,
                **llm_kwargs,
            )
        except Exception as e:
            rec: dict[str, Any] = {
                "question_id": qid,
                "model": model,
                "error": f"{type(e).__name__}: {e}",
            }
            _record_settings(rec, toolset, max_turns, llm_kwargs, model_cutoff)
        rec["finished_at"] = datetime.now(UTC).isoformat()
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        shown = (
            rec.get("probability")
            if rec.get("probability") is not None
            else rec.get("cdf")
        )
        print(
            f"[{i}/{len(ids)}] {qid[:8]} -> {shown} {rec.get('error') or ''}",
            flush=True,
        )
