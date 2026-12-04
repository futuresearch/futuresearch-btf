"""Run a Claude model with tools over a BTF release, through the Anthropic SDK.

    pip install futuresearch-btf anthropic
    python examples/anthropic_messages.py --data <release> --model <model> --out runs/mine.jsonl

The API key comes from ANTHROPIC_API_KEY as usual. This is a starting point for wiring your
harness, not the reference agent. It ends a question the way the reference agent does (see
LAST_TURN below), but it does not count searches and reads, cache prompts or keep transcripts,
and its model settings are the SDK's defaults, so publish numbers from `python -m futuresearch_btf run`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from futuresearch_btf import Release, schemas

NUDGE = "Use one of the tools: search, read_page, or submit_forecast."
# The reference agent's ending: on the last turn the model is told to submit, research calls are
# refused from then on, and it gets FINAL_ATTEMPTS more turns to make a valid submit. Without
# this, a model that keeps researching loses the question.
LAST_TURN = "This is your last turn. Call submit_forecast now."
OUT_OF_BUDGET = "The research budget is used up. Call submit_forecast now."
FINAL_ATTEMPTS = 2
RESEARCH = ("search", "read_page")


def _tell(messages: list[dict], text: str) -> None:
    """Adds text to the pending user turn (the Messages API wants user and assistant turns to
    alternate, so it joins the tool results rather than following them)."""
    last = messages[-1]
    if last["role"] != "user":
        messages.append({"role": "user", "content": text})
        return
    content = last["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    last["content"] = [*content, {"type": "text", "text": text}]


def forecast(
    rel: Release,
    question_id: str,
    client,
    model: str,
    max_turns: int = 30,
    max_tokens: int = 4096,
) -> dict:
    """One question: the model researches with the tools until it submits a valid forecast."""
    system, user = rel.prompt(question_id)
    messages: list[dict] = [{"role": "user", "content": user}]
    tools = schemas("anthropic")
    for turn in range(max_turns + FINAL_ATTEMPTS):
        final = turn >= max_turns - 1
        if turn == max_turns - 1:
            _tell(messages, LAST_TURN)
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": LAST_TURN if final else NUDGE})
            continue
        results = []
        for block in uses:
            if final and block.name in RESEARCH:
                text, is_error = OUT_OF_BUDGET, True
            else:
                result = rel.call_tool(question_id, block.name, block.input)
                if result.forecast:
                    return {**result.forecast, "model": model}
                text, is_error = result.text, result.is_error
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": text,
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": results})
    return {
        "question_id": question_id,
        "model": model,
        "error": f"no forecast in {max_turns} turns",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="the release directory")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--out", type=Path, required=True, help="JSONL forecast file (appended to)"
    )
    ap.add_argument(
        "--model-cutoff", help="the model's training data cutoff, e.g. 2026-03"
    )
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--question-ids", nargs="+", help="default: every question")
    a = ap.parse_args()

    from anthropic import Anthropic  # pyright: ignore[reportMissingImports]

    client = Anthropic()
    rel = Release(a.data)
    rel.build_index()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = (
        set()
    )  # a rerun skips questions whose last line is a forecast, as the scorer reads it
    if a.out.exists():
        last = {}
        for line in a.out.read_text().split("\n"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                last[rec.get("question_id")] = rec
        done = {qid for qid, rec in last.items() if rec.get("error") is None}
        if a.out.read_bytes()[-1:] not in (b"", b"\n"):  # end a half-written line first
            with a.out.open("a") as fh:
                fh.write("\n")
    for qid in a.question_ids or rel.question_ids():
        if qid in done:
            continue
        try:
            rec = forecast(rel, qid, client, a.model, a.max_turns)
        except Exception as e:  # an API failure fails this question, not the run
            rec = {
                "question_id": qid,
                "model": a.model,
                "error": f"{type(e).__name__}: {e}",
            }
        if a.model_cutoff:
            rec["model_cutoff"] = a.model_cutoff
        with a.out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        answer = (
            rec.get("cdf") if rec.get("probability") is None else rec["probability"]
        )
        print(qid[:8], answer, rec.get("error") or "")


if __name__ == "__main__":
    main()
