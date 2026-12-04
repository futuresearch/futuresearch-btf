"""Score a run file against the release's resolutions.

Binary: Brier score, (p - outcome)^2. Numeric: the mean over the five cutpoints
of (cdf_k - [value < cutpoint_k])^2, a ranked probability score over the six bins
the cutpoints make, scaled to [0, 1] like Brier. Lower is better for both.

Every question of the release ends in exactly one status:

- `scored`: a well-formed answer to a resolved question;
- `pending`: a well-formed answer to a question without a resolution yet;
- `failed`: the line has an `error` (anything but null), whatever else it holds;
- `invalid`: the answer does not pass `prompt.validate` (numeric strings such as
  "0.3" are read as numbers first, as the reference agent does);
- `missing`: the file has no line for the question.

If a question has several lines, the last one counts. Lines that are not a JSON
object with a `question_id`, and lines for questions this release does not have,
are reported and skipped.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import pandas as pd

from .corpus import Release
from .prompt import as_numbers, cutpoints, validate

STATUSES = ["scored", "pending", "failed", "invalid", "missing"]


def score_one(q: dict, rec: dict) -> float | None:
    """The score of a well-formed answer, or None if the question is unresolved."""
    y = q.get("resolution")
    if y is None or (isinstance(y, float) and math.isnan(y)):
        return None
    if q["question_type"] == "numeric":
        cdf = rec.get("cdf")
        if not cdf:
            return None
        return (
            sum((p - float(float(y) < c)) ** 2 for p, c in zip(cdf, cutpoints(q))) / 5
        )
    p = rec.get("probability")
    return None if p is None else (float(p) - float(y)) ** 2


def judge(q: dict, rec: dict | None) -> tuple[str, float | None, str | None]:
    """(status, score, problem) for one question and its forecast line (None if it has none)."""
    if rec is None:
        return "missing", None, None
    if rec.get("error") is not None:
        return "failed", None, str(rec["error"])
    probability, cdf = as_numbers(rec.get("probability"), rec.get("cdf"))
    problem = validate(q, probability, cdf)
    if problem:
        return "invalid", None, problem
    s = score_one(q, {"probability": probability, "cdf": cdf})
    return ("pending", None, None) if s is None else ("scored", s, None)


def read_runs(runs: Path) -> tuple[dict[str, dict], list[int]]:
    """The last line per question_id, and the numbers of the lines that could not be used."""
    latest: dict[str, dict] = {}
    bad: list[int] = []
    for n, line in enumerate(runs.read_text().split("\n"), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad.append(n)
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("question_id"), str):
            bad.append(n)
            continue
        latest[rec["question_id"]] = rec
    return latest, bad


def score(data: Path, runs: Path, *, echo: bool = True) -> pd.DataFrame:
    """One row per question of the release: its status, score and any problem. Prints a summary
    unless `echo` is off."""
    import contextlib
    import io

    if not echo:
        with contextlib.redirect_stdout(io.StringIO()):
            return score(data, runs)
    rel = Release(data)
    latest, bad = read_runs(Path(runs))
    if bad:
        print(
            f"skipped {len(bad)} line(s) that are not a JSON object with a question_id: "
            f"line(s) {bad[:10]}"
        )
    known = set(rel.questions["question_id"])
    # forecasts for questions this release does not have (e.g. a run made on an earlier
    # version, before a question was removed) are reported and left out, not scored
    unknown = [qid for qid in latest if qid not in known]
    if unknown:
        print(
            f"skipped {len(unknown)} forecast(s) for questions not in this release: "
            f"{[u[:8] for u in unknown[:10]]}"
        )
    rows = []
    for qid in rel.questions["question_id"]:
        q = rel.question(qid)
        rec = latest.get(qid)
        status, s, problem = judge(q, rec)
        rows.append(
            {
                "question_id": qid,
                "question_type": q["question_type"],
                "model": rec.get("model") if rec else None,
                "status": status,
                "score": s,
                "problem": problem,
            }
        )
    df = pd.DataFrame(rows)
    counts = (
        pd.crosstab(df["question_type"], df["status"])
        .reindex(columns=STATUSES, fill_value=0)
        .astype(int)
    )
    summary = pd.concat(
        [
            cast(pd.Series, df.groupby("question_type").size()).rename("questions"),
            counts,
            cast(pd.Series, df.groupby("question_type")["score"].mean()).rename(
                "mean_score"
            ),
        ],
        axis=1,
    )
    summary.index.name = None
    print(summary.to_string())
    for status in ("invalid", "failed"):
        hit = df[df["status"] == status]
        if len(hit):
            print(f"\n{status}:")
            shown = cast(pd.DataFrame, hit.head(10)[["question_id", "problem"]])
            for qid, problem in shown.itertuples(index=False):
                print(f"  {qid[:8]}  {problem}")
            if len(hit) > 10:
                print(f"  ... and {len(hit) - 10} more")
    return df
