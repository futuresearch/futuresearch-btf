"""The question as shown to a forecaster, and the forecast it must return."""

from __future__ import annotations

from itertools import pairwise
from typing import TypeGuard

SYSTEM = """You are a forecaster. Today is {present_date}. You will be asked about an event whose outcome is not yet known.

You can research it only with the tools provided: `search` looks through web pages captured on or before today, and
`read_page` opens one of them. There is no other access to the internet. When you are done, call `submit_forecast`
exactly once."""

#: The no-research baseline: the same question and answer format, no search or reader.
SYSTEM_CLOSED_BOOK = """You are a forecaster. Today is {present_date}. You will be asked about an event whose outcome is not yet known.

You have no research tools and no access to the internet: forecast from what you already know. Call `submit_forecast`
exactly once."""

QUESTION = """Question: {question}

Background: {background}

Resolution criteria: {resolution_criteria}

Expected resolution date: {expected_resolution_date}
{answer_format}"""

BINARY_FORMAT = "Answer with `probability`: your probability, from 0 to 1, that the question resolves YES."

NUMERIC_FORMAT = """Units: {units}

Answer with `cdf`: five probabilities, from 0 to 1 and non-decreasing, that the resolved value is BELOW each of
these cutpoints, in order: {cutpoints}."""


def cutpoints(q: dict) -> list[float]:
    return [float(q[f"cutpoint_{k}"]) for k in range(1, 6)]


def render(q: dict, closed_book: bool = False) -> tuple[str, str]:
    """(system, user) messages for one question row."""
    fmt = (
        NUMERIC_FORMAT.format(
            units=q.get("units"), cutpoints=", ".join(f"{c:g}" for c in cutpoints(q))
        )
        if q["question_type"] == "numeric"
        else BINARY_FORMAT
    )
    return (
        (SYSTEM_CLOSED_BOOK if closed_book else SYSTEM).format(
            present_date=str(q["present_date"])[:10]
        ),
        QUESTION.format(**{**q, "answer_format": fmt}),
    )


def as_numbers(probability: object, cdf: object) -> tuple[object, object]:
    """The forecast with numeric strings ("0.3") turned into floats, since some models send
    them that way. Anything that does not parse is left as it was, for `validate` to reject."""

    def num(x: object) -> object:
        if isinstance(x, str):
            try:
                return float(x)
            except ValueError:
                return x
        return x

    return num(probability), [num(x) for x in cdf] if isinstance(cdf, list) else cdf


def _number(x: object) -> TypeGuard[int | float]:
    # bool is an int subclass in Python, but JSON `true` is not a probability
    return isinstance(x, int | float) and not isinstance(x, bool)


def validate(q: dict, probability: object, cdf: object) -> str | None:
    """None if the forecast is well formed for this question, else what is wrong."""
    if q["question_type"] == "numeric":
        if not isinstance(cdf, list) or len(cdf) != 5:
            return "numeric questions need `cdf`: exactly five probabilities"
        if not all(_number(p) for p in cdf):
            return "`cdf` values must be numbers"
        if any(not 0 <= p <= 1 for p in cdf) or any(a > b for a, b in pairwise(cdf)):
            return "`cdf` values must be in [0, 1] and non-decreasing"
        return None
    if not _number(probability) or not 0 <= probability <= 1:
        return "binary questions need `probability` in [0, 1]"
    return None
